import asyncio
import io
import logging
import os
import shutil
import sys
import time
from datetime import datetime, timezone, timedelta

import discord
from discord import app_commands
from discord.ext import commands
from discord.ext.voice_recv import VoiceRecvClient

# Logging: our app at INFO, libraries at ERROR only
logging.basicConfig(level=logging.WARNING, stream=sys.stdout)
log = logging.getLogger("tldv")
log.setLevel(logging.INFO)
# Suppress all library loggers — errors only
logging.getLogger("discord").setLevel(logging.ERROR)
logging.getLogger("discord.ext.voice_recv").setLevel(logging.ERROR)
logging.getLogger("faster_whisper").setLevel(logging.ERROR)
# Note: bot.run() is called with log_handler=None to prevent discord.py
# from adding its own handler (which causes duplicate log output).

import config
import storage
from recorder import RecordingSession
from transcriber import transcribe

# Active recording sessions: guild_id -> RecordingSession
active_sessions: dict[int, RecordingSession] = {}

KATALA_BOT_ID = config.KATALA_BOT_ID
JST = timezone(timedelta(hours=9))
SILENCE_TIMEOUT = 60 * 60  # 60 minutes

# Domain vocabulary hints for Whisper initial_prompt.
# These bias the model toward correct transcription of technical terms.
_VOCAB_HINTS = [
    # Server-specific bots/users (highest priority)
    "Katala", "しろくま", "えにぐま", "しえら",
    "自我",
    # AI dev tools the user actually uses
    "CLAUDE.md", "agents.md", "Codex", "Claude Code", "MCP",
    # AI models & systems
    "GPT", "GPT-4o", "GPT-5", "ChatGPT",
    "Claude", "Claude Opus", "Claude Sonnet", "Claude Haiku",
    "Gemini", "LLaMA", "Mistral", "Whisper",
    "DALL-E", "DeepSeek", "Grok", "Copilot",
    # Companies & orgs
    "OpenAI", "Anthropic", "NVIDIA", "Microsoft", "Apple", "Amazon", "Tesla",
    # AI/tech terms
    "LLM", "SLM", "FLM", "AGI", "RAG", "API", "GPU", "CUDA", "TPU",
    "Transformer", "プロンプト", "ファインチューニング",
    "マルチモーダル", "トークン",
    # Platforms
    "Discord", "GitHub", "Hugging Face",
    "Python", "TypeScript", "React", "Next.js",
]

_MAX_PROMPT_CHARS = 250  # tested safe up to 284 on 2.4s chunks


def _build_whisper_prompt(vc_member_names: list[str]) -> str:
    """Build Whisper initial_prompt from VC members + domain vocabulary."""
    parts = list(vc_member_names)
    prompt = "、".join(parts)
    for hint in _VOCAB_HINTS:
        candidate = prompt + "、" + hint if prompt else hint
        if len(candidate) > _MAX_PROMPT_CHARS:
            break
        prompt = candidate
    return prompt


def format_timestamp(seconds: float) -> str:
    total = int(seconds)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_datetime(ts: float) -> str:
    dt = datetime.fromtimestamp(ts, tz=JST)
    return dt.strftime("%Y/%m/%d %H:%M")


async def transcribe_wavs(bot: commands.Bot, guild_id: int, wav_files: dict[int, str], initial_prompt: str = "") -> list[dict]:
    """Transcribe all user WAV files and return merged segments."""
    guild = bot.get_guild(guild_id)
    all_segments = []
    participants = []

    for user_id, wav_path in wav_files.items():
        member = guild.get_member(user_id) if guild else None
        display_name = member.display_name if member else f"User#{user_id}"
        participants.append(display_name)

        segments = await asyncio.to_thread(transcribe, wav_path, initial_prompt)
        for seg in segments:
            all_segments.append({
                "user": display_name,
                "start": seg["start"],
                "end": seg["end"],
                "text": seg["text"],
            })

    all_segments.sort(key=lambda s: s["start"])
    return all_segments, participants


def build_transcript(segments: list[dict]) -> str:
    if not segments:
        return "(無音)"
    lines = []
    for seg in segments:
        ts = format_timestamp(seg["start"])
        lines.append(f"[{ts}] {seg['user']}: {seg['text']}")
    return "\n".join(lines)


def save_transcript(guild_id: int, session_start: float, segment_name: str, text: str) -> str:
    """Save transcript text to file, return path."""
    session_dir = os.path.join(
        config.RECORDINGS_DIR,
        str(guild_id),
        f"session_{int(session_start)}",
    )
    os.makedirs(session_dir, exist_ok=True)
    path = os.path.join(session_dir, f"transcript_{segment_name}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def _cleanup_segment_dirs(guild_id: int, session_start_time: float):
    """Remove segment_* subdirectories (WAV files), keeping transcripts."""
    session_dir = os.path.join(
        config.RECORDINGS_DIR, str(guild_id), f"session_{int(session_start_time)}"
    )
    if os.path.isdir(session_dir):
        for entry in os.listdir(session_dir):
            entry_path = os.path.join(session_dir, entry)
            if os.path.isdir(entry_path) and entry.startswith("segment_"):
                shutil.rmtree(entry_path, ignore_errors=True)


async def finalize_session(bot: commands.Bot, guild_id: int):
    """Stop recording, disconnect immediately, then transcribe in background."""
    session = active_sessions.pop(guild_id, None)
    if session is None:
        return

    text_channel = bot.get_channel(session.text_channel_id)

    # Flush any in-progress speech before stopping
    await session.flush_live_transcript()
    wav_files, seg_start, seg_end = session.stop()

    # Disconnect from VC immediately — don't wait for transcription
    await session.voice_client.disconnect()

    if not wav_files:
        if text_channel:
            await text_channel.send(
                "通話から切断しました。`/tldv-log` から、直近3日以内のログを閲覧できます。"
            )
        return

    if text_channel:
        await text_channel.send("切断しました。バックグラウンドで文字起こし中...")

    try:
        all_segments, participants = await transcribe_wavs(bot, guild_id, wav_files, session.initial_prompt)
        transcript_text = build_transcript(all_segments)
        transcript_path = save_transcript(
            guild_id, session.start_time, f"final_{int(seg_start)}", transcript_text,
        )

        storage.add_session(
            guild_id=guild_id,
            channel_name=session.channel.name,
            text_channel_id=session.text_channel_id,
            transcript_path=transcript_path,
            start_time=seg_start,
            end_time=seg_end,
            participants=participants,
        )
        storage.cleanup_old()

        # Clean up WAV segment directories (transcript is saved separately)
        _cleanup_segment_dirs(guild_id, session.start_time)

        if text_channel:
            await text_channel.send(
                "文字起こし完了。`/tldv-log` から、直近3日以内のログを閲覧できます。"
            )
    except Exception as e:
        log.error("Transcription failed during finalize: %s", e, exc_info=True)
        if text_channel:
            await text_channel.send(f"文字起こし中にエラーが発生しました: {e}")


DISCORD_FILE_SIZE_LIMIT = 8 * 1024 * 1024  # 8MB (safe limit for non-boosted servers)
DISCORD_TXT_CHUNK_SIZE = 7 * 1024 * 1024   # 7MB per chunk to stay well under limit


def split_transcript_text(text: str, chunk_size: int = DISCORD_TXT_CHUNK_SIZE) -> list[str]:
    """Split transcript text into chunks that fit within Discord file size limits."""
    encoded = text.encode("utf-8")
    if len(encoded) <= chunk_size:
        return [text]

    chunks = []
    lines = text.split("\n")
    current_chunk_lines = []
    current_size = 0

    for line in lines:
        line_size = len(line.encode("utf-8")) + 1  # +1 for newline
        if current_size + line_size > chunk_size and current_chunk_lines:
            chunks.append("\n".join(current_chunk_lines))
            current_chunk_lines = []
            current_size = 0
        current_chunk_lines.append(line)
        current_size += line_size

    if current_chunk_lines:
        chunks.append("\n".join(current_chunk_lines))

    return chunks


async def send_to_katala(
    channel: discord.abc.Messageable,
    transcript_text: str,
    call_time_str: str,
    channel_name: str,
    caller: discord.Member,
):
    """Send transcript file(s) with katala mention."""
    chunks = split_transcript_text(transcript_text)

    if len(chunks) > 1:
        await channel.send(f"これから{len(chunks)}回に分割してtxtファイルを送ります。")

    for i, chunk in enumerate(chunks):
        suffix = f"_part{i + 1}" if len(chunks) > 1 else ""
        txt_file = discord.File(
            io.BytesIO(chunk.encode("utf-8")),
            filename=f"transcript{suffix}.txt",
        )
        await channel.send(file=txt_file)

    # Send katala mention at the end
    message = (
        f"<@!{KATALA_BOT_ID}> このtxtファイルは、"
        f"{call_time_str} に {channel_name} で行われた通話の議事録です。"
        f"（記録者: {caller.mention}）"
        f"この内容を要約し、箇条書きで出力してください。"
    )
    await channel.send(content=message)


def create_bot() -> commands.Bot:
    intents = discord.Intents.default()
    intents.message_content = True
    intents.voice_states = True

    guild_obj = discord.Object(id=config.GUILD_ID)
    _silence_started = False

    class TldvBot(commands.Bot):
        async def setup_hook(self):
            # Sync slash commands to the target guild
            self.tree.copy_global_to(guild=guild_obj)
            await self.tree.sync(guild=guild_obj)
            log.info("Slash commands synced.")

    bot = TldvBot(command_prefix="!", intents=intents)

    @bot.event
    async def on_ready():
        nonlocal _silence_started
        log.info("Bot ready: %s (ID: %s)", bot.user.name, bot.user.id)
        if not _silence_started:
            _silence_started = True
            bot.loop.create_task(silence_checker())

    async def silence_checker():
        while True:
            await asyncio.sleep(60)
            now = time.time()
            stale = [
                gid for gid, s in active_sessions.items()
                if now - s.last_audio_time > SILENCE_TIMEOUT
            ]
            for gid in stale:
                log.info("Silence timeout for guild %s", gid)
                await finalize_session(bot, gid)

    @bot.event
    async def on_resumed():
        log.info("Gateway resumed")

    @bot.event
    async def on_disconnect():
        log.warning("Gateway disconnected")

    @bot.event
    async def on_connect():
        pass

    @bot.event
    async def on_voice_state_update(
        member: discord.Member,
        before: discord.VoiceState,
        after: discord.VoiceState,
    ):
        # Ignore bot's own voice state changes
        if member.bot:
            return

        guild_id = member.guild.id
        session = active_sessions.get(guild_id)
        if session is None:
            return

        # Don't auto-disconnect within the first 10 seconds (join race condition)
        elapsed = time.time() - session.start_time
        if elapsed < 10:
            return

        channel = session.channel
        human_members = [m for m in channel.members if not m.bot]
        if len(human_members) == 0:
            log.info("All users left VC, finalizing...")
            await finalize_session(bot, guild_id)

    # ── Slash Commands ──

    @bot.event
    async def on_message(message: discord.Message):
        if message.author.bot:
            return
        # Capture text chat messages during active recording sessions
        if message.guild:
            session = active_sessions.get(message.guild.id)
            if session and message.channel.id == session.text_channel_id:
                session.add_text_message(message.author.display_name, message.content)
        await bot.process_commands(message)

    @bot.command(name="leave")
    async def text_leave(ctx: commands.Context):
        """Fallback text command: !leave"""
        log.info("!leave from %s", ctx.author.display_name)
        guild_id = ctx.guild.id
        if guild_id not in active_sessions:
            await ctx.send("録音してないよ。")
            return
        await ctx.send("⏳ 録音停止中...")
        await finalize_session(bot, guild_id)

    @bot.tree.command(name="tldv-join", description="VCに参加して録音を開始します")
    async def tldv_join(interaction: discord.Interaction):
        log.info("/tldv-join from %s", interaction.user.display_name)
        if interaction.user.voice is None:
            await interaction.response.send_message("VCに入ってからコマンドを使ってね。", ephemeral=True)
            return

        channel = interaction.user.voice.channel
        guild_id = interaction.guild.id

        if guild_id in active_sessions:
            await interaction.response.send_message("既に録音中だよ。", ephemeral=True)
            return

        # Defer first so Discord doesn't time out while connecting
        await interaction.response.defer()
        log.info("Connecting to %s...", channel.name)

        try:
            vc = await channel.connect(cls=VoiceRecvClient, self_mute=True)

            # Wait for voice connection to be fully ready
            for _ in range(50):  # up to 5 seconds
                if vc.is_connected():
                    break
                await asyncio.sleep(0.1)

            if not vc.is_connected():
                log.error("Voice connection failed")
                await interaction.followup.send("VC接続に失敗したよ。もう一回試してみて。")
                await vc.disconnect()
                return

            def resolve_user(uid):
                guild = bot.get_guild(interaction.guild.id)
                member = guild.get_member(uid) if guild else None
                return member.display_name if member else f"User#{uid}"

            # Build initial prompt with VC member names + domain vocabulary hints
            vc_members = [m.display_name for m in channel.members if not m.bot]
            initial_prompt = _build_whisper_prompt(vc_members)
            log.info("Whisper prompt (%d chars): %s", len(initial_prompt), initial_prompt)

            # Ignore all bot users in the VC (don't record their audio)
            bot_ids = {m.id for m in channel.members if m.bot}

            session = RecordingSession(
                vc, channel,
                text_channel_id=interaction.channel_id,
                user_resolver=resolve_user,
                initial_prompt=initial_prompt,
                ignored_user_ids=bot_ids,
            )
            session.start()
            active_sessions[guild_id] = session

            await interaction.followup.send(
                f"🎙️ **{channel.name}** で録音開始！\n"
                f"`/tldv-send` → 途中送信（録音継続）\n"
                f"`/tldv-send [番号]` → 過去ログ送信\n"
                f"`/tldv-leave` → 停止＆退出\n"
                f"`/tldv-log` → ログ一覧"
            )
        except Exception as e:
            log.error("tldv-join failed: %s", e, exc_info=True)
            try:
                await interaction.followup.send(f"エラーが発生したよ: {e}")
            except Exception:
                pass

    @bot.tree.command(name="tldv-leave", description="録音を停止してVCから退出します")
    async def tldv_leave(interaction: discord.Interaction):
        log.info("/tldv-leave from %s", interaction.user.display_name)
        guild_id = interaction.guild.id
        if guild_id not in active_sessions:
            await interaction.response.send_message("録音してないよ。", ephemeral=True)
            return

        await interaction.response.send_message("⏳ 録音停止中...")
        await finalize_session(bot, guild_id)

    @bot.tree.command(name="tldv-log", description="直近3日以内の未送信ログを一覧表示します")
    async def tldv_log(interaction: discord.Interaction):
        guild_id = interaction.guild.id
        unsent = storage.get_unsent_sessions(guild_id)

        if not unsent:
            await interaction.response.send_message("未送信のログはないよ。", ephemeral=True)
            return

        embed = discord.Embed(
            title="📋 録音ログ（直近3日）",
            description="`/tldv-send [番号]` で送信できます",
            color=discord.Color.blue(),
        )

        for display_num, (sid, s) in enumerate(unsent, start=1):
            start_str = format_datetime(s["start_time"])
            end_str = format_datetime(s["end_time"])
            duration_min = int((s["end_time"] - s["start_time"]) / 60)
            participants = ", ".join(s["participants"]) if s["participants"] else "不明"

            embed.add_field(
                name=f"#{display_num}　{s['channel_name']}",
                value=(
                    f"📅 {start_str} ～ {end_str}（{duration_min}分）\n"
                    f"👥 {participants}"
                ),
                inline=False,
            )

        await interaction.response.send_message(embed=embed)

    @bot.tree.command(name="tldv-send", description="katalaに議事録を送信します（番号なし=現在の通話を区切って送信）")
    @app_commands.describe(num="ログ番号（省略で現在の通話を区切って送信）")
    async def tldv_send(interaction: discord.Interaction, num: int = None):
        guild_id = interaction.guild.id

        # ── No number: cut current session and send ──
        if num is None:
            session = active_sessions.get(guild_id)
            if session is None:
                await interaction.response.send_message(
                    "現在録音中じゃないよ。過去ログを送るなら `/tldv-log` で番号を確認して `/tldv-send [番号]` を使ってね。",
                    ephemeral=True,
                )
                return

            await interaction.response.defer()

            # Use live buffer if available, otherwise fall back to cut+transcribe
            if len(session.transcript) > 0:
                transcript_text = session.transcript.get_text()
                participants = session.transcript.get_participants()
                seg_start = session.segment_start_time
                seg_end = time.time()
            else:
                wav_files, seg_start, seg_end = session.cut()
                if not wav_files:
                    await interaction.followup.send("音声データがなかったよ。")
                    return
                all_segments, participants = await transcribe_wavs(bot, guild_id, wav_files, session.initial_prompt)
                transcript_text = build_transcript(all_segments)
                for wav_path in wav_files.values():
                    try:
                        os.remove(wav_path)
                    except OSError:
                        pass
                    wav_dir = os.path.dirname(wav_path)
                    if os.path.isdir(wav_dir) and not os.listdir(wav_dir):
                        shutil.rmtree(wav_dir, ignore_errors=True)

            transcript_path = save_transcript(
                guild_id, session.start_time, f"cut_{int(seg_start)}", transcript_text,
            )

            call_time_str = format_datetime(seg_start)
            await send_to_katala(interaction.channel, transcript_text, call_time_str, session.channel.name, interaction.user)

            # Store in log as already sent
            storage.add_session(
                guild_id=guild_id,
                channel_name=session.channel.name,
                text_channel_id=session.text_channel_id,
                transcript_path=transcript_path,
                start_time=seg_start,
                end_time=seg_end,
                participants=participants,
            )
            unsent = storage.get_unsent_sessions(guild_id)
            if unsent:
                last_sid = unsent[-1][0]
                storage.mark_sent(last_sid)

            # Clean up old segment WAVs BEFORE cutting (so we don't delete the new segment)
            _cleanup_segment_dirs(guild_id, session.start_time)

            # Clear buffer and cut segment for fresh start
            session.transcript.clear()
            if not wav_files:
                # Only cut if we didn't already cut above (live path)
                session.cut()

            await interaction.followup.send("✅ 送信完了！録音は継続中。")
            return

        # ── With number: send from log ──
        unsent = storage.get_unsent_sessions(guild_id)

        if not unsent:
            await interaction.response.send_message("未送信のログはないよ。", ephemeral=True)
            return

        if num < 1 or num > len(unsent):
            await interaction.response.send_message(
                f"1～{len(unsent)} の番号を指定してね。`/tldv-log` で確認できるよ。",
                ephemeral=True,
            )
            return

        sid, session_data = unsent[num - 1]
        transcript_path = session_data["transcript_path"]

        if not os.path.exists(transcript_path):
            await interaction.response.send_message("トランスクリプトファイルが見つからなかったよ。", ephemeral=True)
            return

        await interaction.response.defer()

        with open(transcript_path, "r", encoding="utf-8") as f:
            transcript_text = f.read()

        call_time_str = format_datetime(session_data["start_time"])
        await send_to_katala(interaction.channel, transcript_text, call_time_str, session_data["channel_name"], interaction.user)

        storage.mark_sent(sid)
        await interaction.followup.send("✅ 送信完了！")

    @bot.tree.command(name="tldv-show", description="文字起こし結果を表示します（katalaに送信しません）")
    @app_commands.describe(num="ログ番号（省略で現在の通話を区切って表示）")
    async def tldv_show(interaction: discord.Interaction, num: int = None):
        guild_id = interaction.guild.id

        # ── No number: preview current session (non-destructive) ──
        if num is None:
            session = active_sessions.get(guild_id)
            if session is None:
                await interaction.response.send_message(
                    "現在録音中じゃないよ。過去ログを見るなら `/tldv-log` で番号を確認して `/tldv-show [番号]` を使ってね。",
                    ephemeral=True,
                )
                return

            # Use live transcript buffer if available
            if len(session.transcript) > 0:
                transcript_text = session.transcript.get_text()
                await interaction.response.defer()
            else:
                # Fallback: peek and transcribe on demand
                await interaction.response.defer()
                wav_files, seg_start, seg_end = session.peek()

                if not wav_files:
                    await interaction.followup.send("音声データがまだないよ。")
                    return

                all_segments, participants = await transcribe_wavs(bot, guild_id, wav_files, session.initial_prompt)
                transcript_text = build_transcript(all_segments)

                for path in wav_files.values():
                    try:
                        os.remove(path)
                    except OSError:
                        pass

        else:
            # ── With number: show from log ──
            sessions = storage.get_unsent_sessions(guild_id)
            if not sessions:
                await interaction.response.send_message("ログがないよ。", ephemeral=True)
                return
            if num < 1 or num > len(sessions):
                await interaction.response.send_message(
                    f"1～{len(sessions)} の番号を指定してね。",
                    ephemeral=True,
                )
                return

            sid, session_data = sessions[num - 1]
            transcript_path = session_data["transcript_path"]

            if not os.path.exists(transcript_path):
                await interaction.response.send_message("ファイルが見つからなかったよ。", ephemeral=True)
                return

            with open(transcript_path, "r", encoding="utf-8") as f:
                transcript_text = f.read()

            await interaction.response.defer()

        # Send transcript as txt file(s) only
        chunks = split_transcript_text(transcript_text)
        for i, chunk in enumerate(chunks):
            suffix = f"_part{i + 1}" if len(chunks) > 1 else ""
            txt_file = discord.File(
                io.BytesIO(chunk.encode("utf-8")),
                filename=f"transcript{suffix}.txt",
            )
            await interaction.followup.send(file=txt_file)

    @bot.tree.command(name="tldv-delete", description="ログを削除します")
    @app_commands.describe(num="削除するログ番号（/tldv-log で確認）")
    async def tldv_delete(interaction: discord.Interaction, num: int):
        guild_id = interaction.guild.id
        unsent = storage.get_unsent_sessions(guild_id)

        if not unsent:
            await interaction.response.send_message("削除できるログがないよ。", ephemeral=True)
            return

        if num < 1 or num > len(unsent):
            await interaction.response.send_message(
                f"1～{len(unsent)} の番号を指定してね。`/tldv-log` で確認できるよ。",
                ephemeral=True,
            )
            return

        sid, session_data = unsent[num - 1]
        channel_name = session_data["channel_name"]
        start_str = format_datetime(session_data["start_time"])
        storage.delete_session(sid)
        await interaction.response.send_message(
            f"🗑️ #{num}（{channel_name} {start_str}）を削除しました。"
        )

    @bot.tree.command(name="delete-all-tldv-log", description="未送信のログを全て削除します")
    async def tldv_delete_all(interaction: discord.Interaction):
        guild_id = interaction.guild.id
        count = storage.delete_all_sessions(guild_id)
        if count == 0:
            await interaction.response.send_message("削除できるログがないよ。", ephemeral=True)
        else:
            await interaction.response.send_message(f"🗑️ {count}件のログを全て削除しました。")

    return bot


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    os.makedirs(config.RECORDINGS_DIR, exist_ok=True)

    # Pre-load Whisper model at startup so it's ready when needed
    from transcriber import get_model
    get_model()

    bot = create_bot()
    bot.run(config.DISCORD_BOT_TOKEN, log_handler=None)
