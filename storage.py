import json
import os
import shutil
import time

import config

SESSIONS_FILE = os.path.join(config.RECORDINGS_DIR, "sessions.json")
RETENTION_DAYS = 3


def _load() -> list[dict]:
    if not os.path.exists(SESSIONS_FILE):
        return []
    with open(SESSIONS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def _save(sessions: list[dict]):
    os.makedirs(os.path.dirname(SESSIONS_FILE), exist_ok=True)
    with open(SESSIONS_FILE, "w", encoding="utf-8") as f:
        json.dump(sessions, f, ensure_ascii=False, indent=2)


def _delete_session_files(session: dict):
    """Delete all files for a session (WAVs, transcripts, session directory)."""
    transcript_path = session.get("transcript_path", "")
    if not transcript_path:
        return

    # Session directory is 2 levels up from transcript:
    #   recordings/{guild}/session_{ts}/transcript_xxx.txt
    # Or 1 level up if transcript is directly in session dir
    session_dir = os.path.dirname(transcript_path)

    # Walk up to find the session_* directory
    if os.path.basename(session_dir).startswith("session_"):
        # transcript is directly in session dir
        pass
    else:
        # might be in a subdirectory, check parent
        parent = os.path.dirname(session_dir)
        if os.path.basename(parent).startswith("session_"):
            session_dir = parent

    # Delete the entire session directory (WAVs + transcripts + segments)
    if os.path.isdir(session_dir) and os.path.basename(session_dir).startswith("session_"):
        shutil.rmtree(session_dir, ignore_errors=True)


def add_session(
    guild_id: int,
    channel_name: str,
    text_channel_id: int,
    transcript_path: str,
    start_time: float,
    end_time: float,
    participants: list[str],
) -> dict:
    """Store a completed session's metadata."""
    sessions = _load()
    entry = {
        "guild_id": guild_id,
        "channel_name": channel_name,
        "text_channel_id": text_channel_id,
        "transcript_path": transcript_path,
        "start_time": start_time,
        "end_time": end_time,
        "participants": participants,
        "sent": False,
    }
    sessions.append(entry)
    _save(sessions)
    return entry


def get_unsent_sessions(guild_id: int) -> list[tuple[int, dict]]:
    """Get unsent sessions for a guild within retention period.

    Returns list of (index, session) tuples.
    """
    sessions = _load()
    cutoff = time.time() - (RETENTION_DAYS * 86400)
    results = []
    for i, s in enumerate(sessions):
        if s["guild_id"] == guild_id and not s["sent"] and s["end_time"] >= cutoff:
            results.append((i, s))
    return results


def mark_sent(session_index: int):
    """Mark a session as sent by its internal index."""
    sessions = _load()
    if 0 <= session_index < len(sessions):
        sessions[session_index]["sent"] = True
        _save(sessions)


def delete_session(session_index: int):
    """Delete a single session by its internal index, including all files."""
    sessions = _load()
    if 0 <= session_index < len(sessions):
        s = sessions.pop(session_index)
        _delete_session_files(s)
        _save(sessions)


def delete_all_sessions(guild_id: int) -> int:
    """Delete all unsent sessions for a guild. Returns count deleted."""
    sessions = _load()
    cutoff = time.time() - (RETENTION_DAYS * 86400)
    kept = []
    count = 0
    for s in sessions:
        if s["guild_id"] == guild_id and not s["sent"] and s["end_time"] >= cutoff:
            _delete_session_files(s)
            count += 1
        else:
            kept.append(s)
    _save(kept)
    return count


def cleanup_old():
    """Delete sessions and their files older than retention period."""
    sessions = _load()
    cutoff = time.time() - (RETENTION_DAYS * 86400)
    kept = []
    for s in sessions:
        if s["end_time"] < cutoff:
            _delete_session_files(s)
        else:
            kept.append(s)
    _save(kept)
