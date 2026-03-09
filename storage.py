import json
import os
import shutil
import time
import uuid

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
    tmp_path = SESSIONS_FILE + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(sessions, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, SESSIONS_FILE)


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


def _find_by_id(sessions: list[dict], session_id: str) -> int | None:
    """Find index of a session by its UUID. Returns None if not found."""
    for i, s in enumerate(sessions):
        if s.get("id") == session_id:
            return i
    return None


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
        "id": str(uuid.uuid4()),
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


def get_unsent_sessions(guild_id: int) -> list[tuple[str, dict]]:
    """Get unsent sessions for a guild within retention period.

    Returns list of (session_id, session) tuples.
    """
    sessions = _load()
    cutoff = time.time() - (RETENTION_DAYS * 86400)
    results = []
    for s in sessions:
        if s["guild_id"] == guild_id and not s["sent"] and s["end_time"] >= cutoff:
            results.append((s["id"], s))
    return results


def mark_sent(session_id: str):
    """Mark a session as sent by its UUID."""
    sessions = _load()
    idx = _find_by_id(sessions, session_id)
    if idx is not None:
        sessions[idx]["sent"] = True
        _save(sessions)


def delete_session(session_id: str):
    """Delete a single session by its UUID, including all files."""
    sessions = _load()
    idx = _find_by_id(sessions, session_id)
    if idx is not None:
        s = sessions.pop(idx)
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
