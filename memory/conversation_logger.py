"""
Append user / assistant turns to data/conversation_log.json for demos or submission,
and to data/counsel_eval_records.json as flat { user, assistant } rows for LLM counsel evaluation.
Single-process writes use a threading lock (sufficient for one uvicorn worker).
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from typing import Any, Optional

_lock = threading.Lock()

_DEFAULT_REL = os.path.join("data", "conversation_log.json")
_COUNSEL_EVAL_DEFAULT_REL = os.path.join("data", "counsel_eval_records.json")


def resolved_log_path() -> str:
    """Absolute path to the JSON file (for debugging / submission)."""
    return _log_path()


def resolved_counsel_eval_log_path() -> str:
    """Path to the flat counsel-evaluation JSON (user / assistant records)."""
    return _counsel_eval_path()


def _log_path() -> str:
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    override = (os.getenv("CONVERSATION_LOG_PATH") or "").strip()
    if override:
        p = override if os.path.isabs(override) else os.path.join(base, override)
    else:
        p = os.path.join(base, _DEFAULT_REL)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def _counsel_eval_path() -> str:
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    override = (os.getenv("COUNSEL_EVAL_LOG_PATH") or "").strip()
    if override:
        p = override if os.path.isabs(override) else os.path.join(base, override)
    else:
        p = os.path.join(base, _COUNSEL_EVAL_DEFAULT_REL)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def _empty_counsel_eval_doc() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "purpose": "LLM counsel evaluation: one record per turn with user and assistant messages.",
        "records": [],
    }


def _write_counsel_eval_doc(path: str, doc: dict[str, Any]) -> None:
    payload = json.dumps(doc, indent=2, ensure_ascii=False)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(payload)
    try:
        os.replace(tmp, path)
    except OSError:
        with open(path, "w", encoding="utf-8") as f:
            f.write(payload)
        try:
            os.unlink(tmp)
        except OSError:
            pass


def append_counsel_eval_record(
    *,
    session_id: str,
    user_id: str,
    user_message: str,
    assistant_message: str,
    crisis: bool,
    model: str,
) -> None:
    """Append a flat {user, assistant} record for downstream LLM-as-judge / counsel eval."""
    try:
        import config

        if not config.COUNSEL_EVAL_LOG_ENABLED:
            return

        path = _counsel_eval_path()
        ts = datetime.now(timezone.utc).isoformat()
        record = {
            "timestamp_utc": ts,
            "session_id": session_id,
            "user_id": user_id,
            "user": user_message or "",
            "assistant": assistant_message or "",
            "crisis": crisis,
            "model": model,
        }
        with _lock:
            if os.path.isfile(path):
                with open(path, encoding="utf-8-sig") as f:
                    doc = json.load(f)
            else:
                doc = _empty_counsel_eval_doc()
            doc.setdefault("records", []).append(record)
            doc["updated_at_utc"] = ts
            _write_counsel_eval_doc(path, doc)
    except Exception as e:
        print(f"[conversation_logger] counsel eval append failed: {e}")


def _empty_doc() -> dict[str, Any]:
    return {
        "project": "MindBridge",
        "schema_version": 1,
        "description": "User and assistant messages for submission or evaluation.",
        "sessions": [],
    }


def append_chat_turn(
    *,
    session_id: str,
    user_id: str,
    user_message: str,
    assistant_message: str,
    crisis: bool,
    model: str,
    signals: Optional[dict[str, Any]],
    qdrant_chunks_used: int,
    neo4j_episodes_used: int,
    mood: Optional[str] = None,
) -> None:
    """Best-effort append; failures are printed and never raise to the client.

    Does nothing unless CONVERSATION_LOG_ENABLED=true (off by default: the log
    stores raw user messages). The counsel-eval log has its own flag.
    """
    try:
        import config

        if not config.CONVERSATION_LOG_ENABLED:
            append_counsel_eval_record(
                session_id=session_id,
                user_id=user_id,
                user_message=user_message,
                assistant_message=assistant_message,
                crisis=crisis,
                model=model,
            )
            return
        path = _log_path()
        turn = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "user_message": user_message,
            "assistant_message": assistant_message,
            "crisis": crisis,
            "model": model,
            "mood": mood,
            "signals": signals,
            "qdrant_chunks_used": qdrant_chunks_used,
            "neo4j_episodes_used": neo4j_episodes_used,
        }
        with _lock:
            if os.path.isfile(path):
                with open(path, encoding="utf-8-sig") as f:
                    doc = json.load(f)
            else:
                doc = _empty_doc()

            sessions: list = doc.setdefault("sessions", [])
            sess = next((s for s in sessions if s.get("session_id") == session_id), None)
            if sess is None:
                sess = {
                    "session_id": session_id,
                    "user_id": user_id,
                    "started_at_utc": turn["timestamp_utc"],
                    "turns": [],
                }
                sessions.append(sess)
            sess.setdefault("turns", []).append(turn)
            doc["updated_at_utc"] = turn["timestamp_utc"]

            payload = json.dumps(doc, indent=2, ensure_ascii=False)
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(payload)
            try:
                os.replace(tmp, path)
            except OSError as e:
                # Windows: destination is often locked if open in an editor (WinError 32).
                try:
                    with open(path, "w", encoding="utf-8") as f:
                        f.write(payload)
                except OSError as e2:
                    raise OSError(
                        f"Cannot write {path!r} (close the file in your IDE if it is open). "
                        f"replace: {e!r}; direct write: {e2!r}"
                    ) from e2
                try:
                    os.unlink(tmp)
                except OSError:
                    pass

        append_counsel_eval_record(
            session_id=session_id,
            user_id=user_id,
            user_message=user_message,
            assistant_message=assistant_message,
            crisis=crisis,
            model=model,
        )
    except Exception as e:
        print(f"[conversation_logger] append failed: {e}")


def _clip_one_line(text: str, max_chars: int) -> str:
    s = (text or "").strip().replace("\n", " ")
    if len(s) <= max_chars:
        return s
    return s[: max_chars - 1] + "…"


def _session_last_ts_utc(sess: dict) -> str:
    turns = sess.get("turns") or []
    if turns:
        return (turns[-1].get("timestamp_utc") or "").strip()
    return (sess.get("started_at_utc") or "").strip()


def past_sessions_digest_for_user(
    *,
    user_id: str,
    exclude_session_id: str,
    max_sessions: int = 4,
    max_turns_per_session: int = 5,
    max_chars_per_message: int = 240,
) -> str:
    """
    Build a short text recap of other logged sessions for the same user_id (from
    conversation_log.json). Used so new chat threads can still reference earlier themes.
    """
    try:
        import config

        if not config.PAST_MEMORY_FROM_LOG:
            return ""

        path = _log_path()
        with _lock:
            if not os.path.isfile(path):
                return ""
            with open(path, encoding="utf-8-sig") as f:
                doc = json.load(f)

        sessions: list = doc.get("sessions") or []
        candidates: list[dict] = []
        ex = (exclude_session_id or "").strip()
        uid = (user_id or "").strip() or "default"
        for s in sessions:
            if (s.get("user_id") or "default") != uid:
                continue
            sid = (s.get("session_id") or "").strip()
            if ex and sid == ex:
                continue
            turns = s.get("turns") or []
            if not turns:
                continue
            candidates.append(s)

        if not candidates:
            return ""

        candidates.sort(key=_session_last_ts_utc, reverse=True)
        lines: list[str] = []

        for sess in candidates[:max_sessions]:
            sid = (sess.get("session_id") or "").strip()
            short = sid[-8:] if len(sid) >= 8 else sid or "unknown"
            last_ts = _session_last_ts_utc(sess) or "(unknown time)"
            lines.append(f"--- Earlier chat (session …{short}) — last activity {last_ts} ---")
            turns = sess.get("turns") or []
            for t in turns[-max_turns_per_session:]:
                um = _clip_one_line(t.get("user_message") or "", max_chars_per_message)
                am = _clip_one_line(t.get("assistant_message") or "", max_chars_per_message)
                if um:
                    lines.append(f"USER: {um}")
                if am:
                    lines.append(f"ASSISTANT: {am}")
            lines.append("")

        return "\n".join(lines).strip()
    except Exception as e:
        print(f"[conversation_logger] past_sessions_digest_for_user failed: {e}")
        return ""
