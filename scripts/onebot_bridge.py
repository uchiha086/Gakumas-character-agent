"""JSONL bridge: OneBot v11 group events on stdin, send_group_msg actions on stdout.

The host owns the platform connection, authentication and message delivery.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from typing import Any

import httpx


def parse_group(event: dict[str, Any]) -> tuple[str, bool]:
    if event.get("post_type") != "message" or event.get("message_type") != "group":
        return "", False
    if not event.get("user_id") or event["user_id"] == event.get("self_id"):
        return "", False
    segments = event.get("message", [])
    if isinstance(segments, str):
        return segments.strip(), False
    text = ""
    mentioned = False
    for part in segments:
        data = part.get("data", {})
        if part["type"] == "text":
            text += data.get("text", "")
        if part["type"] == "at" and str(data.get("qq")) == str(event.get("self_id")):
            mentioned = True
    return text.strip(), mentioned


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--character-id", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    history: dict[str, deque[dict[str, Any]]] = {}
    with httpx.Client(base_url=args.base_url, timeout=60) as client:
        for line in sys.stdin:
            try:
                event = json.loads(line)
                text, mentioned = parse_group(event)
                if not text:
                    continue
                group = int(event["group_id"])
                speaker = str(int(event["user_id"]))
                sid = f"onebot_{args.character_id}_{group}"
                recent = history.setdefault(sid, deque(maxlen=12))
                if not recent:
                    created = client.post("/api/sessions", json={
                        "character_id": args.character_id, "session_id": sid,
                    })
                    if created.status_code != 409:
                        created.raise_for_status()
                sender = event.get("sender", {})
                name = sender.get("card") or sender.get("nickname") or "群友"
                body = {
                    "session_id": sid, "user_input": text, "incremental_bubbles": True,
                    "group_context": {"mode":"group", "speaker_id":speaker, "speaker_name":name,
                                      "mentioned_bot":mentioned, "recent_messages":list(recent)},
                }
                parts: list[str] = []
                completed = False
                with client.stream("POST", "/api/chat/stream", json=body) as response:
                    response.raise_for_status()
                    kind = ""
                    for field in response.iter_lines():
                        if field.startswith("event: "):
                            kind = field[7:]
                        elif field.startswith("data: "):
                            data = json.loads(field[6:])
                            if kind == "bubble_chunk":
                                if data["index"] == len(parts):
                                    parts.append("")
                                parts[data["index"]] += data["delta"]
                            elif kind == "message_replace":
                                parts = [data["final_text"]]
                            elif kind == "trace_complete":
                                completed = not data["aborted"]
                # Platform sends cannot be retracted: wait for the final replacement gate.
                if completed:
                    # Only mirror committed turns into local context; skips/errors stay uncommitted.
                    recent.append({"speaker_id":speaker,"speaker_name":name,"content":text})
                    for part in parts:
                        action = {"action":"send_group_msg", "params":{
                            "group_id":group, "message":part, "auto_escape":True,
                        }}
                        print(json.dumps(action, ensure_ascii=False), flush=True)
                    recent.append({"speaker_name":args.character_id,"is_bot":True,
                                   "content":"\n".join(parts)})
            except (ValueError, KeyError, TypeError, httpx.HTTPError) as exc:
                print(f"bridge_error: {type(exc).__name__}", file=sys.stderr)


if __name__ == "__main__":
    main()
