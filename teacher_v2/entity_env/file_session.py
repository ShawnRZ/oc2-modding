"""Restart the current local Story 2-1 round through RLStateMod."""
import json
import os
import time
import uuid
from pathlib import Path


class RestartSession:
    def __init__(self, directory=None):
        self.root = Path(directory or Path(os.environ["LOCALAPPDATA"]) / "OC2RLState")
        self.session = uuid.UUID((self.root / "session").read_text(encoding="utf-8-sig")).hex
        if not (self.root / (self.session + ".restart-v1")).is_file():
            raise RuntimeError("Running plugin does not advertise restart-v1")
        self.owner = uuid.uuid4().hex
        self.seq = 0
        self.beat = self.root / f"{self.session}-{self.owner}.beat"

    def request(self, op, timeout, **fields):
        key = uuid.uuid4().hex
        pending = self.root / (key + ".tmp")
        reply = self.root / f"{self.session}-{key}.json"
        pending.write_text(json.dumps(dict(id=key, op=op, owner=self.owner,
                                          seq=self.seq, **fields)), encoding="utf8")
        self.beat.touch()
        try:
            os.rename(pending, self.root / (self.session + ".req"))
        finally:
            pending.unlink(missing_ok=True)
        self.seq += 1
        deadline = time.monotonic() + timeout
        next_beat = time.monotonic() + 1
        while not reply.exists():
            now = time.monotonic()
            if now >= deadline:
                raise TimeoutError(f"{op} outcome unknown, request {key}")
            if now >= next_beat:
                self.beat.touch()
                next_beat = now + 1
            time.sleep(.02)
        while True:
            try:
                data = json.loads(reply.read_text(encoding="utf-8-sig"))
                break
            except PermissionError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"{op} receipt locked, outcome unknown: {key}")
                time.sleep(.02)
        if op in ("step","restart") and "error" not in data and data.get("snapshot_id")!=key:
            raise RuntimeError(f"Invalid receipt identity: {reply}")
        if "error" in data:
            raise RuntimeError(data["error"])
        if op == "restart" and (data.get("snapshot_id") != key or
                data.get("episode_id") != fields["episode"] or data.get("paused") is not True):
            raise RuntimeError("Invalid restart boundary")
        return data
