"""One local Mod lease. Request IDs belong to this owner only."""
import copy
import threading
import uuid
from pathlib import Path

from .file_session import RestartSession


class EpisodeSession:
    def __init__(self, transport=None, *, native=False):
        self.native = native
        self.transport = transport or RestartSession()
        self.episode = None
        self.receipts = {}
        self.closed = False
        self.stop = threading.Event()
        self.lock = threading.RLock()
        self.heartbeat_error = None
        if not self.transport.request("claim", 5).get("claimed"):
            raise RuntimeError("Game session unavailable")
        self.thread = threading.Thread(target=self._heartbeat, daemon=True)
        self.thread.start()

    def _heartbeat(self):
        try:
            while not self.stop.wait(1):
                self.transport.beat.touch()
        except OSError as exc:
            self.heartbeat_error = exc

    def execute(self, op, request_id, *, action=(0, 0), rgb=False, inputs=None):
        key = uuid.UUID(request_id).hex
        signature = (op, tuple(action), rgb)
        with self.lock:
            if key in self.receipts:
                old, result = self.receipts[key]
                if old != signature:
                    raise ValueError("Request ID reused with different arguments")
                if result is None:
                    raise RuntimeError("Unknown outcome; request is not replayable")
                return copy.deepcopy(result)
            if self.closed or self.heartbeat_error:
                self.close()
                raise RuntimeError("Session unavailable")
            if op not in ("restart", "step") or (op == "step" and not self.episode):
                raise ValueError("Active episode required")
            combo=getattr(self.transport,"combo",False) and op=="step"
            if combo:
                if len(action)!=4 or any(len(row)!=4 or any(type(v)!=int or not 0<=v<=(0 if i>=2 else 8 if j==0 else 1) for j,v in enumerate(row)) for i,row in enumerate(action)):
                    raise ValueError("Invalid active chef action")
            elif len(action)!=2 or any(type(a) is not int or a not in range(8) for a in action):
                raise ValueError("Invalid joint action")
            if self.native and inputs is not None:
                raise ValueError("Native input cannot use keyboard driver")
            if any(action) and ((inputs is None and not self.native) or op != "step"):
                raise ValueError("Nonzero actions require a guarded input driver")
            episode = uuid.uuid4().hex if op == "restart" else self.episode
            self.receipts[key] = signature, None
            try:
                try:
                    if any(action) and not self.native:
                        inputs.press(action)
                    result = self.transport.request(op, 100 if op=="restart" else 10,
                                                    episode=episode, rgb=rgb, **({"joint_action":list(action)} if self.native and op=="step" else {}))
                finally:
                    if inputs is not None:
                        inputs.release()
                if result["episode_id"]!=episode or result["seq"]!=self.transport.seq-1:
                    raise RuntimeError("Unexpected response identity")
                if not result["terminated"] and not result["paused"]:
                    raise RuntimeError("Game did not freeze")
                if rgb:
                    result["rgb_path"]=str(self.transport.root / (self.transport.session+"-"+result["snapshot_id"]+".png"))
                    if not Path(result["rgb_path"]).is_file():
                        raise RuntimeError("Missing synchronized RGB")
                self.episode = None if result["terminated"] else episode
                self.receipts[key] = signature, result
                return copy.deepcopy(result)
            except BaseException:
                self.close()
                raise

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            try:
                reply=self.transport.request("close", 5)
                if reply.get("released") is not True:
                    raise RuntimeError("Release not confirmed")
            except RuntimeError as exc:
                if str(exc)!="No matching owner":
                    raise
            finally:
                self.stop.set()
                self.thread.join(2)
                self.transport.beat.unlink(missing_ok=True)
