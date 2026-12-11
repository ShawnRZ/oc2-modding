"""和游戏里 RLBridge（OC2Modding/RLBridge.cs）通信的客户端。

消息格式：4 字节小端长度 + UTF-8 JSON，双向相同。游戏在每一步的边界阻塞主线程，
等这边发来下一条命令，所以两边天然按步对齐。
"""

from __future__ import annotations

import json
import socket
import struct
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 15777
FRAME_RATE = 60  # 游戏里每帧固定 1/60 秒

# 三个目标关卡在场景目录里的编号（GameUtils.GetLevelID()）
SUSHI_1_2 = 2
SUSHI_1_3 = 3
RAPIDS_2_1 = 7

Action = Sequence[int]  # (方向 0–8, J, K, L)


GameAddress = tuple[str, int]  # (host, port)


def load_games(path: str | Path) -> list[GameAddress]:
    """读取游戏实例列表（TOML），格式见 rl/games.example.toml：

        [[games]]
        host = "192.168.1.20"
        port = 15777
    """
    with open(path, "rb") as f:
        data = tomllib.load(f)
    games = [(str(g.get("host", DEFAULT_HOST)), int(g.get("port", DEFAULT_PORT))) for g in data.get("games", [])]
    if not games:
        raise ValueError(f"{path}: no [[games]] entries")
    if len(set(games)) != len(games):
        raise ValueError(f"{path}: duplicate game addresses")
    return games


class BridgeError(RuntimeError):
    """游戏返回了错误消息。"""


class GameBridge:
    """一条到游戏的连接。连上之后游戏进入按步推进，断开后恢复正常。"""

    def __init__(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, timeout: float = 10.0,
                 step_timeout: float = 30.0, reset_timeout: float = 300.0):
        # timeout：建立连接；step_timeout：普通命令（一步正常只要几十毫秒，超时就当掉线）；
        # reset_timeout：开局，包括加载场景和开局倒计时，不要设得太短
        self.address = (host, port)
        self._reset_id = 0
        self.step_timeout, self.reset_timeout = step_timeout, reset_timeout
        try:
            self.sock = socket.create_connection((host, port), timeout=timeout)
        except OSError as e:
            raise ConnectionError(f"cannot connect to game at {host}:{port}: {e}") from e
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    # ---------- 命令 ----------

    def reset(self, level: int | None = None) -> dict[str, Any]:
        """开第 level 关（None = 重开当前关卡），等回合开始后返回第一帧状态。"""
        self._reset_id += 1
        return self._request({"cmd": "reset", "level": level, "request_id": self._reset_id}, self.reset_timeout)

    def step(self, actions: Sequence[Action], frames: int = 6) -> dict[str, Any]:
        """写入每位厨师的动作，推进 frames 帧，返回之后的状态。"""
        acts = [[int(a[0]), int(bool(a[1])), int(bool(a[2])), int(bool(a[3]))] for a in actions]
        return self._request({"cmd": "step", "actions": acts, "frames": int(frames)})

    def state(self) -> dict[str, Any]:
        """读取当前状态，不推进时间。"""
        return self._request({"cmd": "state"})

    def close(self) -> None:
        try:
            self._send({"cmd": "close"})
        except OSError:
            pass
        self.sock.close()

    def __enter__(self) -> GameBridge:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ---------- 收发 ----------

    def _request(self, msg: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
        self.sock.settimeout(timeout or self.step_timeout)
        self._send(msg)
        reply = self._recv()
        if reply.get("type") == "error":
            raise BridgeError(reply.get("message", "unknown error"))
        return reply

    def _send(self, msg: dict[str, Any]) -> None:
        body = json.dumps(msg, separators=(",", ":")).encode("utf-8")
        self.sock.sendall(struct.pack("<i", len(body)) + body)

    def _recv(self) -> dict[str, Any]:
        (length,) = struct.unpack("<i", self._recv_exact(4))
        return json.loads(self._recv_exact(length).decode("utf-8"))

    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("game closed the connection")
            buf += chunk
        return bytes(buf)
