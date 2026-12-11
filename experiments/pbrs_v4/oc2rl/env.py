"""Gymnasium 环境：通过 RLBridge 按步驱动游戏。

- 观测：编码器的输出（文档 13.1 节），一个 Dict，每项对应 Observation 的一个数组
- 动作：MultiDiscrete([9, 2, 2, 2] × 厨师数)，每位厨师一组（方向、J、K、L），文档第 8 节
- 奖励：这一步的分数增量（文档 12.5 节）；可选加上势函数塑形（shaping.py），单位都是分
- 回合结束：游戏回合结束（生存模式时间耗尽）时 terminated = True
"""

from __future__ import annotations

import dataclasses
import functools
import multiprocessing
import signal
import struct
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .bridge import DEFAULT_HOST, DEFAULT_PORT, RAPIDS_2_1, SUSHI_1_2, SUSHI_1_3, BridgeError, GameBridge
from .encoder import (
    CHEF_CODE_COLS,
    CHEF_DIM,
    GLOBAL_DIM,
    LOOSE_CODE_COLS,
    LOOSE_DIM,
    MAX_CHEFS,
    MAX_LOOSE,
    MAX_ORDERS,
    MAX_STATIONS,
    ORDER_CODE_COLS,
    ORDER_DIM,
    STATION_CODE_COLS,
    STATION_DIM,
    Observation,
    encode,
)
from .shaping import Shaper, ShapingConfig, count_fires, potential

TARGET_LEVELS = (SUSHI_1_2, SUSHI_1_3, RAPIDS_2_1)
# 通信出错：连接断开、超时、对方发来坏数据、游戏拒绝开局（例如还停在标题画面）
_FAILURES = (OSError, BridgeError, ValueError, struct.error)
CODE_LIMIT = 64  # 编码字段取值上限（不含）。编码表只追加，留足余量
NUM_DIRECTIONS = 9


def _part_space(rows: int, dim: int, code_cols: tuple[int, ...]) -> dict[str, spaces.Box]:
    n_codes = len(code_cols)
    return {
        "codes": spaces.Box(0, CODE_LIMIT - 1, (rows, n_codes), np.int64),
        "nums": spaces.Box(-np.inf, np.inf, (rows, dim - n_codes), np.float32),
        "mask": spaces.Box(0.0, 1.0, (rows,), np.float32),
    }


def observation_space() -> spaces.Dict:
    """和 Observation 的字段一一对应（去掉 warnings）。"""
    parts = {
        "order": _part_space(MAX_ORDERS, ORDER_DIM, ORDER_CODE_COLS),
        "chef": _part_space(MAX_CHEFS, CHEF_DIM, CHEF_CODE_COLS),
        "station": _part_space(MAX_STATIONS, STATION_DIM, STATION_CODE_COLS),
        "loose": _part_space(MAX_LOOSE, LOOSE_DIM, LOOSE_CODE_COLS),
    }
    entries: dict[str, spaces.Space] = {"global_nums": spaces.Box(-np.inf, np.inf, (GLOBAL_DIM,), np.float32)}
    for name, part in parts.items():
        for key, space in part.items():
            entries[f"{name}_{key}"] = space
    return spaces.Dict(entries)


_OBS_FIELDS = tuple(f.name for f in dataclasses.fields(Observation) if f.name != "warnings")


def to_dict(obs: Observation) -> dict[str, np.ndarray]:
    return {name: getattr(obs, name) for name in _OBS_FIELDS}


class OC2Env(gym.Env):
    """连接一个正在运行的游戏（已装好 mod，本地双人，已在地图上选好生存模式）。

    reset(options={"level": 3}) 指定关卡；不指定时从 levels 里随机选。
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        levels: Sequence[int] = TARGET_LEVELS,
        n_chefs: int = 2,
        frames_per_step: int = 6,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        shaping: ShapingConfig | None = None,
        retry_interval: float | None = None,
    ):
        """retry_interval：None = 同步开局、通信出错直接抛异常（冒烟测试用）；给一个秒数 = 容错模式：
        开局在后台进行（见 _poll_reset），掉线后隔这么久重连一次（见 _go_offline）。"""
        if not 1 <= n_chefs <= MAX_CHEFS:
            raise ValueError(f"n_chefs must be 1..{MAX_CHEFS}")
        self.levels = tuple(levels)
        self.n_chefs = n_chefs
        self.frames_per_step = frames_per_step
        self.host, self.port = host, port
        self.retry_interval = retry_interval

        self.observation_space = observation_space()
        self.action_space = spaces.MultiDiscrete([NUM_DIRECTIONS, 2, 2, 2] * n_chefs)

        self._bridge: GameBridge | None = None
        self._shaping_cfg = shaping or ShapingConfig()  # 不塑形时也算 Φ，记日志用
        self._shaper = Shaper(shaping) if shaping is not None else None
        self._score = 0
        self._last_obs: dict[str, np.ndarray] | None = None
        # 最近一次真实回复里的原始快照（录制用，见 recording.RecordEpisodes）；不放进 info，
        # 免得每步约 20 KB 的快照在向量环境的进程之间传来传去
        self.last_snapshot: dict[str, Any] | None = None
        # 容错模式（retry_interval 不是 None）的状态，见 _poll_reset：
        #   online  已连接，回合进行中
        #   loading 后台线程正在（重新）连接并开局；step 返回占位数据
        #   offline 掉线了，等到 _next_retry 再启动后台开局；step 返回占位数据
        self._state = "loading"
        self._reconnecting = True  # 正在从“没连上”恢复（含第一次连接），只用来打日志
        self._next_retry = 0.0
        self._job: threading.Thread | None = None
        self._job_result: tuple[dict[str, np.ndarray], dict[str, Any]] | None = None
        self._job_error: str | None = None

    # ---------- Gymnasium 接口 ----------

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        level = (options or {}).get("level")
        if level is None:
            level = int(self.np_random.choice(self.levels))
        if self.retry_interval is None:
            return self._reset(level)
        return self._poll_reset(level)

    def step(self, action):
        if self.retry_interval is not None and self._state != "online":
            # 加载中或离线：每一步都是长度为 1 的“回合”，让向量环境马上调 reset 去查看后台开局。
            # 立即返回，不能等：向量环境每一步要等所有游戏，这里慢了会拖慢其他在线的游戏
            return self._placeholder_obs(), 0.0, False, True, self._placeholder_info()

        acts = np.asarray(action, dtype=np.int64).reshape(self.n_chefs, 4)
        try:
            reply = self._connect().step(acts.tolist(), self.frames_per_step)
        except _FAILURES as e:
            if self.retry_interval is None:
                raise
            self._go_offline(f"step failed: {e}")
            return self._placeholder_obs(), 0.0, False, True, self._placeholder_info()

        if reply.get("snapshot") is None:
            # 已经离开厨房（不该发生）：回合按结束处理
            assert self._last_obs is not None
            return self._last_obs, 0.0, True, False, {
                "warnings": ["no snapshot: not in a kitchen"], "score_reward": 0.0, "shaping_reward": 0.0,
                "potential": 0.0, "fires": 0, "placeholder": False, "offline": False}

        terminated = bool(reply["done"])
        score = _total_score(reply["snapshot"])
        score_reward = float(score - self._score)
        self._score = score
        obs, info = self._observe(reply)
        shaping_reward = 0.0
        if self._shaper is not None:
            shaping_reward = self._shaper.step(info["potential"], terminated)
        info["score_reward"] = score_reward
        info["shaping_reward"] = shaping_reward
        return obs, score_reward + shaping_reward, terminated, False, info

    def close(self):
        if self._job is not None:
            self._job.join(timeout=1.0)
        if self._bridge is not None:
            self._bridge.close()
            self._bridge = None

    # ---------- 内部 ----------

    def _reset(self, level: int):
        reply = self._connect().reset(level)
        if reply.get("chefs", 0) < self.n_chefs:
            raise BridgeError(f"game has {reply.get('chefs')} chefs wired, env expects {self.n_chefs}")
        snapshot = reply["snapshot"]
        self._score = _total_score(snapshot)
        obs, info = self._observe(reply)
        info["level"] = level
        if self._shaper is not None:
            self._shaper.reset(info["potential"])
        return obs, info

    def _poll_reset(self, level: int):
        """容错模式的 reset：开局（加载场景、开局倒计时，几秒钟）在后台线程里做，没做完就先返回
        占位数据。这样一个游戏在开局时，其他游戏不用陪着等（向量环境每一步要等所有游戏）。

        回合正常结束、截断、掉线后重连，都走这里。
        """
        if self._job is not None and not self._job.is_alive():
            self._job = None
            result, error = self._job_result, self._job_error
            self._job_result = self._job_error = None
            if result is not None:
                self._state = "online"
                if self._reconnecting:
                    self._reconnecting = False
                    _log(f"game {self.host}:{self.port} online (level {result[1]['level']})")
                return result
            self._go_offline(f"reset failed: {error}")
        if self._job is None and (self._state != "offline" or time.monotonic() >= self._next_retry):
            self._state = "loading"
            self._job = threading.Thread(target=self._run_reset, args=(level,), daemon=True)
            self._job.start()
        return self._placeholder_obs(), self._placeholder_info()

    def _run_reset(self, level: int) -> None:
        """后台线程：（需要时先连接）开局。加载期间主线程不碰连接和计分状态，所以这里可以直接改。"""
        try:
            self._job_result = self._reset(level)
        except _FAILURES as e:
            self._job_error = str(e)
            if self._bridge is not None:
                try:
                    self._bridge.sock.close()
                except OSError:
                    pass
                self._bridge = None

    def _connect(self) -> GameBridge:
        if self._bridge is None:
            self._bridge = GameBridge(self.host, self.port)
        return self._bridge

    def _go_offline(self, reason: str) -> None:
        """掉线容错：断开连接，之后的 step 都返回截断的占位数据（info["placeholder"] = True，
        训练时不使用），reset 每隔 retry_interval 秒在后台尝试重连并重新开局，成功后自动恢复。"""
        if not self._reconnecting:
            _log(f"game {self.host}:{self.port} offline ({reason}); retrying every {self.retry_interval:.0f}s")
            self._reconnecting = True
        if self._bridge is not None:
            try:
                self._bridge.sock.close()
            except OSError:
                pass
            self._bridge = None
        self._state = "offline"
        self._next_retry = time.monotonic() + (self.retry_interval or 0.0)

    def _placeholder_obs(self) -> dict[str, np.ndarray]:
        return {k: np.zeros(sp.shape, dtype=sp.dtype) for k, sp in self.observation_space.spaces.items()}

    def _placeholder_info(self) -> dict[str, Any]:
        """占位数据的 info：placeholder = 这一步没有真实数据（加载中或掉线），offline = 掉线了。"""
        return {"placeholder": True, "offline": self._reconnecting, "score_reward": 0.0, "shaping_reward": 0.0,
                "potential": 0.0, "fires": 0, "warnings": []}

    def _observe(self, reply: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        encoded = encode(reply["snapshot"])
        self._last_obs = to_dict(encoded)
        self.last_snapshot = reply["snapshot"]
        info = {
            "score": self._score,
            "step": reply.get("step"),
            "frame": reply.get("frame"),
            "time": reply.get("time"),
            "warnings": encoded.warnings,
            "potential": potential(reply["snapshot"], self._shaping_cfg),  # 这一帧真实的 Φ（回合结束时也不置 0）
            "fires": count_fires(reply["snapshot"]),
            "placeholder": False,
            "offline": False,
        }
        return self._last_obs, info


def _total_score(snapshot: dict[str, Any]) -> int:
    return int((snapshot.get("score") or {}).get("total", 0))


# ---------- 多开 ----------


def make_env(
    host: str,
    port: int,
    levels: Sequence[int] = TARGET_LEVELS,
    frames_per_step: int = 6,
    shaping: ShapingConfig | None = None,
    max_episode_steps: int | None = None,
    retry_interval: float | None = 10.0,
    record_dir: str | Path | None = None,
    record_every: int = 1,
    record_meta: dict[str, Any] | None = None,
    ignore_interrupt: bool = False,
) -> gym.Env:
    """一个游戏实例对应的环境；max_episode_steps 到了就截断（truncated = True）。
    默认开启容错模式：开局在后台进行，不拖慢其他游戏；某个游戏掉线时训练继续，它恢复后自动接回来。

    record_dir：给了就把每 record_every 局录 1 局（recording.RecordEpisodes，套在最外层才看得到截断），
    record_meta 写进每局的 meta.json，另外自动记下游戏的地址 game。

    ignore_interrupt：在异步向量环境的子进程里忽略 Ctrl+C，由主进程决定什么时候停、再正常关闭
    （见 collect.collect 的 should_stop）。否则 Ctrl+C 会同时打断主进程和子进程，主进程收尾时
    可能抢先结束子进程，正在录的那一局就写不完。在主进程里（同步向量环境）不起作用。
    """
    if ignore_interrupt and multiprocessing.parent_process() is not None:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    env: gym.Env = OC2Env(levels=levels, frames_per_step=frames_per_step, host=host, port=port,
                          shaping=shaping, retry_interval=retry_interval)
    if max_episode_steps:
        env = gym.wrappers.TimeLimit(env, max_episode_steps)
    if record_dir is not None:
        from .recording import RecordEpisodes  # recording 导入了 env，放在这里避免循环导入

        env = RecordEpisodes(env, record_dir, every=record_every,
                             meta={**(record_meta or {}), "game": f"{host}:{port}"})
    return env


def make_vector_env(games: Sequence[tuple[str, int]], asynchronous: bool = True, **kwargs) -> gym.vector.VectorEnv:
    """每个游戏实例（host, port）一个环境，见 bridge.load_games。异步时每个环境在自己的子进程里，
    编码观测可以并行。

    用 SAME_STEP 自动重置：回合结束的那一步直接返回新一局的第一帧，结束前最后一帧在
    info["final_obs"]、最后一步的 info 在 info["final_info"]。
    """
    fns = [functools.partial(make_env, host, port, **kwargs) for host, port in games]
    mode = gym.vector.AutoresetMode.SAME_STEP
    if asynchronous:
        return gym.vector.AsyncVectorEnv(fns, autoreset_mode=mode)
    return gym.vector.SyncVectorEnv(fns, autoreset_mode=mode)


def _info_array(info: dict[str, Any], key: str, n: int) -> np.ndarray:
    """向量环境 info 里某个键的数组；没有的位置（掩码为假）填 0。"""
    values = np.zeros(n, dtype=np.float64)
    if key in info:
        mask = info.get("_" + key, np.ones(n, dtype=bool))
        values[mask] = np.asarray(info[key], dtype=np.float64)[mask]
    return values


def _last_step_info(info: dict[str, Any], ended: np.ndarray, key: str) -> np.ndarray:
    """这一步（结束前最后一步）的值：回合结束的环境从 final_info 里取。"""
    values = _info_array(info, key, len(ended))
    if ended.any() and "final_info" in info:
        final = _info_array(info["final_info"], key, len(ended))
        values[ended] = final[ended]
    return values


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)
