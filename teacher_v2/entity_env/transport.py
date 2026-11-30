"""Loopback RPC client. One connection owns one Gym session; never retry a step."""
import base64
import json
import math
import socket
import struct
import time
import uuid

import gymnasium as gym
import numpy as np
from gymnasium import spaces


LIMIT = 2_000_000
SHAPE = (180, 320, 3)


def send(sock, obj):
    data = json.dumps(obj, allow_nan=False, separators=(",", ":")).encode()
    if len(data) > LIMIT:
        raise ValueError("Message too large")
    sock.sendall(struct.pack("!I", len(data)) + data)


def receive(sock, timeout):
    deadline = time.monotonic() + timeout

    def exact(n):
        data = bytearray()
        while len(data) < n:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Frame deadline expired")
            sock.settimeout(remaining)
            chunk = sock.recv(n-len(data))
            if not chunk:
                raise ConnectionError("Peer disconnected")
            data.extend(chunk)
        return data

    length, = struct.unpack("!I", exact(4))
    if not 0 < length <= LIMIT:
        raise ValueError("Invalid frame size")
    obj = json.loads(exact(length))
    if not isinstance(obj, dict):
        raise ValueError("Expected JSON object")
    return obj


def observation(msg):
    ob = msg["observation"]
    if ob["shape"] != list(SHAPE) or ob["dtype"] != "uint8":
        raise ValueError("Unexpected RGB specification")
    raw = base64.b64decode(ob["data"], validate=True)
    return np.frombuffer(raw,np.uint8).reshape(SHAPE).copy()


class RemoteGymEnv(gym.Env):
    def __init__(self, port=18765, timeout=15., reset_timeout=150., *, mode=None, schema="teacher21.v1.2"):
        self.port, self.timeout, self.reset_timeout = port, timeout, reset_timeout
        self.sock = None
        self.rpc_sequence=0
        self.active = False
        self.last_rtt_ms = None
        self.observation_space = spaces.Box(0,255,SHAPE,np.uint8)
        self.action_space = spaces.MultiDiscrete([8,8])
        self.mode, self.schema = mode, schema
        if mode not in (None, "rgb", "state", "hybrid"):
            raise ValueError("Unknown observation mode")
        if mode in ("state","hybrid"):
            fields = {k: spaces.Box(-np.inf,np.inf,shape,np.float32)
                      for k,shape in (("map",(32,32,40)),("global",(88,)))}
            if mode=="hybrid":
                fields["rgb"]=self.observation_space
            self.observation_space=spaces.Dict(fields)

    def _observation(self,msg):
        if self.mode is None:
            return observation(msg)
        if __package__:
            from .observation_codec import decode_observation
        else:
            from observation_codec import decode_observation
        return decode_observation(msg["observation"],self.mode,self.schema)

    def _drop(self):
        if self.sock is not None:
            self.sock.close()
        self.sock = None
        self.rpc_sequence=0
        self.active = False

    def _rpc(self, method, **params):
        try:
            if self.sock is None:
                self.sock = socket.create_connection(("127.0.0.1",self.port),self.timeout)
                self.sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
            sequence={}
            req = uuid.uuid4().hex
            if self.schema=="oc2.entity.v2.cucumber17":
                self.rpc_sequence=getattr(self,"rpc_sequence",0)+1
                req=f"{self.rpc_sequence:032x}"
                sequence={"sequence":self.rpc_sequence}
            start = time.perf_counter()
            timeout = self.reset_timeout if method=="reset" else self.timeout
            self.sock.settimeout(timeout)
            send(self.sock,dict(v=1,id=req,method=method,params=params,**sequence))
            msg = receive(self.sock,timeout)
            self.last_rtt_ms = (time.perf_counter()-start)*1000
            if msg.get("id")!=req or msg.get("v")!=1 or msg.get("ok") is not True:
                raise RuntimeError(f"{method} {req}: invalid or failed reply: {str(msg.get('error',''))[:500]}")
            if not isinstance(msg.get("result"),dict):
                raise ValueError("Invalid result")
            return msg["result"]
        except BaseException:
            self._drop()
            raise

    def ping(self):
        return self._rpc("ping")

    def health(self):
        return self._rpc("health")

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        try:
            spec = {} if self.mode is None else dict(mode=self.mode,schema=self.schema)
            msg = self._rpc("reset",seed=seed,options=options,**spec)
            frame = self._observation(msg)
            if not isinstance(msg["info"],dict):
                raise ValueError("Invalid reset info")
            self.active = True
            return frame,msg["info"]
        except BaseException:
            self._drop()
            raise

    def step(self, action):
        action = np.asarray(action)
        if not self.active:
            raise RuntimeError("Reset required")
        if action.dtype.kind not in "iu" or not self.action_space.contains(action):
            raise ValueError("Expected two integer actions in [0,7]")
        try:
            msg = self._rpc("step",action=action.tolist())
            term,cut,reward = msg["terminated"],msg["truncated"],msg["reward"]
            if (type(term)!=bool or type(cut)!=bool or type(reward) not in (float,int)
                    or not math.isfinite(reward) or not isinstance(msg["info"],dict)):
                raise ValueError("Invalid step reply")
            self.active = not (term or cut)
            return self._observation(msg),float(reward),term,cut,msg["info"]
        except BaseException:
            self._drop()
            raise

    def close(self):
        try:
            if self.sock is not None:
                self._rpc("close")
        finally:
            self._drop()
