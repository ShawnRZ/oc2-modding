import os, socket, uuid
from .transport import send, receive
from .gym_v2 import LocalEnv, SCHEMA, pack

def handle(sock):
    env = None
    seen = set()
    schema = SCHEMA
    rpc_sequence=0
    try:
        while True:
            req = receive(sock, 60)
            rid = req.get("id")
            try:
                if uuid.UUID(rid).hex != rid or rid in seen or req["v"] != 1:
                    raise ValueError("Invalid or duplicate request")
                n=req.get("sequence")
                if n is None:
                    if rpc_sequence or len(seen)>=8192:raise ValueError("Legacy session request limit")
                    seen.add(rid)
                else:
                    if seen or type(n)!=int or n!=rpc_sequence+1 or rid!=f"{n:032x}":
                        raise ValueError("Invalid RPC sequence")
                    rpc_sequence=n
                op, params = req["method"], req["params"]
                result = {}
                if op == "health":
                    result = dict(backend="RLStateMod",schema=schema)
                elif op == "ping":
                    result = dict(pong=True)
                elif op in ("reset","step"):
                    if op == "reset":
                        mode = params["mode"]
                        if params["schema"] != schema or mode != "state":
                            raise ValueError("Unsupported observation contract")
                        if env is None:
                            env = LocalEnv()
                        if env.mode != mode:
                            raise ValueError("Mode changed within session")
                        obs, info = env.reset(options=params.get("options"))
                        step_id = 0
                    else:
                        if env is None:
                            raise ValueError("Reset required")
                        obs,reward,terminated,truncated,info = env.step(params["action"])
                        step_id += 1
                        result.update(reward=reward,terminated=terminated,truncated=truncated)
                    result.update(info=dict(info,step_id=step_id,schema=schema),
                                  observation=pack(obs))
                elif op == "close":
                    if env is not None:
                        env.close()
                        env = None
                else:
                    raise ValueError("Unknown method")
                send(sock,dict(v=1,id=rid,ok=True,result=result))
                if op == "close":
                    return
            except Exception as exc:
                send(sock,dict(v=1,id=rid,ok=False,error=str(exc)))
                return
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    with socket.socket() as listener:
        listener.bind(("127.0.0.1",int(os.environ.get("OC2_V2_PORT","8765"))))
        listener.listen(1)
        while True:
            conn,_ = listener.accept()
            with conn:
                try:
                    handle(conn)
                except (OSError,ValueError) as exc:
                    print(repr(exc),flush=True)
