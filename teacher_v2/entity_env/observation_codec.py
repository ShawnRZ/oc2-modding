"""Bounded, pickle-free array encoding for Teacher and RGB observations."""
import base64

import numpy as np


SPECIFICATIONS = {
    "map": ((32, 32, 40), np.dtype("<f4")),
    "global": ((88,), np.dtype("<f4")),
    "rgb": ((180, 320, 3), np.dtype("u1")),
}


def encode_observation(value, mode, schema):
    if mode not in ("state", "rgb", "hybrid") or not isinstance(schema, str) or not schema:
        raise ValueError("Invalid mode or schema")
    expected = {"state": {"map", "global"}, "rgb": {"rgb"},
                "hybrid": {"map", "global", "rgb"}}[mode]
    arrays = {"rgb": value} if mode == "rgb" else value
    if not isinstance(arrays, dict) or set(arrays) != expected:
        raise ValueError("Unexpected observation fields")
    result = {}
    for name, value in arrays.items():
        shape, dtype = SPECIFICATIONS[name]
        array = np.asarray(value)
        if array.shape != shape or array.dtype != dtype or not np.isfinite(array).all():
            raise ValueError("Invalid observation array: " + name)
        result[name] = {"shape": list(shape), "dtype": dtype.str,
                        "data": base64.b64encode(array.tobytes(order="C")).decode("ascii")}
    return {"mode": mode, "schema": schema, "arrays": result}


def decode_observation(message, mode, schema):
    if message.get("mode") != mode or message.get("schema") != schema:
        raise ValueError("Observation mode or schema mismatch")
    expected = {"state": {"map", "global"}, "rgb": {"rgb"},
                "hybrid": {"map", "global", "rgb"}}.get(mode)
    arrays = message.get("arrays")
    if expected is None or not isinstance(arrays, dict) or set(arrays) != expected:
        raise ValueError("Unexpected observation fields")
    result = {}
    for name, encoded in arrays.items():
        shape, dtype = SPECIFICATIONS[name]
        if encoded.get("shape") != list(shape) or encoded.get("dtype") != dtype.str:
            raise ValueError("Unexpected array specification: " + name)
        data = base64.b64decode(encoded["data"], validate=True)
        if len(data) != int(np.prod(shape)) * dtype.itemsize:
            raise ValueError("Unexpected array size: " + name)
        array = np.frombuffer(data, dtype=dtype).reshape(shape).copy()
        if not np.isfinite(array).all():
            raise ValueError("Nonfinite observation: " + name)
        result[name] = array
    return result["rgb"] if mode == "rgb" else result
