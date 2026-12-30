import os, json, hashlib
import numpy as np


def encode_json(x):
    return json.dumps(
        x,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        indent=2,
        default=lambda z: z.item() if isinstance(z, np.generic) else str(z),
    )


def write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    p = path.with_suffix(path.suffix + ".tmp")
    p.write_text(encode_json(data), encoding="utf8")
    os.replace(p, path)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save_csv(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False, encoding="utf-8-sig")
    os.replace(temp, path)


def make_npz(path, **kwargs):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **kwargs)
    os.replace(temp, path)


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
