"""Archive a simplex basis proposal for each endpoint. See replay_bases.py."""
from pathlib import Path
import gzip
import numpy as np
import highspy as hs
from two_orders import Certified, LOSS, data, constraints


def main():
    if not __debug__:
        raise RuntimeError("Run without -O.")
    models = {}
    seen = {}
    output = bytearray()
    for k in (2, 3):
        obs, a = constraints(k)
        models[k] = (obs, [Certified(a, sign*LOSS).model for sign in (1, -1)])
    for row, (key, moments, _) in enumerate(data()):
        for k, (indices, pair) in models.items():
            obs = moments[indices]
            tag = (k, obs.tobytes())
            if tag not in seen:
                buf = bytearray()
                for h in pair:
                    m = h.getNumRow()
                    b = np.zeros(m)
                    b[:len(obs)] = obs
                    h.changeRowsBounds(m, np.arange(m, dtype=np.int32), b, b)
                    h.run()
                    assert h.getModelStatus() == hs.HighsModelStatus.kOptimal
                    status, basis = h.getBasicVariables()
                    assert status == hs.HighsStatus.kOk
                    mask = np.zeros(512+m, dtype=np.uint8)
                    mask[np.where(basis < 0, 511-basis, basis)] = 1
                    assert mask.sum() == m
                    buf.extend(np.packbits(mask, bitorder="little").tobytes())
                seen[tag] = bytes(buf)
            output.extend(seen[tag])
        if (row+1) % 380 == 0:
            print(row+1, "rows", flush=True)
    assert len(seen) == 6160
    path = Path(__file__).with_name("bases.bin.gz")
    path.write_bytes(gzip.compress(output, compresslevel=9, mtime=0))
    print(len(output), "raw bytes,", path.stat().st_size, "archived bytes")


if __name__ == "__main__":
    main()
