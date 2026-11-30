"""Remove a recording's pure latency before fitting a circuit to it.

A device recorded through an audio interface (or a neural model trained on
such a recording) carries a few samples of round-trip latency that no circuit
produces: a fit then bends its filters to fake the delay, which works for one
level and fails at others. This estimates the latency from the quietest knob
level and writes wet.wav advanced by it (the original stays as wet_raw.wav).

    python3 latency.py TARGET_DIR [--max 64] [--dry-run]

Estimate: least-squares FIR fits of the wet signal from the dry one, each
starting k samples late; the error stays flat while k is under the latency
and jumps once the fit loses the start of the response. The latency is the
last k before the error rises 10% (plus 0.005, for flat curves) above its
running minimum.
"""
import argparse
import os

import numpy as np
import soundfile as sf
from numpy.lib.stride_tricks import sliding_window_view

from search import quiet_mask


def estimate(dry: np.ndarray, wet: np.ndarray, max_lag: int = 64, taps: int = 64,
             rise: float = 1.1, floor: float = 0.005) -> tuple[int, list[float]]:
    width = taps + max_lag
    X = sliding_window_view(np.r_[np.zeros(width - 1), dry], width)[:, ::-1]
    # Every lag's FIR fit uses a column window of X: accumulate the normal
    # equations once (in row blocks, never materializing X), then each lag is a
    # small solve.
    G = np.zeros((width, width))
    b = np.zeros(width)
    for r in range(0, len(X), 65536):
        blk = np.ascontiguousarray(X[r:r + 65536])
        G += blk.T @ blk
        b += blk.T @ wet[r:r + 65536]
    yy = float(wet @ wet)
    errs: list[float] = []
    best = np.inf
    for k in range(max_lag + 1):
        bk = b[k:k + taps]
        h = np.linalg.solve(G[k:k + taps, k:k + taps], bk)
        e = (yy - float(h @ bk)) / yy
        if e > rise * best + floor:
            return k - 1, errs + [e]
        errs.append(e)
        best = min(best, e)
    return max_lag, errs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target")
    ap.add_argument("--max", type=int, default=64, help="largest latency considered (samples)")
    ap.add_argument("--seconds", type=float, default=20.0, help="length of the estimation window")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    raw = os.path.join(a.target, "wet_raw.wav")
    wet_path = raw if os.path.exists(raw) else os.path.join(a.target, "wet.wav")
    wet, sr = sf.read(wet_path, dtype="float64")
    cond, _ = sf.read(os.path.join(a.target, "cond.wav"), dtype="float32")
    quiet = np.nonzero(quiet_mask(cond))[0]  # one contiguous run per knob level
    start = quiet[0] + int(sr)  # skip the first second of the slice
    n = min(int(a.seconds * sr), quiet[-1] - start)
    if n < 2 * sr:
        raise SystemExit(f"{a.target}: the quietest knob level is too short to estimate latency")
    dry, _ = sf.read(os.path.join(a.target, "dry.wav"), dtype="float64", start=start, stop=start + n)
    lag, errs = estimate(dry, wet[start:start + n], a.max)
    print(f"latency {lag} samples ({lag / sr * 1e3:.2f} ms); FIR error by lag: "
          + " ".join(f"{e:.3f}" for e in errs))
    if a.dry_run or lag <= 0:
        return
    if not os.path.exists(raw):
        os.rename(os.path.join(a.target, "wet.wav"), raw)
    sf.write(os.path.join(a.target, "wet.wav"), np.r_[wet[lag:], np.zeros(lag)].astype(np.float32), sr,
             subtype="FLOAT")


if __name__ == "__main__":
    main()
