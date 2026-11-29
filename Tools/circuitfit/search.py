"""Topology search: fit chains of library stages to a recording, rank them.

    python3 search.py TARGET_DIR OUT_DIR [--candidates FILE] [--screen-steps N]
                      [--fit-steps N] [--keep K]

TARGET_DIR holds dry.wav, wet.wav and cond.wav (the knob per sample, read as
(in 2); a constant 1 if the device has no knob). Each candidate is a chain of
stage names from stages.LIBRARY. For each one, short fits screen the unknowns
no gradient can fix from a bad start: the input scale (a wrong one drives a
circuit into its rails, where gradients vanish) and the output polarity (an
inverting stage cannot match a non-inverting target with a positive gain).
The best start of the top K candidates is then fitted fully. Results go to
OUT_DIR/results.json and OUT_DIR/results.md, ranked by held-out ESR.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time

import stages

DGEN = os.path.expanduser(os.environ.get("DGENLISP", "~/code/swift/dgen/.build/release/DGenLisp"))

DEFAULT_CANDIDATES = [
    ["triode_cc"],
    ["opamp_noninv", "diode_clip_sym", "rc_lp"],
    ["opamp_fb_diodes", "rc_lp"],
    ["fuzz2"],
    ["bjt_ce", "diode_clip_sym"],
    ["diode_clip_asym", "rc_lp"],
]
GAINS = [1 / 64, 1 / 8, 1.0, 8.0, 64.0]  # --gains 3 uses [1/8, 1, 8]


def train(run_dir: str, steps: int, frames: int, warm: int, lr: float, eval_every: int,
          init_gain: bool = False, eval_batches: int = 0) -> dict:
    """Runs train-effect in run_dir (patch c.lisp); returns initial/best ESR and wall time.
    init_gain sets the output gain in closed form first (screening starts)."""
    t0 = time.time()
    proc = subprocess.run(
        [DGEN, "train-effect", "--patch", "c.lisp", "--input", "dry.wav", "--target", "wet.wav",
         "--cond", "cond.wav", "--frames", str(frames), "--warm", str(warm), "--batch", "8",
         "--steps", str(steps), "--eval-every", str(eval_every), "--lr", str(lr)]
        + (["--init-gain", "gout"] if init_gain else [])
        + (["--eval-batches", str(eval_batches)] if eval_batches else []),
        cwd=run_dir, capture_output=True, text=True)
    log = proc.stdout + proc.stderr
    with open(os.path.join(run_dir, "train.log"), "a") as f:
        f.write(log)
    def last(pattern):
        m = re.findall(pattern, log)
        return float(m[-1]) if m else float("nan")
    return {"initial": last(r"initial held-out ESR ([0-9.eE+-]+|nan)"),
            "best": last(r"saved best weights \(held-out ESR ([0-9.eE+-]+)\)"),
            "seconds": round(time.time() - t0, 1),
            "error": None if proc.returncode == 0 else log.strip().splitlines()[-1][:300]}


def done_before(run_dir: str, text: str) -> dict | None:
    """The result of an earlier run of the same patch in run_dir, if it finished."""
    try:
        if open(os.path.join(run_dir, "c.lisp")).read() != text:
            return None
        log = open(os.path.join(run_dir, "train.log")).read()
    except OSError:
        return None
    best = re.findall(r"saved best weights \(held-out ESR ([0-9.eE+-]+)\)", log)
    init = re.findall(r"initial held-out ESR ([0-9.eE+-]+|nan)", log)
    if not best:
        return None
    return {"initial": float(init[0]) if init else float("nan"), "best": float(best[-1]),
            "seconds": 0.0, "error": None, "reused": True}


def setup(run_dir: str, target: str, text: str):
    os.makedirs(run_dir, exist_ok=True)
    for f in os.listdir(run_dir):
        if f.endswith(".json"):
            os.remove(os.path.join(run_dir, f))
    for name in ("dry.wav", "wet.wav", "cond.wav"):
        link = os.path.join(run_dir, name)
        if not os.path.exists(link):
            os.symlink(os.path.abspath(os.path.join(target, name)), link)
    with open(os.path.join(run_dir, "c.lisp"), "w") as f:
        f.write(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target")
    ap.add_argument("out")
    ap.add_argument("--candidates", help="JSON file: a list of stage-name lists")
    ap.add_argument("--screen-steps", type=int, default=120)
    ap.add_argument("--fit-steps", type=int, default=1500)
    ap.add_argument("--keep", type=int, default=3)
    ap.add_argument("--gains", type=int, default=5, choices=[3, 5],
                    help="input scales screened: 5 (1/64..64) or 3 (1/8, 1, 8)")
    ap.add_argument("--frames", type=int, default=16384)
    ap.add_argument("--warm", type=int, default=8192)
    a = ap.parse_args()
    candidates = json.load(open(a.candidates)) if a.candidates else DEFAULT_CANDIDATES
    os.makedirs(a.out, exist_ok=True)
    results = []
    for chain in candidates:
        key = "+".join(chain)
        _, learnables = stages.chain_netlist(chain)
        starts = []
        for gin in (GAINS if a.gains == 5 else [1 / 8, 1.0, 8.0]):
            # The closed-form output gain reports the target's polarity, so only
            # the matching sign is trained.
            sign = 1.0
            for _ in range(2):
                run = os.path.join(a.out, key, f"g{gin:g}_s{int(sign)}")
                text = stages.patch(chain, gin=gin, sign=sign)
                r = done_before(run, text)
                if r is None:
                    setup(run, a.target, text)
                    # screening needs only a rough score: validate on 8 batches
                    r = train(run, a.screen_steps, a.frames // 2, a.warm // 2, 0.01, a.screen_steps,
                              init_gain=True, eval_batches=8)
                flipped = "opposite polarity" in open(os.path.join(run, "train.log")).read()
                if flipped and sign > 0:
                    sign = -1.0
                    continue
                r.update(gin=gin, sign=sign, dir=run)
                starts.append(r)
                print(f"screen {key} gin={gin:g} sign={sign:+.0f}: {r['best']}", flush=True)
                break
        ok = [s for s in starts if s["best"] == s["best"]]
        best = min(ok, key=lambda s: s["best"]) if ok else None
        results.append({"chain": chain, "learnables": len(learnables) + 2, "screen": starts,
                        "screen_best": best["best"] if best else float("nan"), "start": best})
        json.dump(results, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    ranked = sorted([r for r in results if r["start"]], key=lambda r: r["screen_best"])
    for r in ranked[: a.keep]:
        s = r["start"]
        full = train(s["dir"], a.fit_steps, a.frames, a.warm, 0.005, max(100, a.fit_steps // 6))
        r["fit"] = full
        print(f"fit {'+'.join(r['chain'])}: {full['best']} ({full['seconds']}s)", flush=True)
        json.dump(results, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    lines = ["| candidate | screened ESR | fitted ESR | learnables | input scale | sign |",
             "|---|---|---|---|---|---|"]
    for r in sorted(results, key=lambda r: (r.get("fit", {}).get("best", r["screen_best"]))):
        s = r["start"] or {}
        fit = r.get("fit", {}).get("best")
        lines.append(f"| {' → '.join(r['chain'])} | {r['screen_best']:.4f} | "
                     f"{'' if fit is None else f'{fit:.4f}'} | {r['learnables']} | "
                     f"{s.get('gin', ''):g} | {s.get('sign', 0):+.0f} |" if s else
                     f"| {' → '.join(r['chain'])} | failed | | {r['learnables']} | | |")
    open(os.path.join(a.out, "results.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
