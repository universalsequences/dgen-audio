"""Topology search: fit chains of library stages to a recording, rank them.

    python3 search.py TARGET_DIR OUT_DIR [--candidates FILE] [--starts N]
                      [--budgets 20,40,80,160] [--fit-steps N] [--keep K]

TARGET_DIR holds dry.wav, wet.wav and cond.wav (the knob per sample, read as
(in 2); a constant 1 if the device has no knob). Each candidate is a chain of
stage names from stages.LIBRARY.

A fit can fail for reasons no gradient fixes: a wrong input scale drives a
circuit into its rails, where gradients vanish; an inverting stage cannot match
a non-inverting target with a positive gain; a filter corner that starts far
from the device's takes more steps to travel than a screen allows. So every
candidate is tried from many starts: each input scale, with the library's
values and with --starts - 1 random scatterings of them (each value up to
--spread times either way). The output polarity of each start comes from a
zero-step probe (the closed-form output gain reports it).

Starts compete by successive halving: all of them train for the first budget
of steps, the better half continue (from their best weights) for the next
budget, and so on. The best start of each of the top K candidates is then
fitted fully. Results go to OUT_DIR/results.json and OUT_DIR/results.md,
ranked by held-out ESR.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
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
BATCH = 32  # lanes per step; 32 fill one SIMD group for about 1.8x the time of 8


def train(run_dir: str, steps: int, frames: int, warm: int, lr: float, eval_every: int,
          init_gain: bool = False, eval_batches: int = 0, batch: int = BATCH) -> dict:
    """Runs train-effect in run_dir (patch c.lisp), warm-starting from any weights
    saved there; returns initial/best ESR and wall time. init_gain sets the output
    gain in closed form first and also reports the target's polarity."""
    t0 = time.time()
    proc = subprocess.run(
        [DGEN, "train-effect", "--patch", "c.lisp", "--input", "dry.wav", "--target", "wet.wav",
         "--cond", "cond.wav", "--frames", str(frames), "--warm", str(warm), "--batch", str(batch),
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
            "polarity": (-1.0 if "opposite polarity" in log else 1.0) if init_gain else None,
            "seconds": round(time.time() - t0, 1),
            "error": None if proc.returncode == 0 else log.strip().splitlines()[-1][:300]}


def setup(run_dir: str, target: str, text: str):
    """A fresh run directory holding the patch and links to the recordings."""
    os.makedirs(run_dir, exist_ok=True)
    for f in os.listdir(run_dir):
        if f.endswith(".json") or f == "train.log":
            os.remove(os.path.join(run_dir, f))
    for name in ("dry.wav", "wet.wav", "cond.wav"):
        link = os.path.join(run_dir, name)
        if os.path.lexists(link):
            os.remove(link)
        os.symlink(os.path.abspath(os.path.join(target, name)), link)
    with open(os.path.join(run_dir, "c.lisp"), "w") as f:
        f.write(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target")
    ap.add_argument("out")
    ap.add_argument("--candidates", help="JSON file: a list of stage-name lists")
    ap.add_argument("--starts", type=int, default=4,
                    help="starts per candidate and input scale: the library values plus N-1 random")
    ap.add_argument("--spread", type=float, default=10.0, help="random starts scatter values up to this factor")
    ap.add_argument("--budgets", default="20,40,80,160",
                    help="steps per successive-halving round; the better half survive each round")
    ap.add_argument("--fit-steps", type=int, default=1500)
    ap.add_argument("--keep", type=int, default=3)
    ap.add_argument("--gains", type=int, default=5, choices=[3, 5],
                    help="input scales tried: 5 (1/64..64) or 3 (1/8, 1, 8)")
    ap.add_argument("--frames", type=int, default=16384)
    ap.add_argument("--warm", type=int, default=8192)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    candidates = json.load(open(a.candidates)) if a.candidates else DEFAULT_CANDIDATES
    gains = GAINS if a.gains == 5 else [1 / 8, 1.0, 8.0]
    budgets = [int(b) for b in a.budgets.split(",")]
    os.makedirs(a.out, exist_ok=True)
    sf, sw = a.frames // 2, a.warm // 2  # screening snippets

    # Every (candidate, input scale, start): probe its polarity, write its patch.
    pool = []
    for chain in candidates:
        key = "+".join(chain)
        for gin in gains:
            for s in range(a.starts):
                ov = {} if s == 0 else stages.random_overrides(chain, rng, a.spread)
                run = os.path.join(a.out, key, f"g{gin:g}_r{s}")
                setup(run, a.target, stages.patch(chain, gin=gin, overrides=ov))
                # The probe also saves the closed-form output gain (log |g|, the
                # same for either sign), so only the patch is rewritten.
                probe = train(run, 0, sf, sw, 0.01, 1, init_gain=True, eval_batches=1, batch=a.batch)
                sign = probe["polarity"]
                with open(os.path.join(run, "c.lisp"), "w") as f:
                    f.write(stages.patch(chain, gin=gin, sign=sign, overrides=ov))
                pool.append({"chain": chain, "key": key, "gin": gin, "start": s, "sign": sign,
                             "overrides": ov, "dir": run, "best": float("nan"), "rounds": 0,
                             "steps": 0, "seconds": probe["seconds"]})
    print(f"{len(pool)} starts ({len(candidates)} candidates x {len(gains)} input scales x {a.starts})",
          flush=True)

    alive = pool
    for rnd, steps in enumerate(budgets):
        for p in alive:
            # Each round continues from the weights the previous one (or the
            # probe) saved.
            r = train(p["dir"], steps, sf, sw, 0.01, steps, eval_batches=8, batch=a.batch)
            p["best"] = r["best"] if math.isfinite(r["best"]) else float("inf")
            p["rounds"] = rnd + 1
            p["steps"] += steps
            p["seconds"] += r["seconds"]
        alive.sort(key=lambda p: p["best"])
        print(f"round {rnd + 1} ({steps} steps, {len(alive)} starts): " + ", ".join(
            f"{p['key']} g{p['gin']:g} r{p['start']} {p['best']:.4f}" for p in alive[:6]), flush=True)
        json.dump(pool, open(os.path.join(a.out, "pool.json"), "w"), indent=1)
        if rnd < len(budgets) - 1:
            alive = alive[: max(a.keep, (len(alive) + 1) // 2)]

    # Each candidate's best start, from the deepest round it reached.
    results = []
    for chain in candidates:
        key = "+".join(chain)
        mine = [p for p in pool if p["key"] == key]
        deepest = max(p["rounds"] for p in mine)
        best = min((p for p in mine if p["rounds"] == deepest), key=lambda p: p["best"])
        _, learnables = stages.chain_netlist(chain)
        results.append({"chain": chain, "learnables": len(learnables) + 2, "rounds": deepest,
                        "screen_best": best["best"], "start": best})
    # A candidate whose every start failed (no finite score) is not fitted.
    ranked = sorted((r for r in results if math.isfinite(r["screen_best"])),
                    key=lambda r: (-r["rounds"], r["screen_best"]))
    for r in ranked[: a.keep]:
        s = r["start"]
        r["fit"] = train(s["dir"], a.fit_steps, a.frames, a.warm, 0.005, max(100, a.fit_steps // 6),
                         batch=a.batch)
        print(f"fit {s['key']}: {r['fit']['best']} ({r['fit']['seconds']}s)", flush=True)
        json.dump(results, open(os.path.join(a.out, "results.json"), "w"), indent=1)

    lines = ["| candidate | rounds survived | screened ESR | fitted ESR | learnables | input scale | start | sign |",
             "|---|---|---|---|---|---|---|---|"]
    def order(r):
        fit = r.get("fit", {}).get("best")
        return (0, fit, 0) if fit is not None and math.isfinite(fit) else (1, -r["rounds"], r["screen_best"])
    for r in sorted(results, key=order):
        s = r["start"]
        fit = r.get("fit", {}).get("best")
        if not math.isfinite(r["screen_best"]):
            lines.append(f"| {' → '.join(r['chain'])} | failed | | | {r['learnables']} | | | |")
            continue
        lines.append(f"| {' → '.join(r['chain'])} | {r['rounds']}/{len(budgets)} | {r['screen_best']:.4f} | "
                     f"{'' if fit is None else f'{fit:.4f}'} | {r['learnables']} | {s['gin']:g} | "
                     f"{'library' if s['start'] == 0 else 'random ' + str(s['start'])} | {s['sign']:+.0f} |")
    open(os.path.join(a.out, "results.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
