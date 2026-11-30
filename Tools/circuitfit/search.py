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

When the knob takes several levels, every start first trains briefly on the
quietest one (--quiet-steps, --quiet-lr): there the
circuit is nearly linear, so its gain and filter corners meet a smooth error
surface and move far from wherever they started; the polarity probe runs there
too. Clipping only enters in the rounds.

Starts compete by successive halving: all of them train for the first budget
of steps, the better half continue (from their best weights) for the next
budget, and so on. All starts of a candidate train as one population (one
train-effect process, --population: each start on its own --screen-batch
lanes of the same snippets, its own values, sign and scores); the GPU runs
many lanes for little more than the time of a few. The best start of each of the top K candidates is then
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
BATCH = 32  # lanes per step of a full fit; 32 fill one SIMD group for about 1.8x the time of 8
SCREEN_BATCH = 8  # lanes per start in a population: rankings need less than fits


def train(run_dir: str, steps: int, frames: int, warm: int, lr: float, eval_every: int,
          init_gain: bool = False, eval_batches: int = 0, batch: int = BATCH, data: str = "",
          timeout: float | None = None, population: int = 1) -> dict:
    """Runs train-effect in run_dir (patch c.lisp), warm-starting from any weights
    saved there; returns initial/best ESR and wall time. init_gain sets the output
    gain in closed form first and also reports the target's polarity. data is the
    recording's file prefix ("q_" for the quietest level). A run past timeout
    seconds is stopped; the best weights it saved so far stand. With a population
    of starts, also each start's best ESR and polarity (per_start, polarities)."""
    t0 = time.time()
    cmd = ([DGEN, "train-effect", "--patch", "c.lisp", "--input", f"{data}dry.wav",
            "--target", f"{data}wet.wav", "--cond", f"{data}cond.wav", "--frames", str(frames),
            "--warm", str(warm), "--batch", str(batch), "--steps", str(steps),
            "--eval-every", str(eval_every), "--lr", str(lr)]
           + (["--init-gain", "gout"] if init_gain else [])
           + (["--eval-batches", str(eval_batches)] if eval_batches else [])
           + (["--population", str(population)] if population > 1 else []))
    try:
        proc = subprocess.run(cmd, cwd=run_dir, capture_output=True, text=True, timeout=timeout)
        log, failed = proc.stdout + proc.stderr, proc.returncode != 0
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        log, failed = out + f"\nsearch: stopped after {timeout:.0f}s\n", False
    with open(os.path.join(run_dir, "train.log"), "a") as f:
        f.write(log)
    def last(pattern):
        m = re.findall(pattern, log)
        return float(m[-1]) if m else float("nan")
    initial = last(r"initial held-out ESR ([0-9.eE+-]+|nan)")
    # A stopped run never prints its summary: its last validation (or the
    # starting weights, which are saved first) is its best.
    best = last(r"saved best weights \(held-out ESR ([0-9.eE+-]+)\)")
    if not math.isfinite(best):
        best = last(r"(?m)^step \d+ .* best ([0-9.eE+-]+)")
    if not math.isfinite(best):
        best = initial
    # Each start's best: the minimum over its validations (each start saves its
    # own best weights), which also holds for a stopped run.
    rows = [[float(v) for v in m.split()]
            for m in re.findall(r"(?m)^population (?:initial|held-out): (.*)$", log)]
    per_start = [min((v for v in col if math.isfinite(v)), default=float("inf")) for col in zip(*rows)]
    pol = re.findall(r"(?m)^population polarity: (.*)$", log)
    return {"initial": initial,
            "per_start": per_start,
            "polarities": [float(v) for v in pol[-1].split()] if pol else None,
            "best": best,
            "seconds": round(time.time() - t0, 1),
            "error": log.strip().splitlines()[-1][:300] if failed else None}


def quiet_mask(cond):
    """The samples at the quietest knob level."""
    return cond <= cond.min() + 1e-6 * max(1.0, abs(float(cond.min())))


def quiet_slice(target: str, out: str) -> str | None:
    """The recording at its quietest knob level (where a circuit is nearly linear),
    written to out; None when the knob takes a single value."""
    import numpy as np
    import soundfile as sf
    cond, rate = sf.read(os.path.join(target, "cond.wav"), dtype="float32")
    keep = quiet_mask(cond)
    if keep.all() or keep.sum() < 10 * rate:
        return None
    os.makedirs(out, exist_ok=True)
    for name in ("dry", "wet", "cond"):
        x = cond if name == "cond" else sf.read(os.path.join(target, f"{name}.wav"), dtype="float32")[0]
        sf.write(os.path.join(out, f"{name}.wav"), np.ascontiguousarray(x[keep]), rate, subtype="FLOAT")
    return out


def setup(run_dir: str, target: str, text: str, quiet: str | None = None):
    """A fresh run directory holding the patch and links to the recordings (and
    to the quiet slice as q_*.wav)."""
    os.makedirs(run_dir, exist_ok=True)
    for f in os.listdir(run_dir):
        if f.endswith(".json") or f == "train.log":
            os.remove(os.path.join(run_dir, f))
    links = [(name, target) for name in ("dry.wav", "wet.wav", "cond.wav")]
    if quiet:
        links += [("q_" + name, quiet) for name in ("dry.wav", "wet.wav", "cond.wav")]
    for name, src in links:
        link = os.path.join(run_dir, name)
        if os.path.lexists(link):
            os.remove(link)
        os.symlink(os.path.abspath(os.path.join(src, name.removeprefix("q_"))), link)
    with open(os.path.join(run_dir, "c.lisp"), "w") as f:
        f.write(text)


LEARN = re.compile(r'\(learn "([^"]+)" (-?[0-9.]+(?:[eE][-+]?[0-9]+)?)')


def learn_values(text: str) -> dict[str, float]:
    """The (learn NAME INIT) initial values of a patch."""
    return {name: float(v) for name, v in LEARN.findall(text)}


def write_weights(run_dir: str, starts: list[dict]):
    """Writes the starts' current values as weight files (one value per start)
    and their signs as polarity.json."""
    for name in starts[0]["values"]:
        data = [p["values"][name] for p in starts]
        with open(os.path.join(run_dir, f"{name}.json"), "w") as f:
            json.dump({"shape": [len(data)], "data": data}, f)
    with open(os.path.join(run_dir, "polarity.json"), "w") as f:
        json.dump([int(p["sign"]) for p in starts], f)


def read_weights(run_dir: str, starts: list[dict]):
    for name in starts[0]["values"]:
        with open(os.path.join(run_dir, f"{name}.json")) as f:
            data = json.load(f)["data"]
        for p, v in zip(starts, data):
            p["values"][name] = v


def train_population(run_dir: str, starts: list[dict], steps: int, *args, **kwargs) -> list[float]:
    """Trains starts of one candidate as a population from their current values,
    keeps each start's best values, and returns each start's best ESR. A lone
    start is paired with a copy of itself (one start is not a population)."""
    group = starts if len(starts) > 1 else starts * 2
    write_weights(run_dir, group)
    r = train(run_dir, steps, *args, population=len(group), **kwargs)
    if len(r["per_start"]) != len(group):  # the run failed before validating
        return [float("inf")] * len(starts)
    read_weights(run_dir, group)
    if r["polarities"]:
        for p, sign in zip(group, r["polarities"]):
            p["sign"] = sign
    for p in starts:
        p["seconds"] += r["seconds"] / len(starts)
    return r["per_start"][: len(starts)]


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
    ap.add_argument("--quiet-steps", type=int, default=200,
                    help="steps on the quietest knob level before the rounds (0 skips)")
    ap.add_argument("--quiet-lr", type=float, default=0.05)
    ap.add_argument("--run-timeout", type=float, default=600,
                    help="seconds before a screening run (one candidate's population) is stopped")
    ap.add_argument("--lr", type=float, default=0.03, help="learning rate of the rounds")
    ap.add_argument("--fit-steps", type=int, default=1500)
    ap.add_argument("--keep", type=int, default=3)
    ap.add_argument("--gains", type=int, default=5, choices=[3, 5],
                    help="input scales tried: 5 (1/64..64) or 3 (1/8, 1, 8)")
    ap.add_argument("--frames", type=int, default=16384)
    ap.add_argument("--warm", type=int, default=8192)
    ap.add_argument("--screen-frames", type=int, default=0,
                    help="snippet length while screening (default: --frames; shorter is faster but "
                         "cannot see slow drift)")
    ap.add_argument("--batch", type=int, default=BATCH, help="lanes per step of the full fits")
    ap.add_argument("--screen-batch", type=int, default=SCREEN_BATCH, help="lanes per start while screening")
    ap.add_argument("--eval-batches", type=int, default=16, help="held-out batches per screening validation")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    candidates = json.load(open(a.candidates)) if a.candidates else DEFAULT_CANDIDATES
    gains = GAINS if a.gains == 5 else [1 / 8, 1.0, 8.0]
    budgets = [int(b) for b in a.budgets.split(",")]
    os.makedirs(a.out, exist_ok=True)
    # Screening snippets: as long as the fit's by default. Halved, they
    # ranked starts that track the target for 170 ms and then drift (a slow
    # bias shift or growing mode): a pedal reference scored 0.33 on 8192-frame
    # snippets and 1.14 on 16384 with the same values.
    sf = a.screen_frames or a.frames
    sw = sf * a.warm // a.frames
    quiet = quiet_slice(a.target, os.path.join(a.out, "_quiet")) if a.quiet_steps else None
    q = "q_" if quiet else ""

    # Every (candidate, input scale, start), as starting values; one patch and
    # run directory per candidate serves all of its starts.
    pool, pop_dirs = [], {}
    for chain in candidates:
        key = "+".join(chain)
        pop_dirs[key] = os.path.join(a.out, key, "population")
        setup(pop_dirs[key], a.target, stages.patch(chain), quiet)
        for gin in gains:
            for s in range(a.starts):
                ov = {} if s == 0 else stages.random_overrides(chain, rng, a.spread)
                pool.append({"chain": chain, "key": key, "gin": gin, "start": s, "sign": 1.0,
                             "overrides": ov, "values": learn_values(stages.patch(chain, gin=gin, overrides=ov)),
                             "best": float("nan"), "rounds": 0, "steps": 0, "seconds": 0.0})
    print(f"{len(pool)} starts ({len(candidates)} candidates x {len(gains)} input scales x {a.starts})",
          flush=True)

    def screen(starts, steps, lr, eval_every, data="", init_gain=False, eval_batches=a.eval_batches):
        """Each candidate's starts among `starts` train as one population."""
        out = {}
        for key in dict.fromkeys(p["key"] for p in starts):
            group = [p for p in starts if p["key"] == key]
            scores = train_population(pop_dirs[key], group, steps, sf, sw, lr, eval_every,
                                      init_gain=init_gain, eval_batches=eval_batches,
                                      batch=a.screen_batch, data=data, timeout=a.run_timeout)
            out.update({id(p): v for p, v in zip(group, scores)})
        return [out[id(p)] for p in starts]

    # Each start's output gain is set in closed form first; its sign is the
    # start's polarity. On the quiet slice the circuit is nearly linear, so its
    # polarity is clear, and gain and filter corners meet a smooth error
    # surface: a high learning rate moves them far (a tone corner 20x off),
    # which the clipping rounds then refine. Without a quiet slice, a
    # zero-step probe on all levels.
    if not quiet:
        screen(pool, 0, 0.01, 1, init_gain=True, eval_batches=1)
    else:
        for p, v in zip(pool, screen(pool, a.quiet_steps, a.quiet_lr, 50, data=q, init_gain=True)):
            p["quiet"] = v
        print("quiet fit: " + ", ".join(f"{p['key']} g{p['gin']:g} r{p['start']} {p['quiet']:.4f}"
                                         for p in sorted(pool, key=lambda p: p["quiet"])[:6]), flush=True)

    alive = pool
    for rnd, steps in enumerate(budgets):
        # Each round continues from the values the previous one kept.
        for p, v in zip(alive, screen(alive, steps, a.lr, min(steps, 40))):
            p["best"] = v
            p["rounds"] = rnd + 1
            p["steps"] += steps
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
        # A single-start run from the start's values, its sign in the patch
        # (train-effect reads polarity.json only for a population).
        s["dir"] = os.path.join(a.out, s["key"], "fit")
        setup(s["dir"], a.target, stages.patch(r["chain"], sign=s["sign"]))
        write_weights(s["dir"], [s])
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
        chain = " → ".join(r["chain"]).replace("|", "∥")  # a par() name must not split the table
        if not math.isfinite(r["screen_best"]):
            lines.append(f"| {chain} | failed | | | {r['learnables']} | | | |")
            continue
        lines.append(f"| {chain} | {r['rounds']}/{len(budgets)} | {r['screen_best']:.4f} | "
                     f"{'' if fit is None else f'{fit:.4f}'} | {r['learnables']} | {s['gin']:g} | "
                     f"{'library' if s['start'] == 0 else 'random ' + str(s['start'])} | {s['sign']:+.0f} |")
    open(os.path.join(a.out, "results.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
