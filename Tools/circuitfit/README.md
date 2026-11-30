# circuitfit: fit circuit topologies to recordings

Tools for capturing an audio device as a circuit: a library of
parameterized stages (`stages.py`) and a topology search (`search.py`) that
fits chains of them to a recording with `dgenlisp train-effect` and ranks
them by held-out ESR. Circuits are written with dgenlisp's `(circuit ...)`
form (see Sources/DGenLisp/README.md).

```sh
python3 stages.py triode_cc                     # print a patch for a chain
python3 search.py TARGET_DIR OUT_DIR            # search the default candidates
python3 search.py TARGET_DIR OUT_DIR --candidates chains.json --fit-steps 3000
```

`TARGET_DIR` holds `dry.wav`, `wet.wav` and `cond.wav` (the knob setting per
sample, read as `(in 2)`; all ones for a device without a knob).

A recording made through an audio interface, or a neural model trained on
one, carries a few samples of latency no circuit produces; the fit would bend
its filters to fake it, matching one level and missing the others (a pedal
model: held-out ESR 0.11 at the loudest level, 0.05 with the wet signal
shifted 3 samples). Remove it first:

```sh
python3 latency.py TARGET_DIR      # estimates it, rewrites wet.wav (keeps wet_raw.wav)
```

How a candidate is fitted:

- Every learnable value trains in log space. Each stage fixes one impedance
  reference: scaling all impedances together does not change the sound, so
  without a fixed one the values drift and stop meaning anything.
- The output gain is set in closed form before training (`--init-gain`) and
  learns 20x faster; it has no physical meaning.
- Many starts per candidate cover what gradients cannot fix from a bad start:
  the input scale (a circuit driven into its rails has no gradient), the
  library values plus `--starts - 1` random scatterings of them (a filter
  corner 20x away takes more steps to travel than a screen allows), and the
  output polarity of each, found by a zero-step probe (`--steps 0`).
- Each start first trains on the quietest knob setting alone (`--quiet-steps`
  at `--quiet-lr`). Near-linear, the loss landscape is smooth, and gain and
  filter corners land where the measurement puts them; trained on all levels
  from library defaults, the op-amp reference stalled at ESR 0.40 against
  0.03 after this phase. The polarity probe also runs on this slice. Skipped
  when the knob is constant or the quiet slice is under 10 s.
- Every run has a time limit (`--run-timeout`), and its best weights so far
  count: a start that diverges can slow to a crawl.
- Starts compete by successive halving (`--budgets 20,40,80,160`): all train
  for the first budget, the better half continue from their best weights for
  the next, and so on, validating on `--eval-batches` (16) held-out batches.
- All starts of a candidate train as one population (`train-effect
  --population`, `--screen-batch` lanes each, 8 by default), which costs a
  fraction per start of separate runs.
- The best start of each of the top `--keep` candidates is then fitted fully.
- Screening uses the fit's snippet length (`--screen-frames` to shorten it).
  Half-length snippets ranked starts that track the target for 170 ms and then
  drift: the same values scored ESR 0.33 on short snippets and 1.14 on long ones.

Stages are of two kinds: netlist stages (parts of a `(circuit ...)`) and DSP
stages (dgenlisp code: the dynamics stages `comp_ff`, `comp_fb`, `opto`,
`opto2`). A chain may mix them; each run of netlist stages becomes one
circuit. A stage named `par(A+B|C)` puts two netlist chains side by side,
both fed from the same node and summed by an inverting op-amp (each branch
through its own learnable resistor); a branch may be empty, a straight wire
(`par(opamp_noninv+diode_clip_sym|)`: a clipped path blended with the dry
one).

Lessons that shaped this, from fitting known reference circuits: component
values heard only as products (an RC time constant, the impedance level of
the whole stage) are not individually identifiable, and some parameters
barely affect the sound (a tube's grid-current constants); low-frequency
corners need training snippets several time constants long; filters train
far better from a frequency-domain initial guess than from a generic one;
coupling capacitors between nonlinear stages are structural, not detail (a
clipper's diodes charge them unevenly, shifting its bias with level: without
that capacitor the op-amp clipper reference could not be matched by any
values).
