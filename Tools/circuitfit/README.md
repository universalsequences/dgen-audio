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

How a candidate is fitted:

- Every learnable value trains in log space. Each stage fixes one impedance
  reference: scaling all impedances together does not change the sound, so
  without a fixed one the values drift and stop meaning anything.
- The output gain is set in closed form before training (`--init-gain`) and
  learns 20x faster; it has no physical meaning.
- Short screening fits search what gradients cannot fix from a bad start: the
  input scale (a circuit driven into its rails has no gradient) and the
  output polarity (inverting vs non-inverting).
- The best start of the top candidates is then fitted fully.
- Screening runs validate on 8 held-out batches; a rerun reuses every
  finished run whose patch is unchanged (resume).

Stages are of two kinds: netlist stages (parts of a `(circuit ...)`) and DSP
stages (dgenlisp code: the dynamics stages `comp_ff`, `comp_fb`, `opto`,
`opto2`). A chain may mix them; each run of netlist stages becomes one
circuit.

Lessons that shaped this, from fitting known reference circuits: component
values heard only as products (an RC time constant, the impedance level of
the whole stage) are not individually identifiable, and some parameters
barely affect the sound (a tube's grid-current constants); low-frequency
corners need training snippets several time constants long; filters train
far better from a frequency-domain initial guess than from a generic one.
