"""Stage library: parameterized circuit stages the topology search chains.

Each stage is a netlist fragment for dgenlisp's `(circuit ...)` form with an
input node, an output node and a list of parameters. A parameter is either
fixed or learnable; learnable ones are written as `(exp (learn "<prefix>.<name>"
log(value)))` so every value trains in log space. Each stage fixes one
impedance reference (a resistor whose value is not learned): scaling every
impedance together leaves the audio unchanged, so without a fixed reference
the fitted values drift along that direction and mean nothing.

Values follow common practice for each topology; they are starting points,
not claims about any particular device.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class Param:
    name: str
    value: float
    learn: bool = True
    unit: bool = False  # a fraction in (0, 1): learned as a logit instead of a log
    linear: bool = False  # a signed value (a dB offset, an exponent): learned as is


@dataclass
class Stage:
    name: str
    doc: str
    # Netlist lines; {p} is the stage prefix, {i}/{o} the input/output nodes,
    # {name} a parameter, {s} the stage's supply node.
    parts: list[str]
    params: list[Param]
    supply: float | None = None  # volts, if the stage needs a supply rail
    tags: set[str] = field(default_factory=set)
    # "netlist": parts of a (circuit ...); "dsp": dgenlisp code from {i} (a
    # signal expression) defining the signal {o}.
    kind: str = "netlist"

    def render(self, prefix: str, inp: str, out: str, learn: bool = True,
               overrides: dict[str, float] | None = None,
               placeholders: str | None = None) -> tuple[list[str], list[str]]:
        """Netlist lines and supply lines for this stage; learnable names are
        prefix.param. With `placeholders`, each parameter becomes the template
        field {<placeholders>_<param>} instead of a value (for a composite
        stage that embeds this one)."""
        overrides = overrides or {}
        values = {}
        for p in self.params:
            v = overrides.get(p.name, p.value)
            if placeholders is not None:
                values[p.name] = "{" + f"{placeholders}_{p.name}" + "}"
            elif learn and p.learn and p.linear:
                values[p.name] = f'(learn "{prefix}.{p.name}" {v:.6f})'
            elif learn and p.learn and p.unit:
                values[p.name] = f'(/ 1 (+ 1 (exp (- 0 (learn "{prefix}.{p.name}" {math.log(v / (1 - v)):.6f})))))'
            elif learn and p.learn:
                values[p.name] = f'(exp (learn "{prefix}.{p.name}" {math.log(v):.6f}))'
            else:
                values[p.name] = repr(v)
        sup = f"{prefix}vs"
        fmt = dict(values, p=prefix, i=inp, o=out, s=sup)
        lines = [line.format(**fmt) for line in self.parts]
        supplies = [f"(supply {sup} {self.supply})"] if self.supply is not None else []
        return lines, supplies


class _Library(dict):
    """Stages by name. A name `par(A+B|C)` is built on first use: the netlist
    chains A+B and C both fed from the input, summed by an inverting op-amp
    (see `parallel`). A branch may be empty (a straight wire)."""

    def __missing__(self, name: str) -> Stage:
        if not (name.startswith("par(") and name.endswith(")")):
            raise KeyError(name)
        branches = _split_top(name[4:-1], "|", keep_empty=True)
        if len(branches) != 2:
            raise KeyError(name)
        st = parallel(*(_split_top(b, "+") for b in branches))
        self[name] = st  # also under a non-canonical spelling of the name
        return st


def _split_top(s: str, sep: str, keep_empty: bool = False) -> list[str]:
    """s split at the separators outside parentheses."""
    out, depth, cur = [], 0, ""
    for ch in s:
        depth += ch == "("
        depth -= ch == ")"
        if ch == sep and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    return [x for x in out + [cur] if x or keep_empty]


LIBRARY: dict[str, Stage] = _Library()


def stage(**kw) -> Stage:
    s = Stage(**kw)
    LIBRARY[s.name] = s
    return s


# --- linear -----------------------------------------------------------------

stage(name="rc_hp", tags={"linear", "filter"},
      doc="Coupling high-pass: series capacitor into a fixed load resistor.",
      parts=["(capacitor {p}C {i} {o} {C})", "(resistor {p}R {o} gnd {R})"],
      params=[Param("C", 100e-9), Param("R", 100e3, learn=False)])

stage(name="rc_lp", tags={"linear", "filter"},
      doc="Low-pass: fixed series resistor, shunt capacitor.",
      parts=["(resistor {p}R {i} {o} {R})", "(capacitor {p}C {o} gnd {C})"],
      params=[Param("R", 10e3, learn=False), Param("C", 10e-9)])

stage(name="buffer", tags={"linear"},
      doc="Unity-gain op-amp follower: isolates the stages around it from loading.",
      parts=["(opamp {p}U {i} {o} {o} :sr 13e6 :gbw 3e6 :vmax 12)"],
      params=[])

# --- gain stages ------------------------------------------------------------

stage(name="triode_cc", tags={"tube", "gain"}, supply=300.0,
      doc="12AX7 common-cathode stage: grid coupling and stopper, bypassed cathode, "
          "plate load, output coupling. Rp is the impedance reference.",
      parts=["(capacitor {p}Cin {i} {p}b {Cin})",
             "(resistor {p}Rg {p}b gnd {Rg})",
             "(resistor {p}Rgs {p}b {p}g {Rgs})",
             "(triode {p}V {p}g {p}pl {p}k)",
             "(resistor {p}Rk {p}k gnd {Rk})",
             "(capacitor {p}Ck {p}k gnd {Ck})",
             "(resistor {p}Rp {s} {p}pl {Rp})",
             "(capacitor {p}Cl {p}pl gnd {Cl})",
             "(capacitor {p}Cout {p}pl {o} {Cout})",
             "(resistor {p}RL {o} gnd {RL})"],
      params=[Param("Cin", 22e-9), Param("Rg", 1e6, learn=False), Param("Rgs", 68e3, learn=False),
              Param("Rk", 1.5e3), Param("Ck", 22e-6), Param("Rp", 100e3, learn=False),
              Param("Cl", 100e-12), Param("Cout", 22e-9), Param("RL", 1e6, learn=False)])

stage(name="triode_sag", tags={"tube", "gain", "sag"}, supply=300.0,
      doc="12AX7 common-cathode stage with B+ power-supply sag: a series rectifier/dropping "
          "resistor Rsag and reservoir capacitor Csag feed the plate rail so hot transients "
          "dynamically droop B+ and bloom on recovery. Rp is the impedance reference.",
      parts=["(resistor {p}Rsag {s} {p}vdd {Rsag})",
             "(capacitor {p}Csag {p}vdd gnd {Csag})",
             "(capacitor {p}Cin {i} {p}b {Cin})",
             "(resistor {p}Rg {p}b gnd {Rg})",
             "(resistor {p}Rgs {p}b {p}g {Rgs})",
             "(triode {p}V {p}g {p}pl {p}k)",
             "(resistor {p}Rk {p}k gnd {Rk})",
             "(capacitor {p}Ck {p}k gnd {Ck})",
             "(resistor {p}Rp {p}vdd {p}pl {Rp})",
             "(capacitor {p}Cl {p}pl gnd {Cl})",
             "(capacitor {p}Cout {p}pl {o} {Cout})",
             "(resistor {p}RL {o} gnd {RL})"],
      params=[Param("Rsag", 22e3), Param("Csag", 2.2e-6),
              Param("Cin", 22e-9), Param("Rg", 1e6, learn=False), Param("Rgs", 68e3, learn=False),
              Param("Rk", 1.5e3), Param("Ck", 22e-6), Param("Rp", 100e3, learn=False),
              Param("Cl", 100e-12), Param("Cout", 22e-9), Param("RL", 1e6, learn=False)])

stage(name="jfet_cs", tags={"jfet", "gain"}, supply=18.0,
      doc="N-channel JFET common-source gain stage (2N5457 / console FET style): "
          "self-biased bypassed source, drain load Rd (impedance reference), AC-coupled output.",
      parts=["(capacitor {p}Cin {i} {p}g {Cin})",
             "(resistor {p}Rg {p}g gnd {Rg})",
             "(jfet {p}J {p}g {p}d {p}s :beta {Beta} :vp {Vp} :lambda 0.01)",
             "(resistor {p}Rd {s} {p}d {Rd})",
             "(resistor {p}Rs {p}s gnd {Rs})",
             "(capacitor {p}Cs {p}s gnd {Cs})",
             "(capacitor {p}Cout {p}d {o} {Cout})",
             "(resistor {p}RL {o} gnd {RL})"],
      params=[Param("Cin", 100e-9), Param("Rg", 1e6, learn=False),
              Param("Beta", 1.5e-3), Param("Vp", 2.2),
              Param("Rd", 10e3, learn=False), Param("Rs", 1.8e3), Param("Cs", 22e-6),
              Param("Cout", 100e-9), Param("RL", 100e3, learn=False)])

stage(name="diff_pair", tags={"transistor", "gain", "symmetric"}, supply=15.0,
      doc="Matched NPN BJT long-tailed differential pair: symmetric odd-harmonic tanh "
          "transfer characteristic (classic console / tape / VCA saturation). Rc is the "
          "impedance reference.",
      parts=["(capacitor {p}Cin {i} {p}b1 {Cin})",
             "(resistor {p}Rb1a {s} {p}b1 {Rba})",
             "(resistor {p}Rb1b {p}b1 gnd {Rbb})",
             "(resistor {p}Rb2a {s} {p}b2 {Rba})",
             "(resistor {p}Rb2b {p}b2 gnd {Rbb})",
             "(capacitor {p}Cb2 {p}b2 gnd 10e-6)",
             "(bjt {p}Q1 {p}b1 {p}c1 {p}e :is 1e-14 :bf {Bf} :br 1)",
             "(bjt {p}Q2 {p}b2 {p}c2 {p}e :is 1e-14 :bf {Bf} :br 1)",
             "(resistor {p}Rc1 {s} {p}c1 {Rc})",
             "(resistor {p}Rc2 {s} {p}c2 {Rc})",
             "(resistor {p}Re {p}e gnd {Re})",
             "(capacitor {p}Cout {p}c2 {o} {Cout})",
             "(resistor {p}RL {o} gnd {RL})"],
      params=[Param("Cin", 220e-9), Param("Rba", 47e3, learn=False), Param("Rbb", 22e3, learn=False),
              Param("Bf", 200.0), Param("Rc", 4.7e3, learn=False), Param("Re", 3.3e3),
              Param("Cout", 220e-9), Param("RL", 100e3, learn=False)])

stage(name="transformer_iron", tags={"magnetic", "transformer", "clipper"},
      doc="Saturating audio transformer stage: source resistance Rs driving an iron-core "
          "transformer into fixed load RL (impedance reference). Saturates low frequencies "
          "first via flux integration (phi = integral v dt) with optional magnetic hysteresis.",
      parts=["(capacitor {p}Cin {i} {p}a {Cin})",
             "(resistor {p}Rs {p}a {p}p {Rs})",
             "(transformer {p}T {p}p gnd {o} gnd :l {L} :ratio 1.0 :isat {Isat} :rw {Rw} :rc {Rc} :hys {Hys})",
             "(resistor {p}RL {o} gnd {RL})"],
      params=[Param("Cin", 4.7e-6), Param("Rs", 600.0), Param("L", 1.2), Param("Isat", 8e-3),
              Param("Rw", 50.0), Param("Rc", 12e3), Param("Hys", 0.12, unit=True),
              Param("RL", 10e3, learn=False)])

stage(name="lc_pultec", tags={"magnetic", "filter"},
      doc="Passive series-RLC resonant shunt network (Pultec / inductor EQ building block): "
          "series R1 into a resonant L-C-Rd shunt leg to ground and output load RL (reference).",
      parts=["(resistor {p}R1 {i} {o} {R1})",
             "(inductor {p}L {o} {p}m {L})",
             "(capacitor {p}C {p}m {p}d {C})",
             "(resistor {p}Rd {p}d gnd {Rd})",
             "(resistor {p}RL {o} gnd {RL})"],
      params=[Param("R1", 2.2e3), Param("L", 0.25), Param("C", 100e-9), Param("Rd", 470.0),
              Param("RL", 10e3, learn=False)])

stage(name="opamp_noninv", tags={"opamp", "gain"},
      doc="Non-inverting op-amp gain stage: input coupling, Rf||Cf feedback, a "
          "series R1-C1 leg to ground. R1 is the impedance reference.",
      parts=["(capacitor {p}Cin {i} {p}pp {Cin})",
             "(resistor {p}Rb {p}pp gnd {Rb})",
             "(opamp {p}U {p}pp {p}m {o} :sr {SR} :gbw {GBW} :vmax 3.5)",
             "(resistor {p}Rf {p}m {o} {Rf})",
             "(capacitor {p}Cf {p}m {o} {Cf} :method euler)",
             "(resistor {p}R1 {p}m {p}n {R1})",
             "(capacitor {p}C1 {p}n gnd {C1})"],
      params=[Param("Cin", 22e-9), Param("Rb", 1e6, learn=False), Param("Rf", 10e3),
              Param("Cf", 100e-12), Param("R1", 1e3, learn=False), Param("C1", 4.7e-6),
              Param("SR", 0.5e6), Param("GBW", 1e6)])

stage(name="bjt_ce", tags={"transistor", "gain"}, supply=9.0,
      doc="Silicon common-emitter stage: divider bias, collector load, emitter "
          "resistor with bypass, output coupling. Rc is the impedance reference.",
      parts=["(capacitor {p}Cin {i} {p}b {Cin})",
             "(resistor {p}R1 {s} {p}b {R1})",
             "(resistor {p}R2 {p}b gnd {R2})",
             "(bjt {p}Q {p}b {p}c {p}e :is 1e-14 :bf {Bf} :br 1)",
             "(resistor {p}Rc {s} {p}c {Rc})",
             "(resistor {p}Re {p}e gnd {Re})",
             "(capacitor {p}Ce {p}e gnd {Ce})",
             "(capacitor {p}Cout {p}c {o} {Cout})",
             "(resistor {p}RL {o} gnd {RL})"],
      params=[Param("Cin", 100e-9), Param("R1", 100e3), Param("R2", 22e3), Param("Bf", 200),
              Param("Rc", 4.7e3, learn=False), Param("Re", 1.5e3), Param("Ce", 10e-6),
              Param("Cout", 100e-9), Param("RL", 100e3, learn=False)])

stage(name="fuzz2", tags={"transistor", "gain", "clipper"}, supply=9.0,
      doc="Two-transistor germanium fuzz: shunt feedback from the second emitter to "
          "the first base, collector-base Miller capacitors, AC-coupled output into "
          "the load. Rc2 is the impedance reference.",
      parts=["(resistor {p}Rs {i} {p}a {Rs})",
             "(capacitor {p}Cin {p}a {p}b1 {Cin})",
             "(bjt {p}Q1 {p}b1 {p}c1 gnd :is {Is} :bf {Bf1} :br 10)",
             "(bjt {p}Q2 {p}c1 {p}c2 {p}e2 :is {Is} :bf {Bf2} :br 10)",
             "(resistor {p}Rf {p}b1 {p}e2 {Rf})",
             "(capacitor {p}Ccb1 {p}c1 {p}b1 {Ccb})",
             "(capacitor {p}Ccb2 {p}c2 {p}c1 {Ccb})",
             "(resistor {p}R1 {s} {p}c1 {R1})",
             "(resistor {p}Rc2 {p}c2 {p}t {Rc2})",
             "(resistor {p}Rt {s} {p}t {Rt})",
             "(resistor {p}Ra {p}e2 {p}w {Ra})",
             "(resistor {p}Rb {p}w gnd {Rb})",
             "(capacitor {p}Ce {p}w gnd {Ce})",
             "(capacitor {p}Cout {p}t {o} {Cout})",
             # the load returns to the supply in the original; the supply is AC ground,
             # so returning it to ground gives the same audio at the output node
             "(resistor {p}RL {o} gnd {RL})"],
      params=[Param("Rs", 10e3), Param("Cin", 2.2e-6), Param("Is", 5e-7), Param("Bf1", 70),
              Param("Bf2", 110), Param("Rf", 100e3), Param("Ccb", 22e-12), Param("R1", 33e3),
              Param("Rc2", 8.2e3, learn=False), Param("Rt", 330), Param("Ra", 50), Param("Rb", 950),
              Param("Ce", 20e-6), Param("Cout", 10e-9), Param("RL", 500e3, learn=False)])

# --- clippers ---------------------------------------------------------------

stage(name="diode_clip_sym", tags={"clipper"},
      doc="Shunt clipper: coupling capacitor and fixed series resistor into "
          "antiparallel diodes to ground. The diodes charge the coupling capacitor "
          "unevenly when they clip, shifting the bias with level (blocking). Cs "
          "across the diodes rolls off the clipped edges.",
      parts=["(capacitor {p}Cc {i} {p}c {Cc})",
             "(resistor {p}R {p}c {o} {R})",
             "(diode {p}Dp {o} gnd :is {Is} :nvt {nVt})",
             "(diode {p}Dn gnd {o} :is {Is} :nvt {nVt})",
             "(capacitor {p}Cs {o} gnd {Cs})"],
      params=[Param("Cc", 1e-6), Param("R", 1e3, learn=False), Param("Is", 2.52e-9),
              Param("nVt", 0.045), Param("Cs", 1e-9)])

stage(name="diode_clip_asym", tags={"clipper"},
      doc="Shunt clipper with independent diodes for each polarity (asymmetric), "
          "behind a coupling capacitor.",
      parts=["(capacitor {p}Cc {i} {p}c {Cc})",
             "(resistor {p}R {p}c {o} {R})",
             "(diode {p}Dp {o} gnd :is {IsP} :nvt {nVtP})",
             "(diode {p}Dn gnd {o} :is {IsN} :nvt {nVtN})",
             "(capacitor {p}Cs {o} gnd {Cs})"],
      params=[Param("Cc", 1e-6), Param("R", 1e3, learn=False), Param("IsP", 2.52e-9), Param("nVtP", 0.045),
              Param("IsN", 2.52e-9), Param("nVtN", 0.09),
              Param("Cs", 1e-9)])

stage(name="opamp_fb_diodes", tags={"opamp", "clipper", "gain"},
      doc="Non-inverting op-amp with antiparallel diodes across the feedback "
          "resistor (soft clipping inside the loop). R1 is the impedance reference.",
      parts=["(capacitor {p}Cin {i} {p}pp {Cin})",
             "(resistor {p}Rb {p}pp gnd {Rb})",
             "(opamp {p}U {p}pp {p}m {o} :sr {SR} :gbw {GBW} :vmax 4.5)",
             "(resistor {p}Rf {p}m {o} {Rf})",
             "(capacitor {p}Cf {p}m {o} {Cf} :method euler)",
             "(diode {p}Dp {o} {p}m :is {Is} :nvt {nVt})",
             "(diode {p}Dn {p}m {o} :is {Is} :nvt {nVt})",
             "(resistor {p}R1 {p}m {p}n {R1})",
             "(capacitor {p}C1 {p}n gnd {C1})"],
      params=[Param("Cin", 1e-6), Param("Rb", 510e3, learn=False), Param("Rf", 500e3),
              Param("Cf", 51e-12), Param("R1", 4.7e3, learn=False), Param("C1", 47e-9),
              Param("Is", 2.52e-9), Param("nVt", 0.045), Param("SR", 0.5e6), Param("GBW", 1e6)])

stage(name="opamp_fb_diodes_asym", tags={"opamp", "clipper", "gain"},
      doc="Non-inverting op-amp with feedback diodes of different strength per "
          "polarity (e.g. one diode against two in series): asymmetric soft "
          "clipping inside the loop. R1 is the impedance reference.",
      parts=["(capacitor {p}Cin {i} {p}pp {Cin})",
             "(resistor {p}Rb {p}pp gnd {Rb})",
             "(opamp {p}U {p}pp {p}m {o} :sr {SR} :gbw {GBW} :vmax 4.5)",
             "(resistor {p}Rf {p}m {o} {Rf})",
             "(capacitor {p}Cf {p}m {o} {Cf} :method euler)",
             "(diode {p}Dp {o} {p}m :is {IsP} :nvt {nVtP})",
             "(diode {p}Dn {p}m {o} :is {IsN} :nvt {nVtN})",
             "(resistor {p}R1 {p}m {p}n {R1})",
             "(capacitor {p}C1 {p}n gnd {C1})"],
      params=[Param("Cin", 1e-6), Param("Rb", 510e3, learn=False), Param("Rf", 500e3),
              Param("Cf", 51e-12), Param("R1", 4.7e3, learn=False), Param("C1", 47e-9),
              Param("IsP", 2.52e-9), Param("nVtP", 0.045), Param("IsN", 2.52e-9), Param("nVtN", 0.09),
              Param("SR", 0.5e6), Param("GBW", 1e6)])

# --- tone networks ------------------------------------------------------------

stage(name="tone_active", tags={"linear", "filter", "opamp"},
      doc="Active treble tone control: a fixed RC low-pass into the op-amp's "
          "non-inverting input (biased by Rg), whose pot splits one shunt RC "
          "between the non-inverting side (cutting treble) and the feedback side "
          "(boosting it). Pot halves Ra, Rb learn as independent resistors. R1 "
          "is the impedance reference.",
      parts=["(resistor {p}R1 {i} {p}pp {R1})",
             "(capacitor {p}C1 {p}pp gnd {C1})",
             "(resistor {p}Rg {p}pp gnd {Rg})",
             "(opamp {p}U {p}pp {p}m {o} :sr 13e6 :gbw 3e6 :vmax 4.5)",
             "(resistor {p}Ra {p}pp {p}w {Ra})",
             "(resistor {p}Rb {p}w {p}m {Rb})",
             "(resistor {p}Rs {p}w {p}x {Rs})",
             "(capacitor {p}Cs {p}x gnd {Cs})",
             "(resistor {p}Rf {o} {p}m {Rf})"],
      params=[Param("R1", 1e3, learn=False), Param("C1", 220e-9), Param("Rg", 10e3),
              Param("Ra", 10e3), Param("Rb", 10e3), Param("Rs", 220), Param("Cs", 220e-9),
              Param("Rf", 1e3)])

stage(name="tone_blend", tags={"linear", "filter"},
      doc="Passive tone blend: a low-pass branch (Rl, Cl) and a high-pass branch "
          "(Ch, series Rs, Rh to ground) mixed by a pot (halves Ra, Rb) into the "
          "next stage's input resistance RL, which is the impedance reference. "
          "Gives a mid scoop at the centre.",
      parts=["(resistor {p}Rl {i} {p}l {Rl})",
             "(capacitor {p}Cl {p}l gnd {Cl})",
             "(capacitor {p}Ch {i} {p}c {Ch})",
             "(resistor {p}Rs {p}c {p}h {Rs})",
             "(resistor {p}Rh {p}h gnd {Rh})",
             "(resistor {p}Ra {p}l {o} {Ra})",
             "(resistor {p}Rb {p}h {o} {Rb})",
             "(resistor {p}RL {o} gnd {RL})"],
      params=[Param("Rl", 6.8e3), Param("Cl", 100e-9), Param("Ch", 22e-9), Param("Rs", 2.2e3),
              Param("Rh", 6.8e3),
              Param("Ra", 10e3), Param("Rb", 10e3), Param("RL", 100e3, learn=False)])

# --- parallel paths -----------------------------------------------------------

def parallel(a: list[str], b: list[str]) -> Stage:
    """Two netlist chains fed from the same input and summed by an inverting
    op-amp: each branch output reaches the virtual-ground node through its own
    resistor (Ra, Rb: the branch weights), Rf (with Cf across it) is the
    impedance reference. A
    clean path blended with a clipped one, or a dry path beside a filter. The
    sum is inverted; the polarity probe of the search absorbs that."""
    name = f"par({'+'.join(a)}|{'+'.join(b)})"
    parts: list[str] = []
    params: list[Param] = []
    ends = []
    for tag, chain in (("a", a), ("b", b)):
        nodes = ["{i}"] + [f"{{p}}{tag}n{k}" for k in range(1, len(chain))] + [f"{{p}}{tag}y"]
        if not chain:
            nodes = ["{i}"]
        for k, sname in enumerate(chain):
            st = LIBRARY[sname]
            if st.kind != "netlist":
                raise ValueError(f"{name}: {sname} is not a netlist stage")
            sub = f"{tag}{k}"
            lines, supplies = st.render("{p}" + sub, nodes[k], nodes[k + 1], placeholders=sub)
            parts += supplies + lines
            params += [Param(f"{sub}_{prm.name}", prm.value, prm.learn, prm.unit, prm.linear)
                       for prm in st.params]
        ends.append(nodes[-1])
    parts += [f"(resistor {{p}}Ra {ends[0]} {{p}}m {{Ra}})",
              f"(resistor {{p}}Rb {ends[1]} {{p}}m {{Rb}})",
              "(opamp {p}U gnd {p}m {o} :sr 13e6 :gbw 3e6 :vmax 4.5)",
              "(resistor {p}Rf {o} {p}m {Rf})",
              "(capacitor {p}Cf {o} {p}m {Cf})"]
    params += [Param("Ra", 10e3), Param("Rb", 10e3), Param("Rf", 10e3, learn=False), Param("Cf", 100e-12)]
    return stage(name=name, tags={"parallel"}, parts=parts, params=params,
                 doc=f"Parallel paths {a} and {b} summed by an inverting op-amp.")


# --- dynamics (behavioral dgenlisp stages) ------------------------------------
# Time constants are in seconds; a one-pole smoother with time constant tau has
# coefficient 1 - exp(-1 / (tau fs)). Levels are in dB re 1.0.

_SMOOTH = """(defmacro {p}coef (tau) (- 1 (exp (/ -1 (* tau samplerate)))))"""

stage(name="comp_ff", tags={"dynamics"}, kind="dsp",
      doc="Feed-forward compressor: peak detector on the input with attack and "
          "release, soft-knee threshold/ratio gain law, gain cell.",
      parts=[_SMOOTH,
             "(make-history {p}env)",
             "(def {p}lvl (abs {i}))",
             "(def {p}rise (gt {p}lvl (read-history {p}env)))",
             "(def {p}c (+ (* {p}rise ({p}coef {Att})) (* (- 1 {p}rise) ({p}coef {Rel}))))",
             "(def {p}e (+ (read-history {p}env) (* {p}c (- {p}lvl (read-history {p}env)))))",
             "(write-history {p}env {p}e)",
             "(def {p}db (* 8.685889638 (log (+ {p}e 1e-6))))",
             "(def {p}over (- {p}db (* -1 {Thr})))",
             "(def {p}knee (/ (* (max 0 (+ {p}over (* 0.5 {Knee}))) (max 0 (+ {p}over (* 0.5 {Knee})))) (* 2 {Knee})))",
             "(def {p}excess (min {p}knee (max {p}over (* 0.5 {Knee}))))",
             "(def {p}gr (* {p}excess (- 1 (/ 1 {Ratio}))))",
             "(def {o} (* {i} (exp (* -0.115129255 {p}gr))))"],
      params=[Param("Att", 0.005), Param("Rel", 0.1), Param("Thr", 20.0), Param("Ratio", 4.0),
              Param("Knee", 6.0)])

stage(name="comp_fb", tags={"dynamics"}, kind="dsp",
      doc="Feedback compressor: the detector reads the output (previous sample).",
      parts=[_SMOOTH,
             "(make-history {p}env)",
             "(make-history {p}y)",
             "(def {p}lvl (abs (read-history {p}y)))",
             "(def {p}rise (gt {p}lvl (read-history {p}env)))",
             "(def {p}c (+ (* {p}rise ({p}coef {Att})) (* (- 1 {p}rise) ({p}coef {Rel}))))",
             "(def {p}e (+ (read-history {p}env) (* {p}c (- {p}lvl (read-history {p}env)))))",
             "(write-history {p}env {p}e)",
             "(def {p}db (* 8.685889638 (log (+ {p}e 1e-6))))",
             "(def {p}over (- {p}db (* -1 {Thr})))",
             "(def {p}knee (/ (* (max 0 (+ {p}over (* 0.5 {Knee}))) (max 0 (+ {p}over (* 0.5 {Knee})))) (* 2 {Knee})))",
             "(def {p}excess (min {p}knee (max {p}over (* 0.5 {Knee}))))",
             "(def {p}gr (* {p}excess (- 1 (/ 1 {Ratio}))))",
             "(def {o} (* {i} (exp (* -0.115129255 {p}gr))))",
             "(write-history {p}y {o})"],
      params=[Param("Att", 0.005), Param("Rel", 0.1), Param("Thr", 20.0), Param("Ratio", 4.0),
              Param("Knee", 6.0)])

stage(name="opto", tags={"dynamics"}, kind="dsp",
      doc="Optical-cell compressor (feedback): the output drives a light level "
          "with a fast attack; the cell's gain reduction recovers in two stages, "
          "a fast fraction W with time constant Rel1 and the rest with Rel2.",
      parts=[_SMOOTH,
             "(make-history {p}y)",
             "(make-history {p}fast)",
             "(make-history {p}slow)",
             "(def {p}drive (* {Sens} (abs (read-history {p}y))))",
             # each state charges toward the drive with the attack, discharges with its release
             "(def {p}uf (gt {p}drive (read-history {p}fast)))",
             "(def {p}f (+ (read-history {p}fast) (* (+ (* {p}uf ({p}coef {Att})) (* (- 1 {p}uf) ({p}coef {Rel1}))) (- {p}drive (read-history {p}fast)))))",
             "(def {p}us (gt {p}drive (read-history {p}slow)))",
             "(def {p}s (+ (read-history {p}slow) (* (+ (* {p}us ({p}coef {Att})) (* (- 1 {p}us) ({p}coef {Rel2}))) (- {p}drive (read-history {p}slow)))))",
             "(write-history {p}fast {p}f)",
             "(write-history {p}slow {p}s)",
             "(def {p}light (+ (* {W} {p}f) (* (- 1 {W}) {p}s)))",
             # cell attenuation: 1 / (1 + light^Exp)
             "(def {o} (/ {i} (+ 1 (exp (* {Exp} (log (+ {p}light 1e-9)))))))",
             "(write-history {p}y {o})"],
      params=[Param("Sens", 5.0), Param("Att", 0.01), Param("Rel1", 0.06), Param("Rel2", 1.5),
              Param("W", 0.5, unit=True), Param("Exp", 1.5)])

stage(name="opto2", tags={"dynamics"}, kind="dsp",
      doc="Optical-cell compressor, feedback, with program-dependent timing: the "
          "output drives the cell through a sidechain shelf; drive in dB is a "
          "quadratic in the knob (in 2); two cell states charge with attack time "
          "constants that fall with level (tau = exp(a + b ln level)) and discharge "
          "with fixed releases, a fast fraction W and the rest slow.",
      parts=[_SMOOTH,
             "(make-history {p}y)",
             "(make-history {p}hp)",
             "(make-history {p}fast)",
             "(make-history {p}slow)",
             "(def {p}k (- (in 2) 0.5))",
             "(def {p}gain (exp (* 0.115129255 (+ {D0} (* {p}k (+ {D1} (* {D2} {p}k)))))))",
             # sidechain: the output plus a high-pass shelf of it (TPT one-pole)
             "(def {p}G (/ {Fsc} (+ samplerate {Fsc})))",
             "(def {p}v (* (- (read-history {p}y) (read-history {p}hp)) {p}G))",
             "(def {p}lp (+ {p}v (read-history {p}hp)))",
             "(write-history {p}hp (+ {p}lp {p}v))",
             "(def {p}sc (+ (read-history {p}y) (* {Hsc} (- (read-history {p}y) {p}lp))))",
             "(def {p}drive (* {p}gain (abs {p}sc)))",
             "(def {p}ll (log (+ {p}drive 1e-6)))",
             "(def {p}uf (gt {p}drive (read-history {p}fast)))",
             "(def {p}cf (+ (* {p}uf ({p}coef (exp (+ {Af} (* {Bf} {p}ll))))) (* (- 1 {p}uf) ({p}coef {Rel1}))))",
             "(def {p}f (+ (read-history {p}fast) (* {p}cf (- {p}drive (read-history {p}fast)))))",
             "(def {p}us (gt {p}drive (read-history {p}slow)))",
             "(def {p}cs (+ (* {p}us ({p}coef (exp (+ {As} (* {Bs} {p}ll))))) (* (- 1 {p}us) ({p}coef {Rel2}))))",
             "(def {p}s (+ (read-history {p}slow) (* {p}cs (- {p}drive (read-history {p}slow)))))",
             "(write-history {p}fast {p}f)",
             "(write-history {p}slow {p}s)",
             "(def {p}light (+ (* {W} {p}f) (* (- 1 {W}) {p}s)))",
             "(def {o} (/ {i} (+ 1 (exp (* {Exp} (log (+ {p}light 1e-9)))))))",
             "(write-history {p}y {o})"],
      params=[Param("D0", 10.0, linear=True), Param("D1", 60.0, linear=True), Param("D2", 0.0, linear=True),
              Param("Fsc", 300.0), Param("Hsc", 0.5),
              Param("Af", -4.6, linear=True), Param("Bf", -0.5, linear=True),
              Param("As", -2.3, linear=True), Param("Bs", -0.5, linear=True),
              Param("Rel1", 0.26), Param("Rel2", 3.0), Param("W", 0.75, unit=True), Param("Exp", 1.5)])


def chain_netlist(stages: list[str], learn: bool = True,
                  overrides: dict[str, dict[str, float]] | None = None) -> tuple[str, list[str]]:
    """The parts of a chain of library stages from node `in` to node `out`, and
    the learnable names. Stage k is prefixed s<k>."""
    overrides = overrides or {}
    lines: list[str] = []
    supplies: list[str] = []
    learnables: list[str] = []
    nodes = ["in"] + [f"n{k}" for k in range(1, len(stages))] + ["out"]
    for k, name in enumerate(stages):
        st = LIBRARY[name]
        prefix = f"s{k}"
        ls, ss = st.render(prefix, nodes[k], nodes[k + 1], learn=learn, overrides=overrides.get(prefix))
        lines += ls
        supplies += ss
        learnables += [f"{prefix}.{p.name}" for p in st.params if learn and p.learn]
    return "\n  ".join(supplies + lines), learnables


def chain_code(stages: list[str], inp: str, learn: bool = True, iterations: int | None = None,
               overrides: dict[str, dict[str, float]] | None = None) -> tuple[str, str]:
    """dgenlisp code for a chain that may mix netlist and DSP stages: each run of
    netlist stages is one (circuit ...), DSP stages work on signals between
    them. Returns (code, name of the output signal)."""
    overrides = overrides or {}
    code: list[str] = []
    sig = inp
    k = 0
    seg = 0
    it = f" :iterations {iterations}" if iterations else ""
    while k < len(stages):
        st = LIBRARY[stages[k]]
        if st.kind == "dsp":
            out = f"y{k}"
            lines, _ = st.render(f"s{k}", sig, out, learn=learn, overrides=overrides.get(f"s{k}"))
            code += lines
            sig = out
            k += 1
            continue
        j = k
        while j < len(stages) and LIBRARY[stages[j]].kind == "netlist":
            j += 1
        lines, supplies = [], []
        nodes = ["in"] + [f"n{m}" for m in range(k + 1, j)] + ["out"]
        for m in range(k, j):
            ls, ss = LIBRARY[stages[m]].render(f"s{m}", nodes[m - k], nodes[m - k + 1], learn=learn,
                                                 overrides=overrides.get(f"s{m}"))
            lines += ls
            supplies += ss
        out = f"c{seg}"
        code.append(f"(def {out} (circuit {sig}\n  " + "\n  ".join(supplies + lines) + f"\n  :output out{it}))")
        sig = out
        seg += 1
        k = j
    return "\n".join(code), sig


def random_overrides(stages: list[str], rng, spread: float = 10.0) -> dict[str, dict[str, float]]:
    """A random start for a chain: every learnable log-space value multiplied by
    a log-uniform factor in [1/spread, spread]. Signed and fractional values
    (dB offsets, exponents, mixes) keep their defaults."""
    out: dict[str, dict[str, float]] = {}
    for k, name in enumerate(stages):
        st = LIBRARY[name]
        ov = {p.name: p.value * math.exp(rng.uniform(-math.log(spread), math.log(spread)))
              for p in st.params if p.learn and not p.linear and not p.unit}
        if ov:
            out[f"s{k}"] = ov
    return out


def patch(stages: list[str], gin: float = 1.0, gout: float = 1.0, sign: float = 1.0,
          learn: bool = True, iterations: int | None = None,
          overrides: dict[str, dict[str, float]] | None = None) -> str:
    """A complete train-effect patch: input `(in 1)` scaled by the knob `(in 2)`
    and a learned input gain, the chain, a learned output gain and a fixed sign.
    The output gain has no physical meaning and may be off by orders of
    magnitude at the start, so it learns 20x faster (log space)."""
    x = f'(* (exp (learn "gin" {math.log(gin):.6f})) (* (in 2) (in 1)))'
    code, y = chain_code(stages, "x", learn=learn, iterations=iterations, overrides=overrides)
    return (f"(def x {x})\n{code}\n"
            f'(out (* {sign} (* (exp (learn "gout" {math.log(gout):.6f} @lr 20)) {y})) 1)\n')


if __name__ == "__main__":
    import sys
    print(patch(sys.argv[1:] or ["triode_cc"]))
