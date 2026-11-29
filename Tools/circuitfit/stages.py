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

    def render(self, prefix: str, inp: str, out: str, learn: bool = True,
               overrides: dict[str, float] | None = None) -> tuple[list[str], list[str]]:
        """Netlist lines and supply lines for this stage; learnable names are prefix.param."""
        overrides = overrides or {}
        values = {}
        for p in self.params:
            v = overrides.get(p.name, p.value)
            if learn and p.learn:
                values[p.name] = f'(exp (learn "{prefix}.{p.name}" {math.log(v):.6f}))'
            else:
                values[p.name] = repr(v)
        sup = f"{prefix}vs"
        fmt = dict(values, p=prefix, i=inp, o=out, s=sup)
        lines = [line.format(**fmt) for line in self.parts]
        supplies = [f"(supply {sup} {self.supply})"] if self.supply is not None else []
        return lines, supplies


LIBRARY: dict[str, Stage] = {}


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
          "the first base, collector-base Miller capacitors, output across the load "
          "to the supply. Rc2 is the impedance reference.",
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
             "(capacitor {p}Cout {p}t {p}x {Cout})",
             "(resistor {p}RL {p}x {s} {RL})",
             # the output is the voltage across RL; a follower re-references it to ground
             "(opamp {p}Ub {p}x {o} {o} :sr 13e6 :gbw 3e6 :vmax 12)"],
      params=[Param("Rs", 10e3), Param("Cin", 2.2e-6), Param("Is", 5e-7), Param("Bf1", 70),
              Param("Bf2", 110), Param("Rf", 100e3), Param("Ccb", 22e-12), Param("R1", 33e3),
              Param("Rc2", 8.2e3, learn=False), Param("Rt", 330), Param("Ra", 50), Param("Rb", 950),
              Param("Ce", 20e-6), Param("Cout", 10e-9), Param("RL", 500e3, learn=False)])

# --- clippers ---------------------------------------------------------------

stage(name="diode_clip_sym", tags={"clipper"},
      doc="Shunt clipper: fixed series resistor into antiparallel diodes to ground.",
      parts=["(resistor {p}R {i} {o} {R})",
             "(diode {p}Dp {o} gnd :is {Is} :nvt {nVt})",
             "(diode {p}Dn gnd {o} :is {Is} :nvt {nVt})"],
      params=[Param("R", 1e3, learn=False), Param("Is", 2.52e-9), Param("nVt", 0.045)])

stage(name="diode_clip_asym", tags={"clipper"},
      doc="Shunt clipper with independent diodes for each polarity (asymmetric).",
      parts=["(resistor {p}R {i} {o} {R})",
             "(diode {p}Dp {o} gnd :is {IsP} :nvt {nVtP})",
             "(diode {p}Dn gnd {o} :is {IsN} :nvt {nVtN})"],
      params=[Param("R", 1e3, learn=False), Param("IsP", 2.52e-9), Param("nVtP", 0.045),
              Param("IsN", 2.52e-9), Param("nVtN", 0.09)])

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


def patch(stages: list[str], gin: float = 1.0, gout: float = 1.0, sign: float = 1.0,
          learn: bool = True, iterations: int | None = None,
          overrides: dict[str, dict[str, float]] | None = None) -> str:
    """A complete train-effect patch: input `(in 1)` scaled by the knob `(in 2)`
    and a learned input gain, the chain, a learned output gain and a fixed sign.
    The output gain has no physical meaning and may be off by orders of
    magnitude at the start, so it learns 20x faster (log space)."""
    body, _ = chain_netlist(stages, learn=learn, overrides=overrides)
    it = f" :iterations {iterations}" if iterations else ""
    return (f'(def y (circuit (* (exp (learn "gin" {math.log(gin):.6f})) (* (in 2) (in 1)))\n'
            f"  {body}\n  :output out{it}))\n"
            f'(out (* {sign} (* (exp (learn "gout" {math.log(gout):.6f} @lr 20)) y)) 1)\n')


if __name__ == "__main__":
    import sys
    print(patch(sys.argv[1:] or ["triode_cc"]))
