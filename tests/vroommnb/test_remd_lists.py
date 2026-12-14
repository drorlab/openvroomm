"""Fixed-interval pair lists under a changing temperature or step size (replica exchange, annealing).

usage: python test_remd_lists.py        (the serialization part always; the rest needs the CUDA platform)

accelerate() stores the temperature and step size its fixed lists were chosen for on the force
(setPairListConditions); the CUDA kernel reads FastLMI's current ones on every evaluation and, when the integrator is
hotter or steps longer, evaluates with the strict lists' displacement trigger until it is not.

  1. serialization: the conditions survive an XML round trip; an older file without them loads as unknown (0, 0), and
     setPairListParameters resets them;
  2. setTemperature above the conditions: the one-time warning, strict-trigger lists (seen through VROOMMNB_TL2_STATS,
     which the kernel prints only for evaluations on the device trigger), and a trajectory that matches a strict-list
     reference, where the same fixed lists without known conditions (the control) miss pairs and drift away;
  3. back below the conditions: the fixed schedule again (no trigger output);
  4. setStepSize larger: strict-trigger lists;
  5. accelerate(list_temperature=...): stored conditions are the hotter temperature; no switch up to it, a switch above;
  6. a CompoundIntegrator of two FastLMI members: the current member's conditions count.
Water box (3.2 nm, 0.9 nm cutoff), a small skin and long intervals so that hot dynamics outruns the buffer.
"""
import os, re, sys, tempfile, warnings
import numpy as np
import openmm as mm
from openmm import app, unit

import vroommnb
from vroommnb import VroommNonbondedForce
import fastlmi
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # tests/ (tolerances.py)
import tolerances
TOL = tolerances.load("remd_lists")

failed = []


def report(ok, name, msg=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{': ' + msg if msg else ''}", flush=True)
    if not ok:
        failed.append(name)


def force_of(system):
    return [VroommNonbondedForce.cast(f) for f in system.getForces() if VroommNonbondedForce.cast(f) is not None][-1]


# ------------------------------------------------------------------------------------------------ 1. serialization
f = VroommNonbondedForce(1.0, 0.9, 3.0)
f.addParticle(0.1, 0); f.addParticle(-0.1, 0)
f.setTypeTable(1, [1e-6], [1e-3])
f.setPairListParameters(VroommNonbondedForce.FixedInterval, 0.25, 30, 0.08, 10)
report(f.getPairListTemperature() == 0 and f.getPairListStepSize() == 0, "new force: conditions unknown (0, 0)")
f.setPairListConditions(450.0, 0.004)
xml = mm.XmlSerializer.serialize(f)
back = mm.XmlSerializer.deserialize(xml)
b = VroommNonbondedForce.cast(back)
report(b is not None and b.getPairListTemperature() == 450.0 and b.getPairListStepSize() == 0.004
       and mm.XmlSerializer.serialize(back) == xml, "conditions survive the XML round trip")
old = re.sub(r'\s(temperature|stepSize)="[^"]*"', "", xml)
report(old != xml and 'stepSize' not in old.split("PairList")[1].split(">")[0], "old-format XML built (PairList without the fields)")
o = VroommNonbondedForce.cast(mm.XmlSerializer.deserialize(old))
report(o is not None and o.getPairListTemperature() == 0 and o.getPairListStepSize() == 0 and o.getPairListSkin() == 0.25
       and o.getPairListMode() == VroommNonbondedForce.FixedInterval, "old XML without the fields loads as unknown, lists intact")
f.setPairListParameters(VroommNonbondedForce.FixedInterval, 0.3, 20, 0.1, 5)
report(f.getPairListTemperature() == 0 and f.getPairListStepSize() == 0, "setPairListParameters resets the conditions to unknown")
try:
    f.setPairListConditions(-1.0, 0.002); report(False, "negative temperature refused")
except Exception:
    report(True, "negative temperature refused")


# ---------------------------------------------------------------------------------------------------- CUDA cases
def have_cuda():
    try:
        s = mm.System(); s.addParticle(1.0)
        mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"))
        return True
    except Exception:
        return False


class Capture:
    """Captures the C-level stdout and stderr (the kernel prints with printf / fprintf) of a block."""
    def __enter__(self):
        sys.stdout.flush(); sys.stderr.flush()
        os.environ["VROOMMNB_TL2_STATS"] = "1"
        self.files = [tempfile.TemporaryFile(mode="w+") for _ in range(2)]
        self.saved = [os.dup(1), os.dup(2)]
        os.dup2(self.files[0].fileno(), 1); os.dup2(self.files[1].fileno(), 2)
        return self

    def __exit__(self, *a):
        sys.stdout.flush(); sys.stderr.flush()
        os.dup2(self.saved[0], 1); os.dup2(self.saved[1], 2)
        for s in self.saved: os.close(s)
        os.environ.pop("VROOMMNB_TL2_STATS", None)
        self.out, self.err = [(fl.seek(0), fl.read())[1] for fl in self.files]
        for fl in self.files: fl.close()


def trigger_lines(cap):
    return cap.out.count("tl2 step")   # printed only by evaluations on the device trigger (strict lists / unstepped)


def warned(cap):
    return "hotter or steps longer" in cap.err


if not have_cuda():
    print("no CUDA platform: only the serialization cases ran")
    sys.exit(1 if failed else 0)

CUDA = mm.Platform.getPlatformByName("CUDA")
PROPS = {"Precision": "mixed"}
ff = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")
mod = app.Modeller(app.Topology(), [])
mod.addSolvent(ff, boxSize=mm.Vec3(3.2, 3.2, 3.2) * unit.nanometer)
STOCK = ff.createSystem(mod.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * unit.nanometer,
                        constraints=app.HBonds, rigidWater=True, removeCMMotion=False)
FIXED = dict(skin=0.1, rebuild_every=100, prune_buffer=0.02, prune_every=50)
T0, DT0 = 300.0, 0.002


def lmi(T=T0, dt=DT0):
    i = mm.LangevinMiddleIntegrator(T * unit.kelvin, 1 / unit.picosecond, dt * unit.picoseconds)
    i.setRandomNumberSeed(11)
    return i


def build(lists, conditions=True, T=T0, dt=DT0, **kw):
    system, integ = vroommnb.accelerate(mm.XmlSerializer.clone(STOCK), lmi(T, dt), pair_lists=lists, **kw)
    if lists != "strict" and conditions:
        force_of(system).setPairListConditions(T0, DT0)
    return mm.Context(system, integ, CUDA, PROPS), integ, system


# a relaxed start shared by every context
ctx, integ, _ = build("strict")
ctx.setPositions(mod.positions)
mm.LocalEnergyMinimizer.minimize(ctx, maxIterations=300)
START = ctx.getState(getPositions=True).getPositions(asNumpy=True)
del ctx


def start(ctx, T):
    ctx.setPositions(START)
    ctx.setVelocitiesToTemperature(T * unit.kelvin, 5)


def run_hot(lists, conditions, T=1500.0, steps=60):
    ctx, integ, _ = build(lists, conditions)
    start(ctx, T0)
    with Capture():
        integ.step(10)   # fixed schedule at the setup conditions
    integ.setTemperature(T * unit.kelvin)
    ctx.setVelocitiesToTemperature(T * unit.kelvin, 6)
    with Capture() as cap:
        integ.step(steps)
    return ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer), cap, ctx, integ


def box_dev(a, b):
    d = np.asarray(a) - np.asarray(b)
    return float(np.abs(d).max())


# ------------------------------------------------------------------------ 2. hotter than the conditions: strict
ref, capr, _, _ = run_hot("strict", False)
hot, caph, ctx_hot, integ_hot = run_hot(FIXED, True)
ctl, capc, _, _ = run_hot(FIXED, False)
dev_hot, dev_ctl = box_dev(hot, ref), box_dev(ctl, ref)
report(warned(caph) and caph.err.count("hotter or steps longer") == 1, "setTemperature above the conditions: warned once", caph.err.strip()[:200])
report(trigger_lines(caph) > 0, "hotter: evaluations run on the device trigger")
report(not warned(capc) and trigger_lines(capc) == 0, "control (conditions unknown): no switch, no warning")
report(dev_hot < TOL["hot_trajectory"]["position"], f"hotter: trajectory matches strict lists (max |dx| {dev_hot:.2e} nm)")
report(dev_ctl > TOL["control_drift"]["factor"] * max(dev_hot, 1e-6),
       f"control with the same fixed lists drifts from strict (max |dx| {dev_ctl:.2e} nm, {dev_ctl / max(dev_hot, 1e-9):.0f}x)")

# ------------------------------------------------------------------------ 3. back below: the fixed schedule
integ_hot.setTemperature(T0 * unit.kelvin)
ctx_hot.setVelocitiesToTemperature(T0 * unit.kelvin, 7)
with Capture() as cap:
    integ_hot.step(5)   # the rebuild after the switch back
with Capture() as cap:
    integ_hot.step(120)
report(trigger_lines(cap) == 0 and not warned(cap), "back at the setup temperature: fixed schedule again (no trigger evaluations)")
integ_hot.setTemperature((T0 * (1 + 5e-4)) * unit.kelvin)
with Capture() as cap:
    integ_hot.step(60)
report(trigger_lines(cap) == 0, "temperature within 0.1% of the conditions: no switch")
integ_hot.setTemperature(T0 * 1.01 * unit.kelvin)
with Capture() as cap:
    integ_hot.step(60)
report(trigger_lines(cap) > 0, "1% above the conditions: switch")

# ------------------------------------------------------------------------ 4. longer step
ctx, integ, _ = build(FIXED, True)
start(ctx, T0)
with Capture() as cap:
    integ.step(60)
report(trigger_lines(cap) == 0 and not warned(cap), "setup step size: fixed schedule")
integ.setStepSize(0.004 * unit.picoseconds)
with Capture() as cap:
    integ.step(60)
report(trigger_lines(cap) > 0 and warned(cap), "setStepSize larger: strict-trigger lists and a warning")
integ.setStepSize(0.001 * unit.picoseconds)
with Capture() as cap:
    integ.step(5)
with Capture() as cap:
    integ.step(60)
report(trigger_lines(cap) == 0, "a shorter step: fixed schedule")

# ------------------------------------------------------------------------ 5. list_temperature
with tempfile.TemporaryDirectory() as cache:
    os.environ["VROOMMNB_LIST_CACHE_DIR"] = cache
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        system, integ = vroommnb.accelerate(mm.XmlSerializer.clone(STOCK), lmi(), positions=START, list_temperature=450.0)
    fc = force_of(system)
    if fc.getPairListMode() != VroommNonbondedForce.FixedInterval:
        report(False, "list_temperature: fixed-interval lists were chosen")
    else:
        report(abs(fc.getPairListTemperature() - 450.0) < 1e-9 and abs(fc.getPairListStepSize() - DT0) < 1e-12,
               "list_temperature=450 stored as the conditions", f"{fc.getPairListTemperature()} K, {fc.getPairListStepSize()} ps")
        ctx = mm.Context(system, integ, CUDA, PROPS)
        start(ctx, T0)
        integ.setTemperature(440 * unit.kelvin)
        with Capture() as cap:
            integ.step(60)
        report(trigger_lines(cap) == 0 and not warned(cap), "list_temperature: no switch up to that temperature")
        integ.setTemperature(500 * unit.kelvin)
        with Capture() as cap:
            integ.step(60)
        report(trigger_lines(cap) > 0 and warned(cap), "above list_temperature: switch")
    # a lower list_temperature does not lower the lists' temperature below the integrator's
    system, integ = vroommnb.accelerate(mm.XmlSerializer.clone(STOCK), lmi(), positions=START, list_temperature=100.0)
    fc = force_of(system)
    report(fc.getPairListMode() != VroommNonbondedForce.FixedInterval or abs(fc.getPairListTemperature() - T0) < 1e-9,
           "list_temperature below the integrator's: the integrator's temperature")
    os.environ.pop("VROOMMNB_LIST_CACHE_DIR")

# ------------------------------------------------------------------------ 6. CompoundIntegrator
system, cool = vroommnb.accelerate(mm.XmlSerializer.clone(STOCK), lmi(), pair_lists=FIXED)
force_of(system).setPairListConditions(T0, DT0)
hotter = fastlmi.LangevinMiddleIntegrator(600 * unit.kelvin, 1 / unit.picosecond, DT0 * unit.picoseconds)
hotter.setRandomNumberSeed(11)
comp = mm.CompoundIntegrator()
comp.addIntegrator(cool); comp.addIntegrator(hotter)
ctx = mm.Context(system, comp, CUDA, PROPS)
start(ctx, T0)
with Capture() as cap:
    comp.step(60)
report(trigger_lines(cap) == 0 and not warned(cap), "CompoundIntegrator, current member at the setup temperature: no switch")
comp.setCurrentIntegrator(1)
with Capture() as cap:
    comp.step(60)
report(trigger_lines(cap) > 0 and warned(cap), "CompoundIntegrator, current member hotter: switch")
comp.setCurrentIntegrator(0)
with Capture() as cap:
    comp.step(5)
with Capture() as cap:
    comp.step(60)
report(trigger_lines(cap) == 0, "CompoundIntegrator, back to the cooler member: fixed schedule")

print("FAILED: " + ", ".join(failed) if failed else "all passed")
sys.exit(1 if failed else 0)
