"""accelerate(..., list_tolerance=...) on the GPU: the fixed-interval lists it chooses against the exact per-step search.

usage: python test_list_tolerance.py SYSTEM_DIR [SYSTEM_DIR ...]   (system_hmr.xml + equilibrated_state.xml)

  1. along FastLMI dynamics (3.5 fs, 310 K): every 3 steps for 60 checks, energy and forces of the accelerated System
     (fixed-interval lists, as chosen) against a second Context with VROOMMNB_ALGO=fused (no lists, exact);
  2. minimization (200 iterations) with the fixed-interval lists, which rebuild on every evaluation without a step in
     between: final energy and forces against the exact search at the minimizer's final positions;
  3. getState(energy) mid-run (reporters) does not disturb the step-counted lists: dynamics after a getState matches;
  4. MD speed (ns/day) of the chosen lists vs the default (guaranteed lists / per-step search), 2 interleaved repeats.
PASS / FAIL lines; exit 1 on any FAIL.
"""
import os, sys, time
import numpy as np
import openmm as mm
from openmm import unit
import vroommnb
from vroommnb import VroommNonbondedForce, listbuffer
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # tests/ (tolerances.py)
import tolerances
TOL = tolerances.load("list_tolerance")

failed = []
def report(ok, name, msg=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {msg}", flush=True)
    if not ok: failed.append(name)

def load(d):
    s = mm.XmlSerializer.deserialize(open(os.path.join(d, "system_hmr.xml")).read())
    st = mm.XmlSerializer.deserialize(open(os.path.join(d, "equilibrated_state.xml")).read())
    for i in reversed(range(s.getNumForces())):
        if isinstance(s.getForce(i), (mm.MonteCarloBarostat, mm.MonteCarloMembraneBarostat)): s.removeForce(i)
    return s, st

def integrator():
    i = mm.LangevinMiddleIntegrator(310 * unit.kelvin, 1 / unit.picosecond, 0.0035 * unit.picoseconds)
    i.setRandomNumberSeed(11); i.setConstraintTolerance(1e-6); return i

PLAT = mm.Platform.getPlatformByName("CUDA"); PROPS = {"Precision": "mixed"}
def context(system, integ, st, env=None):
    saved = {k: os.environ.get(k) for k in (env or {})}
    os.environ.update(env or {})
    try:
        c = mm.Context(system, integ, PLAT, PROPS)
    finally:
        for k, v in saved.items():
            if v is None: os.environ.pop(k, None)
            else: os.environ[k] = v
    c.setPeriodicBoxVectors(*st.getPeriodicBoxVectors()); c.setPositions(st.getPositions()); c.setVelocities(st.getVelocities())
    return c

def ef(c):
    s = c.getState(getEnergy=True, getForces=True)
    return s.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole), np.asarray(s.getForces(asNumpy=True)._value)

def frel(a, b):
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, 1)) / np.mean(np.sum(b ** 2, 1))))

for d in sys.argv[1:]:
    name = os.path.basename(os.path.normpath(d))
    stock, st = load(d)
    sys_l = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(stock))
    t = time.time(); sys_l, integ = vroommnb.accelerate(sys_l, integrator(), box=st, list_tolerance=0.005)
    lc = listbuffer.last_choice
    est = lc.get("estimate") if lc else None   # None on a cache hit (the choice was read back, not estimated)
    drift = f"estimated drift {est.total.drift:.4f} kJ/mol/ps/atom" if est is not None else "cached choice"
    print(f"INFO  {name}: chosen in {time.time() - t:.0f} s: skin {lc['skin']} nm every {lc['rebuild_every']}, buffer "
          f"{lc['prune_buffer']} nm every {lc['prune_every']}; {drift}", flush=True)
    a = context(sys_l, integ, st)
    b = context(sys_l, mm.VerletIntegrator(1e-8), st, {"VROOMMNB_ALGO": "fused"})   # the same System, exact search
    worst_f = worst_e = 0.0
    for k in range(60):
        integ.step(3)
        b.setPositions(a.getState(getPositions=True).getPositions())
        ea, fa = ef(a); eb, fb = ef(b)
        df, de = frel(fa, fb), abs(ea - eb)
        if not (np.isfinite(df) and np.isfinite(de)):   # max() would drop a NaN: report the first bad frame
            worst_f = worst_e = float("inf"); print(f"INFO  {name}: non-finite at check {k}", flush=True); break
        worst_f = max(worst_f, df); worst_e = max(worst_e, de)
    report(worst_f < TOL["dynamics"]["force"] and worst_e < TOL["dynamics"]["energy"], f"{name}: dynamics vs exact search (60 checks)",
           f"worst force rel RMS {worst_f:.1e}, worst |dE| {worst_e:.3f} kJ/mol")
    # 2. minimization with the fixed-interval lists
    m = context(sys_l, mm.VerletIntegrator(0.001), st)
    e0 = ef(m)[0]; mm.LocalEnergyMinimizer.minimize(m, 10.0, 200)
    pos = m.getState(getPositions=True).getPositions(); e1, f1 = ef(m)
    b.setPositions(pos); e2, f2 = ef(b)
    report(e1 < e0 and frel(f1, f2) < TOL["minimization"]["force"] and abs(e1 - e2) < TOL["minimization"]["energy"], f"{name}: minimization with fixed-interval lists",
           f"E {e0:.0f} -> {e1:.0f}; at the final positions vs exact: dE {e1 - e2:+.3f} kJ/mol, force rel {frel(f1, f2):.1e}")
    del m
    # 3. getState mid-run (an evaluation without a step): the run continues correctly
    for _ in range(4):
        integ.step(7); a.getState(getEnergy=True)
    integ.step(5); b.setPositions(a.getState(getPositions=True).getPositions())
    ea, fa = ef(a); eb, fb = ef(b)
    report(frel(fa, fb) < TOL["get_state"]["force"], f"{name}: getState between steps", f"force rel {frel(fa, fb):.1e}, dE {ea - eb:+.3f} kJ/mol")
    del a, b
    # 4. speed
    import fastlmi
    sys_d = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(stock)); sys_d, _ = vroommnb.accelerate(sys_d, integrator(), box=st, list_tolerance=None)   # exact lists
    out = {"default": [], "list_tolerance": []}
    for rep in range(2):
        for label, s in (("default", sys_d), ("list_tolerance", sys_l)):
            ig = fastlmi.LangevinMiddleIntegrator(310, 1, 0.0035, seed=11)   # an integrator per Context
            c = context(s, ig, st); ig.step(500); c.getState(getEnergy=True)
            t = time.time(); ig.step(3000); c.getState(getEnergy=True); dt = time.time() - t
            out[label].append(3000 * 0.0035e-3 / (dt / 86400)); del c
    g = np.mean(out["list_tolerance"]) / np.mean(out["default"]) - 1
    # speed is reported, not asserted: a busy GPU or a system that favours strict lists can flip a small difference
    print(f"INFO  {name}: speed: default {np.mean(out['default']):.1f}, list_tolerance {np.mean(out['list_tolerance']):.1f} ns/day "
          f"({100 * g:+.1f}%; 2 interleaved repeats)", flush=True)

if len(sys.argv) < 2:
    failed.append("no system directories given")
print("ALL PASS" if not failed else "FAILED: " + "; ".join(failed))
sys.exit(1 if failed else 0)
