"""Box changes of the accelerated (VroommNonbondedForce + FastLMI) system vs stock PME.  Pass/fail.

usage: python test_box_changes.py [--quick]      (CUDA)
A ~3.5k-atom TIP3P water box (3.3 nm, PME, 0.9 nm cutoff), accelerated with fixed-interval lists (accelerate's default, chosen
from the integrator and positions) and with strict lists (list_tolerance="strict").
  1. box changes in a live Context (setPeriodicBoxVectors + setPositions, as a barostat does), a chain per list mode:
     isotropic, anisotropic, membrane-style (xy vs z) scaling, each followed by a restore of the previous box (a rejected
     Monte Carlo move).  After every change:
       a. vs a fresh Context of the same accelerated System at that box and positions: relative RMS force < 1e-5 and
          |dE| < 1e-6 |E| (the precedent of test_edge_cases 'replaced'): the change must lose nothing
       c. the energy change from the unscaled box (the quantity that sets a barostat's acceptance, free of PME's near-constant
          offset) vs the same change in converged PME: error within 2x stock's (floor 0.05 kJ/mol)
       b. vs stock PME converged to 1e-6 (own Context): within 2x stock's default-tolerance error against that reference
          (floors 5e-4 relative RMS force, 0.05 kJ/mol + 5e-5 |E|: the converted PME's own accuracy)
  2. a real MonteCarloBarostat and a MonteCarloMembraneBarostat (frequency 25, 2 fs, FastLMI) for hundreds of steps;
     afterwards the live forces/energy must match a fresh Context at the final positions and box (a, same bounds as 1a),
     and stock converged PME (b); the box must have actually changed (accepted moves).
  3. grid limit (3.0 nm box, the smallest the CUDA column grid takes at 0.9 nm cutoff + 0.3 nm skin): a MonteCarloBarostat run
     with default (fixed-interval) lists must not throw when the box shrinks; strict lists are run alongside as the control.
--quick: strict and default lists on fewer scenarios and 400 barostat steps (a few minutes); full: all scenarios, 2000 steps.
Exits nonzero on any failure.
"""
import argparse, os, sys, time
import numpy as np
import openmm as mm, openmm.app as app, openmm.unit as u
import vroommnb
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # tests/, for tolerances
import tolerances

KJ = u.kilojoule_per_mole / u.nanometer
CUDA = mm.Platform.getPlatformByName("CUDA")
TOL = tolerances.load("box_changes")
failures, checks = [], 0
refs = {}   # name -> (E ours, E converged PME, E stock) of the last vs_stock call


def check(name, ok, detail=""):
    global checks
    checks += 1
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        failures.append(name)


def water_box(L=3.3, cutoff=0.9):
    cache = f"/tmp/ovm_water_box_{L}.xml"
    """(stock System without barostat, State with equilibrated positions and box).  Cached after the first build."""
    ff = app.ForceField("amber14/tip3p.xml")
    m = app.Modeller(app.Topology(), [])
    m.addSolvent(ff, model="tip3p", boxSize=mm.Vec3(L, L, L) * u.nanometer)
    system = ff.createSystem(m.topology, nonbondedMethod=app.PME, nonbondedCutoff=cutoff * u.nanometer,
                             constraints=app.HBonds, rigidWater=True)
    if os.path.exists(cache):
        return system, mm.XmlSerializer.deserialize(open(cache).read())
    integ = mm.LangevinMiddleIntegrator(300, 1, 0.002)
    ctx = mm.Context(system, integ, CUDA, {"Precision": "mixed"})
    ctx.setPositions(m.positions); mm.LocalEnergyMinimizer.minimize(ctx); ctx.setVelocitiesToTemperature(300, 1)
    integ.step(5000)
    st = ctx.getState(getPositions=True, getVelocities=True, enforcePeriodicBox=True)
    open(cache, "w").write(mm.XmlSerializer.serialize(st))
    return system, st


def evaluate(system, pos, box, double=False):
    ctx = mm.Context(system, mm.VerletIntegrator(1e-3), CUDA, {"Precision": "double" if double else "mixed"})
    ctx.setPeriodicBoxVectors(*box); ctx.setPositions(pos)
    s = ctx.getState(getEnergy=True, getForces=True)
    return s.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole), s.getForces(asNumpy=True).value_in_unit(KJ)


def tight(system):
    s = mm.XmlSerializer.clone(system)
    for f in s.getForces():
        if isinstance(f, mm.NonbondedForce):
            f.setEwaldErrorTolerance(1e-6)
    return s


def rel(f, f0):
    return float(np.linalg.norm(f - f0) / np.linalg.norm(f0))


def vs_stock(name, stock, e, f, pos, box):
    """(b): within 2x stock's own error against converged PME."""
    e0, f0 = evaluate(tight(stock), pos, box, double=True)
    es, fs = evaluate(stock, pos, box)
    se, sf = abs(es - e0), rel(fs, f0)
    refs[name] = (e, e0, es)
    de, df = abs(e - e0), rel(f, f0)
    check(name, np.isfinite(e)
          and de <= max(TOL["vs_stock"]["stock_factor"] * se, TOL["vs_stock"]["energy_floor"] + TOL["vs_stock"]["energy_rel"] * abs(e0))
          and df <= max(TOL["vs_stock"]["stock_factor"] * sf, TOL["vs_stock"]["force_floor"]),
          f"dE {de:.3g} (stock {se:.3g})  relF {df:.3g} (stock {sf:.3g})")


def vs_fresh(name, conv, e, f, pos, box):
    """(a): the live Context equals a fresh one of the same System at this box."""
    e0, f0 = evaluate(mm.XmlSerializer.clone(conv), pos, box)
    df, de = rel(f, f0), abs(e - e0)
    check(name, np.isfinite(e) and df < TOL["vs_fresh"]["force"] and de < TOL["vs_fresh"]["energy_rel"] * max(1.0, abs(e0)), f"dE {de:.3g}  relF {df:.3g}")


def box_vectors(V):
    return [mm.Vec3(*v) for v in V]


def build(stock, state, mode, barostat=None):
    """Accelerated clone of the stock System (optionally with a barostat added first) and its FastLMI integrator."""
    s = mm.XmlSerializer.clone(stock)
    if barostat is not None:
        s.addForce(barostat)
    integ = mm.LangevinMiddleIntegrator(300, 1, 0.002); integ.setRandomNumberSeed(5)
    kw = dict(list_tolerance="strict") if mode == "strict" else {}   # default: fixed-interval lists from integrator + positions
    conv, fast = vroommnb.accelerate(s, integ, box=state, **kw)
    return conv, fast


def lists_of(conv):
    return [f for f in conv.getForces() if f.__class__.__name__ == "VroommNonbondedForce"]


SCENARIOS = [("iso 1.02", (1.02, 1.02, 1.02), "atoms"),
             ("restore", (1, 1, 1), "atoms"),
             ("aniso 1.01/0.99/1.03", (1.01, 0.99, 1.03), "atoms"),
             ("restore", (1, 1, 1), "atoms"),
             ("membrane xy 1.015 z 0.97", (1.015, 1.015, 0.97), "atoms"),
             ("restore", (1, 1, 1), "atoms"),
             ("iso 0.97 (molecule-wise, as the barostat)", (0.97, 0.97, 0.97), "mols"),
             ("restore", (1, 1, 1), "mols"),
             ("membrane xy 0.985 z 1.03 (molecule-wise)", (0.985, 0.985, 1.03), "mols"),
             ("restore", (1, 1, 1), "mols")]
QUICK_SCENARIOS = [SCENARIOS[i] for i in (0, 1, 2, 3, 4, 5)]


def ctx_base(stock, conv, state):
    """(E ours, E converged PME, E stock) at the unscaled box and positions: the origin of the energy-change checks."""
    pos, box = state.getPositions(), state.getPeriodicBoxVectors()
    return (evaluate(mm.XmlSerializer.clone(conv), pos, box)[0], evaluate(tight(stock), pos, box, double=True)[0], evaluate(stock, pos, box)[0])


def box_changes(stock, state, mode, quick):
    conv, _ = build(stock, state, mode)
    ctx = mm.Context(conv, mm.VerletIntegrator(1e-3), CUDA, {"Precision": "mixed"})
    ctx.setPeriodicBoxVectors(*state.getPeriodicBoxVectors()); ctx.setPositions(state.getPositions())
    ctx.getState(getEnergy=True, getForces=True)
    pos0 = state.getPositions(asNumpy=True).value_in_unit(u.nanometer)
    V0 = np.array(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer))
    nw = len(pos0) // 3
    com = pos0.reshape(nw, 3, 3).mean(axis=1)        # water centers (each water is 3 consecutive atoms)
    base = None
    for label, scale, how in (QUICK_SCENARIOS if quick else SCENARIOS):
        s = np.array(scale); V = V0 * s[None, :]
        if how == "atoms":
            pos = pos0 * s
        else:   # molecule centers scaled, internal geometry kept
            pos = (pos0.reshape(nw, 3, 3) - com[:, None, :] + (com * s)[:, None, :]).reshape(-1, 3)
        ctx.setPeriodicBoxVectors(*box_vectors(V)); ctx.setPositions(pos)
        st = ctx.getState(getEnergy=True, getForces=True)
        e = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole); f = st.getForces(asNumpy=True).value_in_unit(KJ)
        name = f"box change [{mode}] {label}"
        vs_fresh(name + " vs fresh context", conv, e, f, pos, box_vectors(V))
        vs_stock(name + " vs stock PME", stock, e, f, pos, box_vectors(V))
        if base is None:   # first scenario's reference box change is measured from the unscaled box
            fb = ctx_base(stock, conv, state)
            base = fb
        eo, et, es = refs[name + " vs stock PME"]
        check(name + " energy change vs stock PME", abs((eo - base[0]) - (et - base[1])) <= max(TOL["energy_change"]["stock_factor"] * abs((es - base[2]) - (et - base[1])), TOL["energy_change"]["floor"]),
              f"dU error {abs((eo - base[0]) - (et - base[1])):.3g} (stock {abs((es - base[2]) - (et - base[1])):.3g}) kJ/mol, dU {et - base[1]:.1f}")


def barostat_run(stock, state, mode, kind, nsteps):
    if kind == "isotropic":
        baro = mm.MonteCarloBarostat(1 * u.bar, 300 * u.kelvin, 25)
    else:
        baro = mm.MonteCarloMembraneBarostat(1 * u.bar, 0 * u.bar * u.nanometer, 300 * u.kelvin,
                                             mm.MonteCarloMembraneBarostat.XYIsotropic, mm.MonteCarloMembraneBarostat.ZFree, 25)
    baro.setRandomNumberSeed(11)
    conv, integ = build(stock, state, mode, baro)
    ctx = mm.Context(conv, integ, CUDA, {"Precision": "mixed"})
    ctx.setPeriodicBoxVectors(*state.getPeriodicBoxVectors()); ctx.setPositions(state.getPositions())
    ctx.setVelocitiesToTemperature(300, 3)
    V0 = np.array(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer))
    changes, last = 0, V0
    for _ in range(nsteps // 25):
        integ.step(25)
        V = np.array(ctx.getState().getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer))
        changes += int(not np.allclose(V, last, atol=1e-12)); last = V
    st = ctx.getState(getEnergy=True, getForces=True, getPositions=True)
    box = st.getPeriodicBoxVectors(); pos = st.getPositions(asNumpy=True).value_in_unit(u.nanometer)
    e = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole); f = st.getForces(asNumpy=True).value_in_unit(KJ)
    name = f"{kind} barostat [{mode}] {nsteps} steps"
    check(name + ": box changed (accepted moves)", changes >= TOL["barostat_moves"]["min_accepted"], f"{changes} accepted of {nsteps // 25}, "
          f"box {np.diag(V0).round(3).tolist()} -> {np.diag(last).round(3).tolist()}")
    nobaro = mm.XmlSerializer.clone(conv)
    for i in reversed(range(nobaro.getNumForces())):
        if isinstance(nobaro.getForce(i), (mm.MonteCarloBarostat, mm.MonteCarloMembraneBarostat)):
            nobaro.removeForce(i)
    vs_fresh(name + ": forces vs fresh context at final box", nobaro, e, f, pos, box)
    vs_stock(name + ": forces vs stock PME at final box", stock, e, f, pos, box)


def grid_limit(nsteps):
    stock, state = water_box(L=3.0)
    for mode in ("strict", "default"):
        baro = mm.MonteCarloBarostat(1 * u.bar, 300 * u.kelvin, 25); baro.setRandomNumberSeed(11)
        conv, integ = build(stock, state, mode, baro)
        ctx = mm.Context(conv, integ, CUDA, {"Precision": "mixed"})
        ctx.setPeriodicBoxVectors(*state.getPeriodicBoxVectors()); ctx.setPositions(state.getPositions()); ctx.setVelocitiesToTemperature(300, 3)
        done = 0
        try:
            for _ in range(nsteps // 25):
                integ.step(25); done += 25
            check(f"grid limit: barostat in a 3.0 nm box [{mode}] runs {nsteps} steps", True,
                  f"box {np.diag(ctx.getState().getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)).round(3).tolist()}")
        except Exception as ex:
            b = np.diag(ctx.getState().getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)).round(3).tolist()
            check(f"grid limit: barostat in a 3.0 nm box [{mode}] runs {nsteps} steps", False,
                  f"threw after {done} steps at box {b}: {str(ex)[:80]}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
    t0 = time.time()
    stock, state = water_box()
    print(f"water box: {stock.getNumParticles()} atoms, box {np.diag(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer))}", flush=True)
    for mode in ("default", "strict"):
        try:
            box_changes(stock, state, mode, a.quick)
        except Exception as ex:
            import traceback; traceback.print_exc(); check(f"box_changes [{mode}] raised", False, f"{type(ex).__name__}: {ex}")
    nsteps = 400 if a.quick else 2000
    for mode in ("default", "strict"):
        for kind in ("isotropic", "membrane"):
            try:
                barostat_run(stock, state, mode, kind, nsteps)
            except Exception as ex:
                import traceback; traceback.print_exc(); check(f"barostat {kind} [{mode}] raised", False, f"{type(ex).__name__}: {ex}")
    grid_limit(nsteps)
    print(f"{checks - len(failures)} / {checks} passed  ({time.time() - t0:.0f} s)", flush=True)
    if failures:
        print("FAILED:", *failures, sep="\n  "); sys.exit(1)


if __name__ == "__main__":
    main()
