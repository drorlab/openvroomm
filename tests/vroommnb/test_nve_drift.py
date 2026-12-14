"""Energy conservation of accelerated MD: constant-energy runs (LangevinMiddle with friction 0, which accelerate() turns
into FastLMI's integrator) of stock OpenMM, OpenVrooMM with strict pair lists, and OpenVrooMM with its default
fixed-interval lists, from the same state. Catches integrator, constraint, kernel and pair-list errors that show up
only as a slow energy drift (none of the force tests see them).

usage: python test_nve_drift.py SYSTEM_DIR [--dt-fs 2] [--ps 300]     (CUDA; system_hmr.xml + equilibrated_state.xml)

The drift D is the slope of a linear fit of the total energy in kT per degree of freedom per ns, se its standard error.
2 fs and 300 ps resolve about 1e-4 kT/dof/ns on DHFR (70k atoms): at 4 fs or over 50 ps the scatter between runs is
10-30x larger and hides drifts of this size. Hybrid FastLMI's float SETTLE (never shipped) drifted -1.6e-3 vs mixed
precision's -1e-4.
Pass criteria:
  strict lists    |D - D_stock| <= TOL + 4 (se + se_stock): the force is exact, so the integrator must conserve energy
                  as well as OpenMM's
  default lists   the same bound, or a warning (fixed-interval lists may miss rare pairs by design: GROMACS's criterion
                  at 0.005 kJ/mol/ps per atom matched exact lists in our tests); beyond the lists' design budget, a failure
"""
import argparse, math, os, sys, time, warnings

import numpy as np
import openmm as mm
from openmm import unit

import vroommnb
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # tests/ (tolerances.py)
import tolerances
TOLERANCES = tolerances.load("nve_drift")

TOL = TOLERANCES["drift"]["value"]      # kT/dof/ns beyond stock's drift (and the fit errors)
BUDGET = TOLERANCES["budget"]["value"]  # kJ/mol/ps per atom (accelerate's default list_tolerance)
T = 310.0


def load(sysdir):
    system = mm.XmlSerializer.deserialize(open(os.path.join(sysdir, "system_hmr.xml")).read())
    state = mm.XmlSerializer.deserialize(open(os.path.join(sysdir, "equilibrated_state.xml")).read())
    for i in reversed(range(system.getNumForces())):
        if isinstance(system.getForce(i), (mm.MonteCarloMembraneBarostat, mm.MonteCarloBarostat, mm.CMMotionRemover)):
            system.removeForce(i)
    return system, state


def run(label, sysdir, dt_fs, ps):
    system, state = load(sysdir)
    integ = mm.LangevinMiddleIntegrator(T, 0.0, dt_fs * 1e-3)
    integ.setConstraintTolerance(1e-6)
    if label != "stock":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            system, integ = vroommnb.accelerate(system, integ, box=state, positions=state.getPositions(),
                                                list_tolerance="strict" if label == "strict" else "auto")
        f = next(f for f in system.getForces() if isinstance(f, vroommnb.VroommNonbondedForce))
        lists = (f"mode {f.getPairListMode()} skin {f.getPairListSkin():.3f}/{f.getPairListRebuildEvery()} "
                 f"prune {f.getPairListPruneBuffer():.3f}/{f.getPairListPruneEvery()}")
    else:
        lists = "OpenMM"
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    ctx.setPeriodicBoxVectors(*state.getPeriodicBoxVectors())
    ctx.setPositions(state.getPositions()); ctx.setVelocities(state.getVelocities())
    ctx.applyConstraints(1e-6); ctx.applyVelocityConstraints(1e-6)
    integ.step(int(round(5000 / dt_fs)))   # 5 ps: let the start relax
    nsteps = int(round(ps * 1000 / dt_fs)); every = 250
    ts, es = [], []
    t0 = time.time()
    for k in range(nsteps // every + 1):
        if k: integ.step(every)
        s = ctx.getState(getEnergy=True)
        ts.append(k * every * dt_fs * 1e-6)
        es.append((s.getPotentialEnergy() + s.getKineticEnergy()).value_in_unit(unit.kilojoule_per_mole))
    ts, es = np.array(ts), np.array(es)
    (d, e0), cov = np.polyfit(ts, es, 1, cov=True)
    n = system.getNumParticles(); kdof = 0.00831446 * T * (3 * n - system.getNumConstraints())
    del ctx, integ
    return {"drift": float(d) / kdof, "se": float(math.sqrt(cov[0, 0])) / kdof, "kJ": float(d), "kdof": kdof,
            "rms": float(np.std(es - (d * ts + e0))), "finite": bool(np.isfinite(es).all()), "n": n, "lists": lists,
            "seconds": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("system_dir"); ap.add_argument("--dt-fs", type=float, default=2.0)
    ap.add_argument("--ps", type=float, default=300.0)
    a = ap.parse_args()
    res = {}
    for label in ("stock", "strict", "default"):
        r = res[label] = run(label, a.system_dir, a.dt_fs, a.ps)
        print(f"{label:8s} drift {r['drift']:+.2e} +- {r['se']:.1e} kT/dof/ns ({r['kJ']:+.0f} kJ/mol/ns)  rms {r['rms']:6.2f} kJ/mol  "
              f"[{r['lists']}]  ({r['seconds']:.0f} s)", flush=True)
    s = res["stock"]
    bound = lambda r: TOL + TOLERANCES["drift"]["sigmas"] * (r["se"] + s["se"])
    fails = []
    for label in ("strict", "default"):
        r = res[label]
        if not r["finite"]:
            fails.append(f"{label}: non-finite energy")
        elif abs(r["drift"] - s["drift"]) > bound(r):
            msg = f"{label}: drift {r['drift']:+.2e} vs stock {s['drift']:+.2e}: differ by more than {bound(r):.1e} kT/dof/ns"
            if label == "strict":
                fails.append(msg)
            else:
                print("WARNING", msg, "(fixed-interval lists may miss rare pairs by design)")
    budget = BUDGET * res["default"]["n"] * 1000   # kJ/mol/ns
    if abs(res["default"]["kJ"]) > budget:
        fails.append(f"default: |drift| {abs(res['default']['kJ']):.0f} > design budget {budget:.0f} kJ/mol/ns")
    for f in fails:
        print("FAIL", f)
    print("ALL PASS" if not fails else f"{len(fails)} FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
