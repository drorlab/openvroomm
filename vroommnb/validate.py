"""Validate the VroommNonbondedForce conversion against stock OpenMM (CUDA, mixed precision).

usage: validate.py SYSTEM_DIR [--out FILE] [--prolate]   (--prolate: convert_charmm_prolate, defaults)
  1. potential energy and per-atom forces at the equilibrated state
  2. energy differences along a 200-step stock trajectory (positions fed to both contexts)
  3. NVE drift over 5000 steps (friction 0), stock vs converted
"""
import argparse, json, math, os, time

import numpy as np
import openmm as mm
from openmm import unit

import vroommnb


def _box(state):
    return [list(v) for v in state.getPeriodicBoxVectors().value_in_unit(mm.unit.nanometer)]
import fastlmi


def load(sysdir):
    system = mm.XmlSerializer.deserialize(open(os.path.join(sysdir, "system_hmr.xml")).read())
    state = mm.XmlSerializer.deserialize(open(os.path.join(sysdir, "equilibrated_state.xml")).read())
    for i in reversed(range(system.getNumForces())):
        if isinstance(system.getForce(i), (mm.MonteCarloMembraneBarostat, mm.MonteCarloBarostat)):
            system.removeForce(i)
    return system, state


def ewald_alpha(system):
    nb = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)][0]
    rc = nb.getCutoffDistance().value_in_unit(unit.nanometer)
    return math.sqrt(-math.log(2 * nb.getEwaldErrorTolerance())) / rc   # OpenMM's own formula


def context(system, state, integ):
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    ctx.setPeriodicBoxVectors(*state.getPeriodicBoxVectors())
    ctx.setPositions(state.getPositions()); ctx.setVelocities(state.getVelocities())
    return ctx


def ef(ctx):
    s = ctx.getState(getEnergy=True, getForces=True)
    return (s.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
            s.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer))


def main():
    p = argparse.ArgumentParser(); p.add_argument("system_dir"); p.add_argument("--out")
    p.add_argument("--prolate", action="store_true"); a = p.parse_args()
    stock, state = load(a.system_dir)
    conv, _ = load(a.system_dir)
    alpha = ewald_alpha(stock)
    if a.prolate:
        _, info = vroommnb.convert_charmm_prolate(conv, box=_box(state))
    else:
        vroommnb.convert_charmm(conv, alpha); info = {}
    res = {"system": os.path.basename(os.path.normpath(a.system_dir)), "alpha": alpha, "prolate": info,
           "forces_converted": [type(f).__name__ for f in conv.getForces()]}

    cs = context(stock, state, mm.VerletIntegrator(0.001))
    cc = context(conv, state, mm.VerletIntegrator(0.001))
    e0, f0 = ef(cs); e1, f1 = ef(cc)
    df = np.linalg.norm(f1 - f0, axis=1)
    res["t0"] = {"E_stock": e0, "E_vroommnb": e1, "dE": e1 - e0, "relE": (e1 - e0) / abs(e0),
                 "force_rel_rms": float(np.sqrt((df**2).mean() / (np.linalg.norm(f0, axis=1)**2).mean())),
                 "force_max_abs": float(df.max())}
    print("t0", json.dumps(res["t0"]), flush=True)

    # energies along a stock trajectory
    integ = mm.LangevinMiddleIntegrator(310, 1, 0.0035); integ.setConstraintTolerance(1e-6)
    traj = context(stock, state, integ)
    des = []
    for k in range(20):
        integ.step(10)
        pos = traj.getState(getPositions=True).getPositions()
        cs.setPositions(pos); cc.setPositions(pos)
        des.append(cc.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
                   - cs.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
    res["trajectory_dE"] = {"mean": float(np.mean(des)), "std": float(np.std(des)), "max_abs": float(np.max(np.abs(des)))}
    print("trajectory", json.dumps(res["trajectory_dE"]), flush=True)
    del traj, cs, cc

    # NVE drift (friction 0, FastLMI; CMMotionRemover dropped as FastLMI requires)
    drift = {}
    for label, system in (("stock", stock), ("vroommnb", conv)):
        for i in reversed(range(system.getNumForces())):
            if isinstance(system.getForce(i), mm.CMMotionRemover):
                system.removeForce(i)
        integ = fastlmi.LangevinMiddleIntegrator(310, 0, 0.0035, comFrequency=0); integ.setConstraintTolerance(1e-6)
        ctx = context(system, state, integ)
        ts, es = [], []
        t = time.time()
        for k in range(11):
            if k: integ.step(500)
            s = ctx.getState(getEnergy=True)
            ts.append(k * 500 * 0.0035e-3); es.append((s.getPotentialEnergy() + s.getKineticEnergy()).value_in_unit(unit.kilojoule_per_mole))
        slope = float(np.polyfit(ts, es, 1)[0])
        drift[label] = {"drift_kj_mol_ns": slope, "E_std": float(np.std(es)), "seconds": round(time.time() - t, 1)}
        del ctx, integ
    res["nve"] = drift
    print("nve", json.dumps(drift), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
