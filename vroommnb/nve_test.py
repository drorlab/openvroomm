"""Energy conservation: velocity Verlet NVE, stock vs VroommNB (erfc) vs VroommNB prolate.

usage: nve_test.py SYSTEM_DIR [--dt-fs 2] [--ps 100] [--out FILE]
Same starting state for all; total energy sampled every 250 steps. Reports the linear drift
(kJ/mol/ns, and per degree of freedom in kT/ns) and the RMS fluctuation about the fit.
The constraint tolerance is tight (1e-8) so constraints do not dominate the drift.
"""
import argparse, json, math, os, time

import numpy as np
import openmm as mm
from openmm import unit

import vroommnb

KT = 0.0083144626 * 310


def load(sysdir):
    system = mm.XmlSerializer.deserialize(open(os.path.join(sysdir, "system_hmr.xml")).read())
    state = mm.XmlSerializer.deserialize(open(os.path.join(sysdir, "equilibrated_state.xml")).read())
    for i in reversed(range(system.getNumForces())):
        if isinstance(system.getForce(i), (mm.MonteCarloMembraneBarostat, mm.MonteCarloBarostat, mm.CMMotionRemover)):
            system.removeForce(i)
    return system, state


def run(system, state, dt_fs, ps):
    integ = mm.VerletIntegrator(dt_fs * 1e-3)
    integ.setConstraintTolerance(1e-8)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    ctx.setPeriodicBoxVectors(*state.getPeriodicBoxVectors())
    ctx.setPositions(state.getPositions()); ctx.setVelocities(state.getVelocities())
    ctx.applyConstraints(1e-8); ctx.applyVelocityConstraints(1e-8)
    nsteps = int(round(ps * 1000 / dt_fs)); every = 250
    ts, es = [], []
    t0 = time.time()
    for k in range(nsteps // every + 1):
        if k: integ.step(every)
        s = ctx.getState(getEnergy=True)
        ts.append(k * every * dt_fs * 1e-6)
        es.append((s.getPotentialEnergy() + s.getKineticEnergy()).value_in_unit(unit.kilojoule_per_mole))
    ts, es = np.array(ts), np.array(es)
    p = np.polyfit(ts, es, 1)
    ndof = 3 * system.getNumParticles() - system.getNumConstraints()
    del ctx, integ
    return {"drift_kj_mol_ns": float(p[0]), "drift_kT_per_dof_ns": float(p[0] / KT / ndof),
            "rms_about_fit": float(np.std(es - np.polyval(p, ts))), "E0": float(es[0]),
            "seconds": round(time.time() - t0, 1), "energies": es.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("system_dir"); ap.add_argument("--dt-fs", type=float, default=2.0)
    ap.add_argument("--ps", type=float, default=100.0); ap.add_argument("--out")
    a = ap.parse_args()
    res = {"system": os.path.basename(os.path.normpath(a.system_dir)), "dt_fs": a.dt_fs, "ps": a.ps}
    for label in ("stock", "vroommnb", "prolate"):
        system, state = load(a.system_dir)
        box = [list(v) for v in state.getPeriodicBoxVectors().value_in_unit(unit.nanometer)]
        if label == "vroommnb":
            nb = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)][0]
            rc = nb.getCutoffDistance().value_in_unit(unit.nanometer)
            vroommnb.convert_charmm(system, math.sqrt(-math.log(2 * nb.getEwaldErrorTolerance())) / rc)
        elif label == "prolate":
            vroommnb.convert_charmm_prolate(system, box=box)
        res[label] = run(system, state, a.dt_fs, a.ps)
        r = res[label]
        print(f"{label:9s} drift {r['drift_kj_mol_ns']:10.1f} kJ/mol/ns ({r['drift_kT_per_dof_ns']:.2e} kT/dof/ns)  "
              f"rms {r['rms_about_fit']:.2f}  ({r['seconds']} s)", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
