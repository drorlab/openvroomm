"""Validate the CUDA prolate path (convert_charmm_prolate) on a CHARMM system.

usage: validate_prolate_gpu.py SYSTEM_DIR [--c 10] [--spacing 0.3] [--order 6] [--influence averaged|spme] [--out FILE] [--skip-ref]
  1. implementation: electrostatics only (LJ zeroed, other forces removed), GPU vs the fp64
     reference (prolate.total) with the same splitting, grid and order
  2. accuracy: full-system energy and forces vs stock OpenMM with PME tolerance 1e-6, next to
     the error of stock OpenMM at its default tolerance (the bar)
"""
import argparse, json, os, time

import numpy as np
import openmm as mm
from openmm import unit

import vroommnb


def _box(state):
    return [list(v) for v in state.getPeriodicBoxVectors().value_in_unit(mm.unit.nanometer)]
from vroommnb import prolate as P


def load(sysdir):
    system = mm.XmlSerializer.deserialize(open(os.path.join(sysdir, "system_hmr.xml")).read())
    state = mm.XmlSerializer.deserialize(open(os.path.join(sysdir, "equilibrated_state.xml")).read())
    for i in reversed(range(system.getNumForces())):
        if isinstance(system.getForce(i), (mm.MonteCarloMembraneBarostat, mm.MonteCarloBarostat)):
            system.removeForce(i)
    return system, state


def ef(system, state, precision="mixed"):
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), {"Precision": precision})
    ctx.setPeriodicBoxVectors(*state.getPeriodicBoxVectors())
    ctx.setPositions(state.getPositions())
    s = ctx.getState(getEnergy=True, getForces=True)
    out = (s.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
           s.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer))
    del ctx
    return out


def errors(E, F, Et, Ft):
    d = np.linalg.norm(F - Ft, axis=1)
    return {"dE": float(E - Et), "relE": float((E - Et) / abs(Et)),
            "force_rel_rms": float(np.sqrt((d ** 2).mean() / (np.linalg.norm(Ft, axis=1) ** 2).mean())),
            "force_max_abs": float(d.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("system_dir"); ap.add_argument("--out")
    ap.add_argument("--c", type=float, default=10.0); ap.add_argument("--spacing", type=float, default=None)
    ap.add_argument("--order", type=int, default=5); ap.add_argument("--skip-ref", action="store_true")
    ap.add_argument("--skip-impl", action="store_true"); ap.add_argument("--influence", default=None)
    a = ap.parse_args()
    res = {"system": os.path.basename(os.path.normpath(a.system_dir)), "c": a.c, "spacing": a.spacing, "order": a.order, "influence": a.influence}

    # 1. implementation check, electrostatics only (the fp64 reference handles rectangular boxes only)
    _, state0 = load(a.system_dir)
    bv = state0.getPeriodicBoxVectors().value_in_unit(unit.nanometer)
    if bv[1][0] != 0 or bv[2][0] != 0 or bv[2][1] != 0:
        print("triclinic box: skipping the fp64 implementation check", flush=True)
        a.skip_impl = True
    if not a.skip_impl:
        system, state = load(a.system_dir)
        nb = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)][0]
        for cn in [f for f in system.getForces() if isinstance(f, mm.CustomNonbondedForce)]:   # CHARMM: LJ table
            for t in range(cn.getNumTabulatedFunctions()):
                nx, ny, vals = cn.getTabulatedFunction(t).getFunctionParameters()
                cn.getTabulatedFunction(t).setFunctionParameters(nx, ny, [0.0] * len(vals))
        for i in range(nb.getNumParticles()):   # AMBER: LJ in the NonbondedForce
            q, sg, _ = nb.getParticleParameters(i); nb.setParticleParameters(i, q, sg, 0.0)
        for k in range(nb.getNumExceptions()):
            a1, a2, cp, sg, _ = nb.getExceptionParameters(k); nb.setExceptionParameters(k, a1, a2, cp, sg, 0.0)
        nb.setUseDispersionCorrection(False)
        rc = nb.getCutoffDistance().value_in_unit(unit.nanometer)
        n = system.getNumParticles()
        q = np.array([nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge) for i in range(n)])
        ex = [nb.getExceptionParameters(k) for k in range(nb.getNumExceptions())]
        excl = np.array([[e[0], e[1]] for e in ex], np.int64)
        cp = np.array([e[2].value_in_unit(unit.elementary_charge ** 2) for e in ex])
        # fold_14=False: a folded 1-4 LJ bond force would bring its LJ into VroommNonbondedForce
        _, info = vroommnb.convert_charmm_prolate(system, box=_box(state), c=a.c, spacing=a.spacing, order=a.order,
                                                        influence=a.influence, fold_14=False)
        res["grid"] = info["grid"]
        print("grid", info, flush=True)
        for i in reversed(range(system.getNumForces() - 1)):   # the converter appends VroommNonbondedForce last
            system.removeForce(i)
        res["elec_forces"] = [system.getForce(i).getName() for i in range(system.getNumForces())]
        Eg, Fg = ef(system, state)
        pos = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer).astype(np.float64)
        box = np.array([v[i] for i, v in enumerate(state.getPeriodicBoxVectors().value_in_unit(unit.nanometer))])
        sp = P.Splitting(rc, kind="prolate", c=a.c, c2=True)
        t = time.time()
        Er, Fr, parts = P.total(pos, q, box, sp, excl, cp, recip="spme", n=tuple(info["grid"]), p=a.order,
                                influence_kind=info["influence"])
        res["implementation_gpu_vs_fp64"] = {**errors(Eg, Fg, Er, Fr), "E_gpu": Eg, "E_fp64": Er, "parts": parts,
                                             "ref_seconds": round(time.time() - t, 1)}
        print("implementation", json.dumps(res["implementation_gpu_vs_fp64"]), flush=True)

    # 2. full system vs converged PME
    if not a.skip_ref:
        stock, state = load(a.system_dir)
        nbs = [f for f in stock.getForces() if isinstance(f, mm.NonbondedForce)][0]
        tol0 = nbs.getEwaldErrorTolerance()
        E0, F0 = ef(stock, state)
        nbs.setEwaldErrorTolerance(1e-6)
        Et, Ft = ef(stock, state)
        conv, _ = load(a.system_dir)
        _, info = vroommnb.convert_charmm_prolate(conv, box=_box(state), c=a.c, spacing=a.spacing, order=a.order,
                                                        influence=a.influence)
        res["grid"] = info["grid"]
        Ep, Fp = ef(conv, state)
        res["accuracy_vs_pme_tol1e-6"] = {"stock_default_tol": tol0, "stock": errors(E0, F0, Et, Ft),
                                         "prolate_gpu": errors(Ep, Fp, Et, Ft), "E_ref": Et}
        print("accuracy", json.dumps(res["accuracy_vs_pme_tol1e-6"]), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
