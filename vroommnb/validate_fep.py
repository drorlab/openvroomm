"""Alchemical (FEP-style) check: decouple one molecule and compare converted vs stock OpenMM.

usage: validate_fep.py SYSTEM_DIR [--resname POPC] [--out FILE] [--steps 3000]

Alchemical setup, done the usual OpenMM way on the stock System:
  - NonbondedForce: the molecule's charges -> 0 plus particle offsets lambda_electrostatics * q
  - LJ-table CustomNonbondedForce: the molecule's atoms get an extra all-zero LJ type
  - a copy of it for (mol, mol) at full strength (intramolecular LJ kept)
  - softcore LJ (Beutler, alpha 0.5) for (mol, env), scaled by lambda_sterics
Then for several (lambda_electrostatics, lambda_sterics) states, energies and forces of
  stock (default PME), VroommNB (erfc + OpenMM PME) and VroommNB prolate
are compared with stock at PME tolerance 1e-6, in particular the FEP-relevant differences
U(lambda) - U(1, 1). Finally a short throughput comparison with the alchemical forces present.
"""
import argparse, json, os, time

import numpy as np
import openmm as mm
from openmm import app, unit

import vroommnb


def _box(state):
    return [list(v) for v in state.getPeriodicBoxVectors().value_in_unit(mm.unit.nanometer)]
import fastlmi

STATES = [(1.0, 1.0), (0.5, 1.0), (0.0, 1.0), (0.0, 0.5), (0.0, 0.2), (0.0, 0.0)]


def load(sysdir):
    system = mm.XmlSerializer.deserialize(open(os.path.join(sysdir, "system_hmr.xml")).read())
    state = mm.XmlSerializer.deserialize(open(os.path.join(sysdir, "equilibrated_state.xml")).read())
    for i in reversed(range(system.getNumForces())):
        if isinstance(system.getForce(i), (mm.MonteCarloMembraneBarostat, mm.MonteCarloBarostat)):
            system.removeForce(i)
    return system, state


def alchemify(system, mol):
    mol = sorted(mol)
    molset = set(mol)
    env = [i for i in range(system.getNumParticles()) if i not in molset]
    nb = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)][0]
    cn = [f for f in system.getForces() if isinstance(f, mm.CustomNonbondedForce)][0]
    nb.addGlobalParameter("lambda_electrostatics", 1.0)
    for i in mol:
        q, sig, eps = nb.getParticleParameters(i)
        nb.setParticleParameters(i, 0.0, sig, eps)
        nb.addParticleParameterOffset("lambda_electrostatics", i, q, 0.0, 0.0)

    def copy_cn(expr):
        f = mm.CustomNonbondedForce(expr)
        f.addPerParticleParameter("type")
        for t in range(cn.getNumTabulatedFunctions()):
            f.addTabulatedFunction(cn.getTabulatedFunctionName(t),
                                   mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(cn.getTabulatedFunction(t))))
        for i in range(cn.getNumParticles()):
            f.addParticle(cn.getParticleParameters(i))
        for k in range(cn.getNumExclusions()):
            f.addExclusion(*cn.getExclusionParticles(k))
        f.setNonbondedMethod(cn.getNonbondedMethod()); f.setCutoffDistance(cn.getCutoffDistance())
        f.setUseSwitchingFunction(cn.getUseSwitchingFunction()); f.setSwitchingDistance(cn.getSwitchingDistance())
        f.setUseLongRangeCorrection(False)
        return f

    intra = copy_cn(cn.getEnergyFunction())
    intra.addInteractionGroup(mol, mol)
    soft = copy_cn("lambda_sterics*4*eps*(1/x^2 - 1/x); x = r^6/sig6 + 0.5*(1 - lambda_sterics); "
                   "sig6 = select(step(bb - 1e-30), aa/bb, 1); eps = select(step(bb - 1e-30), bb*bb/(4*aa), 0); "
                   "aa = acoef(type1, type2); bb = bcoef(type1, type2)")
    soft.addGlobalParameter("lambda_sterics", 1.0)
    soft.addInteractionGroup(mol, env)
    # main LJ table: the molecule gets an extra all-zero type (no interaction group, which stock
    # OpenMM handles badly -- and cannot allocate at all for ~200k atoms)
    nt = cn.getTabulatedFunction(0).getFunctionParameters()[0]
    for t in range(cn.getNumTabulatedFunctions()):
        f = cn.getTabulatedFunction(t)
        _, _, vals = f.getFunctionParameters()
        new = [0.0] * (nt + 1) ** 2
        for a in range(nt):
            for b in range(nt):
                new[a + (nt + 1) * b] = vals[a + nt * b]
        f.setFunctionParameters(nt + 1, nt + 1, new)
    for i in mol:
        cn.setParticleParameters(i, [float(nt)])
    system.addForce(intra)
    system.addForce(soft)
    return system


def context(system, state, integ=None):
    integ = integ or mm.VerletIntegrator(0.001)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    ctx.setPeriodicBoxVectors(*state.getPeriodicBoxVectors())
    ctx.setPositions(state.getPositions()); ctx.setVelocities(state.getVelocities())
    return ctx


def scan(ctx):
    out = []
    for le, ls in STATES:
        ctx.setParameter("lambda_electrostatics", le); ctx.setParameter("lambda_sterics", ls)
        s = ctx.getState(getEnergy=True, getForces=True)
        out.append((s.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
                    s.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)))
    ctx.setParameter("lambda_electrostatics", 1.0); ctx.setParameter("lambda_sterics", 1.0)
    return out


def throughput(system, state, fast, steps):
    if fast:
        for i in reversed(range(system.getNumForces())):
            if isinstance(system.getForce(i), mm.CMMotionRemover):
                system.removeForce(i)
        integ = fastlmi.LangevinMiddleIntegrator(310, 1, 0.0035)
    else:
        integ = mm.LangevinMiddleIntegrator(310, 1, 0.0035)
    integ.setConstraintTolerance(1e-6)
    ctx = context(system, state, integ)
    ctx.setParameter("lambda_electrostatics", 0.5)
    integ.step(1000); ctx.getState(getEnergy=True)
    t = time.time(); integ.step(steps); ctx.getState(getEnergy=True); dt = time.time() - t
    del ctx, integ
    return steps * 0.0035e-3 / (dt / 86400)


PROLATE_OPTS = {}   # --order / --spacing / --influence for convert_charmm_prolate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("system_dir"); ap.add_argument("--resname", default="POPC")
    ap.add_argument("--out"); ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--order", type=int); ap.add_argument("--spacing", type=float); ap.add_argument("--influence")
    a = ap.parse_args()
    PROLATE_OPTS.update({k: v for k, v in (("order", a.order), ("spacing", a.spacing), ("influence", a.influence)) if v is not None})
    top = app.PDBFile(os.path.join(a.system_dir, "solvated.pdb")).topology
    res = next(r for r in top.residues() if r.name == a.resname)
    mol = [at.index for at in res.atoms()]
    out = {"system": os.path.basename(os.path.normpath(a.system_dir)), "molecule": f"{a.resname} {res.id}", "natoms_mol": len(mol),
           "states": STATES}
    print("alchemical", out["molecule"], len(mol), "atoms", flush=True)

    variants = {}
    sysA, state = load(a.system_dir); alchemify(sysA, mol)
    variants["stock"] = sysA
    sysR, _ = load(a.system_dir); alchemify(sysR, mol)
    [f for f in sysR.getForces() if isinstance(f, mm.NonbondedForce)][0].setEwaldErrorTolerance(1e-6)
    variants["ref_tol1e-6"] = sysR
    sysC, _ = load(a.system_dir); alchemify(sysC, mol)
    nbC = [f for f in sysC.getForces() if isinstance(f, mm.NonbondedForce)][0]
    alpha = np.sqrt(-np.log(2 * nbC.getEwaldErrorTolerance())) / nbC.getCutoffDistance().value_in_unit(unit.nanometer)
    vroommnb.convert_charmm(sysC, alpha)
    variants["vroommnb"] = sysC
    sysP, _ = load(a.system_dir); alchemify(sysP, mol)
    vroommnb.convert_charmm_prolate(sysP, box=_box(state), **PROLATE_OPTS)
    variants["prolate"] = sysP
    out["forces"] = {k: [f.getName() for f in v.getForces()] for k, v in variants.items()}

    scans = {}
    for k, v in variants.items():
        ctx = context(v, state)
        scans[k] = scan(ctx)
        del ctx
    ref = scans["ref_tol1e-6"]
    rows = {}
    for k in ("stock", "vroommnb", "prolate"):
        rk = []
        for s, ((E, F), (Er, Fr)) in enumerate(zip(scans[k], ref)):
            d = np.linalg.norm(F - Fr, axis=1)
            dU = (E - scans[k][0][0]) - (Er - ref[0][0])
            rk.append({"state": STATES[s], "E_minus_ref": E - Er, "dU_error": dU,
                       "force_rel_rms": float(np.sqrt((d ** 2).mean() / (np.linalg.norm(Fr, axis=1) ** 2).mean())),
                       "mol_force_rms_err": float(np.sqrt((d[mol] ** 2).mean()))})
        rows[k] = rk
        print(k, json.dumps([{kk: (round(vv, 5) if isinstance(vv, float) else vv) for kk, vv in r.items()} for r in rk]), flush=True)
    out["vs_ref"] = rows
    out["ref_dU"] = [Er - ref[0][0] for Er, _ in ref]
    print("ref dU", out["ref_dU"], flush=True)

    tp = {}
    for k, fast in (("stock", False), ("vroommnb", True), ("prolate", True)):
        sysT, st = load(a.system_dir); alchemify(sysT, mol)
        if k == "vroommnb":
            vroommnb.convert_charmm(sysT, alpha)
        elif k == "prolate":
            vroommnb.convert_charmm_prolate(sysT, box=_box(state), **PROLATE_OPTS)
        tp[k + ("+fastlmi" if fast else "")] = throughput(sysT, st, fast, a.steps)
        print("throughput", k, tp, flush=True)
    out["ns_day"] = tp
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
