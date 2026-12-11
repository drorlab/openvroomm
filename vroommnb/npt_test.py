"""NPT checks for the prolate VroommNonbondedForce path (box changes during a run).

usage: npt_test.py SYSTEM_DIR [--ps 200] [--out FILE]
  1. box changes in a live context: energies/forces after scaling the box (and positions) by
     (1.01, 1.01, 0.98) and back, vs stock PME at tolerance 1e-6 in its own context -- this
     exercises the column-grid, PME and CUDA-graph rebuilds that a barostat triggers
  2. NPT with the system's barostat (MonteCarloMembraneBarostat or MonteCarloBarostat) (3.5 fs, LangevinMiddle / FastLMI): stock vs
     prolate -- box statistics, acceptance, throughput
"""
import argparse, json, os, time

import numpy as np
import openmm as mm
from openmm import unit

import vroommnb
import fastlmi


def load(sysdir, keep_barostat):
    system = mm.XmlSerializer.deserialize(open(os.path.join(sysdir, "system_hmr.xml")).read())
    state = mm.XmlSerializer.deserialize(open(os.path.join(sysdir, "equilibrated_state.xml")).read())
    for i in reversed(range(system.getNumForces())):
        f = system.getForce(i)
        if isinstance(f, (mm.MonteCarloMembraneBarostat, mm.MonteCarloBarostat)) and not keep_barostat:
            system.removeForce(i)
    return system, state


def box_of(state):
    return [list(v) for v in state.getPeriodicBoxVectors().value_in_unit(unit.nanometer)]


def ef(ctx):
    s = ctx.getState(getEnergy=True, getForces=True)
    return (s.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
            s.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer))


def errors(E, F, Et, Ft):
    d = np.linalg.norm(F - Ft, axis=1)
    return {"relE": float((E - Et) / abs(Et)),
            "force_rel_rms": float(np.sqrt((d ** 2).mean() / (np.linalg.norm(Ft, axis=1) ** 2).mean())),
            "force_max_abs": float(d.max())}


def make_ctx(system, state, integ=None):
    ctx = mm.Context(system, integ or mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    ctx.setPeriodicBoxVectors(*state.getPeriodicBoxVectors())
    ctx.setPositions(state.getPositions()); ctx.setVelocities(state.getVelocities())
    return ctx


def box_changes(sysdir):
    ref, state = load(sysdir, False)
    [f for f in ref.getForces() if isinstance(f, mm.NonbondedForce)][0].setEwaldErrorTolerance(1e-6)
    conv, _ = load(sysdir, False)
    vroommnb.convert_charmm_prolate(conv, box=box_of(state), **PROLATE_OPTS)
    cr, cc = make_ctx(ref, state), make_ctx(conv, state)
    pos0 = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    V0 = np.array(box_of(state))   # rows a, b, c; componentwise scaling keeps the reduced form
    out = []
    for scale in ((1, 1, 1), (1.01, 1.01, 0.98), (0.995, 0.995, 1.012), (1, 1, 1)):
        s = np.array(scale)
        V = V0 * s[None, :]
        for c in (cr, cc):
            c.setPeriodicBoxVectors(*[mm.Vec3(*v) for v in V])
            c.setPositions(pos0 * s)
        (Er, Fr), (Ec, Fc) = ef(cr), ef(cc)
        out.append({"scale": scale, **errors(Ec, Fc, Er, Fr)})
        print("box", json.dumps(out[-1]), flush=True)
    return out


def npt_run(sysdir, label, ps):
    system, state = load(sysdir, True)
    if label == "prolate":
        vroommnb.convert_charmm_prolate(system, box=box_of(state), **PROLATE_OPTS)
        for i in reversed(range(system.getNumForces())):
            if isinstance(system.getForce(i), mm.CMMotionRemover):
                system.removeForce(i)
        integ = fastlmi.LangevinMiddleIntegrator(310, 1, 0.0035)
    else:
        integ = mm.LangevinMiddleIntegrator(310, 1, 0.0035)
    integ.setConstraintTolerance(1e-6)
    baro = [f for f in system.getForces() if isinstance(f, (mm.MonteCarloMembraneBarostat, mm.MonteCarloBarostat))][0]
    baro.setRandomNumberSeed(7)
    ctx = make_ctx(system, state, integ)
    nsteps = int(ps * 1000 / 3.5); every = 1000
    boxes, pe = [], []
    integ.step(1000)
    t = time.time()
    for k in range(nsteps // every):
        integ.step(every)
        s = ctx.getState(getEnergy=True)
        boxes.append(box_of(s)); pe.append(s.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
    dt = time.time() - t
    b = np.array(boxes)                         # (samples, 3 vectors, 3), reduced form
    area, lz = b[:, 0, 0] * b[:, 1, 1], b[:, 2, 2]  # xy area |a x b| and height c_z
    res = {"ns_day": nsteps // every * every * 3.5e-6 / (dt / 86400),
           "area_mean": float(area.mean()), "area_std": float(area.std()),
           "lz_mean": float(lz.mean()), "lz_std": float(lz.std()),
           "area_first_last": [float(area[0]), float(area[-1])],
           "pe_mean": float(np.mean(pe)), "n_samples": len(b)}
    print("npt", label, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}), flush=True)
    del ctx, integ
    return res


PROLATE_OPTS = {}   # --order / --spacing / --influence for convert_charmm_prolate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("system_dir"); ap.add_argument("--ps", type=float, default=200.0); ap.add_argument("--out")
    ap.add_argument("--order", type=int); ap.add_argument("--spacing", type=float); ap.add_argument("--influence")
    a = ap.parse_args()
    PROLATE_OPTS.update({k: v for k, v in (("order", a.order), ("spacing", a.spacing), ("influence", a.influence)) if v is not None})
    res = {"system": os.path.basename(os.path.normpath(a.system_dir)), "box_changes": box_changes(a.system_dir)}
    for label in ("stock", "prolate"):
        res["npt_" + label] = npt_run(a.system_dir, label, a.ps)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
