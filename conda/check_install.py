"""Check an install of openvroomm (openmm + fastlmi + vroommnb) on this machine's GPU. Needs nothing but the env.

usage: vroomm-check (pip wheel) or python check_install.py [--device N] [--atoms 30000] [--steps 3000]

Builds a TIP3P water box (amber14, PME 0.9 nm, rigid water, 4 fs steps), then
  1. plugins load, the GPU's compute capability, the CUDA platform's precision
  2. at minimized positions, forces of stock OpenMM (default PME) and of accelerate() (VroommNonbondedForce prolate), vs stock at PME
     tolerance 1e-6: relative force RMS and energy difference (pass: accelerated force error <= 2e-3 and no
     worse than 3x stock's)
  3. short dynamics with FastLMI (accelerate()'s integrator): finite energies, temperature near 300 K
  4. ns/day of stock and accelerated (NVT, same step size)
Prints PASS / FAIL per check and exits non-zero on a failure.
"""
import argparse, math, sys, time

import numpy as np
import openmm as mm
from openmm import app, unit

import vroommnb
import fastlmi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="0"); ap.add_argument("--atoms", type=int, default=30000)
    ap.add_argument("--steps", type=int, default=3000)
    a = ap.parse_args()
    failed = []


    def report(name, ok, msg):
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {msg}", flush=True)
        if not ok:
            failed.append(name)


    # 1. plugins and GPU
    fails = mm.Platform.getPluginLoadFailures()
    report("plugins", len(fails) == 0, "all loaded" if not fails else "; ".join(fails))
    plat = mm.Platform.getPlatformByName("CUDA")
    props = {"Precision": "mixed", "DeviceIndex": a.device}

    # water box of about a.atoms atoms (3 atoms per water, ~33.4 waters/nm^3)
    edge = (a.atoms / 3 / 33.4) ** (1 / 3)
    ff = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")
    mod = app.Modeller(app.Topology(), [])
    mod.addSolvent(ff, boxSize=mm.Vec3(edge, edge, edge) * unit.nanometer)


    def make(tol):
        return ff.createSystem(mod.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * unit.nanometer,
                               constraints=app.HBonds, rigidWater=True, ewaldErrorTolerance=tol)


    def forces(system, integ=None):
        ctx = mm.Context(system, integ or mm.VerletIntegrator(0.001), plat, props)
        ctx.setPositions(pos)
        st = ctx.getState(getEnergy=True, getForces=True)
        out = st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole), np.array(st.getForces(asNumpy=True)._value)
        dev = ctx.getPlatform().getPropertyValue(ctx, "DeviceName")
        del ctx
        return out, dev


    # Compare at minimized positions. addSolvent's box has O-O clashes (~0.18 nm) at the tiled-box seams, where
    # VroommNonbondedForce's per-pair LJ cap (|F/r| <= 1e5 kJ/mol/nm^2, never reached in equilibrated systems) differs
    # from stock by ~1e5 kJ/mol/nm on a few atoms.
    _c = mm.Context(make(5e-4), mm.VerletIntegrator(0.001), plat, props); _c.setPositions(mod.positions)
    mm.LocalEnergyMinimizer.minimize(_c, 10.0, 200); pos = _c.getState(getPositions=True).getPositions(); del _c
    (eref, fref), dev = forces(make(1e-6))
    cc = "?"
    try:
        import subprocess
        cc = subprocess.run(["nvidia-smi", "-i", a.device, "--query-gpu=compute_cap", "--format=csv,noheader"],
                            capture_output=True, text=True).stdout.strip()
    except Exception:
        pass
    print(f"GPU {a.device}: {dev}, compute capability {cc}; {mod.topology.getNumAtoms()} atoms, box {edge:.2f} nm; "
          f"openmm {mm.version.full_version}")
    (es, fs), _ = forces(make(5e-4))
    sys_acc = make(5e-4)
    sys_acc, _ = vroommnb.accelerate(sys_acc, None, box=mod.topology.getPeriodicBoxVectors())
    (ea, fa), _ = forces(sys_acc)


    def rel(f):
        return math.sqrt(np.mean(np.sum((f - fref) ** 2, axis=1)) / np.mean(np.sum(fref ** 2, axis=1)))


    rs, ra = rel(fs), rel(fa)
    report("forces", ra <= 2e-3 and ra <= 3 * rs and math.isfinite(ea),
           f"rel RMS vs PME 1e-6: stock {rs:.2e}, accelerated {ra:.2e}; dE/atom stock {(es - eref) / len(fref):+.2e}, "
           f"accelerated {(ea - eref) / len(fref):+.2e} kJ/mol")


    # 2. dynamics and speed: stock LangevinMiddle vs accelerate() (FastLMI), 4 fs (rigid water, no other H)
    def run(accel):
        s = make(5e-4)
        integ = mm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 0.004 * unit.picoseconds)
        if accel:
            s, integ = vroommnb.accelerate(s, integ, box=mod.topology.getPeriodicBoxVectors(), list_tolerance=None)   # strict lists: no 1-3 min estimate in a quick check
        ctx = mm.Context(s, integ, plat, props)
        ctx.setPositions(mod.positions)
        mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 200)
        ctx.setVelocitiesToTemperature(300 * unit.kelvin, 1)
        integ.step(1000)
        ctx.getState(getEnergy=True)
        t = time.time(); integ.step(a.steps); st = ctx.getState(getEnergy=True); dt = time.time() - t
        dof = 3 * s.getNumParticles() - s.getNumConstraints() - (0 if accel else 3)
        T = 2 * st.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole) / (dof * 0.0083144626)
        e = st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        nsday = a.steps * 0.004e-3 / (dt / 86400)
        kind = type(integ).__module__ + "." + type(integ).__name__
        del ctx
        return e, T, nsday, kind


    es_, Ts, ns_s, _ = run(False)
    ea_, Ta, ns_a, kind = run(True)
    report("dynamics", math.isfinite(ea_) and abs(Ta - 300) < 15 and "fastlmi" in kind.lower(),
           f"accelerated ({kind}): Epot {ea_:.0f} kJ/mol (stock {es_:.0f}), T {Ta:.1f} K (stock {Ts:.1f})")
    print(f"INFO  speed: stock {ns_s:.1f} ns/day, accelerated {ns_a:.1f} ns/day ({ns_a / ns_s:.2f}x) on pure water; "
          f"DHFR and a CHARMM membrane receptor gained 1.8-2.1x on P4/L4/A100")
    print("ALL PASS" if not failed else "FAILED: " + ", ".join(failed))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
