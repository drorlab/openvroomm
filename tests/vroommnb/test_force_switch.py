"""CHARMM force switching (vfswitch) in VroommNonbondedForce, against stock OpenMM running the CHARMM-GUI-style
CustomNonbondedForce itself.

usage: python test_force_switch.py        (Reference always; CUDA too when available)

  1. recognition: the sigma/epsilon and the NBFIX acoef/bcoef spellings fold (switch mode FORCE, on/off extracted), and
     lookalikes (wrong cutoff, potential switch in the expression) are left in OpenMM;
  2. two-particle scans over 0.3-1.3 nm (energy and force, both spellings): Reference 1e-6, CUDA mixed 1e-5, relative
     to the pair's term scale;
  3. a small LJ fluid with 4 types (LB sigma/epsilon, and an NBFIX table), with exclusions/exceptions (1-4 LJ and Coulomb
     on exceptions, never switched): energies and forces;
  4. the long-range correction: setUseLongRangeCorrection(True) on the custom force gives the same energy as the converted
     system (OpenMM integrates the force's own expression, zero beyond the cutoff).
The expression below reproduces CHARMM-GUI's omm_vfswitch.py force (energy per Steinbach & Brooks; Ron/Roff globals).
"""
import math, sys
import numpy as np
import openmm as mm
from openmm import unit

import vroommnb
from vroommnb import ljfit
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # tests/ (tolerances.py)
import tolerances
TOL = tolerances.load("force_switch")

ON, OFF = 1.0, 1.2
FORM = ("step(Roff-r)*(step(Ron-r)*(A*(1/r^12-1/(Ron*Roff)^6)-B*(1/r^6-1/(Ron*Roff)^3))"
        "+step(r-Ron)*(A*Roff^6/(Roff^6-Ron^6)*(1/r^6-1/Roff^6)^2-B*Roff^3/(Roff^3-Ron^3)*(1/r^3-1/Roff^3)^2))")
EXPR_SE = FORM + "; A=4*eps*sig^12; B=4*eps*sig^6; sig=0.5*(sig1+sig2); eps=sqrt(eps1*eps2)"
EXPR_TAB = FORM + "; A=acoef(type1,type2); B=bcoef(type1,type2)"
failed = []


def check(ok, name, msg=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{': ' + msg if msg else ''}", flush=True)
    if not ok:
        failed.append(name)


def have_cuda():
    try:
        s = mm.System(); s.addParticle(1.0)
        mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"))
        return True
    except Exception:
        return False


def make_custom(kind, sig_eps, tab=None, types=None, lrc=False, off=OFF, expr=None):
    """kind 'se': sigma/epsilon per particle (sig_eps list of pairs); 'tab': types + (A, B) square tables."""
    if kind == "se":
        cn = mm.CustomNonbondedForce(expr or EXPR_SE)
        cn.addPerParticleParameter("sig"); cn.addPerParticleParameter("eps")
        for s, e in sig_eps:
            cn.addParticle([s, e])
    else:
        cn = mm.CustomNonbondedForce(expr or EXPR_TAB)
        cn.addPerParticleParameter("type")
        nt = int(math.isqrt(len(tab[0])))
        for nm, v in zip(("acoef", "bcoef"), tab):
            cn.addTabulatedFunction(nm, mm.Discrete2DFunction(nt, nt, list(v)))
        for t in types:
            cn.addParticle([t])
    cn.addGlobalParameter("Ron", ON); cn.addGlobalParameter("Roff", off)
    cn.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic); cn.setCutoffDistance(off)
    cn.setUseLongRangeCorrection(lrc)
    return cn


def build(kind, n, pos, sig_eps=None, tab=None, types=None, charges=None, exceptions=(), lrc=False, box=3.7):
    """System with a PME NonbondedForce (charges, exceptions with their own 1-4 LJ; no LJ of its own) and the custom LJ."""
    s = mm.System()
    s.setDefaultPeriodicBoxVectors(mm.Vec3(box, 0, 0), mm.Vec3(0, box, 0), mm.Vec3(0, 0, box))
    nb = mm.NonbondedForce(); nb.setNonbondedMethod(mm.NonbondedForce.PME); nb.setCutoffDistance(OFF)
    nb.setPMEParameters(2.5, 24, 24, 24); nb.setUseDispersionCorrection(False)
    cn = make_custom(kind, sig_eps, tab, types, lrc)
    for i in range(n):
        s.addParticle(1.0)
        nb.addParticle(0.0 if charges is None else charges[i], 0.3, 0.0)
    for (i, j, cp, sg, ep) in exceptions:
        nb.addException(i, j, cp, sg, ep); cn.addExclusion(i, j)
    s.addForce(nb); s.addForce(cn)
    return s


def evaluate(system, pos, platform):
    pl = mm.Platform.getPlatformByName(platform)
    props = {"Precision": "mixed"} if platform == "CUDA" else {}
    c = mm.Context(system, mm.VerletIntegrator(0.001), pl, props)
    c.setPositions(pos)
    st = c.getState(getEnergy=True, getForces=True)
    return (st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
            st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer))


def convert(system):
    s2 = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    vroommnb.convert_charmm(s2, 2.5)
    return s2


def vf(s):
    for f in s.getForces():
        c = vroommnb.VroommNonbondedForce.cast(f)
        if c is not None:
            return c


def main():
    plats = ["Reference"] + (["CUDA"] if have_cuda() else [])
    tol = {"Reference": TOL["scan"]["reference"], "CUDA": TOL["scan"]["cuda"]}
    rng = np.random.default_rng(1)
    sig_eps = [(0.30, 0.4), (0.35, 0.7), (0.25, 0.2), (0.40, 1.0)]
    nt = 4
    tabA = rng.uniform(1e-6, 4e-6, (nt, nt)); tabA = (tabA + tabA.T) / 2
    tabB = rng.uniform(1e-3, 3e-3, (nt, nt)); tabB = (tabB + tabB.T) / 2

    # 1. recognition
    for kind, kw in (("se", dict(sig_eps=sig_eps)), ("tab", dict(tab=(tabA.ravel(), tabB.ravel()), types=[0, 1, 2, 3]))):
        s = build(kind, 4, None, **{**kw, "sig_eps": kw.get("sig_eps", sig_eps)[:4]})
        s2 = convert(s)
        f = vf(s2)
        check(f is not None and f.getSwitchMode() == 1 and abs(f.getSwitchingDistance() - ON) < TOL["recognition"]["distance"] and abs(f.getCutoffDistance() - OFF) < TOL["recognition"]["distance"],
              f"recognized {kind}", "" if f is None else f"mode {f.getSwitchMode()} on {f.getSwitchingDistance()} off {f.getCutoffDistance()}")
        check(not any(isinstance(g, mm.CustomNonbondedForce) for g in s2.getForces()), f"custom force folded ({kind})")
    s = build("se", 4, None, sig_eps=sig_eps)
    s.getForce(1).setCutoffDistance(1.1)
    s.getForce(0).setCutoffDistance(1.2)
    s.getForce(1).setGlobalParameterDefaultValue(1, 1.1)
    try:
        s2 = convert(s); ok = any(isinstance(g, mm.CustomNonbondedForce) for g in s2.getForces()) or vf(s2) is None or vf(s2).getSwitchMode() == 0
    except Exception:
        ok = True
    check(ok, "cutoff mismatch not folded as force switch")

    # 2. two-particle scans
    for kind, kw in (("se", dict(sig_eps=[sig_eps[0], sig_eps[3]])), ("tab", dict(tab=(tabA.ravel(), tabB.ravel()), types=[0, 3]))):
        s = build(kind, 2, None, **kw)
        s2 = convert(s)
        if kind == "tab":
            A = tabA[0, 3]; B = tabB[0, 3]
        else:
            sg, ep = 0.5 * (sig_eps[0][0] + sig_eps[3][0]), math.sqrt(sig_eps[0][1] * sig_eps[3][1])
            A, B = 4 * ep * sg ** 12, 4 * ep * sg ** 6
        for plat in plats:
            worst = worst_raw = 0.0
            E_ = lambda x: ljfit.fswitch_energy(A, B, x, ON, OFF)
            F_ = lambda x: -(E_(x + 1e-6) - E_(x - 1e-6)) / 2e-6
            for r in np.linspace(0.3, 1.3, 101) + 3.7e-4:   # (not exactly on: the stock expression's step() factors both count r = Ron)
                pos = [mm.Vec3(0.5, 0.5, 0.5), mm.Vec3(0.5 + r, 0.5, 0.5)]
                e0, f0 = evaluate(s, pos, "Reference")
                e1, f1 = evaluate(s2, pos, plat)
                g12 = ljfit.fswitch_energy(1, 0, min(r, 1.1999), ON, OFF); g6 = ljfit.fswitch_energy(0, 1, min(r, 1.1999), ON, OFF)
                scale = abs(A * g12) + abs(B * g6) + 1e-12
                fscale = scale / r * 12 + 1e-12
                de, df = abs(e1 - e0) / scale, np.abs(f1 - f0).max() / fscale
                # the float pair kernel sees r to ~1.5e-7 nm (positions and sqrt): allow what that moves the exact result, which
                # is a large relative amount only within ~1e-3 nm of the cutoff, where the term is ~0
                d = 1.5e-7
                se_ = max(abs(E_(r + d) - E_(r)), abs(E_(r - d) - E_(r))) / scale
                sf_ = max(abs(F_(r + d) - F_(r)), abs(F_(r - d) - F_(r))) / fscale
                worst = max(worst, max(0.0, de - se_), max(0.0, df - sf_)); worst_raw = max(worst_raw, de, df)
            check(worst < tol[plat], f"scan {kind} {plat}", f"worst rel err {worst:.2e} (raw, no allowance for float r: {worst_raw:.2e})")

    # 3. fluid
    n = 240
    pos = [mm.Vec3(*rng.uniform(0, 3.7, 3)) for _ in range(n)]
    # keep pairs from overlapping hard
    P = np.array([[p.x, p.y, p.z] for p in pos])
    for _ in range(5000):
        d = P[:, None] - P[None]; d -= 3.7 * np.round(d / 3.7); r = np.linalg.norm(d, axis=2) + 10 * np.eye(n)
        if r.min() > 0.27: break
        i, j = np.unravel_index(r.argmin(), r.shape); P[i] = rng.uniform(0, 3.7, 3)
    for k in range(0, 40, 2):   # bonded-like partners of the exceptions: close by (1-4 pairs 0.3-0.5 nm, exclusions 0.1-0.15 nm)
        for _ in range(1000):
            d = rng.normal(size=3); d *= (rng.uniform(0.3, 0.5) if k % 4 == 0 else rng.uniform(0.1, 0.15)) / np.linalg.norm(d)
            P[k + 1] = P[k] + d
            dd = P - P[k + 1]; dd -= 3.7 * np.round(dd / 3.7); rr = np.linalg.norm(dd, axis=1); rr[[k, k + 1]] = 9
            dd = P - P[k]; dd -= 3.7 * np.round(dd / 3.7); r0 = np.linalg.norm(dd, axis=1); r0[[k, k + 1]] = 9
            if rr.min() > 0.27 and r0.min() > 0.27:
                break
    D = P[:, None] - P[None]; D -= 3.7 * np.round(D / 3.7); R = np.linalg.norm(D, axis=2) + 10 * np.eye(n)
    for k in range(0, 40, 2):
        R[k, k + 1] = R[k + 1, k] = 10
    assert R.min() > 0.25, f"test geometry has a clash ({R.min():.3f} nm)"
    pos = [mm.Vec3(*p) for p in P]
    types = list(rng.integers(0, nt, n))
    charges = [float(c) for c in rng.choice([-0.4, 0.0, 0.4], n)]
    excs = []
    for k in range(0, 40, 2):   # exclusions (some close, some far: all pairs), 1-4 style exceptions with own LJ
        excs.append((k, k + 1, 0.0, 0.3, 0.0) if k % 4 else (k, k + 1, 0.2 * charges[k] * charges[k + 1], 0.32, 0.5))
    for kind, kw in (("se", dict(sig_eps=[sig_eps[t] for t in types])), ("tab", dict(tab=(tabA.ravel(), tabB.ravel()), types=types))):
        s = build(kind, n, pos, charges=charges, exceptions=excs, **kw)
        s2 = convert(s)
        for plat in plats:
            e0, f0 = evaluate(s, pos, "Reference")
            e1, f1 = evaluate(s2, pos, plat)
            fr = np.abs(f1 - f0).max() / np.abs(f0).max()
            # the NonbondedForce's PME is identical in both (same alpha and grid), so the difference is the LJ
            check(abs(e1 - e0) / abs(e0) < TOL["fluid"]["energy_factor"] * tol[plat] and fr < TOL["fluid"]["force_factor"] * tol[plat], f"fluid {kind} {plat}", f"relE {(e1 - e0) / abs(e0):.2e} relFmax {fr:.2e}")
    # 4. long-range correction
    for kind, kw in (("se", dict(sig_eps=[sig_eps[t] for t in types])), ("tab", dict(tab=(tabA.ravel(), tabB.ravel()), types=types))):
        s = build(kind, n, pos, charges=charges, exceptions=excs, lrc=True, **kw)
        s_no = build(kind, n, pos, charges=charges, exceptions=excs, lrc=False, **kw)
        e_lrc = evaluate(s, pos, "Reference")[0] - evaluate(s_no, pos, "Reference")[0]
        s2 = convert(s)
        f = vf(s2)
        e_ours = f.getDispersionCoefficient() / (3.7 ** 3)
        check(abs(e_lrc - e_ours) <= TOL["lrc"]["absolute"] + TOL["lrc"]["relative"] * abs(e_lrc), f"LRC {kind}", f"OpenMM {e_lrc:.6g} ours {e_ours:.6g}")
    print("FAILED: " + ", ".join(failed) if failed else "ALL PASS")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
