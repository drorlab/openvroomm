"""Converter checks: each LJ layout vs stock OpenMM on the same System (CUDA, mixed precision).

usage: test_converters.py CHARMM_DIR AMBER_DIR
Cases (each compared stock vs VroommNonbondedForce erfc and prolate; energies and forces vs stock with
PME tolerance 1e-6, next to stock's own error at its default tolerance):
  charmm_table_fold14   NBFIX acoef/bcoef table + LennardJones14 CustomBondForce folded into exceptions
  charmm_table_lrc      the same with the LJ table's long-range correction switched on
  amber_nb              LJ in the NonbondedForce (Lorentz-Berthelot, dispersion correction)
  amber_cn_lb           AMBER LJ moved to a per-particle sigma/epsilon CustomNonbondedForce (LB, with LRC)
  amber_cn_geometric    the same with geometric (OPLS-style) combining
  not_lj                a CustomNonbondedForce that is not 12-6 must be left alone (or refused)
"""
import json, math, os, sys

import numpy as np
import openmm as mm
from openmm import unit

import vroommnb
from vroommnb.lj import UnsupportedSystem
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # tests/ (tolerances.py)
import tolerances
TOL = tolerances.load("converters")

UNEXPECTED = []   # (case, converter, message) of errors that are not UnsupportedSystem refusals
# cases where a refusal is the intended outcome; elsewhere even UnsupportedSystem is a failure
REFUSAL_OK = {"not_lj"}


def load(d):
    s = mm.XmlSerializer.deserialize(open(os.path.join(d, "system_hmr.xml")).read())
    st = mm.XmlSerializer.deserialize(open(os.path.join(d, "equilibrated_state.xml")).read())
    for i in reversed(range(s.getNumForces())):
        if isinstance(s.getForce(i), (mm.MonteCarloBarostat, mm.MonteCarloMembraneBarostat, mm.CMMotionRemover)):
            s.removeForce(i)
    return s, st


def ef(system, st):
    c = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    c.setPeriodicBoxVectors(*st.getPeriodicBoxVectors()); c.setPositions(st.getPositions())
    s = c.getState(getEnergy=True, getForces=True)
    out = s.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole), s.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
    del c
    return out


def err(E, F, Et, Ft):
    d = np.linalg.norm(F - Ft, axis=1)
    return {"relE": float((E - Et) / abs(Et)), "Frms": float(np.sqrt((d ** 2).mean() / (np.linalg.norm(Ft, axis=1) ** 2).mean())),
            "Fmax": float(d.max())}


def verify(name, label, e):
    """Errors vs the PME-1e-6 reference must be finite and within the thresholds (NaN fails)."""
    for k, tol in (("relE", TOL["converted"]["relE"]), ("Frms", TOL["converted"]["Frms"]), ("Fmax", TOL["converted"]["Fmax"])):
        v = e[k]
        if not math.isfinite(v):
            UNEXPECTED.append((name, label, f"{k} is not finite ({v})"))
        elif not abs(v) <= tol:
            UNEXPECTED.append((name, label, f"|{k}| = {abs(v):.3e} exceeds {tol:.3e}"))


def lb_custom(system, geometric=False):
    """Move NonbondedForce LJ into a per-particle CustomNonbondedForce (with LRC if dispersion correction was on)."""
    nb = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)][0]
    comb = "sig=sqrt(sig1*sig2)" if geometric else "sig=0.5*(sig1+sig2)"
    cn = mm.CustomNonbondedForce(f"4*eps*((sig/r)^12-(sig/r)^6); {comb}; eps=sqrt(eps1*eps2)")
    cn.addPerParticleParameter("sig"); cn.addPerParticleParameter("eps")
    for i in range(nb.getNumParticles()):
        q, sg, ep = nb.getParticleParameters(i)
        cn.addParticle([sg.value_in_unit(unit.nanometer), ep.value_in_unit(unit.kilojoule_per_mole)])
        nb.setParticleParameters(i, q, sg, 0.0)
    for k in range(nb.getNumExceptions()):
        cn.addExclusion(*nb.getExceptionParameters(k)[:2])
    cn.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic); cn.setCutoffDistance(nb.getCutoffDistance())
    cn.setUseLongRangeCorrection(nb.getUseDispersionCorrection())
    nb.setUseDispersionCorrection(False)
    system.addForce(cn)
    return system


def case(name, sysdir, modify):
    out = {"case": name}
    s0, st = load(sysdir); modify(s0)
    ref, _ = load(sysdir); modify(ref)
    [f for f in ref.getForces() if isinstance(f, mm.NonbondedForce)][0].setEwaldErrorTolerance(1e-6)
    Et, Ft = ef(ref, st)
    E0, F0 = ef(s0, st)
    out["stock"] = err(E0, F0, Et, Ft)
    rep = vroommnb.check(s0)
    out["check"] = str(rep)
    box = [list(v) for v in st.getPeriodicBoxVectors().value_in_unit(unit.nanometer)]
    for label in ("erfc", "prolate"):
        s, _ = load(sysdir); modify(s)
        try:
            if label == "erfc":
                nb = [f for f in s.getForces() if isinstance(f, mm.NonbondedForce)][0]
                vroommnb.convert_charmm(s, math.sqrt(-math.log(2 * nb.getEwaldErrorTolerance())) / nb.getCutoffDistance()._value)
            else:
                vroommnb.convert_charmm_prolate(s, box=box)
            E, F = ef(s, st)
            out[label] = err(E, F, Et, Ft)
            verify(name, label, out[label])
            out[label + "_forces"] = sorted({f.getName() for f in s.getForces()})
        except UnsupportedSystem as e:
            out[label] = f"refused: {e}"
            if name not in REFUSAL_OK:
                UNEXPECTED.append((name, label, f"unexpected refusal: {e}"))
        except Exception as e:
            out[label] = f"ERROR {type(e).__name__}: {e}"
            UNEXPECTED.append((name, label, f"{type(e).__name__}: {e}"))
    print(json.dumps(out, indent=None), flush=True)
    return out


def main():
    charmm, amber = sys.argv[1], sys.argv[2]
    res = []
    res.append(case("charmm_table_fold14", charmm, lambda s: s))
    def lrc(s):
        for f in s.getForces():
            if isinstance(f, mm.CustomNonbondedForce): f.setUseLongRangeCorrection(True)
    res.append(case("charmm_table_lrc", charmm, lrc))
    res.append(case("amber_nb", amber, lambda s: s))
    res.append(case("amber_cn_lb", amber, lambda s: lb_custom(s)))
    res.append(case("amber_cn_geometric", amber, lambda s: lb_custom(s, geometric=True)))
    def not_lj(s):
        lb_custom(s)
        cn = [f for f in s.getForces() if isinstance(f, mm.CustomNonbondedForce)][0]
        cn.setEnergyFunction("4*eps*((sig/r)^12-(sig/r)^6) + 0.01*eps*exp(-r); sig=0.5*(sig1+sig2); eps=sqrt(eps1*eps2)")
    res.append(case("not_lj", amber, not_lj))
    json.dump(res, open("test_converters.json", "w"), indent=1)
    for c, l, m in UNEXPECTED:
        print(f"FAIL  {c} [{l}]: {m}", flush=True)
    print("FAILED: %d unexpected error(s)" % len(UNEXPECTED) if UNEXPECTED else "no unexpected errors (refusals only where expected)")
    return 1 if UNEXPECTED else 0


if __name__ == "__main__":
    sys.exit(main())
