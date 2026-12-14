"""Edge cases of the alchemical (soft-core) paths and the native C++ API of VroommNonbondedForce, each fix's refusal or exact
behaviour. usage: python test_alchemical_edges.py        (CUDA parts are skipped without a GPU)

B36  duplicate members of the alchemical group / environment are refused (setters, and at Context creation)
N01  a hybrid type vector that no longer matches the particle count is refused at Context creation (CUDA and Reference)
B38  an exception with i == j is refused (addException and XML import)
N04  non-0/1 hybrid flags: the hybrid force is not absorbed (left in OpenMM); 0/1 flags are
N09  CUDA soft-core switch at r = 0: finite, equal to Reference
B20  soft-core / intramolecular LJ forces in another force group are left in OpenMM
N11  charge offsets after parameter changes and updateParametersInContext: CUDA vs Reference
B67  more than 256 LJ types: refused before any dense table is allocated
B14/B24  intramolecular table validated (name, shape, exact integer types)
B66  zero switching distance: clear error up front (C++ setters, converter paths)
"""
import re
import sys
import tracemalloc

import numpy as np
import openmm as mm
from openmm import unit

import vroommnb
from vroommnb import VroommNonbondedForce, alchemical
from vroommnb.lj import UnsupportedSystem, lj_from_nonbonded
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # tests/ (tolerances.py)
import tolerances
TOL = tolerances.load("alchemical_edges")

failed = []


def check(ok, name, msg=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{': ' + msg if msg else ''}", flush=True)
    if not ok:
        failed.append(name)


def raises(fn, name, needle=""):
    try:
        fn()
    except Exception as e:
        check(needle in str(e), name, str(e).strip().splitlines()[-1][:110] if needle not in str(e) else "")
        return
    check(False, name, "no exception")


def have_cuda():
    try:
        s = mm.System(); s.addParticle(1.0)
        mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"))
        return True
    except Exception:
        return False


CUDA = have_cuda()
REF = mm.Platform.getPlatformByName("Reference")
L, RC, RS = 3.0, 1.0, 0.9


def positions(n, seed=3, mind=0.22):
    rng = np.random.default_rng(seed)
    pos = []
    while len(pos) < n:
        p = rng.random(3) * L
        if all(np.linalg.norm((p - q + L / 2) % L - L / 2) > mind for q in pos):
            pos.append(p)
    return np.array(pos)


def base_force(n, lj=True):
    f = VroommNonbondedForce(RC, RS, 3.1)
    f.setTypeTable(1, [1e-6 if lj else 0.0], [1e-3 if lj else 0.0])
    rng = np.random.default_rng(5)
    for i in range(n):
        f.addParticle(float(rng.normal(0, 0.2)), 0)
    return f


def add_hybrid(f, n, form, sw=RS, S=None, T=None):
    S = list(range(6)) if S is None else S
    T = list(range(6, n)) if T is None else T
    for nm, v in (("lc", 1.0), ("li", 1.0), ("ld", 1.0), ("alpha", 0.5)):
        f.addGlobalParameter(nm, v)
    # types: 0 environment, 1 core, 2 old (flag 1), 3 new (flag 2)
    types = [0] * n
    for k, s in enumerate(S[:6]):
        types[s] = [1, 1, 2, 2, 3, 3][k]
    f.setHybridSoftcore(form, "lc", "li", "ld", "alpha", 0.5, S, T, 4, types, [0.3, 0.32, 0.31, 0.29], [0.5, 0.6, 0.55, 0.0],
                        [0.3, 0.33, 0.0, 0.3], [0.5, 0.65, 0.0, 0.7], [0, 0, 1, 2], sw)


def system_with(f, n):
    s = mm.System()
    for _ in range(n):
        s.addParticle(12.0)
    s.setDefaultPeriodicBoxVectors(mm.Vec3(L, 0, 0), mm.Vec3(0, L, 0), mm.Vec3(0, 0, L))
    s.addForce(f)
    return s


def context(s, plat):
    props = {"Precision": "mixed"} if plat.getName() == "CUDA" else {}
    return mm.Context(s, mm.VerletIntegrator(0.001), plat, props)


def evaluate(s, plat, pos, params):
    c = context(s, plat)
    for k, v in params.items():
        c.setParameter(k, v)
    c.setPositions([mm.Vec3(*p) for p in pos])
    st = c.getState(getEnergy=True, getForces=True)
    return st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole), st.getForces(asNumpy=True).value_in_unit(
        unit.kilojoule_per_mole / unit.nanometer)


# ---------------------------------------------------------------- B36 / B66 / B38: C++ API
n = 40
for what, call in (
        ("setHybridSoftcore", lambda f, S, T, sw: add_hybrid(f, n, 0, sw, S, T)),
        ("setSoftcore", lambda f, S, T, sw: (f.addGlobalParameter("lam", 1.0),
                                              f.setSoftcore("lam", "", 0.5, S, T, 1, [0] * n, [0.3 ** 6], [0.5], sw))),
        ("setIntraLJ", lambda f, S, T, sw: f.setIntraLJ(S, 1, [0] * n, [1e-6], [1e-3], sw))):
    S0, T0 = [0, 1, 2], list(range(3, 20))
    f = base_force(n); call(f, S0, T0, RS)   # fine
    check(True, f"{what}: valid arguments accepted")
    raises(lambda: call(base_force(n), [0, 1, 1], T0, RS), f"B36 {what}: duplicate group member refused", "more than once")
    if what != "setIntraLJ":
        raises(lambda: call(base_force(n), S0, [5, 6, 6], RS), f"B36 {what}: duplicate environment member refused", "more than once")
    for sw in (0.0, -0.1, float("nan")):
        raises(lambda: call(base_force(n), S0, T0, sw), f"B66 {what}: switching distance {sw} refused", "switching distance")
    call(base_force(n), S0, T0, RC)
    check(True, f"B66 {what}: switching distance = cutoff (no switch) still accepted")

raises(lambda: VroommNonbondedForce(1.0, 0.0, 3.1), "B66 constructor: zero switching distance refused", "switching distance")
f = base_force(n)
raises(lambda: f.addException(3, 3, 0.1), "B38 addException(i, i) refused", "two different particles")
f.addException(3, 4, 0.1)
xml = mm.XmlSerializer.serialize(system_with(f, n))
bad = re.sub(r'p1="3" p2="4"', 'p1="3" p2="3"', xml)
check(bad != xml, "B38 XML edited to a self-exception")
raises(lambda: mm.XmlSerializer.deserialize(bad), "B38 XML import of a self-exception refused", "two different particles")
check(mm.XmlSerializer.deserialize(xml) is not None, "B38 the unedited XML imports")

# ---------------------------------------------------------------- B36 / N01 at Context creation
nn = 60
f = base_force(nn); add_hybrid(f, nn, 1)
s = system_with(f, nn)
f.addParticle(0.0, 0); s.addParticle(12.0)   # a particle added after the hybrid setup: the type vector is now one short
for plat in ([mm.Platform.getPlatformByName("CUDA")] if CUDA else []) + [REF]:
    raises(lambda: context(s, plat), f"N01 {plat.getName()}: stale hybrid type vector refused at Context creation", "types")

# ---------------------------------------------------------------- N09 and a general hybrid CUDA vs Reference
if CUDA:
    pos = positions(nn)
    pos[10] = pos[4]   # an environment particle exactly on a (new) group particle: r = 0
    for form in (1, 0):
        f = base_force(nn, lj=False); add_hybrid(f, nn, form)   # no main LJ: only the soft-core sees the r = 0 pair
        f.setParticleParameters(4, 0.0, 0); f.setParticleParameters(10, 0.0, 0)
        s = system_with(f, nn)
        for lams in ({"lc": 0.5, "li": 0.5, "ld": 0.5}, {"lc": 1.0, "li": 0.7, "ld": 0.0}, {"lc": 0.2, "li": 0.0, "ld": 1.0}):
            p = pos
            pr = pos.copy(); pr[10] += 1e-4   # Reference divides by r at r = 0 in places: it gets the pair 1e-4 nm apart (the energy is smooth there)
            if form == 0:
                p = pr   # Gapsys' quadratic branch divides by r at r = 0 in both kernels

            ec, fc = evaluate(s, mm.Platform.getPlatformByName("CUDA"), p, lams)
            er, fr = evaluate(s, REF, pr, lams)
            ok = np.isfinite(ec) and np.isfinite(fc).all() and abs(ec - er) < TOL["softcore_r0"]["energy"] * max(1, abs(er)) and \
                np.abs(fc - fr).max() < TOL["softcore_r0"]["force"] * max(1, np.abs(fr).max())
            check(ok, f"N09 hybrid form {form} {lams}: CUDA == Reference (r=0 pair {'present' if p is pos else 'moved'})",
                  f"E {ec:.5f} vs {er:.5f}, max|dF| {np.nan_to_num(np.abs(fc - fr).max(), nan=-1):.2e}")
else:
    print("SKIP  N09 / hybrid CUDA vs Reference: no CUDA platform")

# ---------------------------------------------------------------- N11: charge offsets, device tables, update in place
nn = 50
f = base_force(nn)
f.addGlobalParameter("lq", 1.0)
f.addParticleParameterOffset("lq", 3, -0.3); f.addParticleParameterOffset("lq", 7, 0.2)
k = f.addException(1, 2, 0.05, 0.3, 0.4); f.addExceptionParameterOffset("lq", k, 0.04)
s = system_with(f, nn)
pos = positions(nn, seed=9)
plats = ([mm.Platform.getPlatformByName("CUDA")] if CUDA else []) + [REF]
ctxs = [context(s, p) for p in plats]
res = {}
def run_all(tag, **kw):
    out = []
    for p, c in zip(plats, ctxs):
        c.setPositions([mm.Vec3(*x) for x in pos])
        for kk, v in kw.items():
            c.setParameter(kk, v)
        st = c.getState(getEnergy=True, getForces=True)
        out.append((st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
                    st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)))
    return out
def agree(tag, out):
    if len(out) == 2:
        (ec, fc), (er, fr) = out
        check(abs(ec - er) < TOL["charge_offsets"]["energy"] * max(1, abs(er)) and np.abs(fc - fr).max() < TOL["charge_offsets"]["force"] * max(1, np.abs(fr).max()), f"N11 {tag}: CUDA == Reference",
              f"E {ec:.5f} vs {er:.5f}")
    else:
        check(np.isfinite(out[0][0]), f"N11 {tag}: Reference evaluates")
agree("initial", run_all("a"))
e1 = run_all("b", lq=0.4); agree("lq = 0.4", e1)
f.setParticleParameters(3, 0.5, 0); f.setExceptionChargeProd(k, 0.2)
for c in ctxs:
    f.updateParametersInContext(c)
e2 = run_all("c"); agree("after updateParametersInContext (new base charges), lq = 0.4", e2)
e3 = run_all("d", lq=0.9); agree("lq = 0.9", e3)
check(abs(e1[-1][0] - e2[-1][0]) > TOL["charge_offsets"]["min_change"], "N11 the base-charge update changed the energy")
print("NOTE  N11/N12 failure injection (allocation failure, a throwing kernel) is not exercised: only the success path is tested")

# ---------------------------------------------------------------- N04 / B20 / B66: the converter's absorb functions
HYB = alchemical._HYB_FORMS[0]


def hybrid_custom(unique_old, unique_new, group=0, switch=RS):
    nn = 30
    c = mm.CustomNonbondedForce(HYB)
    for nm in alchemical._HYB_PARAMS:
        c.addPerParticleParameter(nm)
    for nm in alchemical._HYB_LAMBDAS:
        c.addGlobalParameter(nm, 1.0)
    c.addGlobalParameter("softcore_alpha", 0.85)
    for i in range(nn):
        uo, un = (unique_old if i == 0 else 0), (unique_new if i == 1 else 0)
        c.addParticle([0.3, 0.5, 0.3, 0.6, uo, un])
    c.addInteractionGroup([0, 1], list(range(2, nn)))
    c.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic); c.setCutoffDistance(RC)
    c.setUseSwitchingFunction(True); c.setSwitchingDistance(switch); c.setForceGroup(group)
    return c, nn


def absorb_hybrid(unique_old, unique_new, **kw):
    c, nn = hybrid_custom(unique_old, unique_new, **kw)
    f = base_force(nn)
    s = system_with(f, nn); s.addForce(c)
    r = alchemical.absorb_hybrid(s, f, RC, 1, c)
    return r, f

r, f = absorb_hybrid(1, 1)
check(r == [1] and f.usesHybridSoftcore(), "N04 binary flags: absorbed")
for uo, un in ((2, 0), (0, 0.5), (1, 3), (-1, 0)):
    r, f = absorb_hybrid(uo, un)
    check(r == [] and not f.usesHybridSoftcore(), f"N04 flags (unique_old, unique_new) = ({uo}, {un}): refused, left in OpenMM")
r, f = absorb_hybrid(1, 1, group=4)
check(r == [] and not f.usesHybridSoftcore(), "B20 hybrid force in another group: left in OpenMM")
try:
    r, f = absorb_hybrid(1, 1, switch=0.0)
    check(r == [] and not f.usesHybridSoftcore(), "B66 hybrid force with switching distance 0: left in OpenMM")
except Exception as e:
    check(False, "B66 hybrid force with switching distance 0: left in OpenMM", str(e)[:100])

_SOFT = ("lam*4*eps*(1/x^2-1/x);x=r^6/sig6+0.5*(1-lam);sig6=select(step(bb-1e-30),aa/bb,1);"
         "eps=select(step(bb-1e-30),bb*bb/(4*aa),0);aa=acoef(type1,type2);bb=bcoef(type1,type2);")


def table_force(expr, group, groups, switch=RS, glob=False):
    c = mm.CustomNonbondedForce(expr)
    c.addPerParticleParameter("type")
    if glob:
        c.addGlobalParameter("lam", 1.0)
    c.addTabulatedFunction("acoef", mm.Discrete2DFunction(1, 1, [1e-6]))
    c.addTabulatedFunction("bcoef", mm.Discrete2DFunction(1, 1, [1e-3]))
    for i in range(30):
        c.addParticle([0])
    for a, b in groups:
        c.addInteractionGroup(a, b)
    c.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic); c.setCutoffDistance(RC)
    c.setUseSwitchingFunction(True); c.setSwitchingDistance(switch); c.setForceGroup(group)
    return c


def absorb_plain(kind, group, switch=RS):
    f = base_force(30)
    s = system_with(f, 30)
    S, T = [0, 1, 2], list(range(3, 30))
    c = table_force(_SOFT if kind == "soft" else "acoef(type1,type2)/r^12-bcoef(type1,type2)/r^6;",
                    group, [(S, T)] if kind == "soft" else [(S, S)], switch, glob=(kind == "soft"))
    s.addForce(c)
    return alchemical.absorb_alchemical(s, f, RC, -1), f

r, f = absorb_plain("soft", 0)
check(r == [1] and f.usesSoftcore(), "B20 soft-core force in the force's group: absorbed")
r, f = absorb_plain("soft", 3)
check(r == [] and not f.usesSoftcore(), "B20 soft-core force in another group: left in OpenMM")
r, f = absorb_plain("intra", 0)
check(r == [1] and f.usesIntraLJ(), "B20 intramolecular LJ force in the force's group: absorbed")
r, f = absorb_plain("intra", 3)
check(r == [] and not f.usesIntraLJ(), "B20 intramolecular LJ force in another group: left in OpenMM")
for kind in ("soft", "intra"):
    try:
        r, f = absorb_plain(kind, 0, switch=0.0)
        check(r == [] and not f.usesSoftcore() and not f.usesIntraLJ(), f"B66 {kind} force with switching distance 0: left in OpenMM")
    except Exception as e:
        check(False, f"B66 {kind} force with switching distance 0: left in OpenMM", str(e)[:100])

# B14 / B24: the intramolecular table branch validates the table like the main force does
def absorb_intra_table(mutate):
    f = base_force(30)
    s = system_with(f, 30)
    c = table_force("acoef(type1,type2)/r^12-bcoef(type1,type2)/r^6;", 0, [([0, 1, 2], [0, 1, 2])])
    c = mutate(c)
    s.addForce(c)
    return alchemical.absorb_alchemical(s, f, RC, -1), f

def _frac_type(c):
    c.setParticleParameters(0, [0.5]); return c
def _bad_type(c):
    c.setParticleParameters(0, [3]); return c      # out of range for a 1-type table
def _custom_table(c, pname="type", shape=(1, 1)):
    d = mm.CustomNonbondedForce(c.getEnergyFunction()); d.addPerParticleParameter(pname)
    d.addTabulatedFunction("acoef", mm.Discrete2DFunction(*shape, [1e-6] * (shape[0] * shape[1])))
    d.addTabulatedFunction("bcoef", mm.Discrete2DFunction(*shape, [1e-3] * (shape[0] * shape[1])))
    for i in range(30): d.addParticle([0])
    d.addInteractionGroup([0, 1, 2], [0, 1, 2]); d.setNonbondedMethod(c.getNonbondedMethod())
    d.setCutoffDistance(RC); d.setUseSwitchingFunction(True); d.setSwitchingDistance(RS)
    return d
def _renamed(c):
    return _custom_table(c, pname="kind")
def _nonsquare(c):
    return _custom_table(c, shape=(1, 2))

r, f = absorb_intra_table(lambda c: c)
check(r == [1] and f.usesIntraLJ(), "B14 valid intramolecular table: absorbed")
for name, mut in (("fractional type value (B24)", _frac_type), ("type out of range", _bad_type),
                  ("per-particle parameter not named type (B14)", _renamed), ("non-square table (B14)", _nonsquare)):
    r, f = absorb_intra_table(mut)
    check(r == [] and not f.usesIntraLJ(), f"B14/B24 intramolecular table with {name}: left in OpenMM")

# ---------------------------------------------------------------- B67 / B66: lj_from_nonbonded
def nb_system(ntypes, switch=None):
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic); nb.setCutoffDistance(RC)
    if switch is not None:
        nb.setUseSwitchingFunction(True); nb.setSwitchingDistance(switch)
    s = mm.System()
    s.setDefaultPeriodicBoxVectors(mm.Vec3(L, 0, 0), mm.Vec3(0, L, 0), mm.Vec3(0, 0, L))
    for i in range(ntypes):
        s.addParticle(12.0); nb.addParticle(0.0, 0.2 + 1e-5 * i, 0.5)
    s.addForce(nb)
    return s, nb

s, nb = nb_system(4000)
tracemalloc.start()
raises(lambda: lj_from_nonbonded(s, nb), "B67 4000 LJ types refused", "256")
peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
check(peak < TOL["dense_table_peak"]["bytes"], "B67 no dense table allocated before the check", f"peak {peak / 1e6:.1f} MB (a 4000^2 table would be ~250 MB)")
s, nb = nb_system(256)
check(lj_from_nonbonded(s, nb).num_types == 256, "B67 exactly 256 types accepted")
s, nb = nb_system(10, switch=0.0)
raises(lambda: lj_from_nonbonded(s, nb), "B66 lj_from_nonbonded: zero switching distance refused", "switching distance")

# ---------------------------------------------------------------- N03: a partial group query must not consume another group's rebuild
if CUDA:
    import os
    def n03(env):
        old = os.environ.get("VROOMMNB_GROUP_LISTS")
        if env is not None:
            os.environ["VROOMMNB_GROUP_LISTS"] = env
        try:
            nn, ns = 160, 40
            f = VroommNonbondedForce(RC, RS, 3.1); f.setTypeTable(1, [0.0], [0.0])
            for i in range(nn):
                f.addParticle(0.0, 0)
            c = mm.CustomNonbondedForce("5*exp(-r)")
            for i in range(nn):
                c.addParticle([])
            c.addInteractionGroup(list(range(ns)), list(range(ns, 2 * ns)))
            c.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic); c.setCutoffDistance(RC); c.setForceGroup(3)
            s = system_with(f, nn); s.addForce(c)
            rng = np.random.default_rng(2)
            blobA = rng.random((ns, 3)) * 0.4 + 0.3
            blobB = rng.random((ns, 3)) * 0.4 + 0.3
            filler = rng.random((nn - 2 * ns, 3)) * 0.4 + np.array([2.2, 2.2, 2.2])
            def pos(shift):
                return [mm.Vec3(*x) for x in np.vstack([blobA, blobB + np.array([shift, 0, 0]), filler])]
            # a multiple-time-step style integrator: group 3 is evaluated only when mode = 1, group 0 on every step
            integ = mm.CustomIntegrator(0.001)
            integ.addGlobalVariable("mode", 0); integ.addPerDofVariable("g3", 0)
            integ.beginIfBlock("mode = 1"); integ.addComputePerDof("g3", "f3"); integ.endBlock()
            integ.addComputePerDof("v", "v+dt*f0/m"); integ.addComputePerDof("x", "x+dt*v")
            cx = mm.Context(s, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
            zero = [mm.Vec3(0, 0, 0)] * nn
            cx.setPositions(pos(1.8)); cx.setVelocities(zero)
            integ.setGlobalVariableByName("mode", 1); integ.step(1)       # blobs far apart: lists built, references set
            vel = [mm.Vec3(-1800, 0, 0) if ns <= i < 2 * ns else mm.Vec3(0, 0, 0) for i in range(nn)]
            cx.setVelocities(vel); integ.setGlobalVariableByName("mode", 0); integ.step(1)   # B moves 1.8 nm onto A; group 0 only
            cx.setVelocities(zero); integ.step(2)                          # more group-0-only evaluations at the new positions
            integ.setGlobalVariableByName("mode", 1); integ.step(1)
            got = np.array([[v for v in x] for x in integ.getPerDofVariableByName("g3")])
            fresh = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
            fresh.setPositions(cx.getState(getPositions=True).getPositions())
            ref = fresh.getState(getForces=True, groups={3}).getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
            return np.abs(got - ref).max(), np.abs(ref).max()
        finally:
            if env is not None:
                if old is None: del os.environ["VROOMMNB_GROUP_LISTS"]
                else: os.environ["VROOMMNB_GROUP_LISTS"] = old
    for env in (None, "0"):
        err, scale = n03(env)
        check(scale > 1 and err < TOL["group_lists"]["force"] * scale, f"N03 group-3 forces after group-0-only steps == fresh Context (VROOMMNB_GROUP_LISTS={env})",
              f"max|dF| {err:.3e}, max|F| {scale:.3e}")

print()
print("ALL PASS" if not failed else f"{len(failed)} FAILED: {failed}")
sys.exit(1 if failed else 0)
