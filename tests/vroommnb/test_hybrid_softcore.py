"""Hybrid-topology soft-core (VroommNonbondedForce.setHybridSoftcore, OpenFE's HybridTopologyFactory sterics force) against
OpenMM. usage: test_hybrid_softcore.py DIR [parts]   DIR: hybrid_system.xml, hybrid_state.xml, schedule.json (an OpenFE
complex or solvent leg); parts: any of pairs,full,dyn,serial (default all).

pairs  two particles of each pair class (old-env, new-env, core-env, core-core, old-old, new-new, old-core, new-core),
       parameters taken from the real force, at every lambda state of the schedule plus off-schedule ones and r from
       0.02 nm to past the cutoff (both sides of r_LJ): the accelerated System on CUDA (mixed) and on the Reference
       platform vs OpenMM's CustomNonbondedForce on Reference (double).
full   the whole System at the 11 states, at the initial positions and 3 MD snapshots: stock CUDA double precision vs
       accelerated (native soft-core) and accelerated with VROOMMNB_HYBRID_SOFTCORE=0 (soft-core left in OpenMM).
       Energies, differences between states, forces; native vs OpenMM soft-core on its own.
dyn    FastLMI NPT dynamics (4 fs) at states 2, 5 and 8 on the native path, compared every 250 steps with the OpenMM
       soft-core path at the same positions and box; then 50 ps at each state for stability.
offsets charge offsets applied on the device (default) vs recomputed on the host (VROOMMNB_DEVICE_OFFSETS=0): the 11
       states in a shuffled order with repeats, energies and forces; and updateParametersInContext in between.
serial XmlSerializer round trip of the accelerated System (same XML again, energies equal to the CUDA kernels'
       run-to-run summation noise), and the hybrid parameters survive.
"""
import json
import math
import os
import sys
import time

import numpy as np
import openmm as mm
from openmm import unit

import vroommnb
from vroommnb import alchemical
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # tests/ (tolerances.py)
import tolerances
TOL = tolerances.load("hybrid_softcore")

D = sys.argv[1]
VALID_PARTS = ("pairs", "full", "dyn", "serial", "offsets")
PARTS = set(sys.argv[2:]) or set(VALID_PARTS)
if len(sys.argv) < 2 or PARTS - set(VALID_PARTS):
    sys.exit(f"usage: test_hybrid_softcore.py DIR [parts]; unknown part(s) {sorted(PARTS - set(VALID_PARTS))}, valid: {', '.join(VALID_PARTS)}")
system0 = mm.XmlSerializer.deserialize(open(os.path.join(D, "hybrid_system.xml")).read())
state0 = mm.XmlSerializer.deserialize(open(os.path.join(D, "hybrid_state.xml")).read())
sched = json.load(open(os.path.join(D, "schedule.json")))
LAMS = [k for k in sched if k != "lambda"]
NSTATES = len(sched["lambda"])
CUDA = mm.Platform.getPlatformByName("CUDA")
REF = mm.Platform.getPlatformByName("Reference")
hyb_i = next(i for i, f in enumerate(system0.getForces()) if alchemical.hybrid_form(f) is not None)
HF = system0.getForce(hyb_i)
FAILS = []
COUNTS = {p: 0 for p in VALID_PARTS}   # checks executed per part
CUR = [None]


def fmax(*vals):
    """max() that propagates NaN / inf (plain max() silently skips a NaN that is not first)."""
    vals = [float(v) for v in vals]
    return next((v for v in vals if not math.isfinite(v)), max(vals))


def copy(s):
    return mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(s))


def accel(s, native=True):
    s = copy(s)
    old = os.environ.get("VROOMMNB_HYBRID_SOFTCORE")
    os.environ["VROOMMNB_HYBRID_SOFTCORE"] = "1" if native else "0"
    try:
        vroommnb.accelerate(s, None)
    finally:
        if old is None:
            del os.environ["VROOMMNB_HYBRID_SOFTCORE"]
        else:
            os.environ["VROOMMNB_HYBRID_SOFTCORE"] = old
    left = [f for f in s.getForces() if isinstance(f, mm.CustomNonbondedForce)]
    assert (not left) == native, f"native={native}: {len(left)} CustomNonbondedForce left"
    return s


def ctx(s, plat, prec=None):
    props = {"Precision": prec} if prec else {}
    return mm.Context(s, mm.VerletIntegrator(0.001), plat, props)


def check(name, ok, msg):
    ok = bool(ok)
    if CUR[0] is not None:
        COUNTS[CUR[0]] += 1
    print(("PASS " if ok else "FAIL ") + name + ": " + msg, flush=True)
    if not ok:
        FAILS.append(name)


names = [HF.getPerParticleParameterName(k) for k in range(HF.getNumPerParticleParameters())]
iold, inew = names.index("unique_old"), names.index("unique_new")
S, T, ss_excl, st_excl = alchemical._hybrid_groups(HF)
flag = {i: (1 if HF.getParticleParameters(i)[iold] else 0) | (2 if HF.getParticleParameters(i)[inew] else 0) for i in S}
print(f"hybrid force {hyb_i}: form {alchemical.hybrid_form(HF)}, {HF.getNumInteractionGroups()} groups, |S| {len(S)} "
      f"(old {sum(1 for v in flag.values() if v == 1)}, new {sum(1 for v in flag.values() if v == 2)}), |T| {len(T)}, "
      f"S-S exclusions {len(ss_excl)}, S-T exclusions {len(st_excl)}", flush=True)

# ---------------------------------------------------------------------------------------------------------------- pairs
if "pairs" in PARTS:
    CUR[0] = "pairs"
    core = [i for i in S if flag[i] == 0]; old = [i for i in S if flag[i] == 1]; new = [i for i in S if flag[i] == 2]
    ss_set, st_set = {tuple(sorted(x)) for x in ss_excl}, {tuple(sorted(x)) for x in st_excl}
    def pick(A, B, same):
        excl = ss_set if same else st_set   # S-S pairs: S-S exclusions; S-T pairs: S-T exclusions
        for a in A:
            for b in B:
                if a != b and (min(a, b), max(a, b)) not in excl:
                    return a, b
        return None
    classes = {"old-env": (old, T[:50], False), "new-env": (new, T[:50], False), "core-env": (core, T[:50], False),
               "core-core": (core, core, True), "old-old": (old, old, True), "new-new": (new, new, True),
               "old-core": (old, core, True), "new-core": (new, core, True)}
    lams = [tuple(sched[k][s] for k in ("lambda_sterics_core", "lambda_sterics_insert", "lambda_sterics_delete")) for s in range(NSTATES)]
    lams += [(0.37, 0.13, 0.71), (0.5, 0.03, 0.02), (0.9, 0.99, 0.97), (0.2, 0.55, 0.45)]
    rs = [r for r in np.round(np.arange(0.02, 0.96, 0.01), 3) if abs(r - 0.9) > 1e-6] + [0.8995, 0.9005]   # not on the cutoff
    alpha = HF.getGlobalParameterDefaultValue([HF.getGlobalParameterName(k) for k in range(HF.getNumGlobalParameters())].index("softcore_alpha"))
    worst = {}
    for cname, (A, B, same) in classes.items():
        pr = pick(A, B, same)
        if pr is None:
            print(f"  {cname}: no such pair in this system", flush=True)
            continue
        a, b = pr
        s = mm.System()
        L = 3.0
        s.setDefaultPeriodicBoxVectors(mm.Vec3(L, 0, 0), mm.Vec3(0, L, 0), mm.Vec3(0, 0, L))
        nd = 30
        for _ in range(2 + nd):
            s.addParticle(12.0)
        nb = mm.NonbondedForce(); nb.setNonbondedMethod(mm.NonbondedForce.PME); nb.setCutoffDistance(0.9)
        for _ in range(2 + nd):
            nb.addParticle(0.0, 0.3, 0.0)
        s.addForce(nb)
        g = mm.CustomNonbondedForce(HF.getEnergyFunction())
        for k in range(HF.getNumPerParticleParameters()):
            g.addPerParticleParameter(HF.getPerParticleParameterName(k))
        for k in range(HF.getNumGlobalParameters()):
            g.addGlobalParameter(HF.getGlobalParameterName(k), HF.getGlobalParameterDefaultValue(k))
        g.addParticle(HF.getParticleParameters(a)); g.addParticle(HF.getParticleParameters(b))
        for _ in range(nd):
            g.addParticle(HF.getParticleParameters(T[0]))
        g.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic); g.setCutoffDistance(0.9)
        if same:
            g.addInteractionGroup([0, 1], [0, 1])
        else:
            g.addInteractionGroup([0], [1]); g.addInteractionGroup([0], [0])   # the self group marks 0 as hybrid
        s.addForce(g)
        acc = accel(s)
        pa = [HF.getParticleParameters(a)[names.index(x)] for x in alchemical._HYB_PARAMS]
        pb = [HF.getParticleParameters(b)[names.index(x)] for x in alchemical._HYB_PARAMS]
        contexts = {"stock-ref": ctx(s, REF), "vroomm-cuda": ctx(acc, CUDA, "mixed"), "vroomm-ref": ctx(acc, REF)}
        dummies = [mm.Vec3(0.25 + 0.5 * (k % 6), 0.25 + 0.5 * (k // 6), 2.2) for k in range(nd)]
        nquad = 0
        for lv in lams:
            for c in contexts.values():
                for name, v in zip(alchemical._HYB_LAMBDAS, lv):
                    c.setParameter(name, v)
            for r in rs:
                u = np.array([1.0, 0.4, -0.3]) / math.sqrt(1.25)   # off-axis: all force components matter
                pos = [mm.Vec3(0.5, 0.6, 0.7), mm.Vec3(*(np.array([0.5, 0.6, 0.7]) + r * u))] + dummies
                res = {}
                for k, c in contexts.items():
                    c.setPositions(pos)
                    st = c.getState(getEnergy=True, getForces=True)
                    res[k] = (st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
                              np.array(st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer))[:2])
                e0, f0 = res["stock-ref"]
                e_py = alchemical.hybrid_energy(alchemical.hybrid_form(HF), pa, pb, lv, alpha, r) if r < 0.9 else 0.0
                la = (1 - lv[1]) * (1 if (flag.get(a, 0) | flag.get(b, 0)) & 2 else 0) + lv[2] * (1 if (flag.get(a, 0) | flag.get(b, 0)) & 1 else 0)
                sig = 0.5 * (pa[0] + pb[0])
                if la > 0 and r < alpha * sig * (26 / 7 * la) ** (1 / 6):
                    nquad += 1
                for k in ("vroomm-cuda", "vroomm-ref", "python"):
                    e, f = (e_py, f0) if k == "python" else res[k]
                    de = abs(e - e0) / max(1.0, abs(e0))
                    df = float(np.max(np.abs(f - f0))) / max(1.0, float(np.max(np.abs(f0))))
                    if k == "vroomm-cuda" and np.max(np.abs(f0)) > TOL["pairs_cuda_force_cap"]["value"]:
                        df = 0.0   # beyond OpenMM's fixed-point force buffer (2^31 kJ/mol/nm, in every CUDA build)
                    # tolerance: double vs double, or fp32 (CUDA: also the float rounding of the positions, ~3e-7 nm,
                    # amplified 12-13x by the r^-12 wall at short range)
                    tol = TOL["pairs_python"]["value"] if k == "python" else (TOL["pairs_reference"]["value"] if k == "vroomm-ref" else TOL["pairs_cuda"]["base"] + TOL["pairs_cuda"]["amplification"] * TOL["pairs_cuda"]["position_rounding"] / r)
                    w = worst.setdefault((cname, k), [0.0, 0.0, None, 0.0, 0.0])
                    if not (math.isfinite(de) and math.isfinite(df)):
                        w[3] = w[4] = float("inf"); w[0] = w[1] = float("nan"); w[2] = (lv, r, e0, e)
                        continue
                    if de / tol > w[3]:
                        w[3] = de / tol; w[0] = de; w[2] = (lv, r, e0, e)
                    if df / tol > w[4]:
                        w[4] = df / tol; w[1] = df
        print(f"  {cname} (particles {a}, {b}): {len(lams)} lambda states x {len(rs)} distances, {nquad} points in the "
              f"quadratic branch", flush=True)
    for (cname, k), (de, df, where, re_, rf_) in sorted(worst.items()):
        check(f"pairs {cname} {k}", re_ <= 1 and rf_ <= 1 and math.isfinite(de) and math.isfinite(df),
              f"worst rel |dE| {de:.2e} (at lambda {where[0] if where else '-'}, r {where[1] if where else '-'}; {re_:.2f} of "
              f"the tolerance), worst rel |dF| {df:.2e} ({rf_:.2f} of the tolerance)")

# ----------------------------------------------------------------------------------------------------------------- full
def set_state(c, s):
    for k in LAMS:
        c.setParameter(k, sched[k][s])


def evaluate(c, pos, box):
    c.setPeriodicBoxVectors(*box); c.setPositions(pos)
    out = []
    for s in range(NSTATES):
        set_state(c, s)
        st = c.getState(getEnergy=True, getForces=True)
        out.append((st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
                    np.array(st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer))))
    return out


if "full" in PARTS:
    CUR[0] = "full"
    t0 = time.time()
    stock = copy(system0)
    for i in reversed(range(stock.getNumForces())):
        if isinstance(stock.getForce(i), mm.MonteCarloBarostat):
            stock.removeForce(i)
    nat, omm = accel(stock, True), accel(stock, False)
    c_stock = ctx(stock, CUDA, "double"); c_nat = ctx(nat, CUDA, "mixed"); c_omm = ctx(omm, CUDA, "mixed")
    # snapshots: initial (minimized) + 3 from stock mixed-precision MD at state 5, 1500 steps (6 ps) apart
    md = copy(system0)
    integ = mm.LangevinMiddleIntegrator(298.15, 1.0, 0.004)
    c_md = mm.Context(md, integ, CUDA, {"Precision": "mixed"})
    c_md.setPeriodicBoxVectors(*state0.getPeriodicBoxVectors()); c_md.setPositions(state0.getPositions())
    set_state(c_md, 5)
    mm.LocalEnergyMinimizer.minimize(c_md, maxIterations=200)
    snaps = []
    for k in range(4):
        if k:
            integ.step(1500)
        st = c_md.getState(getPositions=True)
        snaps.append((st.getPositions(), st.getPeriodicBoxVectors()))
    del c_md
    Sarr = np.array(S)
    rows = []
    for k, (pos, box) in enumerate(snaps):
        rs_ = evaluate(c_stock, pos, box); rn = evaluate(c_nat, pos, box); ro = evaluate(c_omm, pos, box)
        for s in range(NSTATES):
            es, fs = rs_[s]; en, fn = rn[s]; eo, fo = ro[s]
            frms = lambda f: float(np.sqrt(np.mean(np.sum((f - fs) ** 2, axis=1)) / np.mean(np.sum(fs ** 2, axis=1))))
            rows.append(dict(snap=k, state=s, E_stock=es, dE_nat=en - es, dE_omm=eo - es,
                             ddU_nat=(en - es) - (rn[0][0] - rs_[0][0]), ddU_omm=(eo - es) - (ro[0][0] - rs_[0][0]),
                             nat_vs_omm=en - eo, frms_nat=frms(fn), frms_omm=frms(fo),
                             f_nat_vs_omm=float(np.sqrt(np.mean(np.sum((fn - fo) ** 2, axis=1)) / np.mean(np.sum(fo ** 2, axis=1)))),
                             f_hyb_nat_vs_omm=float(np.max(np.linalg.norm(fn[Sarr] - fo[Sarr], axis=1) /
                                                           np.maximum(np.linalg.norm(fo[Sarr], axis=1), 1.0)))))
    print(f"full System: {len(snaps)} snapshots x {NSTATES} states ({time.time() - t0:.0f} s)", flush=True)
    print(" snap state     E_stock(dbl)  E-E_stock: native   omm-softcore | dU(s)-dU(0) err: native  omm | native-omm  "
          "F relRMS: native  omm   native-vs-omm  hybrid-atom worst", flush=True)
    for r in rows:
        print(f" {r['snap']:4d} {r['state']:5d} {r['E_stock']:16.3f} {r['dE_nat']:12.3f} {r['dE_omm']:12.3f} | "
              f"{r['ddU_nat']:9.4f} {r['ddU_omm']:9.4f} | {r['nat_vs_omm']:9.4f} | {r['frms_nat']:.2e} {r['frms_omm']:.2e} "
              f"{r['f_nat_vs_omm']:.2e} {r['f_hyb_nat_vs_omm']:.2e}", flush=True)
    bad = [(r["snap"], r["state"], k) for r in rows for k, v in r.items() if not math.isfinite(v)]
    check("full all values finite", not bad, f"{len(bad)} non-finite entries" + (f", first {bad[0]}" if bad else ""))
    worst_dd = fmax(*(abs(r["ddU_nat"]) for r in rows)); worst_do = fmax(*(abs(r["ddU_omm"]) for r in rows))
    spread = fmax(*(abs(r["nat_vs_omm"] - rows[(r["snap"]) * NSTATES]["nat_vs_omm"]) for r in rows))
    check("full dU between states (native vs stock double)", worst_dd <= max(TOL["full_dU"]["floor"], TOL["full_dU"]["factor"] * worst_do),
          f"worst |dU error| native {worst_dd:.4f} kJ/mol, soft-core in OpenMM {worst_do:.4f}")
    check("full native vs OpenMM soft-core, lambda dependence", spread <= TOL["full_lambda_spread"]["value"],
          f"worst change of E_native - E_omm across states {spread:.4f} kJ/mol")
    check("full forces", fmax(*(r["frms_nat"] for r in rows)) <= TOL["full_forces"]["factor"] * fmax(*(r["frms_omm"] for r in rows)) + TOL["full_forces"]["absolute"],
          f"worst rel RMS vs stock: native {max(r['frms_nat'] for r in rows):.2e}, omm {max(r['frms_omm'] for r in rows):.2e}; "
          f"native vs omm {max(r['f_nat_vs_omm'] for r in rows):.2e}, hybrid atoms {max(r['f_hyb_nat_vs_omm'] for r in rows):.2e}")
    # the plugin's Reference kernel on the full System (double precision) vs its CUDA kernel, one snapshot, 3 states
    c_ref = ctx(nat, REF)
    pos, box = snaps[1]
    c_ref.setPeriodicBoxVectors(*box); c_ref.setPositions(pos); c_nat.setPeriodicBoxVectors(*box); c_nat.setPositions(pos)
    for s in (0, 3, 7):
        set_state(c_ref, s); set_state(c_nat, s)
        a_ = c_ref.getState(getEnergy=True, getForces=True); b_ = c_nat.getState(getEnergy=True, getForces=True)
        fa = np.array(a_.getForces(asNumpy=True)._value); fb = np.array(b_.getForces(asNumpy=True)._value)
        de = a_.getPotentialEnergy()._value - b_.getPotentialEnergy()._value
        rel = float(np.sqrt(np.mean(np.sum((fa - fb) ** 2, axis=1)) / np.mean(np.sum(fa ** 2, axis=1))))
        check(f"full Reference vs CUDA, state {s}", abs(de) < TOL["full_reference_cuda"]["energy"] and rel < TOL["full_reference_cuda"]["force"], f"dE {de:.4f} kJ/mol, force rel RMS {rel:.2e}")
    del c_ref, c_stock, c_nat, c_omm

# ------------------------------------------------------------------------------------------------------------------ dyn
if "dyn" in PARTS:
    CUR[0] = "dyn"
    import fastlmi
    nat, omm = accel(system0, True), accel(system0, False)
    for s in (2, 5, 8):
        integ = fastlmi.LangevinMiddleIntegrator(298.15 * unit.kelvin, 1.0 / unit.picosecond, 4.0 * unit.femtosecond)
        integ.setRandomNumberSeed(11 + s)
        c = mm.Context(nat, integ, CUDA, {"Precision": "mixed"}); co = ctx(omm, CUDA, "mixed")
        c.setPeriodicBoxVectors(*state0.getPeriodicBoxVectors()); c.setPositions(state0.getPositions())
        set_state(c, s); set_state(co, s)
        mm.LocalEnergyMinimizer.minimize(c, maxIterations=200)
        c.setVelocitiesToTemperature(298.15, 5)
        worst_e = worst_f = 0.0
        for k in range(8):
            integ.step(250)
            st = c.getState(getEnergy=True, getForces=True, getPositions=True)
            co.setPeriodicBoxVectors(*st.getPeriodicBoxVectors()); co.setPositions(st.getPositions())
            so = co.getState(getEnergy=True, getForces=True)
            fa = np.array(st.getForces(asNumpy=True)._value); fb = np.array(so.getForces(asNumpy=True)._value)
            worst_e = fmax(worst_e, abs(st.getPotentialEnergy()._value - so.getPotentialEnergy()._value))
            worst_f = fmax(worst_f, float(np.sqrt(np.mean(np.sum((fa - fb) ** 2, axis=1)) / np.mean(np.sum(fb ** 2, axis=1)))))
        t0 = time.time()
        integ.step(12500)   # 50 ps
        st = c.getState(getEnergy=True)
        e, ke = st.getPotentialEnergy()._value, st.getKineticEnergy()._value
        ndf = 3 * nat.getNumParticles() - nat.getNumConstraints()
        temp = 2 * ke / (ndf * 0.0083144626)
        check(f"dyn state {s}", worst_f < TOL["dyn"]["force"] and math.isfinite(e) and TOL["dyn"]["temperature_low"] < temp < TOL["dyn"]["temperature_high"],
              f"2000 steps vs OpenMM soft-core path: worst |dE| {worst_e:.4f} kJ/mol, force rel RMS {worst_f:.2e}; then 50 ps: "
              f"E {e:.1f} kJ/mol, T {temp:.1f} K ({time.time() - t0:.1f} s)")
        del c, co

# --------------------------------------------------------------------------------------------------------------- serial
if "serial" in PARTS:
    CUR[0] = "serial"
    nat = accel(system0, True)
    xml = mm.XmlSerializer.serialize(nat)
    back = mm.XmlSerializer.deserialize(xml)
    f1 = [f for f in nat.getForces() if isinstance(f, vroommnb.VroommNonbondedForce)][0]
    f2 = [f for f in back.getForces() if isinstance(f, vroommnb.VroommNonbondedForce)][0]
    same = (f2.usesHybridSoftcore() and f1.getHybridForm() == f2.getHybridForm() and f1.getHybridNumTypes() == f2.getHybridNumTypes()
            and list(f1.getAlchemicalGroup()) == list(f2.getAlchemicalGroup()) and list(f1.getHybridTypes()) == list(f2.getHybridTypes())
            and mm.XmlSerializer.serialize(back) == xml)
    es = []
    for s_ in (nat, back):
        c = ctx(s_, CUDA, "mixed")
        c.setPeriodicBoxVectors(*state0.getPeriodicBoxVectors()); c.setPositions(state0.getPositions()); set_state(c, 4)
        es.append(c.getState(getEnergy=True).getPotentialEnergy()._value)
        del c
    check("serial round trip", same and abs(es[0] - es[1]) <= TOL["serial"]["energy"] * abs(es[0]), f"parameters equal {same}, energies {es[0]:.4f} / {es[1]:.4f}; XML {len(xml) / 1e6:.1f} MB")

# -------------------------------------------------------------------------------------------------------------- offsets
if "offsets" in PARTS:
    CUR[0] = "offsets"
    import random
    nat = accel(system0, True)
    cs = {}
    for dev in ("1", "0"):
        os.environ["VROOMMNB_DEVICE_OFFSETS"] = dev
        c = ctx(nat, CUDA, "mixed")
        c.setPeriodicBoxVectors(*state0.getPeriodicBoxVectors()); c.setPositions(state0.getPositions())
        cs[dev] = c
    os.environ.pop("VROOMMNB_DEVICE_OFFSETS")
    order = list(range(NSTATES)) * 2
    random.Random(3).shuffle(order)
    worst_e = worst_f = 0.0
    for k, s_ in enumerate(order):
        res = []
        for dev, c in cs.items():
            set_state(c, s_)
            if k == len(order) // 2 and dev == "1":   # a full re-push in between (base charges unchanged)
                f = [f for f in nat.getForces() if isinstance(f, vroommnb.VroommNonbondedForce)][0]
                f.updateParametersInContext(c)
            st = c.getState(getEnergy=True, getForces=True)
            res.append((st.getPotentialEnergy()._value, np.array(st.getForces(asNumpy=True)._value)))
        (e1, f1), (e0, f0) = res
        worst_e = fmax(worst_e, abs(e1 - e0) / abs(e0))
        worst_f = fmax(worst_f, float(np.sqrt(np.mean(np.sum((f1 - f0) ** 2, axis=1)) / np.mean(np.sum(f0 ** 2, axis=1)))))
    # two Contexts differ by the CUDA kernels' run-to-run summation noise (float atomics; ~2e-8 relative on this System)
    check("offsets device vs host", worst_e < TOL["offsets"]["energy"] and worst_f < TOL["offsets"]["force"],
          f"{len(order)} state changes: worst rel |dE| {worst_e:.2e}, force rel RMS {worst_f:.2e}")
    del cs

for p_ in sorted(PARTS):
    if COUNTS[p_] <= 0:
        FAILS.append(f"{p_}: no checks executed")
        print(f"FAIL {p_}: no checks executed", flush=True)
print("FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED", flush=True)
sys.exit(1 if FAILS else 0)
