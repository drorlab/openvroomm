"""Alchemical interaction-group forces VroommNonbondedForce evaluates natively: soft-core LJ between an alchemical group and
its environment (setSoftcore), the group's intramolecular LJ (setIntraLJ), and the sterics force of OpenFE's (perses')
HybridTopologyFactory (setHybridSoftcore: Gapsys or Beutler soft-core, several interaction groups)."""
import math
import os

import openmm

from . import ljfit
from .limits import MAX_ALCH, MAX_TYPES
from .lj import _TABLE_EXPR, _table_ok


_NUM = r"[0-9.]+(?:[eE][-+]?[0-9]+)?"
# Beutler soft-core LJ from an acoef/bcoef type table (validate_fep.py's form): groups 1 lambda, 2 alpha (number or name)
_SOFT_TABLE = (r"^(\w+)\*4\*eps\*\(1/x\^2-1/x\);x=r\^6/sig6\+(" + _NUM + r"|\w+)\*\(1-\1\);"
               r"sig6=select\(step\(bb-1e-30\),aa/bb,1\);eps=select\(step\(bb-1e-30\),bb\*bb/\(4\*aa\),0\);"
               r"aa=acoef\(type1,type2\);bb=bcoef\(type1,type2\);?$")
# the same with per-particle sigma, epsilon and Lorentz-Berthelot rules (openmmtools-style): groups 1 lambda, 2 alpha
_SOFT_LB = (r"^(\w+)\*4\*epsilon\*x\*\(x-1\);x=1/\((" + _NUM + r"|\w+)\*\(1-\1\)\+\(r/sigma\)\^6\);"
            r"sigma=0\.5\*\(sigma1\+sigma2\);epsilon=sqrt\(epsilon1\*epsilon2\);?$")


def _switch_of(f, cutoff):
    """The force's switching distance in nm (the cutoff if it has no switch), or None if it is not in (0, cutoff]:
    VroommNonbondedForce refuses such a switch, so the force stays in OpenMM."""
    from openmm import unit
    sw = f.getSwitchingDistance().value_in_unit(unit.nanometer) if f.getUseSwitchingFunction() else cutoff
    return sw if 0 < sw <= cutoff + 1e-12 else None


def _binary_flags(f):
    """True if every particle's unique_old and unique_new are exactly 0 or 1 (the native class model merges anything else
    as a boolean, which the force's own expression does not: delta() and max() see the values)."""
    names = [f.getPerParticleParameterName(k) for k in range(f.getNumPerParticleParameters())]
    ko, kn = names.index("unique_old"), names.index("unique_new")
    for i in range(f.getNumParticles()):
        p = f.getParticleParameters(i)
        if p[ko] not in (0, 1) or p[kn] not in (0, 1):
            return False
    return True


def _group_force_ok(f, cutoff, group):
    from openmm import unit
    return (f.getForceGroup() == group and f.getNumInteractionGroups() == 1 and f.getNonbondedMethod() == openmm.CustomNonbondedForce.CutoffPeriodic
            and abs(f.getCutoffDistance().value_in_unit(unit.nanometer) - cutoff) < 1e-9 and not f.getUseLongRangeCorrection()
            and f.getNumEnergyParameterDerivatives() == 0 and f.getNumFunctions() == f.getNumTabulatedFunctions())


def _softcore_params(f):
    """(kind, lambda name, alpha name or '', alpha value, types, nt, sigma6, eps) for a recognized soft-core force, else None."""
    import re
    expr = f.getEnergyFunction().replace(" ", "").replace("\n", "")
    gnames = {f.getGlobalParameterName(k): f.getGlobalParameterDefaultValue(k) for k in range(f.getNumGlobalParameters())}
    for kind, pat in (("table", _SOFT_TABLE), ("lb", _SOFT_LB)):
        m = re.match(pat, expr)
        if not m:
            continue
        lam, a = m.group(1), m.group(2)
        if lam not in gnames or (not re.match(_NUM + "$", a) and a not in gnames):
            return None
        alpha_name, alpha = ("", float(a)) if re.match(_NUM + "$", a) else (a, gnames[a])
        n = f.getNumParticles()
        if kind == "table":
            names = [f.getPerParticleParameterName(k) for k in range(f.getNumPerParticleParameters())]
            tabs = {f.getTabulatedFunctionName(k): f.getTabulatedFunction(k) for k in range(f.getNumTabulatedFunctions())}
            if names != ["type"] or set(tabs) != {"acoef", "bcoef"} or any(not isinstance(t, openmm.Discrete2DFunction) for t in tabs.values()):
                return None
            nt, nt2, A = tabs["acoef"].getFunctionParameters()
            _, _, B = tabs["bcoef"].getFunctionParameters()
            if nt != nt2 or nt > MAX_TYPES:   # before any nt^2 table is built
                return None
            types = [int(f.getParticleParameters(i)[0]) for i in range(n)]
            sig6, eps = [], []
            for k in range(nt * nt):   # Discrete2DFunction index: x + nx*y, symmetric tables either way
                aa, bb = A[k], B[k]
                ok = bb >= 1e-30 and aa > 0
                sig6.append(aa / bb if ok else 1.0); eps.append(bb * bb / (4 * aa) if ok else 0.0)
            return kind, lam, alpha_name, alpha, types, nt, sig6, eps
        names = [f.getPerParticleParameterName(k) for k in range(f.getNumPerParticleParameters())]
        if sorted(names) != ["epsilon", "sigma"]:
            return None
        isg, iep = names.index("sigma"), names.index("epsilon")
        classes, types = {}, []
        for i in range(n):
            p = f.getParticleParameters(i)
            types.append(classes.setdefault((p[isg], p[iep]), len(classes)))
            if len(classes) > MAX_TYPES:   # stop before an nt^2 table is built
                return None
        keys = list(classes); nt = len(keys)
        if nt > MAX_TYPES:
            return None
        sig6, eps = [0.0] * nt * nt, [0.0] * nt * nt
        for x, (sa, ea) in enumerate(keys):
            for y, (sb, eb) in enumerate(keys):
                sig6[x * nt + y] = (0.5 * (sa + sb)) ** 6; eps[x * nt + y] = math.sqrt(max(ea * eb, 0.0))
        return kind, lam, alpha_name, alpha, types, nt, sig6, eps
    return None


def _check_softcore(f, S, T, types, nt, sig6, eps, alpha_name, alpha, lam):
    """Evaluate the force itself (Reference platform, two particles, no cutoff) for sample pairs, distances and lambdas
    against the native form; True if they agree."""
    import random
    rng = random.Random(1)
    pairs = {}
    for _ in range(4000):
        a, j = rng.choice(S), rng.choice(T)
        pairs.setdefault((types[a], types[j]), (a, j))
        if len(pairs) >= 24:
            break
    for (ta, tj), (a, j) in pairs.items():
        g = openmm.CustomNonbondedForce(f.getEnergyFunction())
        for k in range(f.getNumPerParticleParameters()):
            g.addPerParticleParameter(f.getPerParticleParameterName(k))
        for k in range(f.getNumGlobalParameters()):
            g.addGlobalParameter(f.getGlobalParameterName(k), f.getGlobalParameterDefaultValue(k))
        for k in range(f.getNumTabulatedFunctions()):
            g.addTabulatedFunction(f.getTabulatedFunctionName(k),
                                   openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(f.getTabulatedFunction(k))))
        g.addParticle(f.getParticleParameters(a)); g.addParticle(f.getParticleParameters(j))
        g.setNonbondedMethod(openmm.CustomNonbondedForce.NoCutoff)
        s = openmm.System(); s.addParticle(1.0); s.addParticle(1.0); s.addForce(g)
        ctx = openmm.Context(s, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))
        k = ta * nt + tj
        for lv in (1.0, 0.6, 0.2):
            ctx.setParameter(lam, lv)
            al = ctx.getParameter(alpha_name) if alpha_name else alpha
            for r in (0.15, 0.3, 0.45, 0.8):
                ctx.setPositions([openmm.Vec3(0, 0, 0), openmm.Vec3(r, 0, 0)])
                e_ref = ctx.getState(getEnergy=True).getPotentialEnergy()._value
                y = r ** 6 / sig6[k] + al * (1 - lv)
                e_nat = lv * 4 * eps[k] * (1 / y ** 2 - 1 / y) if eps[k] > 0 else 0.0
                if abs(e_ref - e_nat) > 1e-6 * max(1.0, abs(e_ref)):
                    return False
    return True


# OpenFE's HybridTopologyFactory sterics force (openfe/protocols/openmm_rfe/_rfe_utils/relative.py, _add_nonbonded_force_terms:
# "U_sterics;" + _nonbonded_custom(v2) + _nonbonded_custom_sterics_common() + _nonbonded_custom_mixing_rules()), whitespace
# removed. reff_sterics and lambda_alpha are unused in the Gapsys (softcore_LJ_v2, OpenFE's default) form.
_HYB_COMMON = ("epsilon=(1-lambda_sterics)*epsilonA+lambda_sterics*epsilonB;"
               "reff_sterics=sigma*((softcore_alpha*lambda_alpha+(r/sigma)^6))^(1/6);"
               "sigma=(1-lambda_sterics)*sigmaA+lambda_sterics*sigmaB;"
               "lambda_alpha=new_interaction*(1-lambda_sterics_insert)+old_interaction*lambda_sterics_delete;"
               "lambda_sterics=core_interaction*lambda_sterics_core+new_interaction*lambda_sterics_insert+old_interaction*lambda_sterics_delete;"
               "core_interaction=delta(unique_old1+unique_old2+unique_new1+unique_new2);new_interaction=max(unique_new1,unique_new2);"
               "old_interaction=max(unique_old1,unique_old2);"
               "epsilonA=sqrt(epsilonA1*epsilonA2);epsilonB=sqrt(epsilonB1*epsilonB2);sigmaA=0.5*(sigmaA1+sigmaA2);sigmaB=0.5*(sigmaB1+sigmaB2);")
_HYB_FORMS = {
    0: ("U_sterics;U_sterics=select(step(r-r_LJ),4*epsilon*x*(x-1.0),U_sterics_quad);"   # HybridGapsys
        "U_sterics_quad=Force*(((r-r_LJ)^2)/2-(r-r_LJ))+U_sterics_cut;"
        "U_sterics_cut=4*epsilon*((sigma/r_LJ)^6)*(((sigma/r_LJ)^6)-1.0);"
        "Force=-4*epsilon*((-12*sigma^12)/(r_LJ^13)+(6*sigma^6)/(r_LJ^7));"
        "x=(sigma/r)^6;"
        "r_LJ=softcore_alpha*((26/7)*(sigma^6)*lambda_sterics_deprecated)^(1/6);"
        "lambda_sterics_deprecated=new_interaction*(1.0-lambda_sterics_insert)+old_interaction*lambda_sterics_delete;" + _HYB_COMMON),
    1: "U_sterics;U_sterics=4*epsilon*x*(x-1.0);x=(sigma/reff_sterics)^6;" + _HYB_COMMON,   # HybridBeutler
}
_HYB_LAMBDAS = ("lambda_sterics_core", "lambda_sterics_insert", "lambda_sterics_delete")
_HYB_PARAMS = ["sigmaA", "epsilonA", "sigmaB", "epsilonB", "unique_old", "unique_new"]


def hybrid_form(f):
    """0 (Gapsys) or 1 (Beutler) if f is a HybridTopologyFactory sterics CustomNonbondedForce, else None (expression,
    parameter names and globals only; absorb_hybrid also checks the groups and the energies)."""
    if not isinstance(f, openmm.CustomNonbondedForce):
        return None
    expr = f.getEnergyFunction().replace(" ", "").replace("\n", "")
    form = next((k for k, e in _HYB_FORMS.items() if e == expr), None)
    if form is None:
        return None
    names = [f.getPerParticleParameterName(k) for k in range(f.getNumPerParticleParameters())]
    globs = {f.getGlobalParameterName(k) for k in range(f.getNumGlobalParameters())}
    if sorted(names) != sorted(_HYB_PARAMS) or not set(_HYB_LAMBDAS) | {"softcore_alpha"} <= globs:
        return None
    return form


def hybrid_energy(form, pa, pb, lam, alpha, r):
    """The HybridTopologyFactory sterics energy of one pair (setHybridSoftcore's definition, double precision).
    pa, pb: (sigmaA, epsilonA, sigmaB, epsilonB, unique_old, unique_new); lam: (core, insert, delete)."""
    o = 1.0 if (pa[4] or pb[4]) else 0.0
    w = 1.0 if (pa[5] or pb[5]) else 0.0
    c = 1.0 if not (o or w) else 0.0
    ls = c * lam[0] + w * lam[1] + o * lam[2]
    la = w * (1 - lam[1]) + o * lam[2]
    eps = (1 - ls) * math.sqrt(pa[1] * pb[1]) + ls * math.sqrt(pa[3] * pb[3])
    sig = (1 - ls) * 0.5 * (pa[0] + pb[0]) + ls * 0.5 * (pa[2] + pb[2])
    if eps == 0:
        return 0.0
    if form == 0:
        rlj = alpha * (26 / 7 * sig ** 6 * la) ** (1 / 6) if la > 0 else 0.0
        if r < rlj:
            y = (sig / rlj) ** 6
            F = 4 * eps * (12 * y * y - 6 * y) / rlj
            return F * ((r - rlj) ** 2 / 2 - (r - rlj)) + 4 * eps * y * (y - 1)
        x = (sig / r) ** 6
        return 4 * eps * x * (x - 1)
    x = 1 / (alpha * la + (r / sig) ** 6)
    return 4 * eps * x * (x - 1)


def _hybrid_groups(f):
    """(S, T, SS-excluded pairs, ST-excluded pairs) if the interaction groups pair every (S, T) and some (S, S) pairs, each
    pair in exactly one group, and nothing in T with T; S = the flagged particles and every particle of a group that pairs
    a set with itself. Else None."""
    import numpy as np
    n = f.getNumParticles()
    names = [f.getPerParticleParameterName(k) for k in range(f.getNumPerParticleParameters())]
    ko, kn = names.index("unique_old"), names.index("unique_new")
    groups = [tuple(set(x) for x in f.getInteractionGroupParameters(g)) for g in range(f.getNumInteractionGroups())]
    if not groups:
        return None
    S = set()
    for i in range(n):
        p = f.getParticleParameters(i)
        if p[ko] != 0 or p[kn] != 0:
            S.add(i)
    for a, b in groups:
        if a & b:
            S |= a | b
    U = set().union(*[a | b for a, b in groups])
    T = U - S
    if not S or len(S) > MAX_ALCH:
        return None
    Sl, Tl = sorted(S), sorted(T)
    ss = set()
    partners = {x: [] for x in Sl}   # the T sets each S particle is paired with
    for a, b in groups:
        aS, bS = a <= S, b <= S
        if not (aS or a <= T) or not (bS or b <= T) or (not aS and not bS):
            return None
        if aS and bS:   # (S, S): each unordered pair once per group, never in two groups
            pairs = {(min(x, y), max(x, y)) for x in a for y in b if x != y}
            if pairs & ss:
                return None
            ss |= pairs
        else:
            s_set, t_set = (a, b) if aS else (b, a)
            arr = np.fromiter(t_set, dtype=np.int64, count=len(t_set))
            for x in s_set:
                partners[x].append(arr)
    mark = np.zeros(n, dtype=np.int8)
    tl = np.asarray(Tl, dtype=np.int64)
    for x in Sl:   # every (x, T) pair exactly once: the sizes add up to |T| and the union is T
        if sum(len(arr) for arr in partners[x]) != len(Tl):
            return None
        mark[:] = 0
        for arr in partners[x]:
            mark[arr] = 1
        if len(Tl) and not mark[tl].all():
            return None
    excl = {tuple(sorted(f.getExclusionParticles(k))) for k in range(f.getNumExclusions())}
    ss_excl = [(x, y) for i, x in enumerate(Sl) for y in Sl[i + 1:] if (x, y) not in ss or (x, y) in excl]
    st_excl = [(x, y) for (x, y) in excl if (x in S) != (y in S) and (x in T or y in T)]
    return Sl, Tl, ss_excl, st_excl


def _check_hybrid(f, form, S, T, ss_excl, alpha_value):
    """Evaluate the force itself (Reference platform, two particles, no cutoff) for sample pairs of every class present,
    at several lambda states and distances on both sides of r_LJ, against hybrid_energy and its derivative."""
    import random
    names = [f.getPerParticleParameterName(k) for k in range(f.getNumPerParticleParameters())]
    order = [names.index(x) for x in _HYB_PARAMS]
    P = lambda i: [f.getParticleParameters(i)[k] for k in order]
    flag = lambda i: (1 if P(i)[4] else 0) | (2 if P(i)[5] else 0)
    rng = random.Random(1)
    excluded = set(ss_excl)
    samples = {}
    PS = {a: P(a) for a in S}
    for a in S:   # every (class, parameters) combination within S, and (S particle, a few environment particles)
        for b in S:
            if a < b and (a, b) not in excluded:
                samples.setdefault((flag(a), flag(b), tuple(PS[a][:4]), tuple(PS[b][:4])), (a, b))
        for j in rng.sample(T, min(4, len(T))):
            samples.setdefault((flag(a), 0, tuple(PS[a][:4]), tuple(P(j)[:4])), (a, j))
    byclass = {}
    for key, pr in samples.items():   # up to 8 per (flags, flags) class
        byclass.setdefault(key[:2], []).append(pr)
    pairs = []
    for prs in byclass.values():
        rng.shuffle(prs)
        pairs += prs[:8]
    lams = [(0, 0, 0), (1, 1, 1), (0.5, 1, 0), (0.3, 0.6, 0), (0.7, 1, 0.4), (0.9, 1, 0.8), (0.1, 0.2, 0), (0.05, 0.02, 0.01),
            (0.6, 0.95, 0.03)]
    for (a, j) in pairs:
        g = openmm.CustomNonbondedForce(f.getEnergyFunction())
        for k in range(f.getNumPerParticleParameters()):
            g.addPerParticleParameter(f.getPerParticleParameterName(k))
        for k in range(f.getNumGlobalParameters()):
            g.addGlobalParameter(f.getGlobalParameterName(k), f.getGlobalParameterDefaultValue(k))
        g.addParticle(f.getParticleParameters(a)); g.addParticle(f.getParticleParameters(j))
        g.setNonbondedMethod(openmm.CustomNonbondedForce.NoCutoff)
        s = openmm.System(); s.addParticle(1.0); s.addParticle(1.0); s.addForce(g)
        ctx = openmm.Context(s, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))
        pa, pj = P(a), P(j)
        sig = max(pa[0], pa[2], pj[0], pj[2])
        for lv in lams:
            for name, v in zip(_HYB_LAMBDAS, lv):
                ctx.setParameter(name, v)
            for r in [x * sig for x in (0.25, 0.5, 0.8, 0.95, 1.05, 1.2, 1.6, 2.5)]:
                ctx.setPositions([openmm.Vec3(0, 0, 0), openmm.Vec3(r, 0, 0)])
                st = ctx.getState(getEnergy=True, getForces=True)
                e_ref = st.getPotentialEnergy()._value
                f_ref = st.getForces()._value[1][0]
                e_nat = hybrid_energy(form, pa, pj, lv, alpha_value, r)
                h = 1e-6 * r
                f_nat = -(hybrid_energy(form, pa, pj, lv, alpha_value, r + h) - hybrid_energy(form, pa, pj, lv, alpha_value, r - h)) / (2 * h)
                if abs(e_ref - e_nat) > 1e-6 * max(1.0, abs(e_ref)) or abs(f_ref - f_nat) > 1e-4 * max(1.0, abs(f_ref)):
                    return False
    return True


def absorb_hybrid(system, force, cutoff, i, f):
    """The HybridTopologyFactory sterics force f (system force i) -> force.setHybridSoftcore, if its form, groups and a
    numerical check against OpenMM's Reference platform agree. Returns [i] or []."""
    from openmm import unit
    form = hybrid_form(f)
    if form is None or os.environ.get("VROOMMNB_HYBRID_SOFTCORE") == "0":
        return []
    if (f.getNonbondedMethod() != openmm.CustomNonbondedForce.CutoffPeriodic
            or abs(f.getCutoffDistance().value_in_unit(unit.nanometer) - cutoff) > 1e-9 or f.getUseLongRangeCorrection()
            or f.getNumEnergyParameterDerivatives() or f.getNumFunctions() or getattr(f, "getNumComputedValues", lambda: 0)()
            or f.getForceGroup() != force.getForceGroup()):
        return []
    sw = _switch_of(f, cutoff)
    if sw is None or not _binary_flags(f):   # a zero switch or non-0/1 flags: left in OpenMM
        return []
    grp = _hybrid_groups(f)
    if grp is None:
        return []
    S, T, ss_excl, st_excl = grp
    gdef = {f.getGlobalParameterName(k): f.getGlobalParameterDefaultValue(k) for k in range(f.getNumGlobalParameters())}
    if not _check_hybrid(f, form, S, T, ss_excl, gdef["softcore_alpha"]):
        return []
    names = [f.getPerParticleParameterName(k) for k in range(f.getNumPerParticleParameters())]
    order = [names.index(x) for x in _HYB_PARAMS]
    classes, types = {}, []
    member = set(S) | set(T)
    for p in range(f.getNumParticles()):
        if p not in member:
            types.append(0)
            continue
        v = f.getParticleParameters(p)
        key = (v[order[0]], v[order[1]], v[order[2]], v[order[3]], (1 if v[order[4]] else 0) | (2 if v[order[5]] else 0))
        types.append(classes.setdefault(key, len(classes)))
    if not classes:
        return []
    keys = list(classes)
    known = {force.getGlobalParameterName(k) for k in range(force.getNumGlobalParameters())}
    for name, value in gdef.items():
        if name not in known:
            force.addGlobalParameter(name, value)
    force.setHybridSoftcore(form, *_HYB_LAMBDAS, "softcore_alpha", gdef["softcore_alpha"], S, T, len(keys), types,
                            [k[0] for k in keys], [k[1] for k in keys], [k[2] for k in keys], [k[3] for k in keys],
                            [k[4] for k in keys], sw)
    for a, b in ss_excl + st_excl:
        force.addHybridExclusion(a, b)
    return [i]


def absorb_alchemical(system, force, cutoff, main_ci):
    """Alchemical (S, T) soft-core and (S, S) intramolecular LJ CustomNonbondedForces -> VroommNonbondedForce (setSoftcore,
    setIntraLJ), or OpenFE's hybrid-topology sterics force (setHybridSoftcore). Returns the absorbed force indices;
    anything unrecognized stays in OpenMM. VROOMMNB_SOFTCORE=0: none; VROOMMNB_HYBRID_SOFTCORE=0: not the hybrid one."""
    from openmm import unit
    if os.environ.get("VROOMMNB_SOFTCORE") == "0":
        return []
    for i, f in enumerate(system.getForces()):   # OpenFE's hybrid topology: one sterics force with all alchemical pairs
        if i != main_ci and hybrid_form(f) is not None:
            return absorb_hybrid(system, force, cutoff, i, f)
    soft = intra = None
    for i, f in enumerate(system.getForces()):
        if i == main_ci or not isinstance(f, openmm.CustomNonbondedForce) or not _group_force_ok(f, cutoff, force.getForceGroup()):
            continue
        S, T = (sorted(set(x)) for x in f.getInteractionGroupParameters(0))
        if S == T:
            if intra is None:
                if f.getEnergyFunction().replace(" ", "") == _TABLE_EXPR:
                    if not _table_ok(f):   # one parameter named type, square symmetric Discrete2D tables, exact integer types
                        continue
                    tab = {f.getTabulatedFunctionName(k): f.getTabulatedFunction(k).getFunctionParameters()
                           for k in range(f.getNumTabulatedFunctions())}
                    if tab["acoef"][0] > MAX_TYPES or _switch_of(f, cutoff) is None:
                        continue
                    lj = ([int(f.getParticleParameters(p)[0]) for p in range(f.getNumParticles())], tab["acoef"][0],
                          list(tab["acoef"][2]), list(tab["bcoef"][2]))
                else:
                    if _switch_of(f, cutoff) is None:
                        continue
                    try:
                        lj = ljfit.fit_custom_lj(f)
                    except ljfit.NotLJ:
                        continue
                intra = (i, f, S, lj)
            continue
        if set(S) & set(T):
            continue
        p = _softcore_params(f)
        if p is None or _switch_of(f, cutoff) is None:
            continue
        if len(S) > len(T):   # the alchemical group is the small one
            S, T = T, S
        if soft is None:
            soft = (i, f, S, T, p)
    S = soft[2] if soft is not None else (intra[2] if intra is not None else None)
    if S is None or len(S) > MAX_ALCH:
        return []
    absorbed = []
    if soft is not None:
        i, f, _, T, (kind, lam, alpha_name, alpha, types, nt, sig6, eps) = soft
        if _check_softcore(f, S, T, types, nt, sig6, eps, alpha_name, alpha, lam):
            known = {force.getGlobalParameterName(k) for k in range(force.getNumGlobalParameters())}
            for k in range(f.getNumGlobalParameters()):
                if f.getGlobalParameterName(k) not in known:
                    force.addGlobalParameter(f.getGlobalParameterName(k), f.getGlobalParameterDefaultValue(k))
            sw = _switch_of(f, cutoff)
            force.setSoftcore(lam, alpha_name, alpha, S, T, nt, types, sig6, eps, sw)
            for k in range(f.getNumExclusions()):
                force.addSoftcoreExclusion(*f.getExclusionParticles(k))
            absorbed.append(i)
    if intra is not None and intra[2] == S:
        i, f, _, (types, nt, A, B) = intra
        sw = _switch_of(f, cutoff)
        force.setIntraLJ(S, nt, list(types), list(A), list(B), sw)
        for k in range(f.getNumExclusions()):
            force.addIntraExclusion(*f.getExclusionParticles(k))
        absorbed.append(i)
    return absorbed
