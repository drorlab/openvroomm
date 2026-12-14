"""One-call acceleration of an OpenMM System / Simulation with VroommNonbondedForce + FastLMI.

    import vroommnb
    print(vroommnb.check(system))                       # what would be converted, and why not
    system, integrator = vroommnb.accelerate(system, integrator, box=state)
    # or, for an existing app.Simulation (positions, velocities, box and parameters are carried over):
    simulation = vroommnb.accelerate_simulation(simulation)

accelerate() converts NonbondedForce + LJ (CHARMM table / any 12-6 CustomNonbondedForce / AMBER
NonbondedForce LJ) into one VroommNonbondedForce with prolate splitting and its own PME, folds 1-4 LJ bond
forces into its exceptions, and replaces a LangevinMiddleIntegrator by FastLMI's fused one, which takes over the
CMMotionRemover (at most every COM_MIN_INTERVAL steps) and the integration force groups. Anything it cannot handle raises UnsupportedSystem with
the reasons, and leaves the System as it was.
"""
import math
import os
import warnings

import openmm as mm
from openmm import unit

from . import ljfit
from .alchemical import _softcore_params, hybrid_form
from .convert import _box_vectors, convert_charmm, convert_charmm_prolate, foldable_14
from .limits import FAST_KERNEL_MAX_TYPES, MAX_TYPES
from .lj import _TABLE_EXPR, UnsupportedSystem, lj_from_custom, lj_from_nonbonded, main_lj_force


class PerformanceWarning(UserWarning):
    """accelerate() converted the System, but something will make it slower than the usual speedup (filter with
    warnings.simplefilter("ignore", vroommnb.PerformanceWarning))."""


class Report:
    def __init__(self):
        self.ok, self.notes, self.problems, self.slow = True, [], [], []

    def note(self, msg):
        self.notes.append(msg)

    def problem(self, msg):
        self.ok = False
        self.problems.append(msg)

    def __str__(self):
        lines = ["VroommNonbondedForce conversion: " + ("supported" if self.ok else "NOT supported")]
        lines += ["  - " + n for n in self.notes]
        lines += ["  ! " + p for p in self.problems]
        return "\n".join(lines)


def _state_has_positions(state):
    try:
        state.getPositions()
        return True
    except Exception:
        return False


def _box_from(box):
    if box is None:
        return None
    if isinstance(box, mm.State):
        box = box.getPeriodicBoxVectors()
    if unit.is_quantity(box):
        box = box.value_in_unit(unit.nanometer)
    box = [x.value_in_unit(unit.nanometer) if unit.is_quantity(x) else x for x in box]
    if all(isinstance(x, (int, float)) for x in box):   # (Lx, Ly, Lz)
        if len(box) != 3:
            raise ValueError("box must be three box vectors or (Lx, Ly, Lz)")
        return [[float(box[0]), 0.0, 0.0], [0.0, float(box[1]), 0.0], [0.0, 0.0, float(box[2])]]
    return [[float(x.value_in_unit(unit.nanometer)) if unit.is_quantity(x) else float(x) for x in v] for v in box]


MIN_STRICT_SKIN = 0.15   # nm: the smallest outer skin the kernel shrinks strict lists to in a small box (inner 0.1 + 0.05)


def _stencil_fits(lx, ly, rc, skin, fixed=False):
    """The CUDA kernel's column-grid rule (setupGrid): its xy stencil, 2 ceil(reach / column) + 1 columns, must fit in the
    grid. reach = cutoff + the outer skin with two-level lists (strict ones below 1.1 nm; fixed-interval ones, fixed=True,
    at any cutoff), else the cutoff (the per-step search strict lists use from 1.1 nm)."""
    colw = max(0.6, rc) if rc <= 0.8 + 1e-6 else 0.6
    nx, ny = max(5, math.floor(lx / colw)), max(5, math.floor(ly / colw))
    reach = rc + (skin if rc < 1.1 or fixed else 0.0)
    R = math.ceil(reach / min(lx / nx, ly / ny) - 1e-9)
    return 2 * R + 1 <= min(nx, ny)


def check(system, box=None):
    """Report on whether (and how) the System would be converted, under the conditions the converter enforces. box: the
    State or box vectors accelerate(box=) is given (default: the System's default box). Does not modify the System."""
    r = Report()
    nbs = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
    if len(nbs) != 1:
        r.problem(f"expected exactly one NonbondedForce, found {len(nbs)}")
        return r
    nb = nbs[0]
    method = nb.getNonbondedMethod()
    if method not in (mm.NonbondedForce.PME, mm.NonbondedForce.Ewald):
        r.problem("electrostatics must be PME or Ewald (found method %d)" % method)
    if method == mm.NonbondedForce.LJPME:
        r.problem("LJ-PME is not supported")
    if not nb.getIncludeDirectSpace():
        r.problem("NonbondedForce with setIncludeDirectSpace(False) is not supported")
    if nb.getReciprocalSpaceForceGroup() not in (-1, nb.getForceGroup()):
        r.problem("NonbondedForce with a reciprocal-space force group different from its own group is not supported "
                  "(VroommNonbondedForce computes both in one group)")
    if nb.getExceptionsUsePeriodicBoundaryConditions():
        r.problem("exceptions with periodic boundary conditions are not supported")
    for k in range(nb.getNumExceptionParameterOffsets()):
        _, e, cs, ss, es = nb.getExceptionParameterOffset(k)
        if es != 0 or (ss != 0 and nb.getExceptionParameters(e)[4].value_in_unit(unit.kilojoule_per_mole) != 0):
            r.problem("exception sigma/epsilon offsets are not supported")
            break
    rc = nb.getCutoffDistance().value_in_unit(unit.nanometer)
    r.note(f"NonbondedForce: PME, cutoff {rc:.3f} nm, {nb.getNumExceptions()} exceptions, "
           f"dispersion correction {'on' if nb.getUseDispersionCorrection() else 'off'}")
    for k in range(nb.getNumParticleParameterOffsets()):
        if any(nb.getParticleParameterOffset(k)[3:]):
            r.problem("sigma/epsilon parameter offsets on the NonbondedForce are not supported")
            break
    if nb.getNumParticleParameterOffsets():
        r.note(f"alchemical charge offsets: {nb.getNumParticleParameterOffsets()} (driven by "
               f"{[nb.getGlobalParameterName(i) for i in range(nb.getNumGlobalParameters())]})")
    main = main_lj_force(system, nb)   # the force the converter takes LJ from (None: the NonbondedForce)
    main_i = main[1] if main is not None else None
    for i, f in enumerate(system.getForces()):
        if i == main_i or not isinstance(f, mm.CustomNonbondedForce):
            continue
        if hybrid_form(f) is not None:
            r.note(f"CustomNonbondedForce '{f.getName()}': OpenFE hybrid-topology soft-core LJ "
                   f"({'Gapsys' if hybrid_form(f) == 0 else 'Beutler'}, {f.getNumInteractionGroups()} interaction groups), "
                   f"evaluated natively by VroommNonbondedForce (if its group and numeric checks pass; "
                   f"VROOMMNB_HYBRID_SOFTCORE=0 keeps it in OpenMM)")
            continue
        if f.getEnergyFunction().replace(" ", "") == _TABLE_EXPR:
            lj = True
        else:
            try:
                ljfit.fit_custom_lj(f)
                lj = True
            except ljfit.NotLJ as e:
                lj, why = False, e
        if lj:
            r.note(f"CustomNonbondedForce '{f.getName()}': interaction-group LJ, evaluated natively by VroommNonbondedForce as "
                   f"intramolecular LJ if its group is the alchemical group, else it stays in OpenMM")
        elif f.getNumInteractionGroups() == 1 and _softcore_params(f) is not None:
            r.note(f"CustomNonbondedForce '{f.getName()}': alchemical soft-core LJ, evaluated natively by "
                   f"VroommNonbondedForce (if its numeric check passes; VROOMMNB_SOFTCORE=0 keeps it in OpenMM)")
        else:
            r.note(f"CustomNonbondedForce '{f.getName()}' stays in OpenMM ({why}); it keeps its own neighbour list")
    if main is not None:
        f = system.getForce(main_i)
        kind = "LJ table (acoef/bcoef)" if main[2] is None else "12-6 LJ (fitted per parameter set)"
        r.note(f"LJ from CustomNonbondedForce '{f.getName()}': {kind}; switch "
               f"{'%.3f nm' % f.getSwitchingDistance().value_in_unit(unit.nanometer) if f.getUseSwitchingFunction() else 'off'}"
               f"{', long-range correction' if f.getUseLongRangeCorrection() else ''}")
        if f.getNumInteractionGroups() > 1:
            r.problem("the LJ CustomNonbondedForce has more than one interaction group")
        if abs(f.getCutoffDistance().value_in_unit(unit.nanometer) - rc) >= 1e-9:
            r.problem("the LJ force's cutoff differs from the NonbondedForce's")
        excl = {tuple(sorted(f.getExclusionParticles(k))) for k in range(f.getNumExclusions())}
        exc = {tuple(sorted(nb.getExceptionParameters(k)[:2])) for k in range(nb.getNumExceptions())}
        if excl != exc:
            r.problem("the LJ force's exclusions differ from the NonbondedForce exceptions")
    else:
        r.note("LJ from the NonbondedForce (Lorentz-Berthelot)")
    if r.ok:
        try:
            lj = lj_from_custom(system, nb, main_i, main[2]) if main is not None else lj_from_nonbonded(system, nb)
        except UnsupportedSystem as e:
            r.problem(f"LJ tables: {e}")
        else:
            nt = lj.num_types
            if nt > MAX_TYPES:
                r.problem(f"{nt} LJ types (VroommNonbondedForce supports at most {MAX_TYPES})")
            elif nt > FAST_KERNEL_MAX_TYPES:
                r.note(f"{nt} LJ types: more than {FAST_KERNEL_MAX_TYPES} use the sub-chunk kernel "
                       f"(per-step search, no tile lists; slower)")
                r.slow.append(f"{nt} LJ types: more than {FAST_KERNEL_MAX_TYPES} use the slower sub-chunk pair kernel "
                              f"(per-step search, no tile lists)")
            else:
                r.note(f"{nt} LJ types")
    exc_index = {tuple(sorted(nb.getExceptionParameters(k)[:2])): k for k in range(nb.getNumExceptions())}
    refused_14 = []
    for fi, terms in foldable_14(system, exc_index, refused_14):
        r.note(f"CustomBondForce '{system.getForce(fi).getName()}' ({len(terms)} 12-6 terms) folded into the exceptions")
    for fi, why in refused_14:
        r.note(f"CustomBondForce '{system.getForce(fi).getName()}' stays in OpenMM ({why})")
    vecs = _box_from(box)
    if vecs is None:
        vecs = [[float(x) for x in v.value_in_unit(unit.nanometer)] for v in system.getDefaultPeriodicBoxVectors()]
    try:
        vecs = _box_vectors(vecs)
    except ValueError as e:
        r.problem(f"box: {e}")
    else:
        tilt = vecs[1][0] != 0 or vecs[2][0] != 0 or vecs[2][1] != 0
        r.note("box: " + ("triclinic (reduced form)" if tilt else "rectangular"))
        width = min(vecs[0][0], vecs[1][1], vecs[2][2])
        if width < 3 * rc:
            r.problem(f"box narrower ({width:.2f} nm) than three cutoffs")
        elif not tilt and not _stencil_fits(vecs[0][0], vecs[1][1], rc, MIN_STRICT_SKIN):   # rectangular search only
            r.problem(f"box too small for the pair search's column grid at a {rc:.2f} nm cutoff")
    if any(system.isVirtualSite(i) for i in range(system.getNumParticles())):
        r.note("virtual sites present: untested")
    others = sorted({type(f).__name__ for f in system.getForces()
                     if not isinstance(f, (mm.NonbondedForce, mm.CustomNonbondedForce, mm.CMMotionRemover))})
    r.note("unchanged forces: " + ", ".join(others))
    return r


def _constraint_leftovers(system):
    """Number of constraints FastLMI's GPU solvers cannot take (they would need CCMA, which it does not have), by a port
    of fastlmi's ConstraintClusters.hpp findConstraintClusters: SETTLE triangles, then stars of one centre with one to
    three outer atoms of one length and mass; everything else is left over."""
    import numpy as np
    f64 = np.float64
    n = system.getNumParticles()
    mass = [system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(n)]
    edges = []
    for k in range(system.getNumConstraints()):
        a, b, d = system.getConstraintParameters(k)
        if mass[a] == 0.0 and mass[b] == 0.0:
            continue
        edges.append((a, b, d.value_in_unit(unit.nanometer) if unit.is_quantity(d) else float(d)))
    if not edges:
        return 0
    degree = [0] * n
    of_atom = [[] for _ in range(n)]
    for k, (a, b, _) in enumerate(edges):
        degree[a] += 1; degree[b] += 1
        of_atom[a].append(k); of_atom[b].append(k)
    taken = [False] * n
    def other(e, atom):
        return edges[e][1] if edges[e][0] == atom else edges[e][0]
    f32 = np.float32
    for p in range(n):
        if degree[p] != 2:
            continue
        e1, e2 = of_atom[p]
        q, r = other(e1, p), other(e2, p)
        lpq, lpr = edges[e1][2], edges[e2][2]
        if q == r or q == p or r == p or q < p or r < p or degree[q] != 2 or degree[r] != 2:
            continue
        eqr = -1
        for e in of_atom[q]:
            if e != e1 and other(e, q) == r:
                eqr = e
        if eqr < 0:
            continue
        if q > r:
            q, r = r, q; lpq, lpr = lpr, lpq
        fpq, fpr, fqr = f32(lpq), f32(lpr), f32(edges[eqr][2])
        if fpq == fpr or fpq == fqr or fpr == fqr:
            taken[p] = taken[q] = taken[r] = True
    stars = {}   # central -> [usable, central 1/m, outer atoms, last length, last outer 1/m]
    spoiled = [False] * n
    def abandon(central):
        stars[central][0] = False
        pending = [central]
        while pending:
            key = pending.pop()
            spoiled[key] = True
            for a in stars[key][2]:
                spoiled[a] = True
            for a in stars[key][2]:
                if a in stars and stars[a][0]:
                    stars[a][0] = False
                    pending.append(a)
    with np.errstate(all="ignore"):
        for a, b, length in edges:
            if taken[a]:
                continue
            if degree[a] > 1: central, outer = a, b
            elif degree[b] > 1: central, outer = b, a
            elif a < b: central, outer = a, b
            else: central, outer = b, a
            if central not in stars:
                stars[central] = [True, f64(1.0) / f64(mass[central]), [], 0.0, 0.0]
            st = stars[central]
            oim = f64(1.0) / f64(mass[outer])
            mismatch = bool(st[2]) and (abs(f64(length) - f64(st[3])) / f64(st[3]) > 1e-8 or
                                        abs(oim - st[4]) / st[4] > 1e-8)
            if len(st[2]) >= 3 or mismatch:
                st[0] = False
            else:
                st[2].append(outer); st[3] = length; st[4] = oim
            if degree[outer] != 1 or spoiled[a] or spoiled[b]:
                abandon(central)
                if outer in stars and stars[outer][0]:
                    abandon(outer)
    for central, st in sorted(stars.items()):
        if not st[0] or spoiled[central] or len(st[2]) != degree[central] or any(spoiled[a] for a in st[2]):
            continue
        taken[central] = True
        for a in st[2]:
            taken[a] = True
    return sum(1 for a, _, _ in edges if not taken[a])


DEFAULT_LIST_TOLERANCE = 0.005   # kJ/mol/ps per atom, GROMACS's default verlet-buffer-tolerance


LIST_MODEL_VERSION = 6   # bump when listbuffer's model (or the kernel it models) changes


# A CMMotionRemover only stops slow drift of the center of mass (thermostat noise adds momentum), so FastLMI removes it
# at most every 100 steps, GROMACS's default nstcomm: every step (OpenMM's default frequency 1) costs two kernels per step,
# 2-4% of MD on 67-71k atoms, for no physical difference under a thermostat
COM_MIN_INTERVAL = 100
BAROSTAT_BOX_MARGIN = 0.05   # fixed-interval skins must fit a box this much smaller per axis when a barostat is present
_BAROSTATS = (mm.MonteCarloBarostat, mm.MonteCarloAnisotropicBarostat, mm.MonteCarloMembraneBarostat,
              mm.MonteCarloFlexibleBarostat)


def _com_plan(system):
    """(FastLMI's comFrequency, warning text or None) for a System whose CMMotionRemover FastLMI's integrator replaces: the
    System's (most frequent) frequency, at most every COM_MIN_INTERVAL steps; 0 when the System has no remover."""
    com = [f.getFrequency() for f in system.getForces() if isinstance(f, mm.CMMotionRemover)]
    note = None
    if com and min(com) < COM_MIN_INTERVAL:
        note = (f"the System's CMMotionRemover removes the center-of-mass motion every {min(com)} step(s); "
                f"FastLMI's integrator does it every {COM_MIN_INTERVAL} steps instead (GROMACS's default). "
                f"Under a thermostat the removal only stops a slow drift of the center of mass, and doing it "
                f"every step costs 2-4% of MD speed. To keep the System's interval: "
                f"integrator.setComFrequency({min(com)}) on the returned integrator")
    return (max(min(com), COM_MIN_INTERVAL) if com else 0), note


def _fitting_skins(system, vecs, rc):
    """The estimator's candidate outer skins (listbuffer.DEFAULT_SKINS) whose stencil fits the column grid: of the box,
    and with a barostat of a box BAROSTAT_BOX_MARGIN smaller per axis, so the fixed intervals chosen for that skin stay
    valid as the box fluctuates (the kernel switches a force to strict lists if the box still shrinks past it). Tilted
    boxes search images without the stencil: every skin."""
    from .listbuffer import DEFAULT_SKINS
    if vecs is None or any(abs(float(vecs[i][j])) > 0 for i, j in ((1, 0), (2, 0), (2, 1))):
        return tuple(DEFAULT_SKINS)
    shrink = 1 - BAROSTAT_BOX_MARGIN if any(isinstance(f, _BAROSTATS) for f in system.getForces()) else 1.0
    lx, ly = float(vecs[0][0]) * shrink, float(vecs[1][1]) * shrink
    return tuple(sk for sk in DEFAULT_SKINS if _stencil_fits(lx, ly, rc, sk, fixed=True))


def _list_cache_path(stock_xml, T, dt, tolerance, vecs, c=10.0, n_offsets=0, skins=None, geometry=""):
    """Where a chosen fixed-interval setting is cached: keyed by the stock System, temperature, step size, tolerance
    and box volume (to 1%, relative), the prolate c, the number of charge offsets, the constraint-group geometry digest
    (listbuffer.geometry_digest) and the estimator version. VROOMMNB_LIST_CACHE=0 disables the cache; VROOMMNB_LIST_CACHE_DIR moves it."""
    import hashlib
    if os.environ.get("VROOMMNB_LIST_CACHE", "1") == "0":
        return None
    vol = 0.0
    if vecs is not None:
        vol = vecs[0][0] * vecs[1][1] * vecs[2][2]
    h = hashlib.sha256(stock_xml.encode())
    # the estimator's version and the volume to 1% (relative): a change to the model must not reuse old choices
    h.update(f"model {LIST_MODEL_VERSION} {T:.3f} {dt:.6f} {tolerance:.6g} {round(math.log(vol) / 0.01) if vol > 0 else 0} "
             f"c {float(c):.6g} offsets {n_offsets} skins {skins} geometry {geometry}".encode())
    root = os.environ.get("VROOMMNB_LIST_CACHE_DIR") or os.path.join(os.environ.get("XDG_CACHE_HOME") or
                                                                     os.path.expanduser("~/.cache"), "openvroomm", "pairlists")
    return os.path.join(root, h.hexdigest()[:32] + ".json")


def _valid_choice(s):
    """The cached/chosen settings as a clean dict, or None when any field is missing, not a number or outside what
    setPairListParameters accepts."""
    try:
        out = {"skin": float(s["skin"]), "rebuild_every": s["rebuild_every"], "prune_buffer": float(s["prune_buffer"]),
               "prune_every": s["prune_every"]}
        for k in ("rebuild_every", "prune_every"):
            if isinstance(out[k], bool) or int(out[k]) != out[k]:
                return None
            out[k] = int(out[k])
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if not (math.isfinite(out["skin"]) and math.isfinite(out["prune_buffer"]) and 0 < out["prune_buffer"] <= out["skin"]
            and 1 <= out["prune_every"] <= out["rebuild_every"]):
        return None
    return out


def _list_conditions(integrator, list_temperature=None):
    """(temperature in K, step size in ps) the fixed-interval lists are chosen for: the integrator's step size, and the
    hotter of the integrator's temperature and list_temperature (a number in K, or a Quantity)."""
    T = integrator.getTemperature().value_in_unit(unit.kelvin)
    dt = integrator.getStepSize().value_in_unit(unit.picosecond)
    if list_temperature is not None:
        Tl = list_temperature.value_in_unit(unit.kelvin) if unit.is_quantity(list_temperature) else float(list_temperature)
        if not (math.isfinite(Tl) and Tl >= 0):
            raise ValueError("list_temperature must be a finite temperature >= 0 K")
        T = max(T, Tl)
    return T, dt


def _choose_lists(system, integrator, box, positions, tolerance, prolate, c=10.0, slow=None, list_temperature=None):
    """listbuffer.choose() on a copy of the stock System (GROMACS's ballistic model): the fixed-interval settings, or None
    for strict lists (no thermal motion to model, virtual sites). The pair model is the converter's own LJ tables and
    charges with the prolate splitting parameter c. The result is cached per System, temperature, step size, tolerance and
    c in a file written atomically (see _list_cache_path)."""
    import json
    import logging
    import tempfile
    from . import listbuffer
    if not prolate:
        raise ValueError("list_tolerance needs prolate=True (the estimate uses the prolate short-range Coulomb)")
    if positions is None and isinstance(box, mm.State):
        positions = box.getPositions()
    if positions is None:
        raise ValueError("list_tolerance needs positions (or box=State with positions)")
    if not isinstance(integrator, mm.LangevinMiddleIntegrator):
        raise ValueError("list_tolerance needs the LangevinMiddleIntegrator (its temperature and step size set the lists)")
    T = _list_conditions(integrator, list_temperature)[0]
    dt = integrator.getStepSize().value_in_unit(unit.picosecond)
    if not (T > 0 and dt > 0):
        return None   # no thermal motion to model (0 K) or no step: strict lists
    if any(system.isVirtualSite(i) for i in range(system.getNumParticles())):
        if slow is not None:
            slow.append("strict pair lists: the System has virtual sites, which the ballistic list model does not cover")
        return None
    vecs = _box_from(box)
    stock_xml = mm.XmlSerializer.serialize(system)
    nb = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)][0]
    skins = _fitting_skins(system, vecs if vecs is not None else _box_from(system.getDefaultPeriodicBoxVectors()),
                           nb.getCutoffDistance().value_in_unit(unit.nanometer))
    if not skins:
        if slow is not None:
            slow.append(f"strict pair lists: no fixed-interval skin fits the column grid of a box {BAROSTAT_BOX_MARGIN:.0%} "
                        "smaller than this one (the barostat's margin)")
        return None
    cache = _list_cache_path(stock_xml, T, dt, tolerance, vecs if vecs is not None else
                             _box_from(system.getDefaultPeriodicBoxVectors()), c, nb.getNumParticleParameterOffsets(), skins,
                             listbuffer.geometry_digest(system, positions))
    log = logging.getLogger("vroommnb")
    if cache and os.path.exists(cache):
        try:
            with open(cache) as fh:
                s = _valid_choice(json.load(fh))
        except (OSError, ValueError):
            s = None
        if s is not None:
            s["estimate"] = None
            listbuffer.last_choice = s
            log.info("fixed-interval pair lists from cache %s: outer skin %g nm every %d steps, inner buffer %g nm every "
                     "%d steps", cache, s["skin"], s["rebuild_every"], s["prune_buffer"], s["prune_every"])
            return s
    import sys
    print("vroommnb: choosing pair-list settings for this system (GROMACS Verlet-buffer criterion, usually 1-3 min "
          "of CPU; cached afterwards; pass pair_lists=... or list_tolerance=None to skip)", file=sys.stderr, flush=True)
    stock = mm.XmlSerializer.deserialize(stock_xml)
    env, est, _ = listbuffer.choose(stock, positions, T, dt, tolerance=tolerance, box=vecs, c=c, skins=skins)
    s = {"skin": float(env["VROOMMNB_SKIN"]), "rebuild_every": int(env["VROOMMNB_NLIST_EVERY"]),
         "prune_buffer": float(env["VROOMMNB_PRUNE_SKIN"]), "prune_every": int(env["VROOMMNB_PRUNE_EVERY"]), "estimate": est}
    listbuffer.last_choice = s
    log.info(
        "fixed-interval pair lists at tolerance %g: outer skin %g nm every %d steps, inner buffer %g nm every %d steps; "
        "estimated drift %.3g kJ/mol/ps/atom", tolerance, s["skin"], s["rebuild_every"], s["prune_buffer"],
        s["prune_every"], est.total.drift)
    print(f"vroommnb: pair lists: skin {s['skin']:g} nm every {s['rebuild_every']} steps, buffer {s['prune_buffer']:g} nm "
          f"every {s['prune_every']} steps. To reuse without the timing: accelerate(..., pair_lists=dict(skin={s['skin']:g}, "
          f"rebuild_every={s['rebuild_every']}, prune_buffer={s['prune_buffer']:g}, prune_every={s['prune_every']}))",
          file=sys.stderr, flush=True)
    if cache:
        tmp = None
        try:   # write beside the file and rename: a reader (or a second process) never sees a half-written cache
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=os.path.dirname(cache), suffix=".tmp")
            with os.fdopen(fd, "w") as fh:
                json.dump({k: v for k, v in s.items() if k != "estimate"}, fh)
            os.replace(tmp, cache)
            tmp = None
        except OSError:
            pass
        finally:
            if tmp is not None:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
    return s


def accelerate(system, integrator=None, box=None, fold_14=True, prolate=True, skip_rigid_water=None, list_tolerance="auto",
               positions=None, verbose=False, pair_lists=None, list_temperature=None, **options):
    """Convert in place. Returns (system, integrator); integrator is FastLMI's when the given one is a
    LangevinMiddleIntegrator (or None: then you create your own and should remove CMMotionRemover).
    box: State or box vectors to size the PME grid for (default: the System's default box).
    skip_rigid_water: drop the exclusion corrections inside rigid (SETTLE) waters, which the constraints cancel;
    exact for dynamics, not for minimization or reading forces (see _rigid_water_exceptions). Default off, or
    VROOMMNB_SKIP_RIGID_WATER=1.
    list_tolerance: pair lists. "auto" (default): fixed-interval lists chosen with GROMACS's Verlet-buffer criterion at
    0.005 kJ/mol/ps per atom (GROMACS's default; 14-20% faster MD than strict lists on 67-71k atoms), whenever that is
    possible: a LangevinMiddleIntegrator (its temperature and step size set the lists), positions (or box as a State
    with positions) and prolate=True; otherwise strict lists, with a PerformanceWarning when only the positions were
    missing. A number: that tolerance, and an error if it is not possible. "strict" (or None, the existing spelling):
    strict (guaranteed) lists, which never miss a pair. Choosing takes 1-3 minutes of CPU the first time; the result
    is cached per System, temperature, step
    size and tolerance in ~/.cache/openvroomm/pairlists (VROOMMNB_LIST_CACHE=0 to disable). See listbuffer.choose.
    pair_lists: set the pair lists directly and skip choosing them (overrides list_tolerance): "strict" (or legacy
    alias "exact"; same as list_tolerance=None), or a dict skin= (nm), rebuild_every= (steps), prune_buffer= (nm),
    prune_every= (steps) for fixed-interval lists, e.g. values a previous run printed or listbuffer.last_choice.
    list_temperature: the temperature (K, or a Quantity) the fixed-interval lists are chosen for: the hotter of this and the
    integrator's (default: the integrator's). Atoms move farther at higher T, so a run that later heats (replica exchange
    through openmmtools' MultiStateSampler, which calls setTemperature on one integrator; simulated annealing) should pass
    its hottest state, as GROMACS sizes its buffer for. The force remembers these conditions and the step size: if FastLMI
    later runs hotter (beyond 0.1%) or with a longer step than they, the force switches to strict lists (exact, slower) and
    warns once on stderr, and returns to the fixed schedule when the conditions do (setTemperature, setStepSize). Not
    checked with pair_lists= (explicit settings have no known conditions) or with other integrators.
    verbose: print check()'s report (what is converted, what stays in OpenMM) before converting.
    Emits a PerformanceWarning for each thing that will cost speed: more than 64 LJ types, a CustomNonbondedForce that
    stays in OpenMM (with its own neighbour list), an integrator other than LangevinMiddleIntegrator (no FastLMI).
    options: passed to convert_charmm_prolate (c, spacing, order, poly_terms, influence, column_width), or with
    prolate=False to convert_charmm (column_width only); the Ewald alpha is then the NonbondedForce's
    (setPMEParameters, or OpenMM's default from the error tolerance)."""
    rep = check(system, box)
    if verbose:
        print(rep, flush=True)
    if not rep.ok:
        raise UnsupportedSystem(str(rep))
    slow = list(rep.slow)
    # a refused or failed conversion must leave the System as it was: restore it from this copy
    backup = mm.XmlSerializer.serialize(system)
    try:
        return _accelerate(system, integrator, box, fold_14, prolate, skip_rigid_water, list_tolerance, positions,
                           pair_lists, options, slow, list_temperature)
    except BaseException:
        _restore(system, backup)
        raise


def _restore(system, xml):
    """Put back the forces of the serialized System xml (the conversion only removes, adds and edits forces)."""
    saved = mm.XmlSerializer.deserialize(xml)
    for i in reversed(range(system.getNumForces())):
        system.removeForce(i)
    for f in saved.getForces():
        system.addForce(mm.XmlSerializer.clone(f))


def _accelerate(system, integrator, box, fold_14, prolate, skip_rigid_water, list_tolerance, positions, pair_lists,
                options, slow, list_temperature=None):
    vecs = _box_from(box)
    lists = None
    chosen = False   # lists came from the estimator (their temperature and step size are known)
    if list_tolerance == "strict":
        list_tolerance = None
    if pair_lists is not None:
        if pair_lists in ("strict", "exact"):
            list_tolerance = None
        else:
            try:
                lists = {k: pair_lists[k] for k in ("skin", "rebuild_every", "prune_buffer", "prune_every")}
            except (KeyError, TypeError):
                raise ValueError('pair_lists must be "strict" (or legacy alias "exact") or a dict with skin, '
                                 'rebuild_every, prune_buffer, prune_every') from None
            list_tolerance = None
    if lists is None and list_tolerance == "auto":
        have_pos = positions is not None or (isinstance(box, mm.State) and _state_has_positions(box))
        if isinstance(integrator, mm.LangevinMiddleIntegrator) and prolate and have_pos:
            try:
                lists = _choose_lists(system, integrator, box, positions, DEFAULT_LIST_TOLERANCE, prolate,
                                      options.get("c", 10.0), slow, list_temperature)
                chosen = lists is not None
            except ValueError as e:   # e.g. no skin that fits the box meets the tolerance: the default falls back
                slow.append(f"strict pair lists: {e}")
                lists = None
        elif isinstance(integrator, mm.LangevinMiddleIntegrator) and prolate:
            slow.append("strict pair lists: pass positions= or box=State with positions to get the faster default "
                        "(fixed-interval) lists, or list_tolerance='strict' to silence this")
    elif lists is None and list_tolerance is not None:
        lists = _choose_lists(system, integrator, box, positions, list_tolerance, prolate, options.get("c", 10.0), slow,
                              list_temperature)
        chosen = lists is not None
    if skip_rigid_water is None:
        skip_rigid_water = os.environ.get("VROOMMNB_SKIP_RIGID_WATER") == "1"
    if prolate:
        convert_charmm_prolate(system, box=vecs, fold_14=fold_14, skip_rigid_water=skip_rigid_water, **options)
    else:
        prolate_only = sorted(set(options) - {"column_width"})
        if prolate_only:
            raise ValueError(f"options {prolate_only} apply to prolate=True only")
        nb = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)][0]
        # the alpha the NonbondedForce's reciprocal space will use: setPMEParameters' if set, else OpenMM's
        # default from the error tolerance (NonbondedForceImpl::calcPMEParameters)
        alpha = nb.getPMEParameters()[0] if nb.getNonbondedMethod() == mm.NonbondedForce.PME else 0.0
        alpha = alpha.value_in_unit(unit.nanometer ** -1) if unit.is_quantity(alpha) else float(alpha)
        if alpha == 0:
            alpha = math.sqrt(-math.log(2 * nb.getEwaldErrorTolerance())) / nb.getCutoffDistance().value_in_unit(unit.nanometer)
        convert_charmm(system, alpha, fold_14=fold_14, skip_rigid_water=skip_rigid_water, **options)
    if lists is not None:
        from . import VroommNonbondedForce
        cp = [VroommNonbondedForce.cast(f) for f in system.getForces() if VroommNonbondedForce.cast(f) is not None][-1]
        bv = system.getDefaultPeriodicBoxVectors() if vecs is None else vecs
        lx, ly = (float(bv[0][0].value_in_unit(unit.nanometer) if unit.is_quantity(bv[0][0]) else bv[0][0]),
                  float(bv[1][1].value_in_unit(unit.nanometer) if unit.is_quantity(bv[1][1]) else bv[1][1]))
        rcut = cp.getCutoffDistance()
        rcut = rcut.value_in_unit(unit.nanometer) if unit.is_quantity(rcut) else float(rcut)
        bv_tilt = any(abs(float(bv[i][j].value_in_unit(unit.nanometer) if unit.is_quantity(bv[i][j]) else bv[i][j])) > 0
                      for i, j in ((1, 0), (2, 0), (2, 1)))
        if not bv_tilt and not _stencil_fits(lx, ly, rcut, lists["skin"], fixed=True):
            slow.append(f"pair lists: a {lists['skin']} nm skin does not fit this box's column grid; strict lists are used")
            lists = None
    if lists is not None:
        cp.setPairListParameters(VroommNonbondedForce.FixedInterval, lists["skin"], lists["rebuild_every"], lists["prune_buffer"],
                                 lists["prune_every"])
        if chosen:
            cp.setPairListConditions(*_list_conditions(integrator, list_temperature))
    for f in system.getForces():
        if isinstance(f, mm.CustomNonbondedForce):
            slow.append(f"CustomNonbondedForce '{f.getName()}' stays in OpenMM, with its own neighbour list "
                        f"(not a form VroommNonbondedForce evaluates natively; check() says why)")
    new = integrator
    com_note = None
    fastlmi = None
    if isinstance(integrator, mm.LangevinMiddleIntegrator):
        try:
            import fastlmi
        except ImportError:
            slow.append("fastlmi is not installed: OpenMM's LangevinMiddleIntegrator is kept (no fused integrator)")
        left = _constraint_leftovers(system) if fastlmi is not None else 0
        if left:
            slow.append(f"{left} constraints are coupled in a way FastLMI's GPU solvers do not take (they would need CCMA): "
                        f"OpenMM's LangevinMiddleIntegrator is kept (no fused integrator)")
            fastlmi = None
        if fastlmi is not None:
            # FastLMI removes the center-of-mass motion itself: at the System's CMMotionRemover frequency (the most
            # frequent one) but at most every COM_MIN_INTERVAL steps, or never when the System has none
            com_frequency, com_note = _com_plan(system)
            new = fastlmi.LangevinMiddleIntegrator(integrator.getTemperature(), integrator.getFriction(),
                                                   integrator.getStepSize(),
                                                   comFrequency=com_frequency,
                                                   seed=integrator.getRandomNumberSeed())
            new.setConstraintTolerance(integrator.getConstraintTolerance())
            new.setIntegrationForceGroups(integrator.getIntegrationForceGroups())
            for i in reversed(range(system.getNumForces())):
                if isinstance(system.getForce(i), mm.CMMotionRemover):
                    system.removeForce(i)
    elif integrator is not None and type(integrator).__module__.split(".")[0] != "fastlmi":
        slow.append(f"{type(integrator).__name__}: only a LangevinMiddleIntegrator is replaced by FastLMI's fused "
                    f"integrator; this one is kept (MD is typically ~10% slower than with FastLMI)")
    for msg in slow:
        warnings.warn(msg, PerformanceWarning, stacklevel=3)
    if com_note:
        warnings.warn(com_note, UserWarning, stacklevel=3)
    return system, new


def accelerate_simulation(simulation, **options):
    """A new app.Simulation on the converted System, with the old one's positions, velocities, box,
    global parameters, reporters and step count. The old Simulation should not be used afterwards."""
    from openmm import app
    old = simulation
    platform = old.context.getPlatform()
    if platform.getName() != "CUDA":
        raise UnsupportedSystem(f"accelerate_simulation needs a Simulation on the CUDA platform (this one uses "
                                f"{platform.getName()}): VroommNonbondedForce and FastLMI are CUDA plugins")
    precision = platform.getPropertyValue(old.context, "Precision")
    if precision == "double":
        warnings.warn("the CUDA platform's double precision is not supported by VroommNonbondedForce or FastLMI: the "
                      "accelerated Simulation uses mixed precision", PerformanceWarning, stacklevel=2)
        precision = "mixed"
    state = old.context.getState(getPositions=True, getVelocities=True, getParameters=True)
    system = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(old.system))
    integ = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(old.integrator))
    system, integ = accelerate(system, integ, box=state, **options)
    props = {"Precision": precision, "DeviceIndex": platform.getPropertyValue(old.context, "DeviceIndex")}   # same device
    sim = app.Simulation(old.topology, system, integ, mm.Platform.getPlatformByName("CUDA"), props)
    sim.context.setPeriodicBoxVectors(*state.getPeriodicBoxVectors())
    sim.context.setPositions(state.getPositions())
    sim.context.setVelocities(state.getVelocities())
    known = set(sim.context.getParameters())   # the conversion may drop forces, and with them their parameters
    for name, value in state.getParameters().items():
        if name in known:
            sim.context.setParameter(name, value)
    sim.reporters = list(old.reporters)
    sim.currentStep = old.currentStep
    sim.context.setTime(old.context.getState().getTime())
    return sim
