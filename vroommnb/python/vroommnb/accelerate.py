"""One-call acceleration of an OpenMM System / Simulation with VroommNonbondedForce + FastLMI.

    import vroommnb
    print(vroommnb.check(system))                       # what would be converted, and why not
    system, integrator = vroommnb.accelerate(system, integrator, box=state)
    # or, for an existing app.Simulation (positions, velocities, box and parameters are carried over):
    simulation = vroommnb.accelerate_simulation(simulation)

accelerate() converts NonbondedForce + LJ (CHARMM table / any 12-6 CustomNonbondedForce / AMBER
NonbondedForce LJ) into one VroommNonbondedForce with prolate splitting and its own PME, folds 1-4 LJ bond
forces into its exceptions, removes CMMotionRemover and replaces a LangevinMiddleIntegrator by
FastLMI's fused one. Anything it cannot handle raises UnsupportedSystem with the reasons.
"""
import math
import os
import warnings

import openmm as mm
from openmm import unit

from . import ljfit
from .alchemical import _softcore_params, hybrid_form
from .convert import convert_charmm, convert_charmm_prolate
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
    return [[float(x.value_in_unit(unit.nanometer)) if unit.is_quantity(x) else float(x) for x in v] for v in box]


def check(system):
    """Report on whether (and how) the System would be converted. Does not modify it."""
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
    for fi, terms in ljfit.fold_14_bonds(system, exc_index):
        r.note(f"CustomBondForce '{system.getForce(fi).getName()}' ({len(terms)} 12-6 terms) folded into the exceptions")
    box = system.getDefaultPeriodicBoxVectors()
    tilt = box[1][0]._value != 0 or box[2][0]._value != 0 or box[2][1]._value != 0
    r.note("box: " + ("triclinic (reduced form)" if tilt else "rectangular"))
    width = min(box[0][0]._value, box[1][1]._value, box[2][2]._value)
    if width < 3 * rc:
        r.problem(f"box narrower ({width:.2f} nm) than three cutoffs")
    if any(system.isVirtualSite(i) for i in range(system.getNumParticles())):
        r.note("virtual sites present: untested")
    others = sorted({type(f).__name__ for f in system.getForces()
                     if not isinstance(f, (mm.NonbondedForce, mm.CustomNonbondedForce, mm.CMMotionRemover))})
    r.note("unchanged forces: " + ", ".join(others))
    return r


DEFAULT_LIST_TOLERANCE = 0.005   # kJ/mol/ps per atom, GROMACS's default verlet-buffer-tolerance


def _list_cache_path(stock_xml, T, dt, tolerance, vecs):
    """Where a chosen fixed-interval setting is cached: keyed by the stock System, temperature, step size, tolerance
    and box volume (to 1%). VROOMMNB_LIST_CACHE=0 disables the cache; VROOMMNB_LIST_CACHE_DIR moves it."""
    import hashlib
    if os.environ.get("VROOMMNB_LIST_CACHE", "1") == "0":
        return None
    vol = 0.0
    if vecs is not None:
        vol = vecs[0][0] * vecs[1][1] * vecs[2][2]
    h = hashlib.sha256(stock_xml.encode())
    h.update(f"{T:.3f} {dt:.6f} {tolerance:.6g} {round(vol, -int(math.floor(math.log10(vol))) + 1) if vol > 0 else 0}".encode())
    root = os.environ.get("VROOMMNB_LIST_CACHE_DIR") or os.path.join(os.environ.get("XDG_CACHE_HOME") or
                                                                     os.path.expanduser("~/.cache"), "openvroomm", "pairlists")
    return os.path.join(root, h.hexdigest()[:32] + ".json")


def _choose_lists(system, integrator, box, positions, tolerance, prolate):
    """listbuffer.choose() on a copy of the stock System (GROMACS's ballistic model): the fixed-interval settings.
    The result is cached per System, temperature, step size and tolerance (see _list_cache_path)."""
    import json
    import logging
    from . import listbuffer
    if not prolate:
        raise ValueError("list_tolerance needs prolate=True (the estimate uses the prolate short-range Coulomb)")
    if positions is None and isinstance(box, mm.State):
        positions = box.getPositions()
    if positions is None:
        raise ValueError("list_tolerance needs positions (or box=State with positions)")
    if not isinstance(integrator, mm.LangevinMiddleIntegrator):
        raise ValueError("list_tolerance needs the LangevinMiddleIntegrator (its temperature and step size set the lists)")
    T = integrator.getTemperature().value_in_unit(unit.kelvin)
    dt = integrator.getStepSize().value_in_unit(unit.picosecond)
    vecs = box.getPeriodicBoxVectors() if isinstance(box, mm.State) else box
    stock_xml = mm.XmlSerializer.serialize(system)
    cache = _list_cache_path(stock_xml, T, dt, tolerance, _box_from(box) if box is not None else
                             _box_from(system.getDefaultPeriodicBoxVectors()))
    log = logging.getLogger("vroommnb")
    if cache and os.path.exists(cache):
        try:
            s = json.load(open(cache))
            s["estimate"] = None
            listbuffer.last_choice = s
            log.info("fixed-interval pair lists from cache %s: outer skin %g nm every %d steps, inner buffer %g nm every "
                     "%d steps", cache, s["skin"], s["rebuild_every"], s["prune_buffer"], s["prune_every"])
            return s
        except (OSError, ValueError, KeyError):
            pass
    import sys
    print("vroommnb: choosing pair-list settings for this system (GROMACS Verlet-buffer criterion, usually 1-3 min "
          "of CPU; cached afterwards; pass pair_lists=... or list_tolerance=None to skip)", file=sys.stderr, flush=True)
    stock = mm.XmlSerializer.deserialize(stock_xml)
    env, est, _ = listbuffer.choose(stock, positions, T, dt, tolerance=tolerance, box=vecs)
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
        try:
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            json.dump({k: v for k, v in s.items() if k != "estimate"}, open(cache, "w"))
        except OSError:
            pass
    return s


def accelerate(system, integrator=None, box=None, fold_14=True, prolate=True, skip_rigid_water=None, list_tolerance="auto",
               positions=None, verbose=False, pair_lists=None, **options):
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
    verbose: print check()'s report (what is converted, what stays in OpenMM) before converting.
    Emits a PerformanceWarning for each thing that will cost speed: more than 64 LJ types, a CustomNonbondedForce that
    stays in OpenMM (with its own neighbour list), an integrator other than LangevinMiddleIntegrator (no FastLMI).
    options: passed to convert_charmm_prolate (c, spacing, order, poly_terms, influence, column_width), or with
    prolate=False to convert_charmm (column_width only); the Ewald alpha is then the NonbondedForce's
    (setPMEParameters, or OpenMM's default from the error tolerance)."""
    rep = check(system)
    if verbose:
        print(rep, flush=True)
    if not rep.ok:
        raise UnsupportedSystem(str(rep))
    slow = list(rep.slow)
    vecs = _box_from(box)
    lists = None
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
            lists = _choose_lists(system, integrator, box, positions, DEFAULT_LIST_TOLERANCE, prolate)
        elif isinstance(integrator, mm.LangevinMiddleIntegrator) and prolate:
            slow.append("strict pair lists: pass positions= or box=State with positions to get the faster default "
                        "(fixed-interval) lists, or list_tolerance='strict' to silence this")
    elif lists is None and list_tolerance is not None:
        lists = _choose_lists(system, integrator, box, positions, list_tolerance, prolate)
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
        cp = [VroommNonbondedForce.cast(f) for f in system.getForces() if VroommNonbondedForce.cast(f) is not None][0]
        cp.setPairListParameters(VroommNonbondedForce.FixedInterval, lists["skin"], lists["rebuild_every"], lists["prune_buffer"],
                                 lists["prune_every"])
    for f in system.getForces():
        if isinstance(f, mm.CustomNonbondedForce):
            slow.append(f"CustomNonbondedForce '{f.getName()}' stays in OpenMM, with its own neighbour list "
                        f"(not a form VroommNonbondedForce evaluates natively; check() says why)")
    new = integrator
    fastlmi = None
    if isinstance(integrator, mm.LangevinMiddleIntegrator):
        try:
            import fastlmi
        except ImportError:
            slow.append("fastlmi is not installed: OpenMM's LangevinMiddleIntegrator is kept (no fused integrator)")
        if fastlmi is not None:
            new = fastlmi.LangevinMiddleIntegrator(integrator.getTemperature(), integrator.getFriction(),
                                                   integrator.getStepSize(), seed=integrator.getRandomNumberSeed())
            new.setConstraintTolerance(integrator.getConstraintTolerance())
            for i in reversed(range(system.getNumForces())):
                if isinstance(system.getForce(i), mm.CMMotionRemover):
                    system.removeForce(i)
    elif integrator is not None and type(integrator).__module__.split(".")[0] != "fastlmi":
        slow.append(f"{type(integrator).__name__}: only a LangevinMiddleIntegrator is replaced by FastLMI's fused "
                    f"integrator; this one is kept (MD is typically ~10% slower than with FastLMI)")
    for msg in slow:
        warnings.warn(msg, PerformanceWarning, stacklevel=2)
    return system, new


def accelerate_simulation(simulation, **options):
    """A new app.Simulation on the converted System, with the old one's positions, velocities, box,
    global parameters, reporters and step count. The old Simulation should not be used afterwards."""
    from openmm import app
    old = simulation
    state = old.context.getState(getPositions=True, getVelocities=True, getParameters=True)
    system = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(old.system))
    integ = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(old.integrator))
    system, integ = accelerate(system, integ, box=state, **options)
    props = {"Precision": "mixed"}
    if old.context.getPlatform().getName() == "CUDA":   # same device and precision
        for key in ("DeviceIndex", "Precision"):
            props[key] = old.context.getPlatform().getPropertyValue(old.context, key)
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
