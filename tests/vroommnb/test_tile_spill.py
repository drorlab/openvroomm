"""In-graph tile-list rebuilds never drop pairs when a warp's list overflows (spill buffer), and a spill overflow is noticed.

usage: python test_tile_spill.py        (CUDA)
The lists are sized for the first (uniform) configuration; positions are then replaced by a dense cluster in a mostly
empty box (which a box-filter density estimate cannot see), so the device-triggered rebuild overflows warps' lists. Every
evaluation after such a replacement is compared with a fresh Context of ample capacity and with the Reference platform.
  strict      strict lists: the trigger rebuilds inside the CUDA graph
  fixed       fixed-interval lists, evaluated again without a step (the strict trigger takes over): in-graph rebuilds on
              every second evaluation (the others rebuild eagerly: a Context's second unstepped evaluation in a row
              switches to the strict lists' prune buffer)
  uniform     a uniform liquid whose jitter changes between evaluations: capacity that just fit the first, a few warps overflow
  spillfull   so dense that the spill buffer itself overflows: warns and recovers within two evaluations
VROOMMNB_TILE_CAP is read at Context creation; a tiny scale (0.001: the minimum capacity) doubles at the first, eager build until
the first configuration fits, so later configurations that are denser overflow in-graph. Exits nonzero on any failure.
"""
import os, sys, tempfile, contextlib
import numpy as np
import openmm as mm, openmm.unit as u
import vroommnb
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # tests/ (tolerances.py)
import tolerances
TOL = tolerances.load("tile_spill")

KJ = u.kilojoule_per_mole / u.nanometer
CUDA = mm.Platform.getPlatformByName("CUDA")
REF = mm.Platform.getPlatformByName("Reference")
failures, checks = [], 0
LISTS = dict(skin=0.3, rebuild_every=20, prune_buffer=0.05, prune_every=5)


def check(name, ok, detail=""):
    global checks
    checks += 1
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        failures.append(name)


@contextlib.contextmanager
def capture_stderr():
    """File descriptor 2 (the plugin writes with fprintf) collected into a list entry while the block runs."""
    out = []
    sys.stderr.flush()
    saved = os.dup(2)
    with tempfile.TemporaryFile(mode="w+b") as tmp:
        os.dup2(tmp.fileno(), 2)
        try:
            yield out
        finally:
            sys.stderr.flush(); os.dup2(saved, 2); os.close(saved)
            tmp.seek(0); out.append(tmp.read().decode(errors="replace"))


def make_system(L, n, seed=1):
    s = mm.System(); s.setDefaultPeriodicBoxVectors(mm.Vec3(L, 0, 0), mm.Vec3(0, L, 0), mm.Vec3(0, 0, L))
    nb = mm.NonbondedForce(); nb.setNonbondedMethod(nb.PME); nb.setCutoffDistance(1.0); nb.setUseDispersionCorrection(False)
    for i in range(n):
        s.addParticle(12.0); nb.addParticle(0.0, 0.12, 0.5)
    s.addForce(nb)
    return s


def lattice(L, k, seed):
    """k^3 sites of a cubic lattice, jittered (neighbours stay > 0.6 of the spacing apart), shuffled order."""
    rng = np.random.default_rng(seed)
    g = (np.arange(k) + 0.5) * (L / k)
    x = np.array([(a, b, c) for a in g for b in g for c in g]) + rng.uniform(-0.1, 0.1, (k ** 3, 3)) * (L / k)
    return x[rng.permutation(k ** 3)]


def cluster(x, L, centre, radius, scale):
    """The atoms within radius of centre pulled in towards it by scale: a dense ball in an otherwise unchanged box."""
    d = x - centre; d -= L * np.round(d / L)
    inside = np.linalg.norm(d, axis=1) < radius
    y = x.copy(); y[inside] = centre + d[inside] * scale
    return y, int(inside.sum())


def run_reference(system, pos):
    ctx = mm.Context(system, mm.VerletIntegrator(1e-3), REF); ctx.setPositions(pos)
    st = ctx.getState(getEnergy=True, getForces=True)
    return st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole), st.getForces(asNumpy=True).value_in_unit(KJ)


def fresh(conv, pos):
    """A new Context of ample capacity (the default tile capacity, an eager build)."""
    old = os.environ.pop("VROOMMNB_TILE_CAP", None)
    try:
        ctx = mm.Context(mm.XmlSerializer.clone(conv), mm.VerletIntegrator(1e-3), CUDA, {"Precision": "mixed"}); ctx.setPositions(pos)
        st = ctx.getState(getEnergy=True, getForces=True)
        return st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole), st.getForces(asNumpy=True).value_in_unit(KJ)
    finally:
        if old is not None: os.environ["VROOMMNB_TILE_CAP"] = old


def rel(f, f0):
    return float(np.linalg.norm(f - f0) / np.linalg.norm(f0)) if np.isfinite(f).all() else float("inf")


def scenario(label, system, conv, configs, cap, expect_warning=False, vs_ref=True):
    """Evaluate the configurations in order in one Context made with VROOMMNB_TILE_CAP=cap (the first, uniform one builds the
    lists eagerly; the others replace the positions, so the device rebuilds). Every evaluation is compared with a fresh Context
    and with Reference. expect_warning: the spill itself overflows: the evaluation that does is allowed to be wrong, the
    warning must appear, and the last evaluation (two after it) must be right; otherwise no evaluation may be wrong and no
    overflow warning may appear."""
    os.environ["VROOMMNB_TILE_CAP"] = str(cap)
    try:
        ctx = mm.Context(mm.XmlSerializer.clone(conv), mm.VerletIntegrator(1e-3), CUDA, {"Precision": "mixed"})
    finally:
        del os.environ["VROOMMNB_TILE_CAP"]
    errs = []
    with capture_stderr() as log:
        # two warm-up evaluations of the first configuration: the first build's growth leaves a pending eager rebuild, and the
        # second unstepped evaluation in a row switches a fixed-interval force to the strict prune buffer (an eager rebuild
        # too); after them every configuration change is rebuilt inside the graph
        for _ in range(2):
            ctx.setPositions(configs[0]); ctx.getState(getEnergy=True, getForces=True)
        for i, pos in enumerate(configs):
            ctx.setPositions(pos)
            st = ctx.getState(getEnergy=True, getForces=True)
            f = st.getForces(asNumpy=True).value_in_unit(KJ); e = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
            e1, f1 = fresh(conv, pos); e0, f0 = run_reference(system, pos) if vs_ref else (e1, f1)
            errs.append((rel(f, f1), rel(f, f0), abs(e - e0) / max(1.0, abs(e0))))
    text = log[0]
    warned = "overflow" in text
    detail = "  ".join(f"[{i}] vs fresh {a:.1e} vs ref {b:.1e} dE {c:.1e}" for i, (a, b, c) in enumerate(errs))
    ftol, etol = TOL["spill"]["force"], TOL["spill"]["energy"]
    if not expect_warning:
        ok = all(a < ftol and b < ftol and c < etol for a, b, c in errs)
        check(f"{label}: every evaluation exact", ok, detail)
        check(f"{label}: no overflow warning (the spill absorbed it)", not warned, text.strip().splitlines()[0] if warned else "")
    else:
        check(f"{label}: spill overflow warns", warned, text.strip().splitlines()[0] if warned else "no warning")
        tail = errs[-1]
        check(f"{label}: recovered", tail[0] < ftol and tail[1] < ftol, detail)


def main():
    L, k = 8.75, 10   # 1000 atoms on an 8.75 nm cube: 1.5 atoms/nm^3, a very dilute box
    system = make_system(L, k ** 3)
    x = lattice(L, k, 1)
    centre = np.array([4.0, 4.0, 4.0])
    for name, pl in (("strict", "strict"), ("fixed", LISTS)):
        conv, _ = vroommnb.accelerate(mm.XmlSerializer.clone(system), None, pair_lists=pl)
        # a dense ball (about 170 atoms within 1 nm), then moved elsewhere, then another
        b1, n1 = cluster(x, L, centre, 4.5, 0.2)
        b2, n2 = cluster(x, L, centre + np.array([1.0, -1.0, 0.7]), 4.5, 0.2)
        print(f"{name}: cluster of {n1} / {n2} atoms")
        scenario(f"cluster {name}", system, conv, [x, b1, x, b2, b1], CAP_CLUSTER)
        # so dense that the spill buffer itself overflows
        c1, m1 = cluster(x, L, centre, 8.0, 0.12)
        scenario(f"spillfull {name}", system, conv, [x, c1, c1, c1], CAP_FULL, expect_warning=True, vs_ref=False)
    # a uniform liquid whose density then doubles (it fills the lower half of the box): the lists fit the first
    # configuration, many warps overflow a little, all inside the spill
    Lu, ku = 4.2, 16
    su = make_system(Lu, ku ** 3)
    xu = lattice(Lu, ku, 2)
    slab = lambda xx, f: xx * np.array([1.0, 1.0, f])
    configs = [xu, slab(lattice(Lu, ku, 3), 0.5), lattice(Lu, ku, 4), slab(lattice(Lu, ku, 5), 0.5)]
    for name, pl in (("strict", "strict"), ("fixed", LISTS)):
        conv, _ = vroommnb.accelerate(mm.XmlSerializer.clone(su), None, pair_lists=pl)
        scenario(f"uniform liquid {name}", su, conv, configs, CAP_UNIFORM)
    print(f"{checks - len(failures)}/{checks} passed")
    sys.exit(1 if failures else 0)


CAP_CLUSTER, CAP_FULL, CAP_UNIFORM = (float(os.environ.get(k, v)) for k, v in (('TS_C', 0.001), ('TS_F', 0.001), ('TS_U', 0.001)))
if __name__ == "__main__":
    main()
