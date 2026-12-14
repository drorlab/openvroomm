"""End-to-end, implementation-agnostic correctness suite for openvroomm: do the accelerated energies and forces match an
independent reference, across many randomized situations?  Nothing here touches pair lists, chunks or kernels: every check is
CUDA (accelerated) vs. a reference that does not share its code, or an invariant that needs no reference.

usage:  python test_e2e_forces.py --tier quick|full [--seed S] [--examples DIR] [--only static,groups,scenario,examples]
        python test_e2e_forces.py --case-id static:tinybox:quick:123456789 [--case-id ...]      (rerun exactly those cases)
        python test_e2e_forces.py --tier quick --seed S --case N                                 (case N of that seeded tier)
        python test_e2e_forces.py --tier full --seed S --range 0:200                              (a slice of a tier)
        python test_e2e_forces.py --tier quick --seed S --list                                   (print the case ids and exit)

Case kinds (the id is self-contained: kind:focus:tier:seed, every parameter is drawn from numpy default_rng(seed)):
  static    random System + positions; CUDA (strict lists / fixed-interval lists / VROOMMNB_ALGO=fused / VROOMMNB_SUBCHUNK=1)
            vs references: neutral LJ-only -> stock NonbondedForce (or the stock NonbondedForce + CustomNonbondedForce table)
            on Reference at ~2e-5; charged -> the converted System on Reference at ~2e-5, and stock PME converged to 1e-6 within
            2x stock's own default-tolerance error; plus translation invariance and finite-difference energy/force consistency.
  groups    force groups assigned before conversion; getState(groups=...) per group vs stock.
  scenario  accelerated MD (FastLMI) with periodic reference comparisons, and the first evaluation after a discontinuity:
            setPositions to an earlier snapshot, setState, loadCheckpoint, setStepCount(0), box change, setParameter, minimize.
  examples  OpenMM's small Amber system and the GPCR (needs --examples).
Exits nonzero on any failure and ends with a reproduction command for each failing case.
"""
import argparse, itertools, os, sys, time, traceback, warnings
from dataclasses import dataclass, field
import numpy as np
import openmm as mm, openmm.app as app, openmm.unit as u
import vroommnb

KJ = u.kilojoule_per_mole / u.nanometer
CUDA = mm.Platform.getPlatformByName("CUDA")
REF = mm.Platform.getPlatformByName("Reference")
warnings.simplefilter("ignore")

# ---------------------------------------------------------------------------------------------------------- tolerances
# every pass/fail tolerance is in tests/tolerances.toml, table [e2e_forces]; the reasons are there
import sys as _sys; _sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # tests/ (tolerances.py)
import tolerances
TOL = tolerances.load("e2e_forces")
RELF = TOL["exact"]["force"]
RELE = TOL["exact"]["energy"]
CSCALE_TOL = TOL["charge_scale"]["value"]
RELF_CHARGED = TOL["charged_vs_reference"]["force"]
ESCALE_TOL = TOL["exclusion_scale"]["value"]
EATOL = TOL["energy_floor"]["value"]
F_FLOOR = TOL["force_floor"]["value"]
TRANS_F, TRANS_E = TOL["translation"]["force"], TOL["translation"]["energy"]
YARD_F_FLOOR, YARD_E_FLOOR = TOL["yardstick"]["force_floor"], TOL["yardstick"]["energy_floor"]

LISTS = dict(skin=0.3, rebuild_every=20, prune_buffer=0.05, prune_every=5)
VARIANTS = {"strict": ("strict", {}), "fixed": (LISTS, {}),
            "fused": ("strict", {"VROOMMNB_ALGO": "fused"}), "subchunk": ("strict", {"VROOMMNB_SUBCHUNK": "1"})}


# ------------------------------------------------------------------------------------------------------------ evaluation
class Env:
    """Set environment variables for the duration of a block (they are read when a Context is created)."""
    def __init__(self, env): self.env, self.saved = env or {}, {}
    def __enter__(self):
        for k, v in self.env.items(): self.saved[k] = os.environ.get(k); os.environ[k] = v
    def __exit__(self, *a):
        for k, v in self.saved.items():
            if v is None: os.environ.pop(k, None)
            else: os.environ[k] = v


def make_ctx(system, platform, env=None, integrator=None, props=None):
    props = props or ({"Precision": "mixed"} if platform.getName() == "CUDA" else {})
    with Env(env):
        return mm.Context(system, integrator or mm.VerletIntegrator(1e-3), platform, props)


def ef(ctx, pos=None, box=None, params=None, groups=None):
    if box is not None: ctx.setPeriodicBoxVectors(*box)
    if params:
        for k, v in params.items(): ctx.setParameter(k, v)
    if pos is not None: ctx.setPositions(pos)
    kw = {} if groups is None else {"groups": groups}
    st = ctx.getState(getEnergy=True, getForces=True, **kw)
    return st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole), st.getForces(asNumpy=True).value_in_unit(KJ)


def tight(system):
    s = mm.XmlSerializer.clone(system)
    for f in s.getForces():
        if isinstance(f, mm.NonbondedForce): f.setEwaldErrorTolerance(1e-6)
    return s


def err(e, f, e0, f0, fscale=0.0):
    """(RMS force error relative to max(|f0|, fscale), |dE|); infinite if anything is not finite. fscale: the size of
    the pair forces that sum to f0 (near a minimum |f0| is small but float noise is not)."""
    if not (np.isfinite(e) and np.isfinite(f).all()): return float("inf"), float("inf")
    return float(np.linalg.norm(f - f0) / max(np.linalg.norm(f0), fscale, F_FLOOR)), abs(e - e0)


class Result:
    """Accumulates the checks of one case."""
    def __init__(self, fscale=0.0): self.fails, self.n, self.worst, self.notes, self.fscale = [], 0, {}, [], fscale
    def check(self, name, ok, **metrics):
        self.n += 1
        for k, v in metrics.items():
            self.worst[k] = max(self.worst.get(k, 0.0), v)
        if not ok:
            self.fails.append(f"{name}: " + " ".join(f"{k}={v:.3g}" for k, v in metrics.items()))
    def exact(self, name, got, ref, ftol=RELF, etol=RELE, escale=0.0, cscale=0.0, wit=(0.0, 0.0), m="ref"):
        """CUDA vs an exact-physics reference. wit = stock CUDA's own (relF, dE) against the same reference: where stock's
        mixed-precision kernels are themselves that far from double precision, ours may be 2x as far."""
        rf, de = err(*got, *ref, self.fscale)
        self.check(name, rf <= max(ftol, TOL["witness"]["factor"] * wit[0]) and de <= etol * abs(ref[0]) + EATOL + ESCALE_TOL * escale
                   + CSCALE_TOL * cscale + TOL["witness"]["factor"] * wit[1], **{f"relF_{m}": rf, f"dE_{m}": de})
    def yard(self, name, got, tref, se, sf, escale=0.0, cscale=0.0):
        """within 2x stock's own error (default tolerance vs converged) plus a small floor"""
        rf, de = err(*got, *tref, self.fscale)
        self.check(name, rf <= TOL["yardstick"]["stock_factor"] * sf + YARD_F_FLOOR and de <= TOL["yardstick"]["stock_factor"] * se + YARD_E_FLOOR + TOL["yardstick"]["energy_rel"] * abs(tref[0]) + ESCALE_TOL * escale + CSCALE_TOL * cscale,
                   relF_stock=rf, dE_stock=de)


# --------------------------------------------------------------------------------------------------------------- geometry
def gen_box(rng, rc, tiny, shape, hi=8.0):
    lo = 3.01 * rc
    def L():
        return lo + rng.uniform(0, 0.4 * rc) if tiny else float(np.exp(rng.uniform(np.log(3.6 * rc), np.log(hi))))
    if shape == "cubic": ax = by = cz = L()
    else: ax, by, cz = L(), L(), L()
    bx = cx = cy = 0.0
    if shape == "tri":
        def tilt(h):
            return rng.choice([-1, 1]) * h if rng.random() < 0.3 else rng.uniform(-h, h)   # sometimes the reduced-form extremes
        bx, cx, cy = tilt(ax / 2), tilt(ax / 2), tilt(by / 2)
    return ((ax, 0.0, 0.0), (bx, by, 0.0), (cx, cy, cz))


def frac_mat(box): return np.array(box).T      # columns a, b, c


def to_frac(P, box): return P @ np.linalg.inv(frac_mat(box)).T


def to_cart(S, box): return S @ frac_mat(box).T


def min_image_dist(d, box):
    a, b, c = (np.array(v) for v in box)
    d = d - c * np.round(d[..., 2:3] / c[2]); d = d - b * np.round(d[..., 1:2] / b[1]); d = d - a * np.round(d[..., 0:1] / a[0])
    return np.linalg.norm(d, axis=-1)


def box_nm(box):
    return tuple(tuple(float(x.value_in_unit(u.nanometer)) if u.is_quantity(x) else float(x) for x in v) for v in box)


def has_clash(P, box, excpairs, rmin=0.14):
    """True if a non-excepted pair is closer than rmin: there the library caps LJ (documented), so stock is not the reference."""
    from scipy.spatial import cKDTree
    box = box_nm(box); W = to_cart(to_frac(P, box) % 1.0, box); n = len(P)
    sh = np.array([i * np.array(box[0]) + j * np.array(box[1]) + k * np.array(box[2]) for i, j, k in itertools.product((-1, 0, 1), repeat=3)])
    tree = cKDTree((W[None] + sh[:, None]).reshape(-1, 3))
    for i, nb in enumerate(tree.query_ball_point(W, rmin)):
        for j in {k % n for k in nb}:
            if j != i and (min(i, j), max(i, j)) not in excpairs: return True
    return False


def violators(P, box, minsep, unit):
    """Units with an atom closer than minsep to an atom of another unit (periodic, triclinic aware)."""
    from scipy.spatial import cKDTree
    W = to_cart(to_frac(P, box) % 1.0, box)
    sh = np.array([i * np.array(box[0]) + j * np.array(box[1]) + k * np.array(box[2]) for i, j, k in itertools.product((-1, 0, 1), repeat=3)])
    imgs = (W[None] + sh[:, None]).reshape(-1, 3)
    n = len(P); bad = set()
    for i, nb in enumerate(cKDTree(imgs).query_ball_point(W, minsep)):
        for j in {k % n for k in nb}:
            if unit[i] != unit[j]: bad.add(max(unit[i], unit[j]))
    return bad


@dataclass
class Spec:
    system: mm.System
    pos: np.ndarray
    box: tuple
    desc: str
    charged: bool = False
    params: dict = field(default_factory=dict)      # global parameter values to evaluate at (list of dicts)
    param_sets: list = field(default_factory=lambda: [{}])
    groups: dict = field(default_factory=dict)
    ntypes: int = 1
    natoms: int = 0
    cscale: float = 0.0
    fscale: float = 0.0
    excpairs: set = field(default_factory=set)
    escale: float = 0.0      # sum of |LJ| + |Coulomb| of the excepted/excluded pairs: the size of terms a pair-subtraction scheme cancels


FOCI = ["tinybox", "tri_sparse", "seam", "many_types", "far_exc", "coincident", "charged_liquid", "neutral_liquid", "slab", "cluster", "few",
        "custom_table", "offsets", "switch", "groups_mix", "generic", "origin"]


def build(rng, focus, cap, profile="static"):
    """A random periodic System, positions and a description.  profile 'md': a moderately dense liquid fit for dynamics."""
    md = profile == "md"
    rc = round(float(rng.uniform(0.9, 1.0) if md else rng.uniform(0.8, 1.2)), 3)
    # boxes just over three cutoffs only where the focus is about boxes (or by chance); the other foci use boxes wide enough
    # that a box-size limitation cannot mask what they test
    tiny = md and rng.random() < 0.15 or rng.random() < {"tinybox": 0.95, "tri_sparse": 0.5, "seam": 0.4, "origin": 0.5, "generic": 0.2, "many_types": 0.25}.get(focus, 0.05)
    shape = "tri" if focus == "tri_sparse" or (focus == "seam" and rng.random() < 0.5) else str(rng.choice(["cubic", "rect", "tri"]))
    box = gen_box(rng, rc, tiny, shape, hi=5.0 * rc if md else 8.0)
    V = box[0][0] * box[1][1] * box[2][2]
    pattern = {"slab": "slab", "cluster": "cluster", "few": "few", "neutral_liquid": "liquid", "charged_liquid": "liquid", "tri_sparse": "sparse", "seam": "seam"}.get(focus)
    if md: pattern = "liquid"
    if pattern is None: pattern = str(rng.choice(["liquid", "sparse", "sparse", "slab", "cluster", "few"], p=[.25, .25, .15, .15, .1, .1]))
    liquid_sites = None
    rho = None
    if pattern == "liquid":
        rho = min(50.0 if md else float(rng.uniform(70, 100)), cap / V)
        h = rho ** (-1 / 3)
        n = [max(2, round(box[i][i] / h)) for i in range(3)]
        g = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).reshape(-1, 3)
        jj = 0.1 if md else 0.08
        liquid_sites = (g + 0.5 + rng.uniform(-jj, jj, g.shape)) / np.array(n)
        minsep = 0.17 if not md else 0.2
        nunits = len(liquid_sites)
    else:
        minsep = float(rng.uniform(0.22, 0.3))
        if pattern == "sparse":
            rho = float(np.exp(rng.uniform(np.log(2), np.log(20)))); nunits = int(min(rho * V, cap))
        elif pattern == "slab":
            w = float(rng.uniform(0.25, 0.5)); rho = float(rng.uniform(30, 70)); nunits = int(min(rho * V * w, cap))
            z0 = float(rng.uniform(0, 1))
        elif pattern == "seam":
            nunits = int(rng.integers(30, 400))
        elif pattern == "cluster":
            ncl = int(rng.integers(2, 6)); ccen = rng.uniform(0, 1, (ncl, 3)); csig = rng.uniform(0.3, 0.7, ncl)
            nunits = int(min(sum(rng.uniform(15, 50) * (s / 0.4) ** 3 for s in csig), cap))
        else:
            nunits = int(rng.integers(2, 13))
        nunits = max(nunits, 2)

    def draw(k):    # fractional coordinates of k new unit centers
        if pattern == "slab":
            s = rng.uniform(0, 1, (k, 3)); s[:, 2] = (z0 + rng.uniform(0, w, k)) % 1.0; return s
        if pattern == "cluster":
            ci = rng.integers(0, len(ccen), k)
            cart = to_cart(ccen[ci], box) + rng.normal(0, 1, (k, 3)) * csig[ci][:, None]
            return to_frac(cart, box)
        if pattern == "seam":     # atoms hugging the faces/edges/corners of the cell, each with a partner across the seam
            s = rng.uniform(0, 1, (k, 3))
            snap = rng.random((k, 3)) < 0.5
            s = np.where(snap, np.where(rng.random((k, 3)) < 0.5, rng.uniform(0, 0.03, (k, 3)), 1 - rng.uniform(0, 0.03, (k, 3))), s)
            half = k // 2
            for m in range(half, k):          # second half: a partner at 0.3 .. 0.95 rc from an atom of the first half
                d = rng.normal(size=3); d *= rng.uniform(0.3, 0.95 * rc) / np.linalg.norm(d)
                s[m] = (to_frac((to_cart(s[m - half][None], box) + d), box)[0]) % 1.0
            return s
        return rng.uniform(0, 1, (k, 3))

    # ---- units: chains of atoms joined by bonded-like exceptions
    far_focus = focus in ("far_exc",)
    pmulti = 0.0 if pattern == "liquid" else (0.45 if focus in ("generic", "groups_mix", "custom_table", "offsets") else 0.25)
    centers_frac = liquid_sites if liquid_sites is not None else draw(nunits)
    unit_sizes = np.ones(nunits, int)
    if pmulti > 0: unit_sizes = rng.choice([1, 2, 3, 4], nunits, p=[1 - pmulti, pmulti * .5, pmulti * .25, pmulti * .25])
    coin = np.zeros(nunits, bool)
    if focus == "coincident" or (focus == "generic" and not md and rng.random() < 0.15):
        k = max(1, nunits // 10) if focus == "coincident" else int(rng.integers(1, 3))
        for i in rng.choice(nunits, min(k, nunits), replace=False):
            unit_sizes[i] = 2; coin[i] = True
    offs = []
    for m, size in enumerate(unit_sizes):
        for _ in range(50):
            o = [np.zeros(3)]
            for _k in range(size - 1):
                d = rng.normal(size=3); d /= np.linalg.norm(d)
                o.append(o[-1] + d * rng.uniform(0.1, 0.3))
            if coin[m]: o = [np.zeros(3), np.zeros(3)]
            if size < 4 or np.linalg.norm(o[3] - o[0]) >= 0.2: break
        offs.append(np.array(o))
    for _ in range(60):
        unit = np.concatenate([[m] * s for m, s in enumerate(unit_sizes)])
        P = np.concatenate([to_cart(centers_frac[m][None], box) + offs[m] for m in range(nunits)])
        bad = violators(P, box, minsep, unit)
        if not bad: break
        bad = sorted(bad)
        if _ < 40:
            centers_frac[bad] = draw(len(bad))
    if bad:   # remove what could not be placed
        keep = [m for m in range(nunits) if m not in bad]
        centers_frac = centers_frac[keep]; unit_sizes = unit_sizes[keep]; coin = coin[keep]; offs = [offs[m] for m in keep]
        nunits = len(keep)
        unit = np.concatenate([[m] * s for m, s in enumerate(unit_sizes)])
        P = np.concatenate([to_cart(centers_frac[m][None], box) + offs[m] for m in range(nunits)])
    N = len(P)
    if N < 2:
        return build(np.random.default_rng(int(rng.integers(1 << 31))), focus, cap, profile)

    # ---- LJ types
    if focus == "many_types": ntypes = int(rng.integers(70, 101))
    elif focus == "custom_table": ntypes = int(rng.choice([2, 8, 64, 75]))
    else: ntypes = int(rng.choice([1, 2, 8, 64, int(rng.integers(70, 101))]))
    if md or focus == "groups_mix": ntypes = int(rng.choice([1, 2, 8, 64]))
    ntypes = min(ntypes, N)
    sigmax = min(0.34, minsep / 0.8)
    sig_t = sigmax * rng.uniform(0.7, 1.0, ntypes); eps_t = rng.uniform(0.3 if md else 0.1, 0.8 if md else 0.7, ntypes)
    typ = np.concatenate([np.arange(ntypes), rng.integers(0, ntypes, N - ntypes)]); rng.shuffle(typ)

    if focus in ("charged_liquid", "offsets", "groups_mix"): charged = True
    elif focus in ("neutral_liquid", "custom_table_neutral"): charged = False
    elif focus in ("many_types", "few"): charged = bool(rng.random() < 0.3)
    else: charged = bool(rng.random() < 0.5)
    q = np.zeros(N)
    if charged:
        q = np.clip(rng.normal(0, 0.1 if md else 0.3, N), -0.2 if md else -0.8, 0.2 if md else 0.8); q -= q.mean()

    # ---- origin anchoring: an atom exactly at the origin / small coordinates (where a padded or empty slot might hide)
    shift = np.zeros(3)
    if focus == "origin" or (focus == "many_types" and rng.random() < 0.5) or (rng.random() < 0.15 and focus == "generic"):
        shift = -P[int(rng.integers(N))]
        if rng.random() < 0.5: shift = shift + rng.uniform(0, 0.05, 3)
    elif rng.random() < 0.3 and not md:
        shift = rng.uniform(-3, 3, 3) * rng.choice([1, 2.5])
    P = P + shift

    # ---- exceptions
    exc = {}     # (i,j) -> (chargeProd, sigma, eps)
    bonds = []
    start = np.concatenate([[0], np.cumsum(unit_sizes)])
    for m in range(nunits):
        a0 = start[m]
        for k in range(unit_sizes[m]):
            for l in range(k + 1, unit_sizes[m]):
                i, j = a0 + k, a0 + l; sep = l - k
                if sep == 3 and not coin[m]:
                    d = np.linalg.norm(P[i] - P[j]); s14 = min(0.34, d / 0.9)
                    exc[(i, j)] = (0.83 * q[i] * q[j], s14, 0.5 * np.sqrt(eps_t[typ[i]] * eps_t[typ[j]]))
                else:
                    exc[(i, j)] = (0.0, 0.3, 0.0)
                if sep == 1 and not coin[m]: bonds.append((i, j, float(np.linalg.norm(P[i] - P[j]))))
    if pattern == "liquid":   # bonded-like pairs among close neighbours of the lattice: pure exclusions and 1-4 style
        from scipy.spatial import cKDTree
        for i, j in sorted(cKDTree(P).query_pairs(0.3)):
            r = rng.random()
            if (i, j) in exc: continue
            if r < 0.15: exc[(i, j)] = (0.0, 0.3, 0.0)
            elif r < 0.25:
                d = np.linalg.norm(P[i] - P[j]); exc[(i, j)] = (0.83 * q[i] * q[j], min(0.34, d / 0.9), 0.5 * np.sqrt(eps_t[typ[i]] * eps_t[typ[j]]))
    nfar = int(rng.integers(2, 6)) if far_focus else (int(rng.integers(1, 3)) if focus == "generic" and rng.random() < 0.2 else 0)
    Lmin = min(box[0][0], box[1][1], box[2][2]); added = 0
    # far exceptions: raw (non-periodic) separation well beyond the cutoff, where the minimum image is a different, shorter vector
    cand = np.sort(rng.integers(0, N, (40000, 2)), axis=1)
    cand = cand[cand[:, 0] != cand[:, 1]]
    dvec = P[cand[:, 0]] - P[cand[:, 1]]; raw = np.linalg.norm(dvec, axis=1); mind = min_image_dist(dvec, box)
    pref = np.flatnonzero((raw >= 0.4 * Lmin) & (raw <= 0.8 * Lmin) & (raw - mind > 0.05))
    spec_range = np.flatnonzero((raw >= 0.4 * Lmin) & (raw <= 0.6 * Lmin))
    order = list(rng.permutation(pref)) + list(rng.permutation(spec_range))
    for k in order:
        if added >= nfar: break
        i, j = int(cand[k, 0]), int(cand[k, 1])
        if (i, j) in exc: continue
        # strong enough to see: the exception's own Coulomb (any chargeProd, even between uncharged atoms) and LJ at the raw distance
        exc[(i, j)] = (float(rng.choice([-1, 1]) * rng.uniform(0.1, 0.5)), float(rng.uniform(0.4, 0.9)), float(rng.uniform(0.3, 1.0)))
        added += 1
    ncoin = int(coin.sum())
    escale = 0.0; f2exc = 0.0
    for (i, j) in exc:
        r = max(float(np.linalg.norm(P[i] - P[j])), 0.05)
        s_ = 0.5 * (sig_t[typ[i]] + sig_t[typ[j]]); e_ = np.sqrt(eps_t[typ[i]] * eps_t[typ[j]])
        escale += min(4 * e_ * (s_ / r) ** 12, 1e3) + 138.935 * abs(q[i] * q[j]) / r   # LJ per pair is capped by the library at 1e3
        f2exc += (min(24 * e_ / r * abs(2 * (s_ / r) ** 12 - (s_ / r) ** 6), 1e5 * r) + 138.935 * abs(q[i] * q[j]) / r ** 2) ** 2

    # ---- forces
    system = mm.System(); system.setDefaultPeriodicBoxVectors(*(mm.Vec3(*v) for v in box))
    custom = focus == "custom_table" or (rng.random() < (0.4 if focus == "groups_mix" else 0.08) and not md)
    switch = focus == "switch" or (rng.random() < 0.2)
    mass = 20.0 if md else 12.0
    for i in range(N): system.addParticle(mass)
    nb = mm.NonbondedForce(); nb.setNonbondedMethod(nb.PME); nb.setCutoffDistance(rc)
    lrc = bool(rng.random() < 0.3)
    nb.setUseDispersionCorrection(lrc and not custom)
    sw = rc - float(rng.uniform(0.05, 0.2))
    if switch: nb.setUseSwitchingFunction(True); nb.setSwitchingDistance(sw)
    for i in range(N):
        t = typ[i]
        nb.addParticle(float(q[i]), 1.0 if custom else float(sig_t[t]), 0.0 if custom else float(eps_t[t]))
    # CHARMM-style 1-4 LJ: the exception carries the Coulomb part only, the LJ is a CustomBondForce (in its own force group)
    charmm14 = (focus == "groups_mix" and rng.random() < 0.6) or (focus == "generic" and rng.random() < 0.1)
    cb_terms = []
    for (i, j), (cp, s, e) in exc.items():
        if charmm14 and e > 0 and np.linalg.norm(P[i] - P[j]) < 0.4 * Lmin:
            cb_terms.append((int(i), int(j), float(s), float(e))); e = 0.0
        nb.addException(int(i), int(j), float(cp), float(s), float(e))
    # offsets: charge offsets on pairs of atoms, global parameter lam
    offsets = focus == "offsets" or (charged and rng.random() < 0.1)
    param_sets = [{}]
    if offsets:
        nb.addGlobalParameter("lam", 0.0)
        for i in rng.choice(N, min(N, 4) // 2 * 2, replace=False)[: min(N, 4) // 2 * 2].reshape(-1, 2):
            d = float(rng.uniform(0.1, 0.4)); nb.addParticleParameterOffset("lam", int(i[0]), d, 0.0, 0.0); nb.addParticleParameterOffset("lam", int(i[1]), -d, 0.0, 0.0)
        param_sets = [{"lam": 0.0}, {"lam": 0.7}]
    gnb = int(rng.choice([0, 0, 1, 3])) if focus == "groups_mix" else 0
    nb.setForceGroup(gnb)
    system.addForce(nb)
    if custom:
        A = np.zeros((ntypes, ntypes)); B = np.zeros((ntypes, ntypes))
        for a in range(ntypes):
            for b in range(ntypes):
                s = 0.5 * (sig_t[a] + sig_t[b]); e = np.sqrt(eps_t[a] * eps_t[b])
                A[a, b], B[a, b] = 4 * e * s ** 12, 4 * e * s ** 6
        for _ in range(int(rng.integers(0, 4))):      # NBFIX-style pair overrides (kept clash-safe: shrink the repulsion never)
            a, b = rng.integers(0, ntypes, 2); f = rng.uniform(1.0, 1.5)
            A[a, b] = A[b, a] = A[a, b] * rng.uniform(1.0, 1.5); B[a, b] = B[b, a] = B[a, b] * f
        cn = mm.CustomNonbondedForce("acoef(type1, type2)/r^12 - bcoef(type1, type2)/r^6;")
        cn.addPerParticleParameter("type")
        cn.addTabulatedFunction("acoef", mm.Discrete2DFunction(ntypes, ntypes, A.flatten().tolist()))
        cn.addTabulatedFunction("bcoef", mm.Discrete2DFunction(ntypes, ntypes, B.flatten().tolist()))
        cn.setNonbondedMethod(cn.CutoffPeriodic); cn.setCutoffDistance(rc)
        if switch: cn.setUseSwitchingFunction(True); cn.setSwitchingDistance(sw)
        for i in range(N): cn.addParticle([float(typ[i])])
        for (i, j) in exc: cn.addExclusion(int(i), int(j))
        cn.setForceGroup(gnb)
        system.addForce(cn)
    if bonds:
        hb = mm.HarmonicBondForce(); hb.setForceGroup(int(rng.choice([1, 2])) if focus == "groups_mix" else 1)
        for i, j, r0 in bonds: hb.addBond(int(i), int(j), r0 * float(rng.uniform(0.95, 1.05)), 2e5)
        system.addForce(hb)
    g14 = None
    if cb_terms:
        cb = mm.CustomBondForce("4*eps*((sigma/r)^12-(sigma/r)^6)"); cb.addPerBondParameter("sigma"); cb.addPerBondParameter("eps")
        for i, j, sg_, ep_ in cb_terms: cb.addBond(i, j, [sg_, ep_])
        g14 = int(rng.choice([gnb, gnb, 4, 5])) if focus == "groups_mix" else gnb
        cb.setForceGroup(g14); system.addForce(cb)
    groups = {"nb": gnb, "bond": hb.getForceGroup() if bonds else None, "lj14": g14}
    nbond_like = len(exc)
    desc = (f"rc={rc} box={'cubic' if shape == 'cubic' else shape}[{box[0][0]:.2f},{box[1][1]:.2f},{box[2][2]:.2f};tilt {box[1][0]:.2f},{box[2][0]:.2f},{box[2][1]:.2f}] "
            f"{pattern} N={N} types={ntypes} {'charged' if charged else 'neutral'} exc={nbond_like} far={added} coin={ncoin}"
            f"{' custom-table' if custom else ''}{' charmm14-g%s' % g14 if cb_terms else ''}{' switch' if switch else ''}{' lrc' if (lrc and not custom) else ''}{' offsets' if offsets else ''}"
            f"{' origin' if np.abs(P).min() < 1e-9 else ''}")
    # the size of the pair-energy terms that the energy is a sum of (each capped as the library caps LJ): float roundoff scales with it
    from scipy.spatial import cKDTree
    Wp = to_cart(to_frac(P, box) % 1.0, box)
    shs = np.array([i * np.array(box[0]) + j * np.array(box[1]) + k * np.array(box[2]) for i, j, k in itertools.product((-1, 0, 1), repeat=3)])
    sdm = cKDTree(Wp).sparse_distance_matrix(cKDTree((Wp[None] + shs[:, None]).reshape(-1, 3)), rc, output_type="ndarray")
    ii, jj_, dd = sdm["i"], sdm["j"] % N, np.maximum(sdm["v"], 0.05)
    keep = ii < jj_
    ii, jj_, dd = ii[keep], jj_[keep], dd[keep]
    excset = {a * N + b for a, b in exc}
    notexc = ~np.isin(ii * N + jj_, np.fromiter(excset, np.int64, len(excset))) if excset else np.ones(len(ii), bool)
    ss = 0.5 * (sig_t[typ[ii]] + sig_t[typ[jj_]]); ee = np.sqrt(eps_t[typ[ii]] * eps_t[typ[jj_]])
    escale += float(np.minimum(4 * ee * (ss / dd) ** 12, 1e3)[notexc].sum() + np.minimum(4 * ee * (ss / dd) ** 6, 1e3)[notexc].sum())
    fpair = np.minimum(24 * ee / dd * np.abs(2 * (ss / dd) ** 12 - (ss / dd) ** 6), 1e5 * dd) + 138.935 * np.abs(q[ii] * q[jj_]) / dd ** 2
    fscale = float(np.sqrt((fpair[notexc] ** 2).sum() + f2exc))    # RMS-sum of the pair forces: absolute float noise scale of the net forces
    fscale += 0.5 * 138.935 * float((q ** 2).sum()) / rc ** 2   # PME's absolute force accuracy scales with the charges, not the nearby pairs
    cscale = 138.935 * float((q ** 2).sum()) * 3 / rc    # Ewald self/reciprocal terms that cancel in float
    return Spec(system, P, box, desc, charged, param_sets=param_sets, groups=groups, ntypes=ntypes, natoms=N, escale=escale, cscale=cscale, fscale=fscale, excpairs=set(exc))


# ------------------------------------------------------------------------------------------------------------------ static
def convert(system, pair_lists):
    conv, _ = vroommnb.accelerate(mm.XmlSerializer.clone(system), None, pair_lists=pair_lists)
    return conv


def case_static(sp, tier, rng):
    r = Result(sp.fscale)
    names = list(VARIANTS)
    if sp.ntypes > 64: names.remove("subchunk")      # > 64 types: the sub-chunk kernel is the default one already
    if tier == "quick":
        names = ["strict"] + [str(rng.choice(names[1:]))]
    stock = sp.system
    ref_stock = make_ctx(stock, REF)
    ref_tight = make_ctx(tight(stock), REF) if sp.charged else ref_stock
    conv_strict = convert(stock, "strict")
    ref_conv = make_ctx(conv_strict, REF) if sp.charged else None
    ref = {}
    for ps in sp.param_sets:
        key = tuple(sorted(ps.items()))
        ref[key] = {"stock": ef(ref_stock, sp.pos, sp.box, ps)}
        ref[key]["wit"] = (0.0, 0.0)
        if not sp.charged:
            # stock's own CUDA platform as a witness: its float error against Reference bounds what ours may show; if it is
            # above 1e-4 the Reference result is the outlier (OpenMM's Reference neighbor list in strongly tilted boxes
            # with a CustomNonbondedForce) and the witness is the reference for this case
            wit = ef(make_ctx(stock, CUDA), sp.pos, sp.box, ps)
            w = err(*wit, *ref[key]["stock"], sp.fscale)
            if w[0] > TOL["witness"]["outlier_force"]:
                r.notes.append(f"Reference-platform stock disagrees with stock CUDA (relF {w[0]:.2g}); stock CUDA used"); ref[key]["stock"] = wit
            else: ref[key]["wit"] = w
        if sp.charged:
            ref[key]["tight"] = ef(ref_tight, sp.pos, sp.box, ps)
            ref[key]["conv"] = ef(ref_conv, sp.pos, sp.box, ps)
            stock_def = ef(ref_stock, sp.pos, sp.box, ps)
            # stock's CUDA platform (double) as a witness of the converged baseline: OpenMM's Reference neighbor list misses
            # pairs in some strongly tilted boxes (e.g. static:far_exc:quick:1078591222, relF 4e-3 against stock CUDA, which
            # agrees with ours); where the two disagree the CUDA result is the baseline, and the stock yardstick is taken there
            wit = ef(make_ctx(tight(stock), CUDA, props={"Precision": "double"}), sp.pos, sp.box, ps)
            if err(*wit, *ref[key]["tight"], sp.fscale)[0] > TOL["witness"]["outlier_force"]:
                r.notes.append("Reference-platform stock PME disagrees with stock CUDA; stock CUDA (double) used as the baseline")
                ref[key]["tight"] = wit
                stock_def = ef(make_ctx(stock, CUDA, props={"Precision": "double"}), sp.pos, sp.box, ps)
            ref[key]["stock_err"] = err(*stock_def, *ref[key]["tight"], sp.fscale)[::-1]   # (dE, relF)
    ctxs = {}
    for v in names:
        pl, env = VARIANTS[v]
        try:
            with Env(env):
                conv = convert(stock, pl)
                ctxs[v] = make_ctx(conv, CUDA, env)
            for ps in sp.param_sets:
                key = tuple(sorted(ps.items())); R = ref[key]
                got = ef(ctxs[v], sp.pos, sp.box, ps)
                tag = f"{v}{ps or ''}"
                if sp.charged:
                    r.exact(f"{tag} vs converted-on-Reference", got, R["conv"], ftol=RELF_CHARGED, escale=sp.escale, cscale=sp.cscale, m="conv")
                    r.yard(f"{tag} vs stock tight PME", got, R["tight"], *R["stock_err"], escale=sp.escale, cscale=sp.cscale)
                else:
                    r.exact(f"{tag} vs stock", got, R["stock"], escale=sp.escale, wit=R["wit"], m="stock")
        except mm.OpenMMException as ex:
            ctxs.pop(v, None); r.check(f"{v} raised {str(ex)[:90]}", False)
    if "strict" not in ctxs: return r      # the strict context could not even be built: already a failure
    # invariants on the first (strict) context, at the first parameter set
    ps0 = sp.param_sets[0]; ctx = ctxs["strict"]
    base = ef(ctx, sp.pos, sp.box, ps0)
    rng2 = np.random.default_rng(int(rng.integers(1 << 31)))
    A = np.array(sp.box)
    for k, t in enumerate([rng2.uniform(-10, 10, 3), A[0] * rng2.integers(-2, 3) + A[1] * rng2.integers(-2, 3) + A[2] * rng2.integers(-2, 3)]):
        got = ef(ctx, sp.pos + t, sp.box, ps0)
        if sp.charged:     # PME's grid is not translation invariant to better than its own accuracy: use the yardstick
            sf = ref[tuple(sorted(ps0.items()))]["stock_err"][1]
            ftol, etol = max(TRANS_F, TOL["translation_charged"]["stock_factor"] * sf), None
        else: ftol = TRANS_F
        rf, de = err(*got, *base, sp.fscale)
        okE = de <= (TRANS_E * abs(base[0]) + EATOL + TOL["translation_charged"]["exclusion_factor"] * ESCALE_TOL * sp.escale if not sp.charged else
                     TOL["translation_charged"]["stock_factor"] * ref[tuple(sorted(ps0.items()))]["stock_err"][0] + TOL["translation_charged"]["energy_abs"] + TOL["translation_charged"]["energy_rel"] * abs(base[0])
                     + TOL["translation_charged"]["exclusion_factor"] * ESCALE_TOL * sp.escale)
        r.check(f"translation {k}", rf <= ftol and okE, relF=rf, dE=de)
    # finite differences on a few atoms (strict context, original positions)
    ef(ctx, sp.pos, sp.box, ps0)
    e0, f0 = base
    h = 2e-3
    for i in rng2.choice(sp.natoms, min(3, sp.natoms), replace=False):
        fd = np.zeros(3)
        for d in range(3):
            pp = sp.pos.copy(); pp[i, d] += h; ep = ef(ctx, pp)[0]
            pp[i, d] -= 2 * h; em = ef(ctx, pp)[0]
            fd[d] = -(ep - em) / (2 * h)
        noise = (TOL["finite_difference"]["energy_noise_rel"] * (abs(e0) + TOL["finite_difference"]["energy_noise_offset"]) * (TOL["finite_difference"]["charged_factor"] if sp.charged else TOL["finite_difference"]["neutral_factor"])
                 + TOL["finite_difference"]["exclusion_factor"] * ESCALE_TOL * sp.escale) / (2 * h)
        dev = float(np.linalg.norm(fd - f0[i])); tol = TOL["finite_difference"]["force_rel"] * float(np.linalg.norm(f0[i])) + noise + TOL["finite_difference"]["force_abs"]
        r.check(f"finite-difference atom {i}", dev <= tol, fd_dev=dev, fd_tol_ratio=dev / tol)
    return r


# ------------------------------------------------------------------------------------------------------------------ groups
def case_groups(sp, tier, rng):
    r = Result(sp.fscale)
    stock = sp.system
    gset = sorted({g for g in sp.groups.values() if g is not None})
    sets = [{g} for g in gset] + ([set(gset)] if len(gset) > 1 else [])
    sets.append(set(range(32)))
    ref_stock = make_ctx(stock, REF); ref_tight = make_ctx(tight(stock), REF) if sp.charged else ref_stock
    ref_cuda = make_ctx(stock, CUDA); ref_cuda.setPeriodicBoxVectors(*sp.box); ref_cuda.setPositions(sp.pos)
    lists = ["strict", LISTS] if tier == "full" else ["strict"]
    for pl in lists:
        conv = convert(stock, pl); ctx = make_ctx(conv, CUDA)
        ctx.setPeriodicBoxVectors(*sp.box); ctx.setPositions(sp.pos)
        for gs in sets:
            ref_stock.setPeriodicBoxVectors(*sp.box); ref_stock.setPositions(sp.pos)
            e_s, f_s = ef(ref_stock, groups=gs)
            got = ef(ctx, groups=gs)
            if sp.charged:
                ref_tight.setPeriodicBoxVectors(*sp.box); ref_tight.setPositions(sp.pos)
                e_t, f_t = ef(ref_tight, groups=gs)
                se, sf = abs(e_s - e_t), err(e_s, f_s, e_t, f_t, sp.fscale)[0]
                r.yard(f"groups {sorted(gs) if len(gs) < 5 else 'all'} ({pl if isinstance(pl, str) else 'fixed'})", got, (e_t, f_t), se, sf, escale=sp.escale, cscale=sp.cscale)
            else:
                r.exact(f"groups {sorted(gs) if len(gs) < 5 else 'all'} ({pl if isinstance(pl, str) else 'fixed'})", got, (e_s, f_s), escale=sp.escale, wit=err(*ef(ref_cuda, groups=gs), e_s, f_s, sp.fscale))
    return r


# --------------------------------------------------------------------------------------------------------------- scenarios
SCENARIOS = ["md", "setPositions", "setState", "checkpoint", "stepcount", "box", "setParameter", "minimize"]


def case_scenario(kind, sp, tier, rng, lists):
    r = Result(sp.fscale)
    seed = int(rng.integers(1 << 30))
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds); integ.setRandomNumberSeed(seed % 10000)
    conv, fast = vroommnb.accelerate(mm.XmlSerializer.clone(sp.system), integ, pair_lists=lists)
    ctx = mm.Context(conv, fast, CUDA, {"Precision": "mixed"})
    ctx.setPeriodicBoxVectors(*sp.box); ctx.setPositions(sp.pos)
    ps0 = dict(sp.param_sets[0])
    for k, v in ps0.items(): ctx.setParameter(k, v)
    if sp.charged:
        ref_a = ref_c = make_ctx(mm.XmlSerializer.clone(conv), REF); ref_t = make_ctx(tight(sp.system), REF); ref_s = make_ctx(sp.system, REF)
    else:
        ref_a = make_ctx(sp.system, REF); ref_t = ref_s = None; ref_c = make_ctx(mm.XmlSerializer.clone(conv), REF); ref_w = make_ctx(sp.system, CUDA)

    def verify(tag, st=None, yard=False):
        st = st or ctx.getState(getEnergy=True, getForces=True, getPositions=True, getParameters=True)
        e = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole); f = st.getForces(asNumpy=True).value_in_unit(KJ)
        pos = st.getPositions(asNumpy=True).value_in_unit(u.nanometer); box = st.getPeriodicBoxVectors()
        pr = {k: v for k, v in st.getParameters().items() if k in ps0}
        clash = has_clash(pos, box, sp.excpairs)
        r.fscale = max(r.fscale, float(np.linalg.norm(f)))   # float noise follows the largest forces the run has seen, not this instant's (a minimized state has small ones)
        if clash and f"clash {tag}" not in r.notes: r.notes.append(f"clash {tag}: compared with the converted System on Reference")
        ra = ef(ref_c if clash else ref_a, pos, box, pr); wit = (0.0, 0.0)
        if not sp.charged and not clash:
            w = err(*ef(ref_w, pos, box, pr), *ra, sp.fscale); wit = w
        if os.environ.get("E2E_DEBUG"): print(f"   [{tag}] |f0|={np.linalg.norm(ra[1]):.4g} |df|={np.linalg.norm(f - ra[1]):.4g} fscale={sp.fscale:.4g} max|f0|={np.abs(ra[1]).max():.4g} dE={e - ra[0]:.4g} E={ra[0]:.6g}")
        r.exact(tag, (e, f), ra, ftol=RELF_CHARGED if sp.charged else RELF, escale=sp.escale, cscale=sp.cscale, wit=wit)
        if sp.charged and yard and not clash:
            t = ef(ref_t, pos, box, pr); s = ef(ref_s, pos, box, pr)
            rs = err(*s, *t, sp.fscale)
            r.yard(tag + " (vs tight PME)", (e, f), t, rs[1], rs[0], escale=sp.escale, cscale=sp.cscale)

    def snap(**kw): return ctx.getState(getPositions=True, getVelocities=True, getParameters=True, **kw)

    minimize_here = kind == "minimize"
    if not minimize_here:
        mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 80)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, seed % 1000 + 1)
    fast.step(20); verify("warmup", yard=True)
    snapA = None
    for i in range(3):
        fast.step(50 if tier == "full" else 40); verify(f"md step {(i + 1) * 50}")
        if i == 0: snapA = snap(); chkA = ctx.createCheckpoint()
    snapB = snap()
    fast.step(40)
    if kind == "md":
        pass
    elif kind == "setPositions":
        ctx.setPositions(snapA.getPositions()); verify("setPositions(earlier) first eval", yard=True)
        fast.step(1); ctx.setPositions(snapB.getPositions()); verify("step(1) then setPositions(later) first eval", yard=True)
        fast.step(10); ctx.setPositions(snapA.getPositions()); fast.step(25); verify("setPositions then step(25)")
    elif kind == "setState":
        ctx.setState(snapA); verify("setState(earlier) first eval", yard=True)
        fast.step(30); verify("setState then step(30)")
        fast.step(1); ctx.setState(snapB); verify("step(1) then setState(later) first eval", yard=True)
    elif kind == "checkpoint":
        ctx.loadCheckpoint(chkA); verify("loadCheckpoint(earlier) first eval", yard=True)
        fast.step(30); verify("loadCheckpoint then step(30)")
        ctx.loadCheckpoint(chkA); fast.step(1); verify("loadCheckpoint then step(1)")
    elif kind == "stepcount":
        ctx.setStepCount(0); fast.step(10); verify("setStepCount(0), step(10)", yard=True)
        ctx.setStepCount(0); ctx.setPositions(snapA.getPositions()); fast.step(7); verify("setStepCount(0), setPositions, step(7)")
        ctx.setStepCount(3); fast.step(30); verify("setStepCount(3), step(30)")
    elif kind == "box":
        bx = np.array(sp.box); Lmin = min(sp.box[0][0], sp.box[1][1], sp.box[2][2])
        s = float(rng.uniform(0.01, 0.02)) * (1 if rng.random() < 0.6 else -1)
        newbox = tuple(mm.Vec3(*(v * (1 + s))) for v in bx)
        ctx.setPeriodicBoxVectors(*newbox); verify(f"box scale {s:+.3f} first eval", yard=True)
        fast.step(15); verify("box change then step(15)")
        ctx.setPeriodicBoxVectors(*(mm.Vec3(*v) for v in bx)); verify("box restored first eval")
    elif kind == "setParameter":
        ctx.setParameter("lam", 0.8); verify("setParameter(lam=0.8) first eval", yard=True)
        fast.step(10); verify("setParameter then step(10)")
        ctx.setParameter("lam", 0.2); verify("setParameter(lam=0.2) first eval")
    elif kind == "minimize":
        fast.step(20)
        mm.LocalEnergyMinimizer.minimize(ctx, 5.0, 60); verify("minimize first eval", yard=True)
        fast.step(20); verify("minimize then step(20)")
    return r


# ------------------------------------------------------------------------------------------------------------------ examples
def case_examples(name, ex, tier, rng):
    r = Result()
    if name == "amber":
        inpcrd = app.AmberInpcrdFile(os.path.join(ex, "input.inpcrd"))
        prmtop = app.AmberPrmtopFile(os.path.join(ex, "input.prmtop"), periodicBoxVectors=inpcrd.boxVectors)
        stock = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=1 * u.nanometer, constraints=app.HBonds)
        pos = np.array(inpcrd.positions.value_in_unit(u.nanometer)); box = inpcrd.boxVectors
    else:
        import lzma
        stock = mm.XmlSerializer.deserialize(lzma.open(os.path.join(ex, "gpcr", "system_hmr.xml.xz"), "rt").read())
        st = mm.XmlSerializer.deserialize(lzma.open(os.path.join(ex, "gpcr", "equilibrated_state.xml.xz"), "rt").read())
        pos = st.getPositions(asNumpy=True).value_in_unit(u.nanometer); box = st.getPeriodicBoxVectors()
        for k in reversed(range(stock.getNumForces())):
            if isinstance(stock.getForce(k), (mm.MonteCarloBarostat, mm.MonteCarloMembraneBarostat)): stock.removeForce(k)
    Lb = np.diag(np.array([[v.value_in_unit(u.nanometer) for v in vec] for vec in box]))
    shifts = [(0, 0, 0), (0.37, 0.81, 0.23)] if tier == "quick" or name == "gpcr" else [(0, 0, 0), (0.05, 0.5, 0.25), (0.5, 0, 0.5), (0.2, 0.8, 0.97)]
    conv = convert(stock, "strict")
    ref_conv = make_ctx(conv, REF); ref_t = make_ctx(tight(stock), REF); ref_s = make_ctx(stock, REF)
    variants = ["strict", "fixed", "fused", "subchunk"] if tier == "full" else ["strict", "fixed"]
    ctxs = {}
    for v in variants:
        pl, env = VARIANTS[v]
        with Env(env): ctxs[v] = make_ctx(convert(stock, pl), CUDA, env)
    for s in shifts:
        P = pos + np.array(s) * Lb
        rc_ = ef(ref_conv, P, box); rt = ef(ref_t, P, box); rs = ef(ref_s, P, box); sf = err(*rs, *rt)
        for v, c in ctxs.items():
            got = ef(c, P, box)
            r.exact(f"{name} shift={s} {v} vs converted-on-Reference", got, rc_, ftol=RELF_CHARGED, escale=1e4, cscale=1e5)
            r.yard(f"{name} shift={s} {v} vs tight PME", got, rt, sf[1], sf[0], escale=1e4, cscale=1e5)
    return r


# ----------------------------------------------------------------------------------------------------------------- runner
def case_ids(tier, seed):
    """The ordered list of case ids of a tier for a master seed."""
    rng = np.random.default_rng(seed)
    nstatic, ngroups, nscen = {"quick": (119, 8, 2), "full": (360, 20, 6)}[tier]
    ids = []
    for i in range(nstatic): ids.append(f"static:{FOCI[i % len(FOCI)]}:{tier}:{int(rng.integers(1 << 31))}")
    for i in range(ngroups): ids.append(f"groups:groups_mix:{tier}:{int(rng.integers(1 << 31))}")
    for rep in range(nscen):
        for k in SCENARIOS:
            lst = "fixed" if rep % 3 != 2 else "strict"
            ids.append(f"scenario-{k}-{lst}:generic:{tier}:{int(rng.integers(1 << 31))}")
    ids.append("examples:amber:" + tier + ":0")
    if tier == "full": ids.append("examples:gpcr:full:0")
    return ids


def build_ok(rng, focus, cap, profile="static"):
    """build(), redrawn while vroommnb.check() refuses the System for its box alone (a rectangular box too small for the
    pair search's column grid is documented as unsupported, though wider than three cutoffs)."""
    for _ in range(200):
        sp = build(rng, focus, cap, profile)
        rep = vroommnb.check(mm.XmlSerializer.clone(sp.system))
        if rep.ok or "box" not in str(rep).split("NOT supported")[-1]: return sp
    raise RuntimeError("could not draw an accepted box")


def run_case(cid, ex):
    kind, focus, tier, seed = cid.split(":")
    seed = int(seed); rng = np.random.default_rng(seed)
    cap = 1500 if tier == "quick" else 3000
    if kind == "examples":
        return "-", case_examples(focus, ex, tier, rng)
    if kind.startswith("scenario"):
        _, sk, lst = kind.split("-")
        sp = None
        for attempt in range(20):
            sp = build_ok(rng, "offsets" if sk == "setParameter" else (rng.choice(["generic", "charged_liquid", "neutral_liquid"])), cap=1200 if tier == "quick" else 2500, profile="md")
            if sk == "setParameter" and sp.param_sets == [{}]: continue
            break
        return sp.desc, case_scenario(sk, sp, tier, rng, LISTS if lst == "fixed" else "strict")
    sp = build_ok(rng, focus, cap)
    if kind == "groups": return sp.desc, case_groups(sp, tier, rng)
    return sp.desc, case_static(sp, tier, rng)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", choices=["quick", "full"], default="quick")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--examples", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "examples"))
    ap.add_argument("--case-id", action="append", default=[])
    ap.add_argument("--case", type=int, action="append", default=[], help="index into the (--tier, --seed) case list")
    ap.add_argument("--only", default="", help="comma list of case kinds: static,groups,scenario,examples")
    ap.add_argument("--range", default="", help="START:END slice of the (--tier, --seed) case list (to run a tier in shards)")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    ids = case_ids(a.tier, a.seed)
    if a.list:
        for i, c in enumerate(ids): print(i, c)
        return 0
    if a.case_id: ids = [c for s in a.case_id for c in s.split(",")]
    elif a.case: ids = [ids[i] for i in a.case]
    if a.range:
        lo, hi = (int(x) if x else None for x in a.range.split(":"))
        ids = ids[lo:hi]
    if a.only: ids = [c for c in ids if c.split(":")[0].split("-")[0] in a.only.split(",")]
    t0 = time.time(); failed = []; ncheck = 0
    print(f"openvroomm {getattr(vroommnb, '__version__', '?')}  openmm {mm.__version__}  tier={a.tier} seed={a.seed} cases={len(ids)}", flush=True)
    for n, cid in enumerate(ids):
        t = time.time()
        try:
            desc, r = run_case(cid, a.examples)
            status = "FAIL" if r.fails else "PASS"; ncheck += r.n
            met = " ".join(f"{k}={v:.2g}" for k, v in r.worst.items())
            print(f"{status} [{n + 1}/{len(ids)}] {cid} {time.time() - t:.1f}s {met} | {desc}", flush=True)
            for nt in r.notes: print(f"      note: {nt}", flush=True)
            for fl in r.fails[:6]: print(f"      - {fl}", flush=True)
            if r.fails: failed.append((cid, r.fails))
        except Exception as ex:
            tb = traceback.format_exc().strip().splitlines()
            print(f"FAIL [{n + 1}/{len(ids)}] {cid} {time.time() - t:.1f}s EXCEPTION {type(ex).__name__}: {str(ex)[:200]}", flush=True)
            print("      " + " | ".join(tb[-3:])[:400], flush=True)
            failed.append((cid, [f"exception {type(ex).__name__}: {str(ex)[:200]}"]))
    print(f"\n{len(ids) - len(failed)}/{len(ids)} cases passed, {ncheck} checks, {time.time() - t0:.0f}s", flush=True)
    if failed:
        print("\nFAILED CASES (reproduce with):")
        for cid, fl in failed: print(f"  python {os.path.basename(__file__)} --case-id {cid} --examples {a.examples}    # {fl[0][:120]}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
