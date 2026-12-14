"""VroommNonbondedForce on the Reference and CPU platforms (platforms/reference), checked against independent references.

usage: python test_reference.py [SYSTEM_DIR]      (SYSTEM_DIR: system_hmr.xml + equilibrated_state.xml, e.g. the receptor)

Runs without a GPU:
  1. tiny systems (64 atoms; erfc mode, long-range kernel with and without reciprocal space, orders 4/5/6, both
     influence functions, exceptions with chargeProd and LJ, exclusions beyond the cutoff, a repeated exception,
     switch on/off, rectangular and triclinic boxes, net charge, dispersion coefficient) against a brute-force numpy
     implementation written here (all pairs and images; the mesh with the same grid and influence function, itself
     checked against prolate.spme), plus finite differences of the energy;
  2. accelerate()-converted TIP3P boxes (rectangular, dodecahedron) and SYSTEM_DIR's system: electrostatics against
     prolate.py's fp64 total() at the force's own grid (rectangular boxes), and the whole System against stock
     OpenMM PME (tolerance 1e-6) on the CPU platform (a sanity bound: different splittings);
  3. Context creation on "CPU" and "Reference", updateParametersInContext, global-parameter charge offsets, force
     groups, the soft-core error, and an energy minimization through a severe clash on the CPU platform.
With a working CUDA platform (else SKIP):
  4. CPU vs CUDA energies and forces of the same accelerated Systems, and OpenMM's minimizer on CUDA through a severe
     clash (its CPU fallback evaluates the System with this kernel) and on SYSTEM_DIR's equilibrated state.
"""
import os, sys, time
import xml.etree.ElementTree as ET
import numpy as np
import openmm as mm
from openmm import app, unit
from scipy.special import erfc as sp_erfc, erf as sp_erf

import vroommnb
from vroommnb import VroommNonbondedForce, prolate
from vroommnb.convert import _prolate_setup
from vroommnb.limits import lj_cap, lj_cap_point
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # tests/ (tolerances.py)
import tolerances
TOL = tolerances.load("reference")

KE = 138.935456
failed = []


def report(status, name, msg=""):
    print(f"{status:4s}  {name}{': ' + msg if msg else ''}", flush=True)
    if status == "FAIL":
        failed.append(name)


def check(ok, name, msg=""):
    report("PASS" if ok else "FAIL", name, msg)


def have_cuda():
    try:
        plat = mm.Platform.getPlatformByName("CUDA")
        s = mm.System(); s.addParticle(1.0)
        mm.Context(s, mm.VerletIntegrator(0.001), plat)
        return True
    except Exception:
        return False


def find_cp(system):
    for f in system.getForces():
        c = VroommNonbondedForce.cast(f)
        if c is not None:
            return c
    return None


def evaluate(system, positions, box, platform, groups=-1, props=None):
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName(platform), props or {})
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*v) for v in box])
    ctx.setPositions(positions)
    st = ctx.getState(getEnergy=True, getForces=True, groups=groups)
    return (st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
            np.asarray(st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)))


def force_xml(force):
    """The VroommNonbondedForce's serialized fields (the Python API has no getters for the kernel tables)."""
    return ET.fromstring(mm.XmlSerializer.serialize(force))


def xml_list(node, name):
    return [float(v.get("v")) for v in node.find(name)]


def frel(F, G):
    """RMS force difference relative to the RMS force."""
    return float(np.sqrt(np.mean(np.sum((F - G) ** 2, 1)) / np.mean(np.sum(G ** 2, 1))))


def fmax(F, G):
    """Largest per-atom force difference relative to the largest force."""
    return float(np.max(np.linalg.norm(F - G, axis=1)) / np.max(np.linalg.norm(G, axis=1)))


# ---- 1. brute-force numpy reference ----------------------------------------------------------------------------------
class Tiny:
    """A hand-built VroommNonbondedForce system and everything the numpy reference needs."""

    def __init__(self, box, mode, rc=0.8, rs=0.7, order=5, influence=1, grid=None, seed=1, repeat=False, dispersion=0.0,
                 consistent=False):
        rng = np.random.default_rng(seed)
        self.box = np.array(box, float)
        self.rc, self.rs, self.mode, self.alpha = rc, rs, mode, 3.5
        f = (np.stack(np.meshgrid(*[np.arange(4)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5) / 4
        f = f + rng.uniform(-0.04, 0.04, f.shape)
        pos = f @ self.box
        # some atoms moved by lattice vectors: the kernels must wrap
        shift = rng.integers(-2, 3, size=(len(pos), 3)) * (rng.uniform(size=(len(pos), 1)) < 0.3)
        self.pos = pos + shift @ self.box
        self.n = n = len(pos)
        self.nt = 3
        self.types = rng.integers(0, self.nt, n)
        sig = rng.uniform(0.25, 0.35, self.nt); eps = rng.uniform(0.2, 1.0, self.nt)
        S = 0.5 * (sig[:, None] + sig[None, :]); E = np.sqrt(eps[:, None] * eps[None, :])
        self.A = 4 * E * S ** 12; self.B = 4 * E * S ** 6
        self.cap = {}   # (ti, tj): the LJ cap point (lj_cap_point)
        self.q = rng.normal(0, 0.5, n)                      # net charge != 0: background term
        # exceptions: near pairs (chargeProd and LJ, plain exclusions), one pair beyond the cutoff
        d = self.min_image(self.pos[:, None] - self.pos[None, :])
        r = np.linalg.norm(d, axis=-1)
        near = [(i, j) for i in range(n) for j in range(i + 1, n) if r[i, j] < 0.75]
        far = [(i, j) for i in range(n) for j in range(i + 1, n) if r[i, j] > rc + 0.05]
        pick = [near[k] for k in rng.choice(len(near), 14, replace=False)] + [far[0], far[1]]
        self.ex = []
        for k, (i, j) in enumerate(pick):
            if k % 3 == 0:
                self.ex.append((i, j, 0.0, 0.0, 0.0))                   # exclusion
            elif k % 3 == 1:
                self.ex.append((i, j, 0.5 * self.q[i] * self.q[j], 0.0, 0.0))   # scaled 1-4 Coulomb
            else:
                self.ex.append((i, j, 0.8 * self.q[i] * self.q[j], 0.3, 0.4))   # with exception LJ
        if repeat:   # a pair named by two exceptions
            i, j = pick[1]
            self.ex.append((j, i, -0.2 * self.q[i] * self.q[j], 0.28, 0.3))
        self.dispersion = dispersion
        self.force = cpf = VroommNonbondedForce(rc, rs, self.alpha if mode == "erfc" else 0.0)
        for i in range(n):
            cpf.addParticle(float(self.q[i]), int(self.types[i]))
        cpf.setTypeTable(self.nt, list(self.A.ravel()), list(self.B.ravel()))
        for (i, j, cp, s, e) in self.ex:
            cpf.addException(int(i), int(j), float(cp), float(s), float(e))
        cpf.setDispersionCoefficient(dispersion)
        self.recip = mode == "recip"
        if mode != "erfc":
            scratch = VroommNonbondedForce(rc, rs, 0.0)
            info = _prolate_setup(scratch, rc, self.box.tolist(), c=10.0, spacing=None, order=order, poly_terms=8,
                                  influence={0: "spme", 1: "averaged"}[influence])
            x = force_xml(scratch)
            lr, rs_ = x.find("LongRangeKernel"), x.find("ReciprocalSpace")
            self.pe, self.pf = xml_list(lr, "EnergyPoly"), xml_list(lr, "ForcePoly")
            self.u0, self.m2 = float(lr.get("u0")), float(lr.get("m2"))
            if consistent:   # (du/dr)/r = 4/rc^2 du/dy exactly (the converter truncates both series separately)
                self.pf = list(np.polynomial.polynomial.polyder(self.pe) * 4 / rc ** 2)
            cpf.setLongRangeKernel(self.pe, self.pf, self.u0, self.m2)
            if self.recip:
                self.grid = list(grid) if grid is not None else info["grid"]
                self.order, self.influence = order, influence
                self.dk, self.H = float(rs_.get("dk")), np.array(xml_list(rs_, "H"))
                cpf.setReciprocalSpace(*self.grid, order, self.dk, list(self.H))
                cpf.setReciprocalInfluence(influence)
        self.system = mm.System()
        for i in range(n):
            self.system.addParticle(1.0)
        self.system.setDefaultPeriodicBoxVectors(*[mm.Vec3(*v) for v in self.box])
        self.system.addForce(cpf)

    def min_image(self, d):
        """Minimum image of displacement(s) d, by brute force over lattice translations."""
        T = np.array([i * self.box[0] + j * self.box[1] + k * self.box[2]
                      for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3)])
        f = d @ np.linalg.inv(self.box)
        cand = ((f - np.round(f)) @ self.box)[..., None, :] + T
        k = np.argmin(np.sum(cand ** 2, -1), -1)
        return np.take_along_axis(cand, k[..., None, None], -2)[..., 0, :]

    def coul(self, r):
        """Short-range Coulomb kernel s(r) and (ds/dr)/r."""
        if self.mode == "erfc":
            a = self.alpha
            s = sp_erfc(a * r) / r
            return s, -(s + 2 * a / np.sqrt(np.pi) * np.exp(-(a * r) ** 2)) / r ** 2
        y = 2 * r ** 2 / self.rc ** 2 - 1
        ue = np.polynomial.polynomial.polyval(y, self.pe)
        uf = np.polynomial.polynomial.polyval(y, self.pf)
        return 1 / r - ue, -1 / r ** 3 - uf

    def long_range(self, r):
        """The long-range part L(r) the mesh holds for a pair (1/r - s within the cutoff; 1/r beyond with the compact
        prolate split, erf(alpha r)/r with the erfc split) and (dL/dr)/r."""
        if r < self.rc:
            s, dsr = self.coul(r)
            return 1 / r - s, -1 / r ** 3 - dsr
        if self.mode == "erfc":
            from math import erf, exp, sqrt, pi
            L = erf(self.alpha * r) / r
            return L, (2 / sqrt(pi) * self.alpha * exp(-(self.alpha * r) ** 2) - L) / r ** 2
        return 1 / r, -1 / r ** 3

    def lj(self, ti, tj, r):
        A, B = self.A[ti, tj], self.B[ti, tj]
        e0 = A / r ** 12 - B / r ** 6
        f0 = (12 * A / r ** 12 - 6 * B / r ** 6) / r ** 2
        if self.rc > self.rs:
            t = np.clip((r - self.rs) / (self.rc - self.rs), 0, None)
            sw = 1 + t ** 3 * (-10 + t * (15 - 6 * t))
            dsw = t ** 2 * (-30 + t * (60 - 30 * t)) / (self.rc - self.rs)
            e0, f0 = e0 * sw, f0 * sw - e0 * dsw / r
        if (ti, tj) not in self.cap:
            self.cap[ti, tj] = lj_cap_point(A, B, self.rc, self.rs, False)
        return lj_cap(e0, f0, r, *self.cap[ti, tj])   # the per-pair LJ cap, as terms.cuh

    def direct(self, pos):
        """All non-excluded pairs, every image within the cutoff (translations up to +-2 lattice vectors)."""
        excl = {(min(i, j), max(i, j)) for (i, j, *_) in self.ex}
        T = np.array([i * self.box[0] + j * self.box[1] + k * self.box[2]
                      for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3)])
        E, F, npairs = 0.0, np.zeros_like(pos), 0
        inv = np.linalg.inv(self.box)
        for i in range(self.n):
            for j in range(i + 1, self.n):
                if (i, j) in excl:
                    continue
                f = (pos[i] - pos[j]) @ inv
                d = (f - np.round(f)) @ self.box + T   # every image near the closest lattice cell
                r = np.linalg.norm(d, axis=1)
                for m in np.nonzero(r < self.rc)[0]:
                    elj, flj = self.lj(self.types[i], self.types[j], r[m])
                    s, dsr = self.coul(r[m])
                    qq = KE * self.q[i] * self.q[j]
                    E += elj + qq * s
                    fr = flj - qq * dsr
                    F[i] += fr * d[m]; F[j] -= fr * d[m]
                    npairs += 1
        return E, F, npairs

    def exceptions(self, pos):
        """Exception terms as exceptions.cuh on top of the pair kernel (a repeated pair: the pair term once, every
        exception (cp - qq)/r - pair LJ), written out directly."""
        E, F = 0.0, np.zeros_like(pos)
        count = {}
        for (i, j, *_) in self.ex:
            count[(min(i, j), max(i, j))] = count.get((min(i, j), max(i, j)), 0) + 1
        for (i, j), c in count.items():   # what the pair kernel adds for the excluded pair (once)
            d = self.min_image(pos[i] - pos[j]); r = np.linalg.norm(d)
            if r < self.rc:
                elj, flj = self.lj(self.types[i], self.types[j], r)
                s, dsr = self.coul(r)
                qq = KE * self.q[i] * self.q[j]
                E += elj + qq * s; fr = flj - qq * dsr
                F[i] += fr * d; F[j] -= fr * d
        for (i, j, cp, sig, eps) in self.ex:
            # cancellation of the pair kernel's direct term at the minimum image, and of the mesh's long-range part L at
            # the raw separation (stock subtracts erf(alpha r)/r there); the exception's own Coulomb and LJ at the raw
            # separation too, as NonbondedForce's nonperiodic exceptions (atoms here may sit lattice vectors apart)
            d = self.min_image(pos[i] - pos[j]); r = np.linalg.norm(d)
            dr = pos[i] - pos[j]; rr = np.linalg.norm(dr)
            qq = KE * self.q[i] * self.q[j]
            e = fr = 0.0
            if r < self.rc:
                s, dsr = self.coul(r)
                elj, flj = self.lj(self.types[i], self.types[j], r)
                e = -qq * s - elj; fr = qq * dsr - flj
            L, dLr = self.long_range(rr)
            E -= qq * L; F[i] += qq * dLr * dr; F[j] -= qq * dLr * dr
            A, B = 4 * eps * sig ** 12, 4 * eps * sig ** 6
            er = KE * cp / rr + A / rr ** 12 - B / rr ** 6
            frr = KE * cp / rr ** 3 + (12 * A / rr ** 12 - 6 * B / rr ** 6) / rr ** 2
            E += er; F[i] += frr * dr; F[j] -= frr * dr
            E += e; F[i] += fr * d; F[j] -= fr * d
        return E, F

    def mesh(self, pos):
        return mesh_reference(pos, self.q, self.box, self.grid, self.order, self.influence, self.dk, self.H)

    def total(self, pos):
        E1, F1, _ = self.direct(pos)
        E2, F2 = self.exceptions(pos)
        E, F = E1 + E2, F1 + F2
        V = np.linalg.det(self.box)
        if self.recip:
            E3, F3 = self.mesh(pos)
            Q = self.q.sum()
            E += E3 - 0.5 * KE * np.sum(self.q ** 2) * self.u0 - KE * Q * Q * np.pi * self.rc ** 2 * self.m2 / V
            F = F + F3
        return E + self.dispersion / V, F


def mesh_reference(pos, q, box, grid, order, influence, dk, H):
    """Smooth PME in numpy for a reduced triclinic box: B-splines (prolate.bspline), influence function on the half
    spectrum with CudaVroommNBReciprocal.cu's conventions (tabulated H, linear interpolation; m = +n/2 at Nyquist)."""
    n = np.array(grid)
    ax, bx, by, cx, cy, cz = box[0, 0], box[1, 0], box[1, 1], box[2, 0], box[2, 1], box[2, 2]
    Hinv = np.array([[1 / ax, -bx / (ax * by), (bx * cy - cx * by) / (ax * by * cz)], [0, 1 / by, -cy / (by * cz)], [0, 0, 1 / cz]])
    s = pos @ Hinv.T
    u = (s - np.floor(s)) * n
    base = np.floor(u).astype(int)
    w = u - base
    th, dth = zip(*[prolate.bspline(order, w[:, d]) for d in range(3)])
    idx = [(base[:, d, None] - (order - 1) + np.arange(order)[None, :]) % n[d] for d in range(3)]
    flat = (idx[0][:, :, None, None] * n[1] + idx[1][:, None, :, None]) * n[2] + idx[2][:, None, None, :]
    W = th[0][:, :, None, None] * th[1][:, None, :, None] * th[2][:, None, None, :]
    Q = np.bincount(flat.ravel(), (q[:, None, None, None] * W).ravel(), minlength=n.prod()).reshape(n)
    nzh = n[2] // 2 + 1
    mx = np.arange(n[0]); my = np.arange(n[1]); mz = np.arange(nzh)
    m1 = np.where(mx <= n[0] // 2, mx, mx - n[0])[:, None, None]
    m2 = np.where(my <= n[1] // 2, my, my - n[1])[None, :, None]
    m3 = mz[None, None, :]
    k = 2 * np.pi * (m1[..., None] * Hinv[0] + m2[..., None] * Hinv[1] + m3[..., None] * Hinv[2])
    kk = np.linalg.norm(k, axis=-1)
    mod = prolate.bspline_power if influence == 1 else prolate.bmod2
    den = mod(n[0], order)[:, None, None] * mod(n[1], order)[None, :, None] * mod(n[2], order)[None, None, :nzh]
    kt = dk * (len(H) - 1)
    Hk = np.where((kk > 0) & (kk < kt), np.interp(kk, dk * np.arange(len(H)), H), 0.0)
    V = ax * by * cz
    G = np.zeros_like(kk)
    nz = Hk != 0
    G[nz] = KE / (2 * V) * 4 * np.pi / kk[nz] ** 2 * Hk[nz] / den[nz]
    S = np.fft.rfftn(Q)
    wgt = np.full(nzh, 2.0); wgt[0] = 1
    if n[2] % 2 == 0:
        wgt[-1] = 1
    E = float(np.sum(wgt * G * np.abs(S) ** 2))
    phi = np.fft.irfftn(2 * G * S, s=tuple(n), axes=(0, 1, 2)) * n.prod()
    phin = phi.ravel()[flat]
    g = [n[0] * np.sum(phin * dth[0][:, :, None, None] * th[1][:, None, :, None] * th[2][:, None, None, :], axis=(1, 2, 3)),
         n[1] * np.sum(phin * th[0][:, :, None, None] * dth[1][:, None, :, None] * th[2][:, None, None, :], axis=(1, 2, 3)),
         n[2] * np.sum(phin * th[0][:, :, None, None] * th[1][:, None, :, None] * dth[2][:, None, None, :], axis=(1, 2, 3))]
    F = -q[:, None] * (g[0][:, None] * Hinv[0] + g[1][:, None] * Hinv[1] + g[2][:, None] * Hinv[2])
    return E, F


def recip_rows(box):
    """Rows of H^-1 (k = 2 pi sum_d m_d g_d) for a reduced box."""
    ax, bx, by, cx, cy, cz = box[0, 0], box[1, 0], box[1, 1], box[2, 0], box[2, 1], box[2, 2]
    return np.array([[1 / ax, -bx / (ax * by), (bx * cy - cx * by) / (ax * by * cz)], [0, 1 / by, -cy / (by * cz)], [0, 0, 1 / cz]])


def ksum_reference(pos, q, box, dk, H, kmax, chunk=512):
    """Exact reciprocal sum over k vectors (no mesh), any reduced box: KE/(2V) sum_k 4 pi/k^2 H(k) |S(k)|^2,
    H interpolated in the force's table."""
    g = recip_rows(box)
    V = np.linalg.det(box)
    M = [int(np.ceil(kmax * np.linalg.norm(box[d]) / (2 * np.pi))) for d in range(3)]
    m = np.stack(np.meshgrid(*[np.arange(-M[d], M[d] + 1) for d in range(3)], indexing="ij"), -1).reshape(-1, 3)
    kv = 2 * np.pi * m @ g
    kn = np.linalg.norm(kv, axis=1)
    keep = (kn > 0) & (kn < kmax)
    kv, kn = kv[keep], kn[keep]
    uh = 4 * np.pi / kn ** 2 * np.interp(kn, dk * np.arange(len(H)), H)
    E, F = 0.0, np.zeros_like(pos)
    for a in range(0, len(kn), chunk):
        kb, ub = kv[a:a + chunk], uh[a:a + chunk]
        ph = pos @ kb.T
        cs, sn = np.cos(ph), np.sin(ph)
        Sr, Si = q @ cs, q @ sn
        E += KE / (2 * V) * np.sum(ub * (Sr ** 2 + Si ** 2))
        F -= KE / V * q[:, None] * (((cs * Si[None, :] - sn * Sr[None, :]) * ub[None, :]) @ kb)
    return float(E), F, len(kn)


def ewald_reference(pos, q, box, split, excl, cp, recip):
    """Electrostatics of the prolate splitting for any reduced box, independent of the kernel's code: direct space
    from a k-d tree over 125 lattice images of the fractional-wrapped atoms with the exact u_lr, excluded-pair terms
    KE (cp/r - qi qj u_lr) at the minimum image, recip(pos, q, box) -> (E, F), self and background energies."""
    from scipy.spatial import cKDTree
    N = len(q)
    rc = split.rc
    g = recip_rows(box)
    f = pos @ g.T
    w = (f - np.floor(f)) @ box
    T = np.array([i * box[0] + j * box[1] + k * box[2] for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3)])
    img = (w[None, :, :] + T[:, None, :]).reshape(-1, 3)
    tree = cKDTree(img)
    lists = tree.query_ball_point(w, rc)
    ii = np.repeat(np.arange(N), [len(l) for l in lists])
    mm_ = np.concatenate([np.asarray(l, dtype=np.int64) for l in lists])
    jj = mm_ % N
    keep = jj > ii
    ii, jj, mm_ = ii[keep], jj[keep], mm_[keep]
    ex = set(map(tuple, np.sort(excl, axis=1).tolist()))
    keep = np.array([(a, b) not in ex for a, b in zip(ii.tolist(), jj.tolist())], dtype=bool)
    ii, jj, mm_ = ii[keep], jj[keep], mm_[keep]
    d = w[ii] - img[mm_]
    r = np.linalg.norm(d, axis=1)
    ul, dul = split.u_lr(r)
    qq = KE * q[ii] * q[jj]
    Ed = float(np.sum(qq * (1 / r - ul)))
    fv = (-qq * (-1 / r ** 2 - dul) / r)[:, None] * d
    F = np.zeros((N, 3))
    for c in range(3):
        F[:, c] += np.bincount(ii, fv[:, c], minlength=N) - np.bincount(jj, fv[:, c], minlength=N)
    # excluded pairs at the minimum image
    a, b = excl[:, 0], excl[:, 1]
    dd = pos[a] - pos[b]
    fd = dd @ g.T
    dd = (fd - np.round(fd)) @ box
    T1 = np.array([i * box[0] + j * box[1] + k * box[2] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
    cand = dd[:, None, :] + T1[None]
    dd = cand[np.arange(len(dd)), np.argmin(np.sum(cand ** 2, -1), 1)]
    r = np.linalg.norm(dd, axis=1)
    ul, dul = split.u_lr(r)
    # the mesh correction at the minimum image; the exception's own cp/r at the raw separation (nonperiodic exceptions)
    draw = pos[a] - pos[b]; rraw = np.linalg.norm(draw, axis=1)
    Ep = float(np.sum(KE * (cp / rraw - q[a] * q[b] * ul)))
    fv = (-KE * (-q[a] * q[b] * dul) / r)[:, None] * dd + (KE * cp / rraw ** 3)[:, None] * draw
    for c in range(3):
        F[:, c] += np.bincount(a, fv[:, c], minlength=N) - np.bincount(b, fv[:, c], minlength=N)
    Er, Fr = recip(pos, q, box)
    V = np.linalg.det(box)
    Econst = -0.5 * KE * np.sum(q ** 2) * split.u_lr0() - KE * q.sum() ** 2 * np.pi * rc ** 2 * split.m2 / V
    return Ed + Ep + Er + Econst, F + Fr


def k_table(dk, H):
    """The end of the H table: the k-sum's range (H = 0 beyond, as in the kernels)."""
    return dk * (len(H) - 1)


RECT = [[2.6, 0, 0], [0, 2.5, 0], [0, 0, 2.45]]
TRI = [[2.6, 0, 0], [0.9, 2.5, 0], [-1.0, 0.8, 2.45]]


def part1(platform):
    cases = [
        ("erfc, switch, rectangular", dict(box=RECT, mode="erfc")),
        ("erfc, no switch, triclinic, repeated exception", dict(box=TRI, mode="erfc", rs=0.8, repeat=True)),
        ("long-range kernel, no reciprocal, switch, triclinic", dict(box=TRI, mode="lr", dispersion=-12.5)),
        ("reciprocal order 5 averaged, rectangular", dict(box=RECT, mode="recip", order=5, influence=1)),
        ("reciprocal order 4 |b|^2, odd grid, triclinic", dict(box=TRI, mode="recip", order=4, influence=0, grid=(15, 16, 17))),
        ("reciprocal order 6 |b|^2, no switch, triclinic, repeated exception",
         dict(box=TRI, mode="recip", order=6, influence=0, rs=0.8, repeat=True, dispersion=3.0)),
        ("reciprocal order 5 averaged, triclinic", dict(box=TRI, mode="recip", order=5, influence=1, seed=7)),
    ]
    worst = 0.0
    for label, kw in cases:
        t = Tiny(**kw)
        E, F = evaluate(t.system, t.pos, t.box, platform)
        Er, Fr = t.total(t.pos)
        de, df = abs(E - Er) / max(1.0, abs(Er)), fmax(F, Fr)
        worst = max(worst, de, df)
        check(de < TOL["brute_force"]["energy"] and df < TOL["brute_force"]["force"], f"{platform} tiny {label}: vs numpy brute force",
              f"E {E:.10f} vs {Er:.10f} (rel {de:.1e}), max |dF|/max|F| {df:.1e}")
    # the mesh against an exact k-sum (no mesh) at a fine grid, where the mesh error is ~1e-9 (64^3: 3e-7, 96^3: 8e-9):
    # checks the triclinic conventions independently of the numpy mesh above, which follows the CUDA code's
    for label, kw in [("triclinic", dict(box=TRI, mode="recip", order=6, influence=0, grid=(128, 128, 128))),
                      ("rectangular", dict(box=RECT, mode="recip", order=6, influence=0, grid=(128, 120, 120)))]:
        t = Tiny(**kw)
        E, F = evaluate(t.system, t.pos, t.box, platform)
        E1, F1, _ = t.direct(t.pos); E2, F2 = t.exceptions(t.pos)
        Ek, Fk, nk = ksum_reference(t.pos, t.q, t.box, t.dk, t.H, k_table(t.dk, t.H))
        V = np.linalg.det(t.box)
        Er = E1 + E2 + Ek - 0.5 * KE * np.sum(t.q ** 2) * t.u0 - KE * t.q.sum() ** 2 * np.pi * t.rc ** 2 * t.m2 / V
        Fr = F1 + F2 + Fk
        de, df = abs(E - Er) / abs(Er), fmax(F, Fr)
        check(de < TOL["exact_ksum"]["energy"] and df < TOL["exact_ksum"]["force"], f"{platform} tiny {label}, grid {t.grid}, order 6: vs exact k-sum ({nk} k vectors)",
              f"E {E:.8f} vs {Er:.8f} (rel {de:.1e}), max |dF|/max|F| {df:.1e}")
    # the test's own mesh against prolate.spme (rectangular, exact H instead of the table)
    t = Tiny(box=RECT, mode="recip", order=5, influence=1)
    Em, Fm = t.mesh(t.pos)
    sp = prolate.Splitting(t.rc, kind="prolate", c=10.0, c2=True)
    Ep, Fp = prolate.spme(t.pos, t.q, np.diag(t.box), t.grid, 5, sp, influence_kind="averaged")
    check(abs(Em - Ep) / abs(Ep) < TOL["numpy_mesh_vs_prolate"]["energy"] and fmax(Fm, Fp) < TOL["numpy_mesh_vs_prolate"]["force"], "numpy mesh reference vs prolate.spme",
          f"rel E {abs(Em - Ep) / abs(Ep):.1e}, max dF {fmax(Fm, Fp):.1e} (tabulated vs exact H)")
    # finite differences of the kernel's energy (forcePoly = the energy polynomial's derivative: the converter's
    # separately truncated series differ by ~1e-5 relative, by design)
    for label, kw in [("erfc triclinic", dict(box=TRI, mode="erfc")), ("reciprocal order 5 triclinic", dict(box=TRI, mode="recip", order=5, consistent=True)),
                      ("reciprocal order 4 rectangular, repeated exception", dict(box=RECT, mode="recip", order=4, influence=0, repeat=True, consistent=True))]:
        t = Tiny(**kw)
        ctx = mm.Context(t.system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName(platform))
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*v) for v in t.box])
        def energy(p):
            ctx.setPositions(p)
            return ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        ctx.setPositions(t.pos)
        F = np.asarray(ctx.getState(getForces=True).getForces(asNumpy=True)._value)
        h, errs = 1e-5, []
        for i in range(0, t.n, 5):
            for d in range(3):
                p = t.pos.copy(); p[i, d] += h; ep = energy(p)
                p[i, d] -= 2 * h; em = energy(p)
                errs.append(abs(-(ep - em) / (2 * h) - F[i, d]))
        err = max(errs) / np.abs(F).max()
        check(err < TOL["finite_difference"]["value"], f"{platform} tiny {label}: finite differences", f"max |dE/dx + F| / max|F| = {err:.1e} (h = 1e-5 nm)")
    return worst


# ---- 2. converted systems --------------------------------------------------------------------------------------------
def water_box(shape="cube"):
    ff = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")
    mod = app.Modeller(app.Topology(), [])
    if shape == "cube":
        mod.addSolvent(ff, boxSize=mm.Vec3(3.2, 3.2, 3.2) * unit.nanometer)
    else:   # rhombic dodecahedron, image distance 4 nm (reduced form; widths 4, 4, 2.83 nm)
        d = 4.0
        vecs = [mm.Vec3(d, 0, 0), mm.Vec3(0, d, 0), mm.Vec3(0.5 * d, 0.5 * d, 0.5 * np.sqrt(2) * d)] * unit.nanometer
        mod.addSolvent(ff, boxVectors=vecs)
    system = ff.createSystem(mod.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * unit.nanometer,
                             constraints=app.HBonds, rigidWater=True)
    box = [v.value_in_unit(unit.nanometer) for v in mod.topology.getPeriodicBoxVectors()]
    # addSolvent's tiled boxes have O-O contacts near 0.18 nm at the seams, where VroommNonbondedForce's per-pair LJ cap (GPU
    # and CPU alike) and stock OpenMM differ by design: minimize with stock OpenMM first, as the README advises
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CPU"))
    ctx.setPeriodicBoxVectors(*mod.topology.getPeriodicBoxVectors()); ctx.setPositions(mod.positions)
    mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 200)
    pos = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer); del ctx
    return system, np.array(pos), np.array([[x for x in v] for v in box])


def load_dir(d):
    system = mm.XmlSerializer.deserialize(open(os.path.join(d, "system_hmr.xml")).read())
    state = mm.XmlSerializer.deserialize(open(os.path.join(d, "equilibrated_state.xml")).read())
    pos = np.array(state.getPositions().value_in_unit(unit.nanometer))
    box = np.array([[x for x in v] for v in state.getPeriodicBoxVectors().value_in_unit(unit.nanometer)])
    return system, pos, box


def clone(system):
    return mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))


def accelerated(system, box):
    s = clone(system)
    s, _ = vroommnb.accelerate(s, mm.LangevinMiddleIntegrator(300, 1, 0.002), box=[mm.Vec3(*v) for v in box])
    return s


def electrostatics_only(system):
    """The accelerated System's VroommNonbondedForce alone in group 31, with no LJ (zero table and exception LJ, no dispersion)."""
    s = clone(system)
    k = [i for i, f in enumerate(s.getForces()) if VroommNonbondedForce.cast(f) is not None][0]
    x = force_xml(s.getForce(k))
    for v in list(x.find("TableA")) + list(x.find("TableB")):
        v.set("v", "0")
    for e in x.find("Exceptions"):
        e.set("A", "0"); e.set("B", "0")
    x.set("dispersionCoefficient", "0")
    x.set("forceGroup", "31")
    for f in s.getForces():
        f.setForceGroup(0)
    s.removeForce(k)
    s.addForce(mm.XmlSerializer.deserialize(ET.tostring(x, encoding="unicode")))
    return s, x


def part2(label, system, pos, box, platform="CPU", oracle=True):
    acc = accelerated(system, box)
    cpf = find_cp(acc)
    rect = not (box[1, 0] or box[2, 0] or box[2, 1])
    t0 = time.time()
    if oracle and rect:   # electrostatics against prolate.total at the force's own grid
        es, x = electrostatics_only(acc)
        E, F = evaluate(es, pos, box, platform, groups={31})
        r = x.find("ReciprocalSpace")
        nx, ny, nz, order = (int(r.get(a)) for a in ("nx", "ny", "nz", "order"))
        q = np.array([cpf.getParticleParameters(i)[0] for i in range(cpf.getNumParticles())])
        excl = np.array([cpf.getExclusionParticles(k) for k in range(cpf.getNumExclusions())], dtype=np.int64)
        cp = np.array([cpf.getExceptionChargeProd(k) for k in range(cpf.getNumExclusions())])
        sp = prolate.Splitting(cpf.getCutoffDistance(), kind="prolate", c=10.0, c2=True)
        kind = {0: "spme", 1: "averaged"}[cpf.getReciprocalInfluence()]
        Er, Fr, parts = prolate.total(pos, q, np.diag(box), sp, excl, cp, recip="spme", n=(nx, ny, nz), p=order, influence_kind=kind)
        de = abs(E - Er) / abs(Er)
        check(de < TOL["prolate_total"]["energy"] and frel(F, Fr) < TOL["prolate_total"]["force"], f"{platform} {label}: electrostatics vs prolate.total (spme {nx}x{ny}x{nz}, order {order})",
              f"E {E:.4f} vs {Er:.4f} (rel {de:.1e}), rel RMS dF {frel(F, Fr):.1e}, max {fmax(F, Fr):.1e}")
    if oracle and not rect:   # electrostatics against the independent reference for any box
        es, x = electrostatics_only(acc)
        E, F = evaluate(es, pos, box, platform, groups={31})
        r = x.find("ReciprocalSpace")
        dk, H = float(r.get("dk")), np.array(xml_list(r, "H"))
        grid, order = [int(r.get(a)) for a in ("nx", "ny", "nz")], int(r.get("order"))
        q = np.array([cpf.getParticleParameters(i)[0] for i in range(cpf.getNumParticles())])
        excl = np.array([cpf.getExclusionParticles(k) for k in range(cpf.getNumExclusions())], dtype=np.int64)
        cp = np.array([cpf.getExceptionChargeProd(k) for k in range(cpf.getNumExclusions())])
        sp = prolate.Splitting(cpf.getCutoffDistance(), kind="prolate", c=10.0, c2=True)
        mesh = lambda p_, q_, b_: mesh_reference(p_, q_, b_, grid, order, cpf.getReciprocalInfluence(), dk, H)
        Er, Fr = ewald_reference(pos, q, box, sp, excl, cp, mesh)
        de = abs(E - Er) / abs(Er)
        check(de < TOL["numpy_reference"]["energy"] and frel(F, Fr) < TOL["numpy_reference"]["force"], f"{platform} {label}: electrostatics vs numpy reference (SPME {grid}, order {order})",
              f"E {E:.4f} vs {Er:.4f} (rel {de:.1e}), rel RMS dF {frel(F, Fr):.1e}, max {fmax(F, Fr):.1e}")
        ks = lambda p_, q_, b_: ksum_reference(p_, q_, b_, dk, H, k_table(dk, H))[:2]
        Ek, Fk = ewald_reference(pos, q, box, sp, excl, cp, ks)
        de = abs(E - Ek) / abs(Ek)
        check(de < TOL["exact_ksum_mesh"]["energy"] and frel(F, Fk) < TOL["exact_ksum_mesh"]["force"], f"{platform} {label}: electrostatics vs exact k-sum (mesh error)",
              f"E {E:.4f} vs {Ek:.4f} (rel {de:.1e}), rel RMS dF {frel(F, Fk):.1e}")
    # whole System against stock OpenMM PME (tolerance 1e-6) on the CPU platform
    ref = clone(system)
    for f in ref.getForces():
        if isinstance(f, mm.NonbondedForce):
            f.setEwaldErrorTolerance(1e-6)
    E, F = evaluate(acc, pos, box, platform)
    Er, Fr = evaluate(ref, pos, box, "CPU")
    de = abs(E - Er) / abs(Er)
    check(de < TOL["stock_pme"]["energy"] and frel(F, Fr) < TOL["stock_pme"]["force"], f"{platform} {label}: total vs stock OpenMM PME 1e-6 (CPU)",
          f"E {E:.3f} vs {Er:.3f} (rel {de:.1e}), rel RMS dF {frel(F, Fr):.1e} ({time.time() - t0:.0f} s)")
    return acc


# ---- 3. API -----------------------------------------------------------------------------------------------------------
def part3():
    t = Tiny(box=TRI, mode="recip", order=5)
    E = {}
    for plat in ("CPU", "Reference"):
        try:
            E[plat], _ = evaluate(t.system, t.pos, t.box, plat)
            check(np.isfinite(E[plat]), f"Context on {plat}: getState(energy, forces)", f"E = {E[plat]:.6f}")
        except Exception as e:
            check(False, f"Context on {plat}", str(e))
    if len(E) == 2:
        check(abs(E["CPU"] - E["Reference"]) < TOL["cpu_reference"]["energy"] * abs(E["CPU"]), "CPU and Reference agree")
    # updateParametersInContext: charges and an exception chargeProd
    ctx = mm.Context(t.system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CPU"))
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*v) for v in t.box]); ctx.setPositions(t.pos)
    e0 = ctx.getState(getEnergy=True).getPotentialEnergy()._value
    for i in (0, 5, 17):
        q, ty = t.force.getParticleParameters(i)
        t.force.setParticleParameters(i, q + 0.3, ty)
    t.force.setExceptionChargeProd(1, 0.25)
    t.force.updateParametersInContext(ctx)
    e1 = ctx.getState(getEnergy=True).getPotentialEnergy()._value
    fresh, _ = evaluate(t.system, t.pos, t.box, "CPU")
    check(abs(e1 - fresh) < TOL["update_parameters"]["energy"] * abs(fresh) and abs(e1 - e0) > TOL["update_parameters"]["min_change"], "updateParametersInContext",
          f"{e0:.6f} -> {e1:.6f}, fresh Context {fresh:.6f}")
    # global-parameter charge offsets
    t2 = Tiny(box=RECT, mode="recip", order=4, influence=0, seed=3)
    f2 = t2.force
    f2.addGlobalParameter("lam", 0.0)
    f2.addParticleParameterOffset("lam", 2, 0.4)
    f2.addExceptionParameterOffset("lam", 2, -0.1)
    ctx = mm.Context(t2.system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CPU"))
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*v) for v in t2.box]); ctx.setPositions(t2.pos)
    e0 = ctx.getState(getEnergy=True).getPotentialEnergy()._value
    ctx.setParameter("lam", 1.0)
    e1 = ctx.getState(getEnergy=True).getPotentialEnergy()._value
    ref = Tiny(box=RECT, mode="recip", order=4, influence=0, seed=3)   # same system, offsets baked in
    q, ty = ref.force.getParticleParameters(2); ref.force.setParticleParameters(2, q + 0.4, ty)
    ref.force.setExceptionChargeProd(2, ref.force.getExceptionChargeProd(2) - 0.1)
    er, _ = evaluate(ref.system, ref.pos, ref.box, "CPU")
    check(abs(e1 - er) < TOL["charge_offsets"]["energy"] * abs(er) and abs(e1 - e0) > TOL["charge_offsets"]["min_change"], "global-parameter charge offsets (setParameter)",
          f"lam 0: {e0:.6f}, lam 1: {e1:.6f}, baked-in charges {er:.6f}")
    # force groups
    t3 = Tiny(box=RECT, mode="lr", seed=4)
    ecp, _ = evaluate(t3.system, t3.pos, t3.box, "CPU")
    t3.force.setForceGroup(3)
    bond = mm.HarmonicBondForce(); bond.addBond(0, 1, 0.1, 1000.0); t3.system.addForce(bond)
    e3, _ = evaluate(t3.system, t3.pos, t3.box, "CPU", groups={3})
    e0, _ = evaluate(t3.system, t3.pos, t3.box, "CPU", groups={0})
    eall, _ = evaluate(t3.system, t3.pos, t3.box, "CPU")
    check(abs(e3 - ecp) < TOL["force_groups"]["energy"] * abs(ecp) and abs(eall - e3 - e0) < TOL["force_groups"]["energy"] * abs(eall) and abs(e0) > 0, "force groups",
          f"group 3 {e3:.6f} (VroommNonbondedForce alone {ecp:.6f}), group 0 {e0:.6f}, all {eall:.6f}")
    # soft-core / intramolecular LJ: a clear error
    for what in ("soft-core", "intramolecular LJ"):
        t4 = Tiny(box=RECT, mode="erfc", seed=5)
        f4 = t4.force
        if what == "soft-core":
            f4.addGlobalParameter("lambda", 1.0)
            f4.setSoftcore("lambda", "", 0.5, [0, 1, 2], list(range(3, t4.n)), 1, [0] * t4.n, [0.3 ** 6], [0.5], 0.7)
        else:
            f4.setIntraLJ([0, 1, 2], 1, [0] * t4.n, [1e-6], [1e-3], 0.7)
        for plat in ("CPU", "Reference"):
            try:
                mm.Context(t4.system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName(plat))
                check(False, f"{what} on {plat} raises", "no exception")
            except Exception as e:
                ok = "not implemented on the CPU platforms" in str(e)
                check(ok, f"{what} on {plat} raises", str(e).strip().splitlines()[-1][:120])


def clash(system, pos, gap):
    """Positions with the second water translated so that its O sits gap nm from the first water's O."""
    waters = [i for i in range(system.getNumParticles()) if system.getParticleMass(i).value_in_unit(unit.dalton) > 15][:2]
    o1, o2 = waters
    p = pos.copy()
    p[o2:o2 + 3] += p[o1] + np.array([gap, 0, 0]) - p[o2]
    return p, o1, o2


def cap_gradient(platform):
    """Two neutral LJ particles (sigma 0.3 nm, epsilon 1 kJ/mol) at separations from deep inside the per-pair LJ cap
    (E ~ 2e5 kJ/mol uncapped at 0.12 nm) through its onset (force/r 1e5 kJ/mol/nm^2 at 0.2056 nm, E 333 kJ/mol) to the
    normal range: the force along the pair must equal -dE/dr by central differences (B21: the old separately clamped
    energy was flat, dE/dr = 0, where the force was 1e4 kJ/mol/nm)."""
    s = mm.System()
    nb = mm.NonbondedForce(); nb.setNonbondedMethod(mm.NonbondedForce.PME); nb.setCutoffDistance(0.9)
    for _ in range(2):
        s.addParticle(16.0); nb.addParticle(0.0, 0.3, 1.0)
    s.addForce(nb)
    box = np.eye(3) * 3.0
    s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*v) for v in box])
    s, _ = vroommnb.accelerate(s, None, list_tolerance="strict", box=[mm.Vec3(*v) for v in box])
    props = {"Precision": "mixed"} if platform == "CUDA" else {}
    ctx = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName(platform), props)
    h = 1e-4 if platform == "CUDA" else 1e-6   # float energies on CUDA: a wider difference
    def state(r):   # at the origin: the CUDA kernels see float positions, which round to ~1.5e-8 nm here (2.4e-7 at 2 nm)
        ctx.setPositions([mm.Vec3(0.0, 0.0, 0.0), mm.Vec3(r, 0.0, 0.0)])
        st = ctx.getState(getEnergy=True, getForces=True)
        return st.getPotentialEnergy()._value, st.getForces(asNumpy=True)._value[1][0]
    worst, at = 0.0, None
    for r in (0.12, 0.15, 0.18, 0.2, 0.204, 0.2055, 0.2058, 0.207, 0.22, 0.26):
        _, f = state(r)
        fd = -(state(r + h)[0] - state(r - h)[0]) / (2 * h)
        err = abs(fd - f) / max(abs(f), 1.0)
        if err > worst:
            worst, at = err, f"r {r} nm: F {f:.1f}, -dE/dr {fd:.1f}"
    check(worst < (TOL["cap_gradient"]["cuda"] if platform == "CUDA" else TOL["cap_gradient"]["reference"]), f"{platform} LJ cap: force = -dE/dr through the cap",
          f"worst relative difference {worst:.1e} ({at}; h = {h} nm)")


# The per-pair LJ cap keeps the force the gradient of the energy, so L-BFGS's line search works inside it (with
# separately clamped energy and force it could stall: B21).
def minimize_clash(system, pos, box, platform, gap, label, overflow=False):
    """LocalEnergyMinimizer from a clash: the second water's O gap nm from the first's. overflow: also a stiff bond
    (k = 1e10 kJ/mol/nm^2, 1 nm from its length) between the two Os, whose 1e10 kJ/mol/nm force overflows the GPU's
    fixed-point force sums (~2e9) at the start: OpenMM's GPU minimizer then evaluates the System on a CPU Context
    (CommonMinimizeKernel::evaluateCpu), which needs this kernel. (The clash alone does not overflow on the GPU: the
    CUDA kernels cap pair LJ; Coulomb overflows only below ~2e-4 nm, where the true LJ, ~1e42 kJ/mol, is past what
    L-BFGS can step out of on any platform.)"""
    p, o1, o2 = clash(system, pos, gap)
    if overflow:
        system = clone(system)
        bond = mm.HarmonicBondForce()
        bond.addBond(o1, o2, gap + 1.0, 1e10)
        system.addForce(bond)
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName(platform))
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*v) for v in box]); ctx.setPositions(p)
    e0 = ctx.getState(getEnergy=True).getPotentialEnergy()._value
    t0 = time.time()
    name = f"{platform} minimize through a clash ({label}{', GPU force overflow' if overflow else ''})"
    try:
        mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 200)
    except Exception as e:
        check(False, name, str(e)[:200])
        return
    st = ctx.getState(getEnergy=True, getPositions=True)
    e1 = st.getPotentialEnergy()._value
    q = np.array(st.getPositions(asNumpy=True)._value)
    r = np.linalg.norm(q[o1] - q[o2])
    check(np.isfinite(e1) and e1 < e0 and r > TOL["clash_minimization"]["min_distance"], name, f"E {e0:.3e} -> {e1:.4e}, O-O {gap} -> {r:.3f} nm ({time.time() - t0:.0f} s)")


# ---- 4. CUDA -------------------------------------------------------------------------------------------------------------
def part4(label, acc, pos, box):
    E, F = evaluate(acc, pos, box, "CPU")
    Eg, Fg = evaluate(acc, pos, box, "CUDA", props={"Precision": "mixed"})
    de = abs(E - Eg) / abs(E)
    check(de < TOL["cpu_vs_cuda"]["energy"] and frel(Fg, F) < TOL["cpu_vs_cuda"]["force"], f"CPU vs CUDA {label}", f"E {E:.4f} vs {Eg:.4f} (rel {de:.1e}), rel RMS dF {frel(Fg, F):.1e}")


def main():
    sysdir = sys.argv[1] if len(sys.argv) > 1 else None
    cuda = have_cuda()
    print(f"OpenMM {mm.__version__}; CUDA {'available' if cuda else 'not available: CUDA checks SKIP'}", flush=True)
    for plat in ("Reference", "CPU"):
        part1(plat)
    systems = [("TIP3P box", *water_box("cube")), ("TIP3P dodecahedron", *water_box("dodecahedron"))]
    if sysdir:
        systems.append((os.path.basename(os.path.normpath(sysdir)), *load_dir(sysdir)))
    accs = []
    for label, system, pos, box in systems:
        accs.append((label, part2(label, system, pos, box), pos, box))
    part3()
    label, acc, pos, box = accs[0]
    cap_gradient("Reference")
    for overflow in (False, True):
        minimize_clash(acc, pos, box, "CPU", 0.15, f"{label}, O-O 0.15 nm", overflow)
    if not cuda:
        for name in ["CPU vs CUDA (each system)", "CUDA LJ cap gradient", "CUDA minimize through a clash (CPU fallback)", "CUDA minimize equilibrated system"]:
            report("SKIP", name, "no CUDA")
    else:
        for label, acc, pos, box in accs:
            part4(label, acc, pos, box)
        cap_gradient("CUDA")
        label, acc, pos, box = accs[0]
        for overflow in (False, True):
            minimize_clash(acc, pos, box, "CUDA", 0.15, f"{label}, O-O 0.15 nm", overflow)
        label, acc, pos, box = accs[-1]
        ctx = mm.Context(acc, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"))
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*v) for v in box]); ctx.setPositions(pos)
        e0 = ctx.getState(getEnergy=True).getPotentialEnergy()._value
        t0 = time.time()
        mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 300)
        e1 = ctx.getState(getEnergy=True).getPotentialEnergy()._value
        check(np.isfinite(e1) and e1 < e0, f"CUDA minimize {label}, 300 iterations", f"E {e0:.2f} -> {e1:.2f} ({time.time() - t0:.0f} s)")
    print("ALL PASS" if not failed else f"FAILED: {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
