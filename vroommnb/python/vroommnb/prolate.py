"""Double-precision reference implementation of prolate (ESP-style) Ewald splitting.

Coulomb's 1/r is split as 1/r = u_sr(r) + u_lr(r), with
    u_lr(r) = F(r/rc) / r  (r < rc),   1/r  (r >= rc),     F(s) = int_0^s chi / int_0^1 chi,
so u_sr vanishes identically beyond the cutoff. chi is even on [-1, 1]:
  - kind="prolate": the zeroth-order prolate spheroidal wave function psi_0^c, optionally with the
    even polynomial correction  chi = psi - psi(1) - psi'(1)/2 (x^2 - 1)  that makes chi(1) = chi'(1) = 0,
    i.e. u_sr, u_sr' and u_sr'' all vanish at rc ("C2");
  - kind="gauss": chi = exp(-(alpha rc x)^2) on [0, inf), which reproduces Ewald's erf/erfc split
    (used to check the machinery against OpenMM's PME).
The long-range kernel's 3-D Fourier transform is  u_lr^(k) = 4 pi / k^2 * H(k),
    H(k) = int_0^1 chi(x) cos(k rc x) dx / int_0^1 chi       (exp(-k^2 / 4 alpha^2) for "gauss").

Energies in kJ/mol, lengths in nm, forces in kJ/mol/nm; KE = ONE_4PI_EPS0.
Reciprocal space: smooth particle-mesh Ewald (Essmann et al. 1995) with cardinal B-splines of
order p and the influence function KE/(2V) * u_lr^(k) * B(m) (or a position-averaged / optimal
variant, see influence()), or an exact sum over k vectors.
"""
import numpy as np
from numpy.polynomial import chebyshev as C
from scipy.special import erf, pro_ang1
from scipy.spatial import cKDTree

KE = 138.935456


class Splitting:
    def __init__(self, rc, kind="prolate", c=8.0, c2=True, alpha=None, degree=48):
        self.rc, self.kind, self.c, self.c2, self.alpha = rc, kind, c, c2, alpha
        gx, gw = np.polynomial.legendre.leggauss(400)
        self._qx, self._qw = 0.5 * (gx + 1), 0.5 * gw            # Gauss-Legendre on [0, 1]
        if kind == "gauss":
            a = alpha * rc
            self.chi = lambda x: np.exp(-(a * x) ** 2)
            self.Z = np.sqrt(np.pi) / (2 * a)                      # integral over [0, inf)
            self.G0 = 2 * a / np.sqrt(np.pi)                       # F(s)/s at s -> 0
            self.m2 = 1 / (2 * a * a)                              # int chi x^2 / Z
            return
        # psi_0^c sampled on Chebyshev-in-t nodes (t = 2x^2 - 1), fitted as a Chebyshev series in t
        tn = np.cos(np.pi * (np.arange(200) + 0.5) / 200)
        xn = np.sqrt((tn + 1) / 2)
        psi = np.array([pro_ang1(0, 0, c, min(x, 1 - 1e-14))[0] for x in xn])
        self._psi = C.chebfit(tn, psi, degree)
        p1 = C.chebval(1.0, self._psi)                             # psi(1)
        dpsi_dt = C.chebder(self._psi)
        dp1 = C.chebval(1.0, dpsi_dt) * 4.0                         # dpsi/dx at x=1: dt/dx = 4x
        # chi(t) = psi(t) - psi(1) - (dp1/2) (x^2 - 1),  x^2 - 1 = (t - 1)/2
        chi = self._psi.copy()
        if c2:
            chi = C.chebadd(chi, [-p1 + dp1 / 4, -dp1 / 4])        # -(dp1/2)*((t-1)/2) = dp1/4 - dp1/4 t
        self._chi = chi
        self.chi = lambda x: np.where(np.abs(x) < 1, C.chebval(2 * np.asarray(x) ** 2 - 1, self._chi), 0.0)
        self.Z = float(np.sum(self._qw * self.chi(self._qx)))
        self.m2 = float(np.sum(self._qw * self.chi(self._qx) * self._qx ** 2)) / self.Z
        # G(s) = F(s)/s, even and smooth: sample by quadrature, fit in t
        s = xn
        F = np.array([np.sum(self._qw * si * self.chi(self._qx * si)) for si in s]) / self.Z
        self._G = C.chebfit(tn, F / s, degree)
        self.G0 = float(C.chebval(-1.0, self._G))
        self.chi1 = float(self.chi(np.array([1 - 1e-12]))[0])     # check: 0 when c2

    # ---- real space -------------------------------------------------------
    def G(self, s):
        """F(s)/s for 0 <= s <= 1."""
        if self.kind == "gauss":
            a = self.alpha * self.rc
            s = np.asarray(s, float)
            out = np.empty_like(s)
            small = s < 1e-8
            out[~small] = erf(a * s[~small]) / s[~small]
            out[small] = self.G0
            return out
        return C.chebval(2 * np.asarray(s) ** 2 - 1, self._G)

    def u_lr(self, r):
        """Long-range kernel and its radial derivative."""
        r = np.asarray(r, float)
        if self.kind == "gauss":
            a = self.alpha
            u = erf(a * r) / r
            du = (2 * a / np.sqrt(np.pi) * np.exp(-(a * r) ** 2) - u) / r
            return u, du
        s = r / self.rc
        inside = s < 1
        u = np.where(inside, self.G(np.minimum(s, 1)) / self.rc, 1 / r)
        # d/dr [F(r/rc)/r] = chi(r/rc)/(Z rc r) - F/r^2
        F = self.G(np.minimum(s, 1)) * np.minimum(s, 1)
        du = np.where(inside, self.chi(np.minimum(s, 1)) / (self.Z * self.rc * r) - F / r ** 2, -1 / r ** 2)
        return u, du

    def u_lr0(self):
        return self.G0 / self.rc

    # ---- reciprocal space -------------------------------------------------
    def H(self, k):
        k = np.asarray(k, float)
        if self.kind == "gauss":
            return np.exp(-k * k / (4 * self.alpha ** 2))
        flat = k.ravel()
        out = np.empty_like(flat)
        w = self._qw * self.chi(self._qx)
        for a in range(0, flat.size, 1 << 16):
            kk = flat[a:a + (1 << 16)]
            out[a:a + kk.size] = np.cos(np.outer(kk * self.rc, self._qx)) @ w / self.Z
        return out.reshape(k.shape)

    def uhat(self, k):
        k = np.asarray(k, float)
        out = np.zeros_like(k)
        nz = k > 0
        out[nz] = 4 * np.pi / k[nz] ** 2 * self.H(k[nz])
        return out


# ---- B-splines ------------------------------------------------------------
def bspline(p, w):
    """Cardinal B-spline weights M_p(w + j), j = 0..p-1, and derivatives, for w in [0,1) (Essmann)."""
    w = np.asarray(w, float)[..., None]
    data = np.zeros(w.shape[:-1] + (p,))
    data[..., p - 1] = 0
    data[..., 1] = w[..., 0]
    data[..., 0] = 1 - w[..., 0]
    for k in range(3, p):
        div = 1.0 / (k - 1)
        data[..., k - 1] = div * w[..., 0] * data[..., k - 2]
        for j in range(1, k - 1):
            data[..., k - j - 1] = div * ((w[..., 0] + j) * data[..., k - j - 2] + (k - j - w[..., 0]) * data[..., k - j - 1])
        data[..., 0] = div * (1 - w[..., 0]) * data[..., 0]
    ddata = np.empty_like(data)
    ddata[..., 0] = -data[..., 0]
    ddata[..., 1:] = data[..., :-1] - data[..., 1:]
    div = 1.0 / (p - 1)
    data[..., p - 1] = div * w[..., 0] * data[..., p - 2]
    for j in range(1, p - 1):
        data[..., p - j - 1] = div * ((w[..., 0] + j) * data[..., p - j - 2] + (p - j - w[..., 0]) * data[..., p - j - 1])
    data[..., 0] = div * (1 - w[..., 0]) * data[..., 0]
    return data, ddata


def bmod2(n, p):
    """|b(m)|^2 Euler exponential spline moduli for one dimension (OpenMM/Essmann convention)."""
    data, _ = bspline(p, np.array([0.0]))
    data = data[0]
    m = np.arange(n)
    arg = 2 * np.pi * np.outer(m, np.arange(p)) / n
    s = (data[None, :] * np.exp(1j * arg)).sum(1)
    mod = np.abs(s) ** 2
    # fix zeros (odd p at Nyquist) as OpenMM does: average of neighbours
    for i in range(n):
        if mod[i] < 1e-7:
            mod[i] = 0.5 * (mod[(i - 1) % n] + mod[(i + 1) % n])
    return mod


def bspline_power(n, p, nquad=0):
    """Position-averaged stencil power for one dimension,
        D(m) = < |sum_j M_p(w + j) e^{2 pi i m j / n}|^2 >_w,   w uniform on [0, 1).
    The average of the product of two shifted B-splines is their autocorrelation, M_2p, so exactly
        D(m) = sum_{d=-(p-1)}^{p-1} M_2p(p + d) cos(2 pi m d / n) = sum_a sinc^2p(pi (m/n + a))
    (the second form by Poisson summation: the aliases' power, with no cross terms). It never
    vanishes, odd p included. nquad > 0: nquad-point Gauss-Legendre quadrature over w instead (check)."""
    m = np.arange(n)
    if nquad:
        x, wq = np.polynomial.legendre.leggauss(nquad)
        data, _ = bspline(p, 0.5 * (x + 1))                       # (nquad, p); the ordering doesn't matter
        s = data @ np.exp(2j * np.pi * np.outer(np.arange(p), m) / n)
        return 0.5 * wq @ np.abs(s) ** 2
    data, _ = bspline(2 * p, np.array([0.0]))
    M2p = data[0][::-1]                                           # M_2p(i), i = 0..2p-1
    d = np.arange(1, 2 * p) - p
    return np.cos(2 * np.pi * np.outer(m, d) / n) @ M2p[1:]


def alias_sums(n, p, amax=8):
    """Per-axis sums over the aliases a = -amax..amax of U_a^2 = sinc^2p(pi f), f = m/n + a (m signed):
    T0 = sum U^2 (= bspline_power), T1 = sum mu U^2, T2 = sum mu^2 U^2 with mu = n f = m + n a, and
    U0^2 = sinc^2p(pi m/n) (the principal term)."""
    m = np.fft.fftfreq(n) * n
    a = np.arange(-amax, amax + 1)
    f = m[:, None] / n + a[None, :]
    U2 = np.sinc(f) ** (2 * p)
    mu = n * f
    return U2.sum(1), (mu * U2).sum(1), (mu * mu * U2).sum(1), np.sinc(m / n) ** (2 * p)


def influence(n, p, recip_rows, split, kind="spme", nalias=0):
    """Influence function G(m) on the full grid without the KE/(2V) factor (G(0) = 0).
    recip_rows: 3x3, row d = g_d, so k = 2 pi sum_d mu_d g_d (rows of H^-1 as in the GPU code).
      "spme":     u^(k) / prod_d |b_d(m_d)|^2                       (Essmann et al.)
      "averaged": u^(k) / prod_d D_d(m_d)                           (position-averaged stencil power)
      "optimal":  sum_a |k_a|^2 U_a^2 u^(k_a) / (sum_a |k_a|^2 U_a^2 * sum_a U_a^2)
                  the Hockney-Eastwood optimum for analytically differentiated (SPME-style) forces
                  (Ballenegger, Cerda & Holm, JCTC 8, 936 (2012)); the numerator keeps only the
                  principal term a = 0 unless nalias > 0 (aliases |a_d| <= nalias)."""
    n = np.asarray(n, int)
    g = np.asarray(recip_rows, float)
    mm_ = [np.fft.fftfreq(n[d]) * n[d] for d in range(3)]
    def kvec(mu):   # mu: three broadcastable arrays -> |k|^2
        kv = sum(2 * np.pi * mu[d][..., None] * g[d] for d in range(3))
        return np.sqrt((kv ** 2).sum(-1))
    grid = np.meshgrid(*mm_, indexing="ij")
    kk = kvec(grid)
    if kind == "spme":
        den = bmod2(n[0], p)[:, None, None] * bmod2(n[1], p)[None, :, None] * bmod2(n[2], p)[None, None, :]
        G = split.uhat(kk) / den
    elif kind == "averaged":
        den = bspline_power(n[0], p)[:, None, None] * bspline_power(n[1], p)[None, :, None] * bspline_power(n[2], p)[None, None, :]
        G = split.uhat(kk) / den
    elif kind == "optimal":
        T = [alias_sums(n[d], p) for d in range(3)]
        sh = [(-1, 1, 1), (1, -1, 1), (1, 1, -1)]
        T0, T1, T2, U0 = [[T[d][i].reshape(sh[d]) for d in range(3)] for i in range(4)]
        gg = (2 * np.pi) ** 2 * g @ g.T
        D = T0[0] * T0[1] * T0[2]
        Sk2 = (gg[0, 0] * T2[0] * T0[1] * T0[2] + gg[1, 1] * T0[0] * T2[1] * T0[2] + gg[2, 2] * T0[0] * T0[1] * T2[2]
               + 2 * gg[0, 1] * T1[0] * T1[1] * T0[2] + 2 * gg[0, 2] * T1[0] * T0[1] * T1[2] + 2 * gg[1, 2] * T0[0] * T1[1] * T1[2])
        # |k|^2 u^(k) = 4 pi H(k)
        num = 4 * np.pi * split.H(kk) * U0[0] * U0[1] * U0[2]
        for ax in range(-nalias, nalias + 1):
            for ay in range(-nalias, nalias + 1):
                for az in range(-nalias, nalias + 1):
                    if ax == ay == az == 0:
                        continue
                    mu = [grid[0] + n[0] * ax, grid[1] + n[1] * ay, grid[2] + n[2] * az]
                    num = num + 4 * np.pi * split.H(kvec(mu)) * np.prod([np.sinc(mu[d] / n[d]) ** (2 * p) for d in range(3)], axis=0)
        G = num / (Sk2 * D)
    else:
        raise ValueError(kind)
    G[0, 0, 0] = 0.0
    return G


def spme(pos, q, box, n, p, split, influence_kind="spme", nalias=0):
    """Reciprocal energy and forces with SPME (order p, grid n = (nx, ny, nz)) for the long-range kernel.
    influence_kind: "spme" (classic |b(m)|^2 moduli), "averaged" or "optimal" (see influence())."""
    box = np.asarray(box, float); n = np.asarray(n, int)
    N = len(q)
    frac = (pos / box) % 1.0
    u = frac * n
    base = np.floor(u).astype(int)
    w = u - base
    theta, dtheta = [], []
    for d in range(3):
        t, dt = bspline(p, w[:, d])
        theta.append(t); dtheta.append(dt)
    # bspline() returns OpenMM's ordering, weight j = M_p(w + p-1-j), which belongs to grid point
    # base - (p-1) + j (theta(u - k) with u - k = w + p-1-j)
    idx = [((base[:, d, None] - (p - 1) + np.arange(p)[None, :]) % n[d]) for d in range(3)]
    # flatten p^3 stencil
    ix = idx[0][:, :, None, None]; iy = idx[1][:, None, :, None]; iz = idx[2][:, None, None, :]
    flat = (ix * n[1] + iy) * n[2] + iz
    W = theta[0][:, :, None, None] * theta[1][:, None, :, None] * theta[2][:, None, None, :]
    Q = np.bincount(flat.ravel(), weights=(q[:, None, None, None] * W).ravel(), minlength=n.prod()).reshape(n)
    FQ = np.fft.fftn(Q)
    V = box.prod()
    Gk = KE / (2 * V) * influence(n, p, np.diag(1 / box), split, influence_kind, nalias)
    E = float(np.sum(Gk * np.abs(FQ) ** 2))
    phi = 2 * n.prod() * np.real(np.fft.ifftn(Gk * FQ))       # dE/dQ(g)
    phin = phi.ravel()[flat]                                 # (N, p, p, p)
    F = np.empty((N, 3))
    for d, comb in enumerate((dtheta[0][:, :, None, None] * theta[1][:, None, :, None] * theta[2][:, None, None, :],
                              theta[0][:, :, None, None] * dtheta[1][:, None, :, None] * theta[2][:, None, None, :],
                              theta[0][:, :, None, None] * theta[1][:, None, :, None] * dtheta[2][:, None, None, :])):
        F[:, d] = -q * (n[d] / box[d]) * np.sum(phin * comb, axis=(1, 2, 3))
    return E, F


def ksum(pos, q, box, kmax, split, chunk=256):
    """Exact reciprocal sum over k vectors with |k| < kmax (no mesh): isolates the splitting error."""
    box = np.asarray(box, float)
    V = box.prod()
    mmax = np.ceil(kmax * box / (2 * np.pi)).astype(int)
    grids = np.meshgrid(*[np.arange(-mmax[d], mmax[d] + 1) for d in range(3)], indexing="ij")
    kv = np.stack([2 * np.pi * g.ravel() / box[d] for d, g in enumerate(grids)], 1)
    kn = np.linalg.norm(kv, axis=1)
    keep = (kn > 0) & (kn < kmax)
    kv, kn = kv[keep], kn[keep]
    uh = split.uhat(kn)
    E = 0.0
    F = np.zeros_like(pos)
    for a in range(0, len(kn), chunk):
        kb, ub = kv[a:a + chunk], uh[a:a + chunk]
        ph = pos @ kb.T                                       # (N, nk)
        cs, sn = np.cos(ph), np.sin(ph)
        Sr, Si = q @ cs, q @ sn                               # S(k) = sum q e^{ik.r}
        E += KE / (2 * V) * np.sum(ub * (Sr ** 2 + Si ** 2))
        # dE/dr_i = KE/(2V) sum_k u 2 q_i k (cos_i Si - sin_i Sr)
        g = (cs * Si[None, :] - sn * Sr[None, :]) * ub[None, :]
        F -= KE / V * q[:, None] * (g @ kb)
    return float(E), F, int(len(kn))


def direct(pos, q, box, rc, split, excluded_keys):
    """Short-range energy/forces over non-excluded pairs within rc (minimum image)."""
    box = np.asarray(box, float)
    N = len(q)
    wrapped = pos % box
    wrapped = np.where(wrapped >= box, wrapped - box, wrapped)
    tree = cKDTree(wrapped, boxsize=box)
    pairs = tree.query_pairs(rc, output_type="ndarray")
    i, j = pairs[:, 0], pairs[:, 1]
    lo, hi = np.minimum(i, j), np.maximum(i, j)
    keys = lo.astype(np.int64) * N + hi
    keep = ~np.isin(keys, excluded_keys, assume_unique=False)
    i, j = i[keep], j[keep]
    E = 0.0
    F = np.zeros((N, 3))
    for a in range(0, len(i), 1 << 22):
        ii, jj = i[a:a + (1 << 22)], j[a:a + (1 << 22)]
        d = wrapped[ii] - wrapped[jj]
        d -= box * np.round(d / box)
        r = np.linalg.norm(d, axis=1)
        ul, dul = split.u_lr(r)
        usr = 1 / r - ul
        dusr = -1 / r ** 2 - dul
        qq = KE * q[ii] * q[jj]
        E += float(np.sum(qq * usr))
        f = (-qq * dusr / r)[:, None] * d                     # force on i
        for c in range(3):
            F[:, c] += np.bincount(ii, f[:, c], minlength=N) - np.bincount(jj, f[:, c], minlength=N)
    return E, F, int(len(i))


def pair_terms(pos, q, split, excl, exc_cp):
    """Excluded-pair reciprocal correction (-qi qj u_lr) plus exception Coulomb (cp/r), raw (non-periodic)
    coordinates as OpenMM uses when exceptions are non-periodic."""
    i, j = excl[:, 0], excl[:, 1]
    d = pos[i] - pos[j]
    r = np.linalg.norm(d, axis=1)
    ul, dul = split.u_lr(r)
    e_pair = KE * (exc_cp / r - q[i] * q[j] * ul)
    de = KE * (-exc_cp / r ** 2 - q[i] * q[j] * dul)
    f = (-de / r)[:, None] * d
    N = len(q)
    F = np.zeros((N, 3))
    for c in range(3):
        F[:, c] = np.bincount(i, f[:, c], minlength=N) - np.bincount(j, f[:, c], minlength=N)
    return float(np.sum(e_pair)), F


def total(pos, q, box, split, excl, exc_cp, recip="spme", n=None, p=5, kmax=None, influence_kind="spme"):
    """Full electrostatic energy and forces (direct + reciprocal + self + background + pair terms)."""
    box = np.asarray(box, float)
    N = len(q)
    keys = np.minimum(excl[:, 0], excl[:, 1]).astype(np.int64) * N + np.maximum(excl[:, 0], excl[:, 1])
    Ed, Fd, npairs = direct(pos, q, box, split.rc, split, keys)
    if recip == "spme":
        Er, Fr = spme(pos, q, box, n, p, split, influence_kind); nk = None
    else:
        Er, Fr, nk = ksum(pos, q, box, kmax, split)
    Ep, Fp = pair_terms(pos, q, split, excl, exc_cp)
    Eself = -0.5 * KE * np.sum(q ** 2) * split.u_lr0()
    Qn = q.sum()
    Ebg = -KE * Qn ** 2 / (2 * box.prod()) * 2 * np.pi * split.rc ** 2 * split.m2
    parts = dict(direct=Ed, recip=Er, pairs=Ep, self=float(Eself), background=float(Ebg), npairs=npairs, nk=nk)
    return Ed + Er + Ep + Eself + Ebg, Fd + Fr + Fp, parts
