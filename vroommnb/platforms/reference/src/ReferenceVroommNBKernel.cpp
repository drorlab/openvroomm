// VroommNonbondedForce on the Reference and CPU platforms (ReferenceVroommNBKernel.h): double precision, one thread, simple
// loops. The CUDA kernels define the physics; each part below names the CUDA code it mirrors:
//   direct space   pairs within the cutoff, not excluded: switched LJ + Coulomb       kernels/pair.cuh, terms.cuh
//   exceptions     exception Coulomb and LJ, the reciprocal part cancelled            kernels/exceptions.cuh
//   reciprocal     smooth PME with the force's grid, order and influence function     CudaVroommNBReciprocal.cu, mesh.cuh
//   constants      self (u0) and neutralizing-background (m2) energies, dispersion    CudaVroommNBKernel.cu
// The per-pair LJ cap (vroommnb/internal/LJCap.h) is applied as on the GPU, so that OpenMM's minimizer, which mixes GPU
// and CPU evaluations of one line search when the GPU's fixed-point forces overflow, sees one energy function.
// FFTs: pocketfft (third_party/pocketfft_hdronly.h, BSD-3-Clause; github.com/mreineck/pocketfft branch cpp, commit
// 4d865cba of 2026-10-18, unmodified).
#include "ReferenceVroommNBKernel.h"
#include "ReferencePlatform.h"
#include "vroommnb/internal/LJCap.h"
#include "openmm/OpenMMException.h"
#include "openmm/System.h"
#include "openmm/internal/ContextImpl.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <string>

#define POCKETFFT_NO_MULTITHREADING
#include "third_party/pocketfft_hdronly.h"

using namespace VroommNB;
using namespace OpenMM;
using namespace std;

namespace {

// Coulomb constant as the CUDA kernels (kernels/common.cuh); OpenMM's ONE_4PI_EPS0 macro (SimTKOpenMMRealType.h) is
// computed from CODATA constants and differs in the 9th digit
constexpr double KE = 138.935456;
constexpr double TWO_OVER_SQRT_PI = 1.12837916709551257390;

ReferencePlatform::PlatformData& platformData(ContextImpl& context) {
    // The CPU platform derives from the Reference platform and keeps the Reference PlatformData as the context's
    // platform data (CpuPlatform::contextCreated calls ReferencePlatform's; its own data lives in a separate table)
    return *static_cast<ReferencePlatform::PlatformData*>(context.getPlatformData());
}

// B-spline weights in OpenMM's ordering (weight j belongs to grid point base - (order-1) + j) and their derivatives:
// mesh.cuh's bspline<ORDER, true> in double precision.
void bspline(int order, double w, double* data, double* ddata) {
    data[order - 1] = 0; data[1] = w; data[0] = 1 - w;
    for (int k = 3; k < order; k++) {
        const double div = 1.0 / (k - 1);
        data[k - 1] = div * w * data[k - 2];
        for (int j = 1; j < k - 1; j++) data[k - j - 1] = div * ((w + j) * data[k - j - 2] + (k - j - w) * data[k - j - 1]);
        data[0] = div * (1 - w) * data[0];
    }
    ddata[0] = -data[0];
    for (int j = 1; j < order; j++) ddata[j] = data[j - 1] - data[j];
    const double div = 1.0 / (order - 1);
    data[order - 1] = div * w * data[order - 2];
    for (int j = 1; j < order - 1; j++) data[order - j - 1] = div * ((w + j) * data[order - j - 2] + (order - j - w) * data[order - j - 1]);
    data[0] = div * (1 - w) * data[0];
}

// The influence function's per-axis denominators, as mesh.cuh's host functions.
vector<double> bsplineAtZero(int order) {
    vector<double> data(order, 0.0);
    data[1] = 0; data[0] = 1;
    for (int k = 3; k < order; k++) {
        const double div = 1.0 / (k - 1);
        data[k - 1] = 0;
        for (int j = 1; j < k - 1; j++) data[k - j - 1] = div * (j * data[k - j - 2] + (k - j) * data[k - j - 1]);
        data[0] = div * data[0];
    }
    const double div = 1.0 / (order - 1);
    data[order - 1] = 0;
    for (int j = 1; j < order - 1; j++) data[order - j - 1] = div * (j * data[order - j - 2] + (order - j) * data[order - j - 1]);
    data[0] = div * data[0];
    return data;
}

vector<double> bsplineModuli(int n, int order) {   // |b(m)|^2, zeros replaced by the neighbours' mean
    const vector<double> data = bsplineAtZero(order);
    vector<double> mod(n);
    for (int m = 0; m < n; m++) {
        double sr = 0, si = 0;
        for (int j = 0; j < order; j++) { const double a = 2 * M_PI * m * j / n; sr += data[j] * cos(a); si += data[j] * sin(a); }
        mod[m] = sr * sr + si * si;
    }
    vector<double> fixed = mod;
    for (int m = 0; m < n; m++) if (mod[m] < 1e-7) fixed[m] = 0.5 * (mod[(m - 1 + n) % n] + mod[(m + 1) % n]);
    return fixed;
}

vector<double> bsplinePower(int n, int order) {   // the stencil power averaged over the position in a cell
    const vector<double> data = bsplineAtZero(2 * order);
    vector<double> mod(n);
    for (int m = 0; m < n; m++) {
        double s = 0;
        for (int j = 0; j < 2 * order - 1; j++) s += data[j] * cos(2 * M_PI * m * (order - 1 - j) / n);
        mod[m] = s;
    }
    return mod;
}

// box = a, b, c in OpenMM's reduced form; R = the rows of H^-1: s1 = R0 x + R1 y + R2 z, s2 = R3 y + R4 z, s3 = R5 z
void inverseBox(const double* box, double* R) {
    const double ax = box[0], bx = box[3], by = box[4], cx = box[6], cy = box[7], cz = box[8];
    R[0] = 1 / ax; R[1] = -bx / (ax * by); R[2] = (bx * cy - cx * by) / (ax * by * cz);
    R[3] = 1 / by; R[4] = -cy / (by * cz); R[5] = 1 / cz;
}

// d reduced by lattice vectors c, b, a (OpenMM's order), then the shortest of it and its 26 neighbouring images:
// the minimum image for any displacement (the reduction alone can miss it in tilted boxes)
Vec3 minimumImage(Vec3 d, const Vec3* box) {
    d -= box[2] * round(d[2] / box[2][2]);
    d -= box[1] * round(d[1] / box[1][1]);
    d -= box[0] * round(d[0] / box[0][0]);
    Vec3 best = d;
    double best2 = d.dot(d);
    for (int i = -1; i <= 1; i++) for (int j = -1; j <= 1; j++) for (int k = -1; k <= 1; k++) {
        const Vec3 e = d + box[0] * i + box[1] * j + box[2] * k;
        const double e2 = e.dot(e);
        if (e2 < best2) { best2 = e2; best = e; }
    }
    return best;
}

} // namespace

void ReferenceCalcVroommNonbondedForceKernel::initialize(const System& system, const VroommNonbondedForce& force) {
    if (force.usesSoftcore() || force.usesIntraLJ())
        throw OpenMMException("VroommNonbondedForce: soft-core / intramolecular LJ is not implemented on the CPU platforms yet (CUDA only)");
    n = system.getNumParticles();
    if (force.getNumParticles() != n)
        throw OpenMMException("VroommNonbondedForce must have exactly one entry per particle");
    cutoff = force.getCutoffDistance();
    switchDistance = force.getSwitchingDistance();
    switchMode = force.getSwitchMode();
    if (switchMode == VroommNonbondedForce::FORCE && force.usesHybridSoftcore())
        throw OpenMMException("VroommNonbondedForce: force switching is not supported with hybrid LJ");
    alpha = force.getEwaldAlpha();
    nt = force.getNumTypes();
    if (nt > VroommNonbondedForce::MAX_TYPES)
        throw OpenMMException("VroommNonbondedForce supports at most " + to_string(VroommNonbondedForce::MAX_TYPES) + " LJ types");
    tableA = force.getTableA();
    tableB = force.getTableB();
    capS1.resize(nt * nt); capE1.resize(nt * nt);
    for (int t = 0; t < nt * nt; t++)
        VroommNB::internal::ljCapPoint(tableA[t], tableB[t], cutoff, switchDistance, switchMode == VroommNonbondedForce::FORCE, capS1[t], capE1[t]);
    charges.resize(n);
    types.resize(n);
    for (int i = 0; i < n; i++) {
        force.getParticleParameters(i, charges[i], types[i]);
        if (types[i] < 0 || types[i] >= nt) throw OpenMMException("VroommNonbondedForce: particle type out of range");
    }
    const int nEx = force.getNumExclusions();
    exA.resize(nEx); exB.resize(nEx); exRepeat.assign(nEx, 0); exCP.resize(nEx); exLJA.resize(nEx); exLJB.resize(nEx);
    excluded.assign(n, {});
    for (int k = 0; k < nEx; k++) {
        int a, b;
        force.getExclusionParticles(k, a, b);
        if (a < 0 || a >= n || b < 0 || b >= n)
            throw OpenMMException("VroommNonbondedForce: exception " + to_string(k) + " has a particle index out of range ("
                                  + to_string(a) + ", " + to_string(b) + "; " + to_string(n) + " particles)");
        exA[k] = a; exB[k] = b; exCP[k] = force.getExceptionChargeProd(k);
        force.getExceptionLJ(k, exLJA[k], exLJB[k]);
        const int lo = min(a, b), hi = max(a, b);
        if (find(excluded[lo].begin(), excluded[lo].end(), hi) != excluded[lo].end()) exRepeat[k] = 1;
        else excluded[lo].push_back(hi);
    }
    for (auto& v : excluded) sort(v.begin(), v.end());
    dispersionCoefficient = force.getDispersionCoefficient();
    longRange = force.usesLongRangeKernel();
    recip = force.usesReciprocalSpace();
    if (recip && !longRange)
        throw OpenMMException("VroommNonbondedForce: setReciprocalSpace() requires setLongRangeKernel()");
    if (longRange) {
        energyPoly = force.getEnergyPoly();
        forcePoly = force.getForcePoly();
        u0 = force.getU0(); m2 = force.getM2();
    }
    if (recip) {
        force.getReciprocalGrid(gx, gy, gz, order);
        influence = force.getReciprocalInfluence();
        dk = force.getReciprocalDk();
        tableH = force.getReciprocalH();
        auto moduli = [&](int ng) { return influence == 1 ? bsplinePower(ng, order) : bsplineModuli(ng, order); };
        modX = moduli(gx); modY = moduli(gy); modZ = moduli(gz);
    }
    sumQ = sumQ2 = 0;
    for (double q : charges) { sumQ += q; sumQ2 += q * q; }
    hyb = force.usesHybridSoftcore();
    if (hyb) {
        hybGapsys = force.getHybridForm() == VroommNonbondedForce::HybridGapsys;
        hybS = force.getAlchemicalGroup(); hybT = force.getSoftcoreEnvironment(); hybType = force.getHybridTypes();
        hybFlags = force.getHybridFlags(); hybSigA = force.getHybridSigmaA(); hybSigB = force.getHybridSigmaB();
        hybSqEpsA.clear(); hybSqEpsB.clear();
        for (double e : force.getHybridEpsilonA()) hybSqEpsA.push_back(sqrt(e));
        for (double e : force.getHybridEpsilonB()) hybSqEpsB.push_back(sqrt(e));
        for (int i : hybS) if (i < 0 || i >= n) throw OpenMMException("VroommNonbondedForce: hybrid soft-core particle out of range");
        for (int j : hybT) if (j < 0 || j >= n) throw OpenMMException("VroommNonbondedForce: hybrid soft-core particle out of range");
        if ((int) hybType.size() != n) throw OpenMMException("VroommNonbondedForce: the hybrid soft-core types must have one entry per particle");
        {
            vector<char> inS(n, 0), inT(n, 0);
            for (int i : hybS) { if (inS[i]) throw OpenMMException("VroommNonbondedForce: the alchemical group lists a particle more than once"); inS[i] = 1; }
            for (int j : hybT) {
                if (inT[j] || inS[j]) throw OpenMMException("VroommNonbondedForce: the hybrid soft-core environment repeats a particle or overlaps the group");
                inT[j] = 1;
            }
            for (int t : hybType) if (t < 0 || t >= (int) hybFlags.size()) throw OpenMMException("VroommNonbondedForce: hybrid soft-core type out of range");
        }
        hybExcluded.assign(n, {});
        for (auto& pr : force.getHybridExclusions()) {
            if (pr.first < 0 || pr.first >= n || pr.second < 0 || pr.second >= n)
                throw OpenMMException("VroommNonbondedForce: a hybrid soft-core exclusion has a particle index out of range");
            hybExcluded[pr.first].push_back(pr.second); hybExcluded[pr.second].push_back(pr.first);
        }
        for (auto& v : hybExcluded) sort(v.begin(), v.end());
        const double rs = force.getHybridSwitchingDistance();
        hybRs = rs < cutoff ? rs : cutoff;
        double lam[3] = {0, 0, 0}, a = force.getHybridAlpha();
        for (int p = 0; p < force.getNumGlobalParameters(); p++) {
            for (int k = 0; k < 3; k++)
                if (force.getGlobalParameterName(p) == force.getHybridLambdaParameter(k)) lam[k] = force.getGlobalParameterDefaultValue(p);
            if (force.getGlobalParameterName(p) == force.getHybridAlphaParameter()) a = force.getGlobalParameterDefaultValue(p);
        }
        setHybridValues(lam[0], lam[1], lam[2], a);
    }
}

void ReferenceCalcVroommNonbondedForceKernel::setHybridValues(double lambdaCore, double lambdaInsert, double lambdaDelete, double a) {
    hybLam[0] = lambdaCore; hybLam[1] = lambdaInsert; hybLam[2] = lambdaDelete; hybLam[3] = a;
}

// The hybrid-topology soft-core (VroommNonbondedForce::setHybridSoftcore): every (S, T) pair and every pair within S, not
// excluded, within the cutoff (minimum image), as kernels/alchemical.cuh's hybridPair in double precision.
double ReferenceCalcVroommNonbondedForceKernel::hybrid(const vector<Vec3>& pos, const Vec3* box, vector<Vec3>& f) const {
    const double rc2 = cutoff * cutoff;
    double energy = 0;
    auto pair = [&](int i, int j) {
        if (!hybExcluded[i].empty() && binary_search(hybExcluded[i].begin(), hybExcluded[i].end(), j)) return;
        const Vec3 d = minimumImage(pos[i] - pos[j], box);
        const double r2 = d.dot(d);
        if (r2 >= rc2) return;
        const int ti = hybType[i], tj = hybType[j], fl = hybFlags[ti] | hybFlags[tj];
        const double o = (fl & 1) ? 1 : 0, w = (fl & 2) ? 1 : 0, c = fl ? 0 : 1;
        const double ls = c * hybLam[0] + w * hybLam[1] + o * hybLam[2], la = w * (1 - hybLam[1]) + o * hybLam[2];
        const double eps = (1 - ls) * hybSqEpsA[ti] * hybSqEpsA[tj] + ls * hybSqEpsB[ti] * hybSqEpsB[tj];
        if (eps == 0) return;
        const double sig = 0.5 * ((1 - ls) * (hybSigA[ti] + hybSigA[tj]) + ls * (hybSigB[ti] + hybSigB[tj]));
        const double r = sqrt(r2);
        double e, fr;
        if (hybGapsys) {
            const double rlj = la > 0 ? hybLam[3] * pow(26.0 / 7.0 * pow(sig, 6) * la, 1.0 / 6.0) : 0.0;
            if (r < rlj) {
                const double y = pow(sig / rlj, 6), F = 4 * eps * (12 * y * y - 6 * y) / rlj, dd = r - rlj;
                e = F * (0.5 * dd * dd - dd) + 4 * eps * y * (y - 1);
                fr = F * (1 - dd) / r;
            }
            else {
                const double x = pow(sig / r, 6);
                e = 4 * eps * x * (x - 1);
                fr = 4 * eps * (12 * x * x - 6 * x) / r2;
            }
        }
        else {
            const double is6 = pow(sig, -6), x = 1 / (hybLam[3] * la + r2 * r2 * r2 * is6);
            e = 4 * eps * x * (x - 1);
            fr = 24 * eps * (2 * x - 1) * x * x * r2 * r2 * is6;
        }
        if (cutoff > hybRs && r > hybRs) {   // OpenMM's switch on [switchDistance, cutoff]
            const double invW = 1 / (cutoff - hybRs), t = (r - hybRs) * invW;
            const double sw = 1 + t * t * t * (-10 + t * (15 - 6 * t)), dsw = t * t * (-30 + t * (60 - 30 * t)) * invW;
            fr = fr * sw - e * dsw / r;
            e *= sw;
        }
        energy += e;
        f[i] += d * fr;
        f[j] -= d * fr;
    };
    for (size_t a = 0; a < hybS.size(); a++) {
        for (int j : hybT) pair(hybS[a], j);
        for (size_t b = a + 1; b < hybS.size(); b++) pair(hybS[a], hybS[b]);
    }
    return energy;
}

void ReferenceCalcVroommNonbondedForceKernel::setCharges(const vector<double>& q, const vector<double>& chargeProds) {
    if ((int) q.size() != n || chargeProds.size() != exCP.size()) throw OpenMMException("VroommNonbondedForce: wrong number of charges");
    charges = q;
    exCP = chargeProds;
    sumQ = sumQ2 = 0;
    for (double c : charges) { sumQ += c; sumQ2 += c * c; }
    if (recipReady) {
        const double V = recipBox[0] * recipBox[4] * recipBox[8];
        energyOffset = -0.5 * KE * sumQ2 * u0 - KE * sumQ * sumQ * M_PI * cutoff * cutoff * m2 / V;
    }
}

void ReferenceCalcVroommNonbondedForceKernel::ljPair(int ti, int tj, double r, double& e, double& fr) const {
    const int t = ti * nt + tj;
    const double cap = VroommNB::internal::LJ_FR_CAP;
    VroommNB::internal::ljSwitched(tableA[t], tableB[t], r, cutoff, switchDistance, switchMode == VroommNonbondedForce::FORCE, e, fr);
    if (!(std::fabs(fr) <= cap)) {   // as terms.cuh (ljCap), after the switch: inside the cap (NaN: -cap, as fminf/fmaxf)
        fr = fr > 0 ? cap : -cap;
        e = capE1[t] + 0.5 * fr * (capS1[t] - r * r);
    }
}

void ReferenceCalcVroommNonbondedForceKernel::shortRange(double r, double& s, double& dsr) const {
    if (longRange) {   // s = 1/r - u_lr, u_lr and (du_lr/dr)/r polynomials in y = 2 r^2/rc^2 - 1
        const double y = 2 * r * r / (cutoff * cutoff) - 1;
        double ue = 0, uf = 0;
        for (int t = (int) energyPoly.size() - 1; t >= 0; t--) ue = ue * y + energyPoly[t];
        for (int t = (int) forcePoly.size() - 1; t >= 0; t--) uf = uf * y + forcePoly[t];
        s = 1 / r - ue;
        dsr = -1 / (r * r * r) - uf;
    }
    else {
        s = erfc(alpha * r) / r;
        dsr = -(s + TWO_OVER_SQRT_PI * alpha * exp(-alpha * alpha * r * r)) / (r * r);
    }
}

void ReferenceCalcVroommNonbondedForceKernel::longRangePart(double r, double& L, double& dLr) const {
    if (r * r >= cutoff * cutoff) {
        if (longRange) { L = 1 / r; dLr = -1 / (r * r * r); return; }   // the prolate split is compact: s = 0 beyond rc
        L = erf(alpha * r) / r;                                            // erfc split: its direct tail is not zero there
        dLr = (TWO_OVER_SQRT_PI * alpha * exp(-alpha * alpha * r * r) / r - L / r) / r;
        return;
    }
    double s, dsr;
    shortRange(r, s, dsr);
    L = 1 / r - s;
    dLr = -1 / (r * r * r) - dsr;
}

// Every non-excluded pair within the cutoff, each image once (box at least two cutoffs wide: at most one image of a
// pair is within the cutoff). Atoms are wrapped into the brick [0,ax) x [0,by) x [0,cz), which tiles space under
// lattice translations (as the CUDA sort does); pair images are j + S with S = i a + j b + k c, |i| <= 2,
// |j|, |k| <= 1 (two brick points within a cutoff need no more), found with a cell grid over the brick.
double ReferenceCalcVroommNonbondedForceKernel::directSpace(const vector<Vec3>& pos, const Vec3* box, vector<Vec3>& f) const {
    const double L[3] = {box[0][0], box[1][1], box[2][2]};
    vector<Vec3> w(n);
    for (int i = 0; i < n; i++) {
        Vec3 p = pos[i];
        p -= box[2] * floor(p[2] / L[2]);
        p -= box[1] * floor(p[1] / L[1]);
        p -= box[0] * floor(p[0] / L[0]);
        w[i] = p;
    }
    int nc[3];
    double h[3];
    for (int d = 0; d < 3; d++) { nc[d] = max(1, (int) floor(L[d] / cutoff)); h[d] = L[d] / nc[d]; }
    auto cellOf = [&](double x, int d) { return min(max((int) floor(x / h[d]), 0), nc[d] - 1); };
    vector<int> cellStart(nc[0] * nc[1] * nc[2] + 1, 0), cellAtoms(n), cell(n);
    for (int i = 0; i < n; i++) { cell[i] = (cellOf(w[i][0], 0) * nc[1] + cellOf(w[i][1], 1)) * nc[2] + cellOf(w[i][2], 2); cellStart[cell[i] + 1]++; }
    for (size_t c = 1; c < cellStart.size(); c++) cellStart[c] += cellStart[c - 1];
    {
        vector<int> fill(cellStart.begin(), cellStart.end() - 1);
        for (int i = 0; i < n; i++) cellAtoms[fill[cell[i]]++] = i;
    }
    const double rc2 = cutoff * cutoff;
    double energy = 0;
    for (int i = 0; i < n; i++) {
        const vector<int>& ex = excluded[i];
        for (int si = -2; si <= 2; si++) for (int sj = -1; sj <= 1; sj++) for (int sk = -1; sk <= 1; sk++) {
            const Vec3 S = box[0] * si + box[1] * sj + box[2] * sk;
            const Vec3 q = w[i] - S;   // partners j with w[j] within the cutoff of q: d = w[i] - (w[j] + S)
            int lo[3], hi[3];
            bool empty = false;
            for (int d = 0; d < 3; d++) {
                if (q[d] + cutoff < 0 || q[d] - cutoff >= L[d]) { empty = true; break; }
                lo[d] = cellOf(q[d] - cutoff, d); hi[d] = cellOf(q[d] + cutoff, d);
            }
            if (empty) continue;
            for (int cx = lo[0]; cx <= hi[0]; cx++) for (int cy = lo[1]; cy <= hi[1]; cy++) for (int cz = lo[2]; cz <= hi[2]; cz++) {
                const int c = (cx * nc[1] + cy) * nc[2] + cz;
                for (int a = cellStart[c]; a < cellStart[c + 1]; a++) {
                    const int j = cellAtoms[a];
                    if (j <= i) continue;   // each pair once (its other orientation is image -S of j's loop)
                    const Vec3 d = q - w[j];
                    const double r2 = d.dot(d);
                    if (r2 >= rc2) continue;
                    if (!ex.empty() && binary_search(ex.begin(), ex.end(), j)) continue;
                    const double r = sqrt(r2);
                    double elj, flj, s, dsr;
                    ljPair(types[i], types[j], r, elj, flj);
                    shortRange(r, s, dsr);
                    const double qq = KE * charges[i] * charges[j];
                    const double fr = flj - qq * dsr;   // force/r on i along d
                    energy += elj + qq * s;
                    f[i] += d * fr;
                    f[j] -= d * fr;
                }
            }
        }
    }
    return energy;
}

// Per exception (excluded pair, chargeProd cp): KE (cp/r - qi qj L(r)) + A/r^12 - B/r^6, L the long-range
// part that the reciprocal space (this force's or a NonbondedForce's) includes for the pair: u_lr, or erf(alpha r)/r,
// within the cutoff and 1/r beyond, exactly what exceptions.cuh's (cp - qq)/r on top of the pair kernel's qq s(r)
// amounts to. Exception LJ is never cut off or switched. The CUDA pair kernel computes an excluded pair once however
// many exceptions name it and every exception subtracts it again; for a pair repeated in several exceptions the
// repeats here subtract qq s(r) + pair LJ (within the cutoff) likewise, so the totals agree.
double ReferenceCalcVroommNonbondedForceKernel::exceptions(const vector<Vec3>& pos, const Vec3* box, vector<Vec3>& f) const {
    double energy = 0;
    for (size_t k = 0; k < exA.size(); k++) {
        const int a = exA[k], b = exB[k];
        const Vec3 d = minimumImage(pos[a] - pos[b], box);   // the image of the direct-space pair and the mesh correction
        const Vec3 dr = pos[a] - pos[b];                       // the exception's own terms: raw (nonperiodic) separation
        const double r2 = d.dot(d), r = sqrt(r2), invR2 = 1 / r2;
        const double er2 = dr.dot(dr), er = sqrt(er2), einvR2 = 1 / er2;
        const double qq = KE * charges[a] * charges[b];
        const bool pure = exCP[k] == 0 && exLJA[k] == 0 && exLJB[k] == 0;
        if (r2 == 0 && er2 == 0 && pure) {   // coincident pure exclusion: the limit of -qq L(r), L(0) = u_lr(0) or
            energy -= qq * (longRange ? u0 : TWO_OVER_SQRT_PI * alpha);   // 2 alpha/sqrt(pi); no force
            continue;
        }
        double e = 0, fr = 0, ee = 0, efr = 0, efrL = 0;
        if (er2 > 0) {   // the reciprocal space's part is removed at the raw separation (stock: erf(alpha r)/r there), which
            double Lr, dLr;   // is the minimum image unless the pair is farther apart than half the box
            longRangePart(er, Lr, dLr);
            e = -qq * Lr;
            efrL = qq * dLr;
        }
        if (!pure) {
            ee = KE * exCP[k] / er;
            efr = KE * exCP[k] / er * einvR2;
            if (exLJA[k] != 0 || exLJB[k] != 0) {
                const double invR6 = einvR2 * einvR2 * einvR2;
                ee += (exLJA[k] * invR6 - exLJB[k]) * invR6;
                efr += (12 * exLJA[k] * invR6 - 6 * exLJB[k]) * invR6 * einvR2;
            }
        }
        if (exRepeat[k] && r2 < cutoff * cutoff && r2 > 0) {
            double elj, flj, s, dsr;
            ljPair(types[a], types[b], r, elj, flj);
            shortRange(r, s, dsr);
            e -= elj + qq * s;
            fr -= flj - qq * dsr;
        }
        energy += e + ee;
        f[a] += d * fr + dr * (efr + efrL);
        f[b] -= d * fr + dr * (efr + efrL);
    }
    return energy;
}

// Influence function on the half spectrum, as buildInfluence (mesh.cuh): G = KE/(2V) 4 pi/k^2 H(k) / (Dx Dy Dz),
// H linearly interpolated in the table (0 at and beyond its end), m1, m2 = the signed frequencies with +n/2 at Nyquist;
// and the constant self and background energies (CudaVroommNBReciprocal.cu's setupReciprocal).
void ReferenceCalcVroommNonbondedForceKernel::setupReciprocal(const Vec3* box) {
    for (int v = 0; v < 3; v++) for (int d = 0; d < 3; d++) recipBox[3 * v + d] = box[v][d];
    inverseBox(recipBox, R);
    const double V = recipBox[0] * recipBox[4] * recipBox[8], kTable = dk * (tableH.size() - 1);
    const int nzh = gz / 2 + 1, nH = (int) tableH.size();
    pref.assign((size_t) gx * gy * nzh, 0.0);
    for (int mx = 0; mx < gx; mx++) for (int my = 0; my < gy; my++) for (int mz = 0; mz < nzh; mz++) {
        const double m1 = mx <= gx / 2 ? mx : mx - gx, m2v = my <= gy / 2 ? my : my - gy, m3 = mz;
        const double kx = 2 * M_PI * m1 * R[0], ky = 2 * M_PI * (m1 * R[1] + m2v * R[3]), kz = 2 * M_PI * (m1 * R[2] + m2v * R[4] + m3 * R[5]);
        const double k2 = kx * kx + ky * ky + kz * kz, k = sqrt(k2);
        double g = 0;
        if (k2 > 0 && k < kTable) {
            const double u = k / dk;
            const int a = min((int) u, nH - 2);
            const double H = tableH[a] + (u - a) * (tableH[a + 1] - tableH[a]);
            g = KE / (2 * V) * 4 * M_PI / k2 * H / (modX[mx] * modY[my] * modZ[mz]);
        }
        pref[((size_t) mx * gy + my) * nzh + mz] = g;
    }
    energyOffset = -0.5 * KE * sumQ2 * u0 - KE * sumQ * sumQ * M_PI * cutoff * cutoff * m2 / V;
    recipReady = true;
}

// Smooth PME: spread (B-splines at u = n s, s = H^-1 p), real-to-complex FFT, E = sum over the full spectrum of
// G |S(m)|^2 (half spectrum, weight 2 off the mz = 0 and Nyquist planes), multiply by 2G, complex-to-real FFT (both
// unnormalized, cuFFT's sign conventions), gather F = -q sum_d dphi/du_d n_d grad s_d (mesh.cuh's convolve, gatherForces).
double ReferenceCalcVroommNonbondedForceKernel::reciprocal(const vector<Vec3>& pos, vector<Vec3>& f) const {
    const int nzh = gz / 2 + 1, p = order;
    const int ng[3] = {gx, gy, gz};
    vector<double> grid((size_t) gx * gy * gz, 0.0);
    vector<int> base(3 * (size_t) n);
    vector<double> theta(3 * (size_t) n * p), dtheta(3 * (size_t) n * p);
    for (int i = 0; i < n; i++) {
        const Vec3& x = pos[i];
        const double s[3] = {R[0] * x[0] + R[1] * x[1] + R[2] * x[2], R[3] * x[1] + R[4] * x[2], R[5] * x[2]};
        for (int d = 0; d < 3; d++) {
            const double u = (s[d] - floor(s[d])) * ng[d];   // periodic: s wrapped into [0, 1)
            int b = (int) floor(u);
            double wgt = u - b;
            if (b >= ng[d]) { b -= ng[d]; }   // s just below 1 rounding to u = n
            base[3 * i + d] = b;
            bspline(p, wgt, &theta[(3 * (size_t) i + d) * p], &dtheta[(3 * (size_t) i + d) * p]);
        }
    }
    auto wrap = [](int g, int m) { g %= m; return g < 0 ? g + m : g; };
    for (int i = 0; i < n; i++) {
        const double q = charges[i];
        if (q == 0) continue;
        const double *tx = &theta[(3 * (size_t) i) * p], *ty = tx + p, *tz = ty + p;
        for (int a = 0; a < p; a++) {
            const int ix = wrap(base[3 * i] - (p - 1) + a, gx);
            for (int b = 0; b < p; b++) {
                const int iy = wrap(base[3 * i + 1] - (p - 1) + b, gy);
                const double qab = q * tx[a] * ty[b];
                for (int c = 0; c < p; c++) grid[((size_t) ix * gy + iy) * gz + wrap(base[3 * i + 2] - (p - 1) + c, gz)] += qab * tz[c];
            }
        }
    }
    const pocketfft::shape_t shape = {(size_t) gx, (size_t) gy, (size_t) gz}, axes = {0, 1, 2};
    const pocketfft::stride_t rstride = {(ptrdiff_t) (sizeof(double) * gy * gz), (ptrdiff_t) (sizeof(double) * gz), (ptrdiff_t) sizeof(double)};
    const pocketfft::stride_t cstride = {(ptrdiff_t) (sizeof(complex<double>) * gy * nzh), (ptrdiff_t) (sizeof(complex<double>) * nzh),
                                         (ptrdiff_t) sizeof(complex<double>)};
    vector<complex<double>> spec((size_t) gx * gy * nzh);
    pocketfft::r2c(shape, rstride, cstride, axes, pocketfft::FORWARD, grid.data(), spec.data(), 1.0);
    double energy = 0;
    for (size_t t = 0; t < spec.size(); t++) {
        const int mz = (int) (t % nzh);
        const double wgt = (mz == 0 || (gz % 2 == 0 && mz == gz / 2)) ? 1.0 : 2.0;
        energy += wgt * pref[t] * norm(spec[t]);
        spec[t] *= 2 * pref[t];
    }
    pocketfft::c2r(shape, cstride, rstride, axes, pocketfft::BACKWARD, spec.data(), grid.data(), 1.0);
    for (int i = 0; i < n; i++) {
        const double q = charges[i];
        if (q == 0) continue;
        const double *tx = &theta[(3 * (size_t) i) * p], *ty = tx + p, *tz = ty + p;
        const double *dx = &dtheta[(3 * (size_t) i) * p], *dy = dx + p, *dz = dy + p;
        double fx = 0, fy = 0, fz = 0;
        for (int a = 0; a < p; a++) {
            const int ix = wrap(base[3 * i] - (p - 1) + a, gx);
            for (int b = 0; b < p; b++) {
                const int iy = wrap(base[3 * i + 1] - (p - 1) + b, gy);
                double sv = 0, sz = 0;
                for (int c = 0; c < p; c++) {
                    const double v = grid[((size_t) ix * gy + iy) * gz + wrap(base[3 * i + 2] - (p - 1) + c, gz)];
                    sv += v * tz[c]; sz += v * dz[c];
                }
                fx += dx[a] * ty[b] * sv; fy += tx[a] * dy[b] * sv; fz += tx[a] * ty[b] * sz;
            }
        }
        const double g1 = fx * gx, g2 = fy * gy, g3 = fz * gz;
        f[i] += Vec3(-q * g1 * R[0], -q * (g1 * R[1] + g2 * R[3]), -q * (g1 * R[2] + g2 * R[4] + g3 * R[5]));
    }
    return energy;
}

double ReferenceCalcVroommNonbondedForceKernel::execute(ContextImpl& context, bool includeForces, bool includeEnergy) {
    ReferencePlatform::PlatformData& data = platformData(context);
    const vector<Vec3>& pos = *data.positions;
    const Vec3* box = data.periodicBoxVectors;
    if (box[0][1] != 0 || box[0][2] != 0 || box[1][2] != 0)
        throw OpenMMException("VroommNonbondedForce: box vectors must be in OpenMM's reduced form");
    if (min(box[0][0], min(box[1][1], box[2][2])) < 2 * cutoff)
        throw OpenMMException("VroommNonbondedForce: the box must be at least two cutoffs wide in every direction");
    double b9[9];
    for (int v = 0; v < 3; v++) for (int d = 0; d < 3; d++) b9[3 * v + d] = box[v][d];
    if (recip && (!recipReady || !equal(b9, b9 + 9, recipBox)))
        setupReciprocal(box);
    vector<Vec3> f(n, Vec3());
    double energy = directSpace(pos, box, f) + exceptions(pos, box, f);
    if (hyb) energy += hybrid(pos, box, f);
    if (recip) energy += reciprocal(pos, f) + energyOffset;
    energy += dispersionCoefficient / (box[0][0] * box[1][1] * box[2][2]);
    if (includeForces) {
        vector<Vec3>& forces = *data.forces;
        for (int i = 0; i < n; i++) forces[i] += f[i];
    }
    return includeEnergy ? energy : 0.0;
}
