#ifndef VROOMMNB_REFERENCE_KERNEL_H_
#define VROOMMNB_REFERENCE_KERNEL_H_

#include "vroommnb/Kernels.h"
#include "openmm/Vec3.h"
#include <vector>

namespace VroommNB {

/**
 * VroommNonbondedForce on OpenMM's Reference and CPU platforms: plain single-threaded double-precision code that computes
 * what the CUDA kernels compute (platforms/cuda/src is the definition), for testing without a GPU and for
 * OpenMM's L-BFGS minimizer, which re-evaluates the System on a CPU Context when the GPU's fixed-point force sums
 * overflow. Speed is not a goal. Differences from the CUDA kernels (see ARCHITECTURE.md):
 *   - none in the LJ: the per-pair cap (vroommnb/internal/LJCap.h) is applied as on the GPU, so the minimizer's CPU fallback
 *     evaluates the same energy function as the GPU;
 *   - soft-core / intramolecular LJ (setSoftcore, setIntraLJ) are not implemented: initialize() throws. The hybrid-
 *     topology soft-core (setHybridSoftcore) is (hybrid(), mirroring kernels/alchemical.cuh's hybridKernel and
 *     hybridIntraKernel in double precision).
 */
class ReferenceCalcVroommNonbondedForceKernel : public CalcVroommNonbondedForceKernel {
public:
    ReferenceCalcVroommNonbondedForceKernel(std::string name, const OpenMM::Platform& platform) : CalcVroommNonbondedForceKernel(name, platform) {}
    void initialize(const OpenMM::System& system, const VroommNonbondedForce& force) override;
    double execute(OpenMM::ContextImpl& context, bool includeForces, bool includeEnergy) override;
    void setCharges(const std::vector<double>& charges, const std::vector<double>& chargeProds) override;
    void setHybridValues(double lambdaCore, double lambdaInsert, double lambdaDelete, double alpha) override;
private:
    double hybrid(const std::vector<OpenMM::Vec3>& pos, const OpenMM::Vec3* box, std::vector<OpenMM::Vec3>& f) const;
    void setupReciprocal(const OpenMM::Vec3* box);
    double directSpace(const std::vector<OpenMM::Vec3>& pos, const OpenMM::Vec3* box, std::vector<OpenMM::Vec3>& f) const;
    double exceptions(const std::vector<OpenMM::Vec3>& pos, const OpenMM::Vec3* box, std::vector<OpenMM::Vec3>& f) const;
    double reciprocal(const std::vector<OpenMM::Vec3>& pos, std::vector<OpenMM::Vec3>& f) const;
    // Coulomb kernel s(r) of non-excluded pairs within the cutoff (1/r - u_lr, or erfc(alpha r)/r), and
    // ds/dr / r; the long-range part L(r) = 1/r - s(r) inside the cutoff (1/r beyond) and dL/dr / r
    void shortRange(double r, double& s, double& dsr) const;
    void longRangePart(double r, double& L, double& dLr) const;
    // switched, capped LJ of one pair: energy and force/r
    void ljPair(int ti, int tj, double r, double& e, double& fr) const;
    int n = 0, nt = 0;
    int switchMode = 0;   // VroommNonbondedForce::SwitchMode
    double cutoff = 0, switchDistance = 0, alpha = 0, dispersionCoefficient = 0;
    std::vector<double> charges, tableA, tableB;
    std::vector<double> capS1, capE1;   // per type pair: the LJ cap point r1^2, E(r1) (vroommnb/internal/LJCap.h)
    std::vector<int> types;
    // exceptions: pairs, chargeProds, LJ; exRepeat = 1 for repeats of an earlier exception's pair (see exceptions())
    std::vector<int> exA, exB;
    std::vector<char> exRepeat;
    std::vector<double> exCP, exLJA, exLJB;
    std::vector<std::vector<int>> excluded;   // per atom: sorted partners of its exceptions (direct space skips them)
    bool longRange = false, recip = false;
    std::vector<double> energyPoly, forcePoly;
    double u0 = 0, m2 = 0;
    // reciprocal space
    int gx = 0, gy = 0, gz = 0, order = 0, influence = 0;
    double dk = 0, sumQ = 0, sumQ2 = 0, energyOffset = 0, recipBox[9] = {}, R[6] = {};
    std::vector<double> tableH, modX, modY, modZ, pref;   // pref: the influence function on the half spectrum
    bool recipReady = false;
    // hybrid-topology soft-core
    bool hyb = false, hybGapsys = true;
    std::vector<int> hybS, hybT, hybType, hybFlags;
    std::vector<double> hybSigA, hybSqEpsA, hybSigB, hybSqEpsB;
    std::vector<std::vector<int>> hybExcluded;   // per particle: sorted excluded hybrid partners
    double hybLam[4] = {0, 0, 0, 0}, hybRs = 0;
};

} // namespace VroommNB

#endif
