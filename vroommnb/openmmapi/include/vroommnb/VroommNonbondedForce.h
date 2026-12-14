#ifndef VROOMMNB_FORCE_H_
#define VROOMMNB_FORCE_H_

#include "openmm/Context.h"
#include "openmm/Force.h"
#include "openmm/OpenMMException.h"
#include <string>
#include <utility>
#include <vector>

namespace VroommNB {

/**
 * Direct-space nonbonded force for OpenMM's CUDA platform. Atoms are sorted into xy columns of thin z bins; pairs come
 * from two-level tile lists built on that sort (outer lists at cutoff + skin, rebuilt on the device when atoms could
 * have moved far enough, inner lists pruned from them; the default below 1.1 nm cutoffs) or from a per-step search
 * of the sort (see platforms/cuda/src and ARCHITECTURE.md).
 *
 * For every non-excluded pair within the cutoff:
 *   E = S(r) (A_ab/r^12 - B_ab/r^6) + ONE_4PI_EPS0 qi qj erfc(alpha r)/r
 * with a, b the particles' types and S OpenMM's quintic switch on [switchDistance, cutoff].
 * Use it together with a NonbondedForce that has setIncludeDirectSpace(false) (reciprocal space and self energy);
 * exceptions and exclusions belong to this force (addException), which also cancels their reciprocal-space part.
 *
 * Alternatively, setLongRangeKernel() replaces erf with a general splitting 1/r = u_sr + u_lr
 * (u_lr = 1/r beyond the cutoff, e.g. prolate/ESP splitting): the Coulomb term becomes
 * ONE_4PI_EPS0 qi qj (1/r - u_lr(r)), and setReciprocalSpace() makes this force compute the
 * matching smooth-PME reciprocal space, self and neutralizing-background energies itself, so
 * no NonbondedForce is needed (exceptions then cancel u_lr in place of erf).
 * CUDA platform, single or mixed precision. Rectangular or triclinic (OpenMM's reduced form) boxes at least three
 * cutoffs wide; the box may change between steps (barostats). The Reference and CPU platforms have a slow
 * double-precision kernel (platforms/reference: OpenMM's minimizer fallback, testing) with the CUDA kernels' LJ
 * cap, the hybrid-topology soft-core (setHybridSoftcore), and without setSoftcore / setIntraLJ.
 */
class VroommNonbondedForce : public OpenMM::Force {
public:
    /** At most this many LJ types; more than 64 use the slower sub-chunk kernel (per-step search, no tile lists). */
    static constexpr int MAX_TYPES = 256;
    /** At most this many terms in each long-range kernel polynomial (setLongRangeKernel). */
    static constexpr int MAX_POLY_TERMS = 8;
    VroommNonbondedForce(double cutoff, double switchDistance, double ewaldAlpha);
    /** The VroommNonbondedForce behind a Force reference (e.g. System::getForce() after XmlSerializer::deserialize), or nullptr. */
    static VroommNonbondedForce* cast(OpenMM::Force& force);
    /** index, or an OpenMMException when it is outside [0, size) (the Python API reaches these accessors directly). */
    static int checkedIndex(int index, size_t size, const char* what) {
        if (index < 0 || (size_t) index >= size)
            throw OpenMM::OpenMMException(std::string("VroommNonbondedForce: ") + what + " index " + std::to_string(index) + " out of range");
        return index;
    }
    int getNumParticles() const { return (int) charges.size(); }
    int addParticle(double charge, int type);
    void getParticleParameters(int index, double& charge, int& type) const;
    /** a, b: numTypes*numTypes row-major tables, E_lj = a/r^12 - b/r^6. numTypes: at most MAX_TYPES (checked at Context creation). */
    void setTypeTable(int numTypes, const std::vector<double>& a, const std::vector<double>& b);
    int getNumTypes() const { return numTypes; }
    const std::vector<double>& getTableA() const { return tableA; }
    const std::vector<double>& getTableB() const { return tableB; }
    /**
     * An excluded pair with exception Coulomb ONE_4PI_EPS0 chargeProd/r (chargeProd 0: a plain
     * exclusion). This force handles the pair completely: no direct-space LJ or Coulomb, and the
     * reciprocal-space part is cancelled -- -qi qj u_lr with the long-range kernel, or with Ewald
     * -qi qj erf(alpha r)/r (the correction a NonbondedForce adds itself when direct space is on).
     * Each entry is applied on its own: a pair listed more than once is corrected (and its exception terms added) once
     * per entry, which is not a single exception (OpenMM's NonbondedForce refuses repeated pairs). List each pair once;
     * the converters do (one entry per NonbondedForce exception).
     */
    int addException(int particle1, int particle2, double chargeProd, double sigma = 0, double epsilon = 0);
    int addExclusion(int particle1, int particle2) { return addException(particle1, particle2, 0.0); }
    int getNumExclusions() const { return (int) exclusions.size(); }
    void getExclusionParticles(int index, int& particle1, int& particle2) const;
    double getExceptionChargeProd(int index) const { return exceptionChargeProds.at(checkedIndex(index, exceptionChargeProds.size(), "exception")); }
    /**
     * Exception LJ A/r^12 - B/r^6 (from addException's sigma, epsilon: A = 4 eps sigma^12,
     * B = 4 eps sigma^6), never cut off or switched -- AMBER 1-4 terms, or CHARMM 1-4 terms folded
     * in from a separate bond force with addExceptionLJ (which adds to A and B).
     */
    void getExceptionLJ(int index, double& A, double& B) const { checkedIndex(index, exceptionA.size(), "exception"); A = exceptionA[index]; B = exceptionB[index]; }
    void addExceptionLJ(int index, double A, double B) { checkedIndex(index, exceptionA.size(), "exception"); exceptionA[index] += A; exceptionB[index] += B; }
    /** Long-range dispersion correction: energy += coefficient / volume (as NonbondedForce's). */
    void setDispersionCoefficient(double c) { dispersionCoefficient = c; }
    double getDispersionCoefficient() const { return dispersionCoefficient; }
    void setExceptionChargeProd(int index, double chargeProd) { exceptionChargeProds[checkedIndex(index, exceptionChargeProds.size(), "exception")] = chargeProd; }
    /** chargeProd of exception index += p * chargeProdScale (global parameter p, as for particles). */
    int addExceptionParameterOffset(const std::string& parameter, int exceptionIndex, double chargeProdScale);
    int getNumExceptionParameterOffsets() const { return (int) exceptionOffsets.size(); }
    void getExceptionParameterOffset(int index, int& parameter, int& exceptionIndex, double& chargeProdScale) const;
    /**
     * Has no effect; kept for compatibility (and still serialized). Pairs are never skipped by distance: what bounds
     * close contacts (excluded pairs, whose LJ the exception kernel subtracts again) is the cap on each pair's LJ
     * force/r at 1e5 kJ/mol/nm^2, with the energy its exact integral (vroommnb/internal/LJCap.h; the Reference/CPU kernel
     * applies the same cap).
     */
    void setLJFloor(double r) { ljFloor = r; }
    double getLJFloor() const { return ljFloor; }
    double getCutoffDistance() const { return cutoff; }
    double getSwitchingDistance() const { return switchDistance; }
    /** LJ switching style on [switchingDistance, cutoff]: POTENTIAL (default: energy times OpenMM's quintic smoothstep) or
     *  FORCE (CHARMM force switching, Steinbach & Brooks 1994: the r^-12 and r^-6 terms each switched, vfswitch; energy shifted
     *  below the switch distance for continuity). Force switching is not supported with soft-core, intramolecular or hybrid LJ. */
    enum SwitchMode { POTENTIAL = 0, FORCE = 1 };
    void setSwitchMode(int mode) { if (mode != POTENTIAL && mode != FORCE) throw OpenMM::OpenMMException("VroommNonbondedForce: unknown switch mode"); switchMode = mode; }
    int getSwitchMode() const { return switchMode; }
    double getEwaldAlpha() const { return alpha; }
    /** Target xy column width (nm); the grid uses the nearest width that tiles the box.
     *  0 (default): automatic, the cutoff for cutoffs up to 0.8 nm (one ring of neighbour columns), else 0.6. */
    void setColumnWidth(double width) { columnWidth = width; }
    double getColumnWidth() const { return columnWidth; }
    /**
     * Long-range kernel for r < cutoff as polynomials in y = 2 r^2/cutoff^2 - 1 (power basis):
     * u_lr(r) = sum_n energyPoly[n] y^n,  (du_lr/dr)/r = sum_n forcePoly[n] y^n.
     * u0 = u_lr(0) (self energy), m2 = int_0^1 chi x^2 / int_0^1 chi for the splitting's
     * charge density chi (neutralizing-background energy). Both polynomials: 1 to MAX_POLY_TERMS terms.
     */
    void setLongRangeKernel(const std::vector<double>& energyPoly, const std::vector<double>& forcePoly, double u0, double m2);
    bool usesLongRangeKernel() const { return !energyPoly.empty(); }
    const std::vector<double>& getEnergyPoly() const { return energyPoly; }
    const std::vector<double>& getForcePoly() const { return forcePoly; }
    double getU0() const { return u0; }
    double getM2() const { return m2; }
    /**
     * Smooth-PME reciprocal space for the long-range kernel: grid nx*ny*nz, B-spline order 4, 5 or 6,
     * u_lr^(k) = 4 pi / k^2 * H(k) with H sampled at k = i*dk (1/nm); H = 0 beyond the table.
     * Requires setLongRangeKernel().
     */
    void setReciprocalSpace(int nx, int ny, int nz, int order, double dk, const std::vector<double>& H);
    bool usesReciprocalSpace() const { return pmeOrder > 0; }
    void getReciprocalGrid(int& nx, int& ny, int& nz, int& order) const { nx = gridX; ny = gridY; nz = gridZ; order = pmeOrder; }
    /**
     * Denominator of the influence function, per axis: 0 = |b(m)|^2, the stencil's power spectrum at
     * fractional offset 0 (Essmann et al.; default), 1 = the power averaged over the particle's
     * fractional position in a grid cell, sum_a sinc^2p(pi (m/n + a)), which is never small, so odd
     * orders work as well.
     */
    void setReciprocalInfluence(int kind) { influence = kind; }
    int getReciprocalInfluence() const { return influence; }
    double getReciprocalDk() const { return dk; }
    const std::vector<double>& getReciprocalH() const { return tableH; }
    /**
     * Alchemical charges (NonbondedForce-style offsets): the charge of particle i is
     * charge_i + sum_p p * chargeScale_{p,i} over global parameters p. Energies follow the
     * context's parameter values; parameter derivatives are not computed.
     */
    int addGlobalParameter(const std::string& name, double defaultValue);
    int getNumGlobalParameters() const { return (int) globalNames.size(); }
    const std::string& getGlobalParameterName(int index) const { return globalNames[checkedIndex(index, globalNames.size(), "global parameter")]; }
    double getGlobalParameterDefaultValue(int index) const { return globalDefaults[checkedIndex(index, globalDefaults.size(), "global parameter")]; }
    /** As NonbondedForce's: a Context created afterwards starts from this value (openmmtools sets lambda defaults this way). */
    void setGlobalParameterDefaultValue(int index, double defaultValue);
    int addParticleParameterOffset(const std::string& parameter, int particleIndex, double chargeScale);
    int getNumParticleParameterOffsets() const { return (int) offsets.size(); }
    void getParticleParameterOffset(int index, int& parameter, int& particleIndex, double& chargeScale) const;
    void setParticleParameters(int index, double charge, int type);
    /**
     * Alchemical soft-core LJ between an alchemical group S and an environment group T (disjoint), in place of an
     * interaction-group CustomNonbondedForce. For a pair (a in S, j in T) within the cutoff, with x = r^6/sigma6 +
     * alpha (1 - lambda):  E = lambda 4 eps (1/x^2 - 1/x), switched like the main LJ: OpenMM's switch on [switchDistance,
     * cutoff] when switchDistance < cutoff, no switch when switchDistance >= cutoff. sigma6 and eps come from numTypes x numTypes tables over the soft-core types (one per particle;
     * eps = 0: no interaction). lambda (and alpha, if alphaParameter is not empty) are global parameters of this force,
     * read on every evaluation. Pairs added with addSoftcoreExclusion are skipped.
     */
    void setSoftcore(const std::string& lambdaParameter, const std::string& alphaParameter, double alpha,
                     const std::vector<int>& groupS, const std::vector<int>& groupT, int numTypes, const std::vector<int>& types,
                     const std::vector<double>& sigma6, const std::vector<double>& epsilon, double switchDistance);
    int addSoftcoreExclusion(int particle1, int particle2);
    /**
     * Full-strength LJ A/r^12 - B/r^6 between all pairs of the alchemical group (an (S, S) interaction-group LJ force),
     * with its own types and tables, switched like the main LJ. Pairs added with addIntraExclusion are skipped.
     * groupS: the alchemical group (must equal setSoftcore's, if both are used).
     */
    void setIntraLJ(const std::vector<int>& groupS, int numTypes, const std::vector<int>& types, const std::vector<double>& A,
                    const std::vector<double>& B, double switchDistance);
    int addIntraExclusion(int particle1, int particle2);
    bool usesSoftcore() const { return !softLambda.empty(); }
    bool usesIntraLJ() const { return intraNumTypes > 0; }
    const std::vector<int>& getAlchemicalGroup() const { return groupS; }
    const std::vector<int>& getSoftcoreEnvironment() const { return groupT; }
    const std::string& getSoftcoreLambdaParameter() const { return softLambda; }
    const std::string& getSoftcoreAlphaParameter() const { return softAlphaName; }
    double getSoftcoreAlpha() const { return softAlpha; }
    double getSoftcoreSwitchingDistance() const { return softSwitch; }
    int getSoftcoreNumTypes() const { return softNumTypes; }
    const std::vector<int>& getSoftcoreTypes() const { return softTypes; }
    const std::vector<double>& getSoftcoreSigma6() const { return softSigma6; }
    const std::vector<double>& getSoftcoreEpsilon() const { return softEps; }
    const std::vector<std::pair<int, int>>& getSoftcoreExclusions() const { return softExclusions; }
    int getIntraNumTypes() const { return intraNumTypes; }
    const std::vector<int>& getIntraTypes() const { return intraTypes; }
    const std::vector<double>& getIntraA() const { return intraA; }
    const std::vector<double>& getIntraB() const { return intraB; }
    double getIntraSwitchingDistance() const { return intraSwitch; }
    const std::vector<std::pair<int, int>>& getIntraExclusions() const { return intraExclusions; }
    /**
     * Hybrid-topology soft-core LJ: the sterics CustomNonbondedForce of OpenFE's (perses') HybridTopologyFactory, in
     * place of that force. Pairs: every (S, T) pair and every pair within S, except pairs added with addHybridExclusion
     * (the factory's interaction groups leave out unique-old / unique-new pairs; the converter adds them here). S: the
     * hybrid atoms (core and unique, at most 1024), T: the environment (disjoint from S). Per soft-core type t (types:
     * one per particle): sigmaA, epsilonA, sigmaB, epsilonB and flags (1 unique old, 2 unique new; T particles' types
     * must have flags 0). For a pair (i, j) within the cutoff, with o = 1 if either is unique old, w = 1 if either is
     * unique new, c = 1 if neither:
     *   lambda_s = c lambdaCore + w lambdaInsert + o lambdaDelete,  lambda_a = w (1 - lambdaInsert) + o lambdaDelete
     *   sigma = (1 - lambda_s) (sigmaA_i + sigmaA_j)/2 + lambda_s (sigmaB_i + sigmaB_j)/2
     *   eps = (1 - lambda_s) sqrt(epsilonA_i epsilonA_j) + lambda_s sqrt(epsilonB_i epsilonB_j)
     *   HybridGapsys (OpenFE's default, Gapsys et al. 2012): r_LJ = alpha (26/7 sigma^6 lambda_a)^(1/6);
     *     r >= r_LJ: E = 4 eps x (x - 1), x = (sigma/r)^6;
     *     r <  r_LJ: E = F ((r - r_LJ)^2/2 - (r - r_LJ)) + 4 eps y (y - 1), y = (sigma/r_LJ)^6, F = 4 eps (12 y^2 - 6 y)/r_LJ
     *   HybridBeutler: E = 4 eps x (x - 1), x = 1/(alpha lambda_a + (r/sigma)^6)
     * switched as setSoftcore (OpenMM's switch on [switchDistance, cutoff] if switchDistance < cutoff). lambdaCore,
     * lambdaInsert, lambdaDelete (and alphaParameter, unless empty) are global parameters of this force, read on every
     * evaluation. Not combined with setSoftcore / setIntraLJ.
     */
    enum HybridForm { HybridGapsys = 0, HybridBeutler = 1 };
    void setHybridSoftcore(int form, const std::string& lambdaCore, const std::string& lambdaInsert, const std::string& lambdaDelete,
                           const std::string& alphaParameter, double alpha, const std::vector<int>& groupS, const std::vector<int>& groupT,
                           int numTypes, const std::vector<int>& types, const std::vector<double>& sigmaA, const std::vector<double>& epsilonA,
                           const std::vector<double>& sigmaB, const std::vector<double>& epsilonB, const std::vector<int>& flags,
                           double switchDistance);
    int addHybridExclusion(int particle1, int particle2);
    bool usesHybridSoftcore() const { return hybridForm >= 0; }
    int getHybridForm() const { return hybridForm; }
    const std::string& getHybridLambdaParameter(int k) const { return hybridLambda[checkedIndex(k, 3, "hybrid lambda")]; }   // 0 core, 1 insert, 2 delete
    const std::string& getHybridAlphaParameter() const { return hybridAlphaName; }
    double getHybridAlpha() const { return hybridAlpha; }
    double getHybridSwitchingDistance() const { return hybridSwitch; }
    int getHybridNumTypes() const { return hybridNumTypes; }
    const std::vector<int>& getHybridTypes() const { return hybridTypes; }
    const std::vector<double>& getHybridSigmaA() const { return hybridSigmaA; }
    const std::vector<double>& getHybridEpsilonA() const { return hybridEpsA; }
    const std::vector<double>& getHybridSigmaB() const { return hybridSigmaB; }
    const std::vector<double>& getHybridEpsilonB() const { return hybridEpsB; }
    const std::vector<int>& getHybridFlags() const { return hybridFlags; }
    const std::vector<std::pair<int, int>>& getHybridExclusions() const { return hybridExclusions; }
    /** Copies particle charges and offsets (not types, exclusions or tables) to an existing context. */
    void updateParametersInContext(OpenMM::Context& context);
    /**
     * Pair-list algorithm (CUDA). Automatic (default): guaranteed two-level tile lists below 1.1 nm cutoffs, the
     * per-step search above. Guaranteed: tile lists refreshed whenever atom displacements could have closed a list's
     * buffer (no pair is ever missed). FixedInterval: the outer list (cutoff + skin) rebuilt every rebuildEvery steps and
     * the inner list (cutoff + pruneBuffer) pruned every pruneEvery steps, which can miss pairs entering the cutoff:
     * choose the four values with vroommnb.listbuffer.choose() (GROMACS's Verlet-buffer criterion) or
     * accelerate(..., list_tolerance=...). Force evaluations without an integrator step in between (minimization,
     * getState) rebuild the lists. PerStep: no lists, the pairs are searched on every evaluation.
     * The VROOMMNB_ALGO / VROOMMNB_TL2_SAFE / VROOMMNB_SKIN / VROOMMNB_NLIST_EVERY / VROOMMNB_PRUNE_SKIN /
     * VROOMMNB_PRUNE_EVERY environment variables, when set, override these values.
     */
    enum PairListMode { Automatic = 0, Guaranteed = 1, FixedInterval = 2, PerStep = 3 };
    void setPairListParameters(int mode, double skin = 0.3, int rebuildEvery = 20, double pruneBuffer = 0.1, int pruneEvery = 5);
    int getPairListMode() const { return listMode; }
    double getPairListSkin() const { return listSkin; }
    int getPairListRebuildEvery() const { return listRebuildEvery; }
    double getPairListPruneBuffer() const { return listPruneBuffer; }
    int getPairListPruneEvery() const { return listPruneEvery; }
    /**
     * The conditions the fixed-interval lists were chosen for: the hottest temperature (K) and the largest step size (ps) of the
     * run. 0 (the default, and after every setPairListParameters) means unknown: no check. When both are known and the
     * context's FastLMI integrator is hotter (by more than 0.1%) or takes a longer step, the CUDA kernel evaluates with the strict
     * lists' displacement trigger (exact) until the conditions return, and says so once on stderr. Other integrators are not checked.
     */
    void setPairListConditions(double temperature, double stepSize);
    double getPairListTemperature() const { return listTemperature; }
    double getPairListStepSize() const { return listStepSize; }
    bool usesPeriodicBoundaryConditions() const override { return true; }
protected:
    OpenMM::ForceImpl* createImpl() const override;
private:
    double cutoff, switchDistance, alpha, columnWidth = 0, u0 = 0, m2 = 0, dk = 0;
    int numTypes = 0, gridX = 0, gridY = 0, gridZ = 0, pmeOrder = 0, influence = 0;
    std::vector<double> charges, tableA, tableB, energyPoly, forcePoly, tableH;
    std::vector<int> types;
    std::vector<std::pair<int, int>> exclusions;
    std::vector<std::string> globalNames;
    std::vector<double> globalDefaults;
    struct Offset { int parameter, particle; double scale; };
    std::vector<Offset> offsets, exceptionOffsets;
    std::vector<double> exceptionChargeProds, exceptionA, exceptionB;
    double ljFloor = 0.2, dispersionCoefficient = 0;
    int switchMode = 0;
    std::vector<int> groupS, groupT, softTypes, intraTypes;
    std::string softLambda, softAlphaName;
    double softAlpha = 0, softSwitch = 0, intraSwitch = 0;
    int softNumTypes = 0, intraNumTypes = 0;
    std::vector<double> softSigma6, softEps, intraA, intraB;
    std::vector<std::pair<int, int>> softExclusions, intraExclusions;
    int hybridForm = -1, hybridNumTypes = 0;
    std::string hybridLambda[3], hybridAlphaName;
    double hybridAlpha = 0, hybridSwitch = 0;
    std::vector<int> hybridTypes, hybridFlags;
    std::vector<double> hybridSigmaA, hybridEpsA, hybridSigmaB, hybridEpsB;
    std::vector<std::pair<int, int>> hybridExclusions;
    int listMode = Automatic, listRebuildEvery = 20, listPruneEvery = 5;
    double listSkin = 0.3, listPruneBuffer = 0.1, listTemperature = 0, listStepSize = 0;
};

} // namespace VroommNB

#endif
