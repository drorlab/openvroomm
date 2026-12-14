#include "vroommnb/VroommNonbondedForce.h"
#include "vroommnb/Kernels.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/internal/ForceImpl.h"
#include <cmath>
#include <cstdlib>

using namespace VroommNB;
using namespace std;

namespace {

void checkUnique(const vector<int>& v, size_t numParticles, const char* what) {
    vector<char> seen(numParticles, 0);
    for (int i : v) {
        if (i < 0 || i >= (int) numParticles) throw OpenMM::OpenMMException(string("VroommNonbondedForce: ") + what + " particle out of range");
        if (seen[i]) throw OpenMM::OpenMMException(string("VroommNonbondedForce: ") + what + " lists particle " + to_string(i) + " more than once");
        seen[i] = 1;
    }
}

// the switch of the alchemical LJ terms: positive and finite (not above the cutoff: that means no switch)
void checkSwitch(double sw, const char* what) {
    if (!(sw > 0) || !std::isfinite(sw))
        throw OpenMM::OpenMMException(string("VroommNonbondedForce: the ") + what + " switching distance must be positive and finite (use the cutoff for no switch)");
}

class VroommNonbondedForceImpl : public OpenMM::ForceImpl {
public:
    explicit VroommNonbondedForceImpl(const VroommNonbondedForce& owner) : owner(owner) {}
    void initialize(OpenMM::ContextImpl& context) override {
        kernel = context.getPlatform().createKernel(CalcVroommNonbondedForceKernel::Name(), context);
        kernel.getAs<CalcVroommNonbondedForceKernel>().initialize(context.getSystem(), owner);
        const char* dev = getenv("VROOMMNB_DEVICE_OFFSETS");
        deviceOffsets = !(dev && atoi(dev) == 0) && kernel.getAs<CalcVroommNonbondedForceKernel>().setChargeOffsetTables(owner);
    }
    const VroommNonbondedForce& getOwner() const override { return owner; }
    void updateContextState(OpenMM::ContextImpl& context, bool& forcesInvalid) override {}
    // Global parameters are checked on every evaluation (as OpenMM's own forces do):
    // updateContextState() only runs from integrator steps, not from getState().
    void refreshParameters(OpenMM::ContextImpl& context) {
        if (owner.getNumGlobalParameters() == 0) return;
        vector<double> values(owner.getNumGlobalParameters());
        for (int p = 0; p < (int) values.size(); p++) values[p] = context.getParameter(owner.getGlobalParameterName(p));
        if (values == lastValues) return;
        // charges only when a parameter that drives a charge offset changed (soft-core lambda changes are cheap)
        bool chargesChanged = lastValues.empty();
        for (int k = 0; k < owner.getNumParticleParameterOffsets() && !chargesChanged; k++) {
            int p, i; double s; owner.getParticleParameterOffset(k, p, i, s);
            chargesChanged = values[p] != lastValues[p];
        }
        for (int k = 0; k < owner.getNumExceptionParameterOffsets() && !chargesChanged; k++) {
            int p, e; double s; owner.getExceptionParameterOffset(k, p, e, s);
            chargesChanged = values[p] != lastValues[p];
        }
        const bool first = lastValues.empty();
        // the first evaluation sets every charge; later lambda changes only recompute the offset particles and
        // exceptions, on the device (no host loops over all particles, no synchronous uploads)
        if (chargesChanged && deviceOffsets && !first) kernel.getAs<CalcVroommNonbondedForceKernel>().setChargeParameterValues(values);
        else if (chargesChanged) pushCharges(context);
        if (owner.usesSoftcore()) {
            const double alpha = owner.getSoftcoreAlphaParameter().empty() ? owner.getSoftcoreAlpha()
                                 : context.getParameter(owner.getSoftcoreAlphaParameter());
            kernel.getAs<CalcVroommNonbondedForceKernel>().setSoftcoreValues(context.getParameter(owner.getSoftcoreLambdaParameter()), alpha);
        }
        if (owner.usesHybridSoftcore()) {
            const double alpha = owner.getHybridAlphaParameter().empty() ? owner.getHybridAlpha()
                                 : context.getParameter(owner.getHybridAlphaParameter());
            kernel.getAs<CalcVroommNonbondedForceKernel>().setHybridValues(context.getParameter(owner.getHybridLambdaParameter(0)),
                context.getParameter(owner.getHybridLambdaParameter(1)), context.getParameter(owner.getHybridLambdaParameter(2)), alpha);
        }
        lastValues = values;   // published only once every update above succeeded: a failure is retried at the next evaluation
    }
    void pushCharges(OpenMM::ContextImpl& context) {
        vector<double> q(owner.getNumParticles());
        for (int i = 0; i < (int) q.size(); i++) { int t; owner.getParticleParameters(i, q[i], t); }
        for (int k = 0; k < owner.getNumParticleParameterOffsets(); k++) {
            int p, i; double s;
            owner.getParticleParameterOffset(k, p, i, s);
            q[i] += context.getParameter(owner.getGlobalParameterName(p)) * s;
        }
        vector<double> cp(owner.getNumExclusions());
        for (int k = 0; k < (int) cp.size(); k++) cp[k] = owner.getExceptionChargeProd(k);
        for (int k = 0; k < owner.getNumExceptionParameterOffsets(); k++) {
            int p, e; double s;
            owner.getExceptionParameterOffset(k, p, e, s);
            cp[e] += context.getParameter(owner.getGlobalParameterName(p)) * s;
        }
        kernel.getAs<CalcVroommNonbondedForceKernel>().setCharges(q, cp);
    }
    void updateParametersInContext(OpenMM::ContextImpl& context) {
        // the device tables first: if they cannot be rebuilt the old ones are kept (the kernel swaps only on success), and
        // nothing has been pushed yet
        if (deviceOffsets) deviceOffsets = kernel.getAs<CalcVroommNonbondedForceKernel>().setChargeOffsetTables(owner);   // new base charges
        pushCharges(context);
        context.systemChanged();
    }
    double calcForcesAndEnergy(OpenMM::ContextImpl& context, bool includeForces, bool includeEnergy, int groups) override {
        if ((groups & (1 << owner.getForceGroup())) == 0)
            return 0.0;
        refreshParameters(context);
        return kernel.getAs<CalcVroommNonbondedForceKernel>().execute(context, includeForces, includeEnergy);
    }
    map<string, double> getDefaultParameters() override {
        map<string, double> m;
        for (int p = 0; p < owner.getNumGlobalParameters(); p++) m[owner.getGlobalParameterName(p)] = owner.getGlobalParameterDefaultValue(p);
        return m;
    }
    vector<string> getKernelNames() override { return {CalcVroommNonbondedForceKernel::Name()}; }
private:
    const VroommNonbondedForce& owner;
    OpenMM::Kernel kernel;
    vector<double> lastValues;
    bool deviceOffsets = false;
};

} // namespace

VroommNonbondedForce::VroommNonbondedForce(double cutoff, double switchDistance, double ewaldAlpha)
    : cutoff(cutoff), switchDistance(switchDistance), alpha(ewaldAlpha) {
    if (!(switchDistance > 0 && switchDistance <= cutoff))
        throw OpenMM::OpenMMException("VroommNonbondedForce: switching distance must be in (0, cutoff]");
}

VroommNonbondedForce* VroommNonbondedForce::cast(OpenMM::Force& force) {
    return dynamic_cast<VroommNonbondedForce*>(&force);
}

int VroommNonbondedForce::addParticle(double charge, int type) {
    charges.push_back(charge);
    types.push_back(type);
    return (int) charges.size() - 1;
}

void VroommNonbondedForce::getParticleParameters(int index, double& charge, int& type) const {
    if (index < 0 || index >= (int) charges.size()) throw OpenMM::OpenMMException("VroommNonbondedForce: particle index out of range");
    charge = charges[index];
    type = types[index];
}

void VroommNonbondedForce::setTypeTable(int n, const vector<double>& a, const vector<double>& b) {
    if (a.size() != (size_t) n * n || b.size() != (size_t) n * n)
        throw OpenMM::OpenMMException("VroommNonbondedForce: type tables must have numTypes^2 entries");
    numTypes = n;
    tableA = a;
    tableB = b;
}

int VroommNonbondedForce::addException(int particle1, int particle2, double chargeProd, double sigma, double epsilon) {
    if (particle1 == particle2)
        throw OpenMM::OpenMMException("VroommNonbondedForce: an exception needs two different particles (got " + to_string(particle1) + " twice)");
    if (particle1 < 0 || particle2 < 0)
        throw OpenMM::OpenMMException("VroommNonbondedForce: exception particle index out of range");
    exclusions.emplace_back(particle1, particle2);
    exceptionChargeProds.push_back(chargeProd);
    const double s6 = sigma * sigma * sigma * sigma * sigma * sigma;
    exceptionA.push_back(4 * epsilon * s6 * s6);
    exceptionB.push_back(4 * epsilon * s6);
    return (int) exclusions.size() - 1;
}

int VroommNonbondedForce::addExceptionParameterOffset(const string& parameter, int exceptionIndex, double chargeProdScale) {
    int p = -1;
    for (int k = 0; k < (int) globalNames.size(); k++) if (globalNames[k] == parameter) p = k;
    if (p < 0) throw OpenMM::OpenMMException("VroommNonbondedForce: unknown global parameter " + parameter);
    if (exceptionIndex < 0 || exceptionIndex >= (int) exclusions.size()) throw OpenMM::OpenMMException("VroommNonbondedForce: exception index out of range");
    exceptionOffsets.push_back({p, exceptionIndex, chargeProdScale});
    return (int) exceptionOffsets.size() - 1;
}

void VroommNonbondedForce::getExceptionParameterOffset(int index, int& parameter, int& exceptionIndex, double& chargeProdScale) const {
    if (index < 0 || index >= (int) exceptionOffsets.size()) throw OpenMM::OpenMMException("VroommNonbondedForce: offset index out of range");
    parameter = exceptionOffsets[index].parameter; exceptionIndex = exceptionOffsets[index].particle; chargeProdScale = exceptionOffsets[index].scale;
}

void VroommNonbondedForce::getExclusionParticles(int index, int& particle1, int& particle2) const {
    if (index < 0 || index >= (int) exclusions.size()) throw OpenMM::OpenMMException("VroommNonbondedForce: exclusion index out of range");
    particle1 = exclusions[index].first;
    particle2 = exclusions[index].second;
}

void VroommNonbondedForce::setLongRangeKernel(const vector<double>& e, const vector<double>& f, double u0_, double m2_) {
    if (e.empty() || f.empty() || e.size() > (size_t) MAX_POLY_TERMS || f.size() > (size_t) MAX_POLY_TERMS)
        throw OpenMM::OpenMMException("VroommNonbondedForce: long-range polynomials need 1 to " + to_string(MAX_POLY_TERMS) + " terms");
    energyPoly = e; forcePoly = f; u0 = u0_; m2 = m2_;
}

void VroommNonbondedForce::setReciprocalSpace(int nx, int ny, int nz, int order, double dk_, const vector<double>& H) {
    if (order < 4 || order > 6)
        throw OpenMM::OpenMMException("VroommNonbondedForce: reciprocal-space B-spline order must be 4, 5 or 6");
    if (nx < order || ny < order || nz < order || dk_ <= 0 || H.size() < 2)
        throw OpenMM::OpenMMException("VroommNonbondedForce: invalid reciprocal-space grid or table");
    gridX = nx; gridY = ny; gridZ = nz; pmeOrder = order; dk = dk_; tableH = H;
}

int VroommNonbondedForce::addGlobalParameter(const string& name, double defaultValue) {
    globalNames.push_back(name);
    globalDefaults.push_back(defaultValue);
    return (int) globalNames.size() - 1;
}

void VroommNonbondedForce::setGlobalParameterDefaultValue(int index, double defaultValue) {
    if (index < 0 || index >= (int) globalDefaults.size()) throw OpenMM::OpenMMException("VroommNonbondedForce: global parameter index out of range");
    globalDefaults[index] = defaultValue;
}

int VroommNonbondedForce::addParticleParameterOffset(const string& parameter, int particleIndex, double chargeScale) {
    int p = -1;
    for (int k = 0; k < (int) globalNames.size(); k++) if (globalNames[k] == parameter) p = k;
    if (p < 0) throw OpenMM::OpenMMException("VroommNonbondedForce: unknown global parameter " + parameter);
    if (particleIndex < 0 || particleIndex >= (int) charges.size()) throw OpenMM::OpenMMException("VroommNonbondedForce: particle index out of range");
    offsets.push_back({p, particleIndex, chargeScale});
    return (int) offsets.size() - 1;
}

void VroommNonbondedForce::getParticleParameterOffset(int index, int& parameter, int& particleIndex, double& chargeScale) const {
    if (index < 0 || index >= (int) offsets.size()) throw OpenMM::OpenMMException("VroommNonbondedForce: offset index out of range");
    parameter = offsets[index].parameter; particleIndex = offsets[index].particle; chargeScale = offsets[index].scale;
}

void VroommNonbondedForce::setParticleParameters(int index, double charge, int type) {
    if (index < 0 || index >= (int) charges.size()) throw OpenMM::OpenMMException("VroommNonbondedForce: particle index out of range");
    charges[index] = charge;
    types[index] = type;
}

void VroommNonbondedForce::setSoftcore(const string& lambdaParameter, const string& alphaParameter, double alpha,
                                const vector<int>& S, const vector<int>& T, int numTypes, const vector<int>& t,
                                const vector<double>& sigma6, const vector<double>& epsilon, double switchDistance) {
    auto known = [&](const string& name) { for (auto& g : globalNames) if (g == name) return true; return false; };
    if (!known(lambdaParameter) || (!alphaParameter.empty() && !known(alphaParameter)))
        throw OpenMM::OpenMMException("VroommNonbondedForce: soft-core parameters must be global parameters of this force (addGlobalParameter)");
    if (sigma6.size() != (size_t) numTypes * numTypes || epsilon.size() != (size_t) numTypes * numTypes || t.size() != charges.size())
        throw OpenMM::OpenMMException("VroommNonbondedForce: soft-core tables need numTypes^2 entries and one type per particle");
    if (!groupS.empty() && groupS != S)
        throw OpenMM::OpenMMException("VroommNonbondedForce: soft-core and intramolecular groups must be the same alchemical group");
    if (usesHybridSoftcore()) throw OpenMM::OpenMMException("VroommNonbondedForce: setSoftcore cannot be combined with setHybridSoftcore");
    checkSwitch(switchDistance, "soft-core");
    checkUnique(S, charges.size(), "the soft-core group");
    checkUnique(T, charges.size(), "the soft-core environment");
    vector<char> inS(charges.size(), 0);
    for (int i : S) { if (i < 0 || i >= (int) charges.size()) throw OpenMM::OpenMMException("VroommNonbondedForce: soft-core particle out of range"); inS[i] = 1; }
    for (int j : T) { if (j < 0 || j >= (int) charges.size() || inS[j]) throw OpenMM::OpenMMException("VroommNonbondedForce: soft-core groups must be disjoint"); }
    for (int v : t) if (v < 0 || v >= numTypes) throw OpenMM::OpenMMException("VroommNonbondedForce: soft-core type out of range");
    softLambda = lambdaParameter; softAlphaName = alphaParameter; softAlpha = alpha;
    groupS = S; groupT = T; softNumTypes = numTypes; softTypes = t; softSigma6 = sigma6; softEps = epsilon; softSwitch = switchDistance;
}

int VroommNonbondedForce::addSoftcoreExclusion(int particle1, int particle2) {
    softExclusions.emplace_back(particle1, particle2);
    return (int) softExclusions.size() - 1;
}

void VroommNonbondedForce::setIntraLJ(const vector<int>& S, int numTypes, const vector<int>& t, const vector<double>& A,
                               const vector<double>& B, double switchDistance) {
    if (A.size() != (size_t) numTypes * numTypes || B.size() != (size_t) numTypes * numTypes || t.size() != charges.size())
        throw OpenMM::OpenMMException("VroommNonbondedForce: intramolecular LJ tables need numTypes^2 entries and one type per particle");
    if (!groupS.empty() && groupS != S)
        throw OpenMM::OpenMMException("VroommNonbondedForce: soft-core and intramolecular groups must be the same alchemical group");
    for (int v : t) if (v < 0 || v >= numTypes) throw OpenMM::OpenMMException("VroommNonbondedForce: intramolecular LJ type out of range");
    checkSwitch(switchDistance, "intramolecular LJ");
    checkUnique(S, charges.size(), "the intramolecular LJ group");
    if (usesHybridSoftcore()) throw OpenMM::OpenMMException("VroommNonbondedForce: setIntraLJ cannot be combined with setHybridSoftcore");
    groupS = S; intraNumTypes = numTypes; intraTypes = t; intraA = A; intraB = B; intraSwitch = switchDistance;
}

int VroommNonbondedForce::addIntraExclusion(int particle1, int particle2) {
    intraExclusions.emplace_back(particle1, particle2);
    return (int) intraExclusions.size() - 1;
}

void VroommNonbondedForce::setHybridSoftcore(int form, const string& lambdaCore, const string& lambdaInsert, const string& lambdaDelete,
                                             const string& alphaParameter, double alpha, const vector<int>& S, const vector<int>& T,
                                             int nt, const vector<int>& t, const vector<double>& sigmaA, const vector<double>& epsilonA,
                                             const vector<double>& sigmaB, const vector<double>& epsilonB, const vector<int>& flags,
                                             double switchDistance) {
    auto known = [&](const string& name) { for (auto& g : globalNames) if (g == name) return true; return false; };
    if (form != HybridGapsys && form != HybridBeutler) throw OpenMM::OpenMMException("VroommNonbondedForce: unknown hybrid soft-core form");
    if (!known(lambdaCore) || !known(lambdaInsert) || !known(lambdaDelete) || (!alphaParameter.empty() && !known(alphaParameter)))
        throw OpenMM::OpenMMException("VroommNonbondedForce: hybrid soft-core parameters must be global parameters of this force (addGlobalParameter)");
    if (usesSoftcore() || usesIntraLJ())
        throw OpenMM::OpenMMException("VroommNonbondedForce: setHybridSoftcore cannot be combined with setSoftcore / setIntraLJ");
    if (nt < 1 || sigmaA.size() != (size_t) nt || epsilonA.size() != (size_t) nt || sigmaB.size() != (size_t) nt
        || epsilonB.size() != (size_t) nt || flags.size() != (size_t) nt || t.size() != charges.size())
        throw OpenMM::OpenMMException("VroommNonbondedForce: hybrid soft-core tables need numTypes entries and one type per particle");
    for (int k = 0; k < nt; k++) {
        if (flags[k] < 0 || flags[k] > 3) throw OpenMM::OpenMMException("VroommNonbondedForce: hybrid soft-core flags must be 0-3");
        if (epsilonA[k] < 0 || epsilonB[k] < 0) throw OpenMM::OpenMMException("VroommNonbondedForce: hybrid soft-core epsilon must be >= 0");
    }
    for (int v : t) if (v < 0 || v >= nt) throw OpenMM::OpenMMException("VroommNonbondedForce: hybrid soft-core type out of range");
    checkSwitch(switchDistance, "hybrid soft-core");
    checkUnique(S, charges.size(), "the hybrid soft-core group");
    checkUnique(T, charges.size(), "the hybrid soft-core environment");
    vector<char> inS(charges.size(), 0);
    for (int i : S) { if (i < 0 || i >= (int) charges.size()) throw OpenMM::OpenMMException("VroommNonbondedForce: hybrid soft-core particle out of range"); inS[i] = 1; }
    for (int j : T) {
        if (j < 0 || j >= (int) charges.size() || inS[j]) throw OpenMM::OpenMMException("VroommNonbondedForce: hybrid soft-core groups must be disjoint");
        if (flags[t[j]] != 0) throw OpenMM::OpenMMException("VroommNonbondedForce: hybrid soft-core environment particles must have flags 0");
    }
    hybridForm = form; hybridLambda[0] = lambdaCore; hybridLambda[1] = lambdaInsert; hybridLambda[2] = lambdaDelete;
    hybridAlphaName = alphaParameter; hybridAlpha = alpha; groupS = S; groupT = T; hybridNumTypes = nt; hybridTypes = t;
    hybridSigmaA = sigmaA; hybridEpsA = epsilonA; hybridSigmaB = sigmaB; hybridEpsB = epsilonB; hybridFlags = flags; hybridSwitch = switchDistance;
}

int VroommNonbondedForce::addHybridExclusion(int particle1, int particle2) {
    hybridExclusions.emplace_back(particle1, particle2);
    return (int) hybridExclusions.size() - 1;
}

void VroommNonbondedForce::setPairListParameters(int mode, double skin, int rebuildEvery, double pruneBuffer, int pruneEvery) {
    if (mode < Automatic || mode > PerStep)
        throw OpenMM::OpenMMException("VroommNonbondedForce: pair-list mode must be Automatic, Guaranteed, FixedInterval or PerStep");
    if (!(skin > 0) || !(pruneBuffer > 0) || pruneBuffer > skin || rebuildEvery < 1 || pruneEvery < 1 || pruneEvery > rebuildEvery)
        throw OpenMM::OpenMMException("VroommNonbondedForce: pair lists need 0 < pruneBuffer <= skin and 1 <= pruneEvery <= rebuildEvery");
    listMode = mode; listSkin = skin; listRebuildEvery = rebuildEvery; listPruneBuffer = pruneBuffer; listPruneEvery = pruneEvery;
    listTemperature = listStepSize = 0;   // the new lists were chosen for unknown conditions
}

void VroommNonbondedForce::setPairListConditions(double temperature, double stepSize) {
    if (!(temperature >= 0) || !(stepSize >= 0) || !std::isfinite(temperature) || !std::isfinite(stepSize))
        throw OpenMM::OpenMMException("VroommNonbondedForce: the pair lists' temperature and step size must be finite and >= 0 (0 = unknown)");
    listTemperature = temperature; listStepSize = stepSize;
}
void VroommNonbondedForce::updateParametersInContext(OpenMM::Context& context) {
    dynamic_cast<VroommNonbondedForceImpl&>(getImplInContext(context)).updateParametersInContext(getContextImpl(context));
}

OpenMM::ForceImpl* VroommNonbondedForce::createImpl() const {
    return new VroommNonbondedForceImpl(*this);
}
