#include "vroommnb/VroommNonbondedForceProxy.h"
#include "vroommnb/VroommNonbondedForce.h"
#include "openmm/OpenMMException.h"
#include "openmm/serialization/SerializationNode.h"
#include <vector>

using namespace VroommNB;
using namespace OpenMM;
using namespace std;

// Every field goes through VroommNonbondedForce's public setters, so deserialize() runs the same validation as code that
// builds the force by hand. Version 3 (2 had no hybrid soft-core, 1 no pair-list settings; both still load).

namespace {

template<class T> void putList(SerializationNode& parent, const string& name, const vector<T>& v) {
    SerializationNode& list = parent.createChildNode(name);
    for (const T& x : v) {
        if constexpr (is_same<T, int>::value) list.createChildNode("v").setIntProperty("v", x);
        else list.createChildNode("v").setDoubleProperty("v", x);
    }
}

template<class T> vector<T> getList(const SerializationNode& parent, const string& name) {
    vector<T> v;
    for (const SerializationNode& c : parent.getChildNode(name).getChildren()) {
        if constexpr (is_same<T, int>::value) v.push_back(c.getIntProperty("v"));
        else v.push_back(c.getDoubleProperty("v"));
    }
    return v;
}

void putPairs(SerializationNode& parent, const string& name, const vector<pair<int, int>>& v) {
    SerializationNode& list = parent.createChildNode(name);
    for (auto& p : v) list.createChildNode("Pair").setIntProperty("p1", p.first).setIntProperty("p2", p.second);
}

vector<pair<int, int>> getPairs(const SerializationNode& parent, const string& name) {
    vector<pair<int, int>> v;
    for (const SerializationNode& c : parent.getChildNode(name).getChildren())
        v.emplace_back(c.getIntProperty("p1"), c.getIntProperty("p2"));
    return v;
}

} // namespace

VroommNonbondedForceProxy::VroommNonbondedForceProxy() : SerializationProxy("VroommNonbondedForce") {}

void VroommNonbondedForceProxy::serialize(const void* object, SerializationNode& node) const {
    node.setIntProperty("version", 3);
    const VroommNonbondedForce& f = *reinterpret_cast<const VroommNonbondedForce*>(object);
    node.setIntProperty("forceGroup", f.getForceGroup());
    node.setStringProperty("name", f.getName());
    node.setDoubleProperty("cutoff", f.getCutoffDistance());
    node.setDoubleProperty("switchingDistance", f.getSwitchingDistance());
    node.setDoubleProperty("ewaldAlpha", f.getEwaldAlpha());
    node.setIntProperty("switchMode", f.getSwitchMode());
    node.setDoubleProperty("columnWidth", f.getColumnWidth());
    node.setDoubleProperty("ljFloor", f.getLJFloor());
    node.setDoubleProperty("dispersionCoefficient", f.getDispersionCoefficient());
    node.setIntProperty("numTypes", f.getNumTypes());
    putList(node, "TableA", f.getTableA());
    putList(node, "TableB", f.getTableB());
    node.createChildNode("PairList").setIntProperty("mode", f.getPairListMode()).setDoubleProperty("skin", f.getPairListSkin())
        .setIntProperty("rebuildEvery", f.getPairListRebuildEvery()).setDoubleProperty("pruneBuffer", f.getPairListPruneBuffer())
        .setIntProperty("pruneEvery", f.getPairListPruneEvery())
        .setDoubleProperty("temperature", f.getPairListTemperature()).setDoubleProperty("stepSize", f.getPairListStepSize());
    SerializationNode& particles = node.createChildNode("Particles");
    for (int i = 0; i < f.getNumParticles(); i++) {
        double q; int t;
        f.getParticleParameters(i, q, t);
        particles.createChildNode("Particle").setDoubleProperty("q", q).setIntProperty("type", t);
    }
    SerializationNode& exceptions = node.createChildNode("Exceptions");
    for (int k = 0; k < f.getNumExclusions(); k++) {
        int p1, p2; double A, B;
        f.getExclusionParticles(k, p1, p2);
        f.getExceptionLJ(k, A, B);
        exceptions.createChildNode("Exception").setIntProperty("p1", p1).setIntProperty("p2", p2)
            .setDoubleProperty("chargeProd", f.getExceptionChargeProd(k)).setDoubleProperty("A", A).setDoubleProperty("B", B);
    }
    SerializationNode& globals = node.createChildNode("GlobalParameters");
    for (int p = 0; p < f.getNumGlobalParameters(); p++)
        globals.createChildNode("Parameter").setStringProperty("name", f.getGlobalParameterName(p))
            .setDoubleProperty("default", f.getGlobalParameterDefaultValue(p));
    SerializationNode& offsets = node.createChildNode("ParticleOffsets");
    for (int k = 0; k < f.getNumParticleParameterOffsets(); k++) {
        int p, i; double s;
        f.getParticleParameterOffset(k, p, i, s);
        offsets.createChildNode("Offset").setStringProperty("parameter", f.getGlobalParameterName(p))
            .setIntProperty("particle", i).setDoubleProperty("chargeScale", s);
    }
    SerializationNode& exOffsets = node.createChildNode("ExceptionOffsets");
    for (int k = 0; k < f.getNumExceptionParameterOffsets(); k++) {
        int p, e; double s;
        f.getExceptionParameterOffset(k, p, e, s);
        exOffsets.createChildNode("Offset").setStringProperty("parameter", f.getGlobalParameterName(p))
            .setIntProperty("exception", e).setDoubleProperty("chargeProdScale", s);
    }
    SerializationNode& lr = node.createChildNode("LongRangeKernel");
    lr.setIntProperty("used", f.usesLongRangeKernel() ? 1 : 0);
    if (f.usesLongRangeKernel()) {
        lr.setDoubleProperty("u0", f.getU0()).setDoubleProperty("m2", f.getM2());
        putList(lr, "EnergyPoly", f.getEnergyPoly());
        putList(lr, "ForcePoly", f.getForcePoly());
    }
    SerializationNode& recip = node.createChildNode("ReciprocalSpace");
    recip.setIntProperty("influence", f.getReciprocalInfluence());
    int nx, ny, nz, order;
    f.getReciprocalGrid(nx, ny, nz, order);
    recip.setIntProperty("order", order);
    if (f.usesReciprocalSpace()) {
        recip.setIntProperty("nx", nx).setIntProperty("ny", ny).setIntProperty("nz", nz).setDoubleProperty("dk", f.getReciprocalDk());
        putList(recip, "H", f.getReciprocalH());
    }
    SerializationNode& soft = node.createChildNode("Softcore");
    soft.setIntProperty("used", f.usesSoftcore() ? 1 : 0);
    if (f.usesSoftcore()) {
        soft.setStringProperty("lambda", f.getSoftcoreLambdaParameter()).setStringProperty("alphaParameter", f.getSoftcoreAlphaParameter())
            .setDoubleProperty("alpha", f.getSoftcoreAlpha()).setDoubleProperty("switchingDistance", f.getSoftcoreSwitchingDistance())
            .setIntProperty("numTypes", f.getSoftcoreNumTypes());
        putList(soft, "GroupS", f.getAlchemicalGroup());
        putList(soft, "GroupT", f.getSoftcoreEnvironment());
        putList(soft, "Types", f.getSoftcoreTypes());
        putList(soft, "Sigma6", f.getSoftcoreSigma6());
        putList(soft, "Epsilon", f.getSoftcoreEpsilon());
        putPairs(soft, "Exclusions", f.getSoftcoreExclusions());
    }
    SerializationNode& intra = node.createChildNode("IntraLJ");
    intra.setIntProperty("used", f.usesIntraLJ() ? 1 : 0);
    if (f.usesIntraLJ()) {
        intra.setIntProperty("numTypes", f.getIntraNumTypes()).setDoubleProperty("switchingDistance", f.getIntraSwitchingDistance());
        putList(intra, "GroupS", f.getAlchemicalGroup());
        putList(intra, "Types", f.getIntraTypes());
        putList(intra, "A", f.getIntraA());
        putList(intra, "B", f.getIntraB());
        putPairs(intra, "Exclusions", f.getIntraExclusions());
    }
    SerializationNode& hyb = node.createChildNode("HybridSoftcore");
    hyb.setIntProperty("used", f.usesHybridSoftcore() ? 1 : 0);
    if (f.usesHybridSoftcore()) {
        hyb.setIntProperty("form", f.getHybridForm()).setStringProperty("lambdaCore", f.getHybridLambdaParameter(0))
            .setStringProperty("lambdaInsert", f.getHybridLambdaParameter(1)).setStringProperty("lambdaDelete", f.getHybridLambdaParameter(2))
            .setStringProperty("alphaParameter", f.getHybridAlphaParameter()).setDoubleProperty("alpha", f.getHybridAlpha())
            .setDoubleProperty("switchingDistance", f.getHybridSwitchingDistance()).setIntProperty("numTypes", f.getHybridNumTypes());
        putList(hyb, "GroupS", f.getAlchemicalGroup());
        putList(hyb, "GroupT", f.getSoftcoreEnvironment());
        putList(hyb, "Types", f.getHybridTypes());
        putList(hyb, "SigmaA", f.getHybridSigmaA());
        putList(hyb, "EpsilonA", f.getHybridEpsilonA());
        putList(hyb, "SigmaB", f.getHybridSigmaB());
        putList(hyb, "EpsilonB", f.getHybridEpsilonB());
        putList(hyb, "Flags", f.getHybridFlags());
        putPairs(hyb, "Exclusions", f.getHybridExclusions());
    }
}

void* VroommNonbondedForceProxy::deserialize(const SerializationNode& node) const {
    const int version = node.getIntProperty("version");
    if (version < 1 || version > 3)
        throw OpenMMException("Unsupported version number for VroommNonbondedForce");
    VroommNonbondedForce* f = new VroommNonbondedForce(node.getDoubleProperty("cutoff"), node.getDoubleProperty("switchingDistance"),
                                         node.getDoubleProperty("ewaldAlpha"));
    try {
        f->setForceGroup(node.getIntProperty("forceGroup", 0));
        f->setName(node.getStringProperty("name", f->getName()));
        f->setColumnWidth(node.getDoubleProperty("columnWidth"));
        f->setLJFloor(node.getDoubleProperty("ljFloor"));
        f->setSwitchMode(node.getIntProperty("switchMode", 0));
        f->setDispersionCoefficient(node.getDoubleProperty("dispersionCoefficient"));
        if (version >= 2) {
            const SerializationNode& pl = node.getChildNode("PairList");
            f->setPairListParameters(pl.getIntProperty("mode"), pl.getDoubleProperty("skin"), pl.getIntProperty("rebuildEvery"),
                                     pl.getDoubleProperty("pruneBuffer"), pl.getIntProperty("pruneEvery"));
            f->setPairListConditions(pl.getDoubleProperty("temperature", 0.0), pl.getDoubleProperty("stepSize", 0.0));   // absent in older files: unknown
        }
        const int numTypes = node.getIntProperty("numTypes");
        if (numTypes > 0)
            f->setTypeTable(numTypes, getList<double>(node, "TableA"), getList<double>(node, "TableB"));
        for (const SerializationNode& p : node.getChildNode("Particles").getChildren())
            f->addParticle(p.getDoubleProperty("q"), p.getIntProperty("type"));
        for (const SerializationNode& e : node.getChildNode("Exceptions").getChildren()) {
            const int k = f->addException(e.getIntProperty("p1"), e.getIntProperty("p2"), e.getDoubleProperty("chargeProd"));
            f->addExceptionLJ(k, e.getDoubleProperty("A"), e.getDoubleProperty("B"));   // starts from A = B = 0
        }
        for (const SerializationNode& g : node.getChildNode("GlobalParameters").getChildren())
            f->addGlobalParameter(g.getStringProperty("name"), g.getDoubleProperty("default"));
        for (const SerializationNode& o : node.getChildNode("ParticleOffsets").getChildren())
            f->addParticleParameterOffset(o.getStringProperty("parameter"), o.getIntProperty("particle"), o.getDoubleProperty("chargeScale"));
        for (const SerializationNode& o : node.getChildNode("ExceptionOffsets").getChildren())
            f->addExceptionParameterOffset(o.getStringProperty("parameter"), o.getIntProperty("exception"), o.getDoubleProperty("chargeProdScale"));
        const SerializationNode& lr = node.getChildNode("LongRangeKernel");
        if (lr.getIntProperty("used"))
            f->setLongRangeKernel(getList<double>(lr, "EnergyPoly"), getList<double>(lr, "ForcePoly"), lr.getDoubleProperty("u0"), lr.getDoubleProperty("m2"));
        const SerializationNode& recip = node.getChildNode("ReciprocalSpace");
        f->setReciprocalInfluence(recip.getIntProperty("influence"));
        if (recip.getIntProperty("order") > 0)
            f->setReciprocalSpace(recip.getIntProperty("nx"), recip.getIntProperty("ny"), recip.getIntProperty("nz"),
                                  recip.getIntProperty("order"), recip.getDoubleProperty("dk"), getList<double>(recip, "H"));
        const SerializationNode& soft = node.getChildNode("Softcore");
        if (soft.getIntProperty("used")) {
            f->setSoftcore(soft.getStringProperty("lambda"), soft.getStringProperty("alphaParameter"), soft.getDoubleProperty("alpha"),
                           getList<int>(soft, "GroupS"), getList<int>(soft, "GroupT"), soft.getIntProperty("numTypes"),
                           getList<int>(soft, "Types"), getList<double>(soft, "Sigma6"), getList<double>(soft, "Epsilon"),
                           soft.getDoubleProperty("switchingDistance"));
            for (auto& p : getPairs(soft, "Exclusions")) f->addSoftcoreExclusion(p.first, p.second);
        }
        const SerializationNode& intra = node.getChildNode("IntraLJ");
        if (intra.getIntProperty("used")) {
            f->setIntraLJ(getList<int>(intra, "GroupS"), intra.getIntProperty("numTypes"), getList<int>(intra, "Types"),
                          getList<double>(intra, "A"), getList<double>(intra, "B"), intra.getDoubleProperty("switchingDistance"));
            for (auto& p : getPairs(intra, "Exclusions")) f->addIntraExclusion(p.first, p.second);
        }
        if (version >= 3) {
            const SerializationNode& hyb = node.getChildNode("HybridSoftcore");
            if (hyb.getIntProperty("used")) {
                f->setHybridSoftcore(hyb.getIntProperty("form"), hyb.getStringProperty("lambdaCore"), hyb.getStringProperty("lambdaInsert"),
                                     hyb.getStringProperty("lambdaDelete"), hyb.getStringProperty("alphaParameter"), hyb.getDoubleProperty("alpha"),
                                     getList<int>(hyb, "GroupS"), getList<int>(hyb, "GroupT"), hyb.getIntProperty("numTypes"),
                                     getList<int>(hyb, "Types"), getList<double>(hyb, "SigmaA"), getList<double>(hyb, "EpsilonA"),
                                     getList<double>(hyb, "SigmaB"), getList<double>(hyb, "EpsilonB"), getList<int>(hyb, "Flags"),
                                     hyb.getDoubleProperty("switchingDistance"));
                for (auto& p : getPairs(hyb, "Exclusions")) f->addHybridExclusion(p.first, p.second);
            }
        }
    }
    catch (...) {
        delete f;
        throw;
    }
    return f;
}
