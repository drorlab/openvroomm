%module(package="vroommnb") vroommnb_swig

%include "std_string.i"
%include "std_vector.i"
%include "swig/typemaps.i"
%include "typemaps.i"
namespace std { %template(vectord) vector<double>; %template(vectori) vector<int>; }

%{
#include "OpenMM.h"
#include "OpenMMAmoeba.h"
#include "OpenMMDrude.h"
#include "openmm/RPMDIntegrator.h"
#include "openmm/RPMDMonteCarloBarostat.h"
#include "openmm/DPDIntegrator.h"
#include "openmm/serialization/SerializationNode.h"
#include "openmm/serialization/SerializationProxy.h"
#include "openmm/serialization/XmlSerializer.h"
#include "vroommnb/VroommNonbondedForce.h"
using namespace OpenMM;
%}

%exception {
    try {
        $action
    }
    catch (std::exception& e) {
        PyErr_SetString(PyExc_Exception, e.what());
        SWIG_fail;
    }
}

%import(module="openmm") "swig/OpenMMSwigHeaders.i"

%feature("docstring") VroommNB::VroommNonbondedForce::cast "The VroommNonbondedForce behind a Force reference (e.g. from System.getForce), or None.
The result is a borrowed reference: it does not own the force, so the owner (the System or Force passed in) must outlive it. Using it after the owner is gone is undefined."

namespace VroommNB {
class VroommNonbondedForce : public OpenMM::Force {
public:
    VroommNonbondedForce(double cutoff, double switchDistance, double ewaldAlpha);
    static VroommNonbondedForce* cast(OpenMM::Force& force);
    int getNumParticles() const;
    int addParticle(double charge, int type);
    %apply double& OUTPUT { double& charge };
    %apply int& OUTPUT { int& type };
    void getParticleParameters(int index, double& charge, int& type) const;
    %clear double& charge;
    %clear int& type;
    %apply int& OUTPUT { int& particle1, int& particle2 };
    void getExclusionParticles(int index, int& particle1, int& particle2) const;
    %clear int& particle1, int& particle2;
    double getExceptionChargeProd(int index) const;
    void setTypeTable(int numTypes, const std::vector<double>& a, const std::vector<double>& b);
    int getNumTypes() const;
    int addExclusion(int particle1, int particle2);
    int addException(int particle1, int particle2, double chargeProd, double sigma = 0, double epsilon = 0);
    void setDispersionCoefficient(double c);
    void addExceptionLJ(int index, double A, double B);
    double getDispersionCoefficient() const;
    int addExceptionParameterOffset(const std::string& parameter, int exceptionIndex, double chargeProdScale);
    void setExceptionChargeProd(int index, double chargeProd);
    void setLJFloor(double r);
    void setSwitchMode(int mode);
    int getSwitchMode() const;
    double getLJFloor() const;
    int getNumExclusions() const;
    double getCutoffDistance() const;
    double getSwitchingDistance() const;
    double getEwaldAlpha() const;
    void setColumnWidth(double width);
    double getColumnWidth() const;
    void setLongRangeKernel(const std::vector<double>& energyPoly, const std::vector<double>& forcePoly, double u0, double m2);
    bool usesLongRangeKernel() const;
    void setReciprocalSpace(int nx, int ny, int nz, int order, double dk, const std::vector<double>& H);
    bool usesReciprocalSpace() const;
    void setReciprocalInfluence(int kind);
    int getReciprocalInfluence() const;
    int addGlobalParameter(const std::string& name, double defaultValue);
    int getNumGlobalParameters() const;
    const std::string& getGlobalParameterName(int index) const;
    double getGlobalParameterDefaultValue(int index) const;
    void setGlobalParameterDefaultValue(int index, double defaultValue);
    int addParticleParameterOffset(const std::string& parameter, int particleIndex, double chargeScale);
    int getNumParticleParameterOffsets() const;
    void setParticleParameters(int index, double charge, int type);
    void setSoftcore(const std::string& lambdaParameter, const std::string& alphaParameter, double alpha,
                     const std::vector<int>& groupS, const std::vector<int>& groupT, int numTypes, const std::vector<int>& types,
                     const std::vector<double>& sigma6, const std::vector<double>& epsilon, double switchDistance);
    int addSoftcoreExclusion(int particle1, int particle2);
    void setIntraLJ(const std::vector<int>& groupS, int numTypes, const std::vector<int>& types, const std::vector<double>& A,
                    const std::vector<double>& B, double switchDistance);
    int addIntraExclusion(int particle1, int particle2);
    bool usesSoftcore() const;
    bool usesIntraLJ() const;
    enum HybridForm { HybridGapsys = 0, HybridBeutler = 1 };
    void setHybridSoftcore(int form, const std::string& lambdaCore, const std::string& lambdaInsert, const std::string& lambdaDelete,
                           const std::string& alphaParameter, double alpha, const std::vector<int>& groupS, const std::vector<int>& groupT,
                           int numTypes, const std::vector<int>& types, const std::vector<double>& sigmaA, const std::vector<double>& epsilonA,
                           const std::vector<double>& sigmaB, const std::vector<double>& epsilonB, const std::vector<int>& flags,
                           double switchDistance);
    int addHybridExclusion(int particle1, int particle2);
    bool usesHybridSoftcore() const;
    int getHybridForm() const;
    const std::string& getHybridLambdaParameter(int k) const;
    const std::string& getHybridAlphaParameter() const;
    double getHybridAlpha() const;
    double getHybridSwitchingDistance() const;
    int getHybridNumTypes() const;
    const std::vector<int>& getAlchemicalGroup() const;
    const std::vector<int>& getSoftcoreEnvironment() const;
    const std::vector<int>& getHybridTypes() const;
    void updateParametersInContext(OpenMM::Context& context);
    enum PairListMode { Automatic = 0, Guaranteed = 1, FixedInterval = 2, PerStep = 3 };
    void setPairListParameters(int mode, double skin = 0.3, int rebuildEvery = 20, double pruneBuffer = 0.1, int pruneEvery = 5);
    int getPairListMode() const;
    double getPairListSkin() const;
    int getPairListRebuildEvery() const;
    double getPairListPruneBuffer() const;
    int getPairListPruneEvery() const;
    void setPairListConditions(double temperature, double stepSize);
    double getPairListTemperature() const;
    double getPairListStepSize() const;
};
}
