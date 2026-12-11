#ifndef VROOMMNB_KERNELS_H_
#define VROOMMNB_KERNELS_H_

#include "vroommnb/VroommNonbondedForce.h"
#include "openmm/KernelImpl.h"
#include "openmm/Platform.h"
#include "openmm/System.h"
#include "openmm/internal/ContextImpl.h"
#include <string>

namespace VroommNB {

class CalcVroommNonbondedForceKernel : public OpenMM::KernelImpl {
public:
    static std::string Name() { return "VroommNBCalcForce"; }
    CalcVroommNonbondedForceKernel(std::string name, const OpenMM::Platform& platform) : OpenMM::KernelImpl(name, platform) {}
    virtual void initialize(const OpenMM::System& system, const VroommNonbondedForce& force) = 0;
    virtual double execute(OpenMM::ContextImpl& context, bool includeForces, bool includeEnergy) = 0;
    /** New charges (System particle order) and exception chargeProds (exception order). */
    virtual void setCharges(const std::vector<double>& charges, const std::vector<double>& chargeProds) = 0;
    /** Current soft-core lambda and alpha (VroommNonbondedForce::setSoftcore). */
    virtual void setSoftcoreValues(double lambda, double alpha) {}
    /**
     * Charge offsets applied on the device: take the base charges / chargeProds and the offsets of the particles and
     * exceptions that have offsets from the force; setChargeParameterValues then recomputes only those, asynchronously.
     * Returns false if unsupported (the caller recomputes all charges and calls setCharges). Called at initialization
     * and after updateParametersInContext.
     */
    virtual bool setChargeOffsetTables(const VroommNonbondedForce& force) { return false; }
    /** The force's global parameter values (its order): recompute the offset particles' charges and exceptions' chargeProds. */
    virtual void setChargeParameterValues(const std::vector<double>& values) {}
    /** Current hybrid soft-core lambdas (core, insert, delete) and alpha (VroommNonbondedForce::setHybridSoftcore). */
    virtual void setHybridValues(double lambdaCore, double lambdaInsert, double lambdaDelete, double alpha) {}
};

} // namespace VroommNB

#endif
