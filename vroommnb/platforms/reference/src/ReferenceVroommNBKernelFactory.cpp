// Registers the Reference/CPU VroommNonbondedForce kernel with every loaded platform that is a ReferencePlatform: the
// Reference platform itself and the CPU platform, which derives from it and shares its PlatformData layout (so
// one kernel serves both; OpenMM's minimizer asks for "CPU" first when it falls back to a CPU Context).
#include "ReferenceVroommNBKernel.h"
#include "ReferencePlatform.h"
#include "openmm/KernelFactory.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/internal/windowsExport.h"

using namespace VroommNB;

namespace {
class ReferenceVroommNBKernelFactory : public OpenMM::KernelFactory {
public:
    OpenMM::KernelImpl* createKernelImpl(std::string name, const OpenMM::Platform& platform, OpenMM::ContextImpl& context) const override {
        if (name == CalcVroommNonbondedForceKernel::Name())
            return new ReferenceCalcVroommNonbondedForceKernel(name, platform);
        throw OpenMM::OpenMMException("VroommNB: unknown kernel " + name);
    }
};
}

extern "C" OPENMM_EXPORT void registerPlatforms() {}

extern "C" OPENMM_EXPORT void registerKernelFactories() {
    for (int i = 0; i < OpenMM::Platform::getNumPlatforms(); i++) {
        OpenMM::Platform& platform = OpenMM::Platform::getPlatform(i);
        if (dynamic_cast<OpenMM::ReferencePlatform*>(&platform) != nullptr)
            platform.registerKernelFactory(CalcVroommNonbondedForceKernel::Name(), new ReferenceVroommNBKernelFactory());
    }
}
