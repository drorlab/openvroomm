#include "CudaVroommNBKernel.hpp"
#include "CudaContext.h"
#include "CudaPlatform.h"
#include "openmm/KernelFactory.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/internal/windowsExport.h"

using namespace VroommNB;

namespace {
class CudaVroommNBKernelFactory : public OpenMM::KernelFactory {
public:
    OpenMM::KernelImpl* createKernelImpl(std::string name, const OpenMM::Platform& platform, OpenMM::ContextImpl& context) const override {
        OpenMM::CudaContext& cu = *static_cast<OpenMM::CudaPlatform::PlatformData*>(context.getPlatformData())->contexts[0];
        if (name == CalcVroommNonbondedForceKernel::Name())
            return new CudaCalcVroommNonbondedForceKernel(name, platform, cu);
        throw OpenMM::OpenMMException("VroommNB: unknown kernel " + name);
    }
};
}

extern "C" OPENMM_EXPORT void registerPlatforms() {}

extern "C" OPENMM_EXPORT void registerKernelFactories() {
    try {
        OpenMM::Platform& platform = OpenMM::Platform::getPlatformByName("CUDA");
        platform.registerKernelFactory(CalcVroommNonbondedForceKernel::Name(), new CudaVroommNBKernelFactory());
    }
    catch (std::exception&) {
        // CUDA platform not available
    }
}
