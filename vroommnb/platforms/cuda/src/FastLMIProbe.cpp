// Detects replaced positions through FastLMI's integrator (no OpenMM patch needed).
//
// OpenMM's ContextImpl::setPositions / loadCheckpoint (and so Context.setPositions, setState) call
// Integrator::stateChanged(State::Positions); FastLMI's LangevinMiddleIntegrator counts those calls.
// VroommNBCUDA links FastLMI's API library (libFastLMI.so, shipped with it), so the dynamic_cast below
// sees the one copy of the typeinfo, whichever plugin library OpenMM loaded first.
#include "FastLMIProbe.h"
#include "fastlmi/LangevinMiddleIntegrator.h"
#include "openmm/CompoundIntegrator.h"
#include "openmm/Integrator.h"

namespace VroommNBCuda {

bool fastlmiPositionsVersion(OpenMM::Integrator& integrator, unsigned long long& version) {
    if (auto* f = FastLMI::LangevinMiddleIntegrator::cast(integrator)) {
        version = f->getPositionsVersion();
        return true;
    }
    // A CompoundIntegrator forwards stateChanged to every member, so the members' counters all advance together:
    // their sum changes exactly when positions were replaced, whichever member is current. Every member must be
    // FastLMI's; otherwise a member that does not count could be the one that steps next.
    if (auto* c = dynamic_cast<OpenMM::CompoundIntegrator*>(&integrator)) {
        unsigned long long sum = 0;
        for (int i = 0; i < c->getNumIntegrators(); i++) {
            auto* f = FastLMI::LangevinMiddleIntegrator::cast(c->getIntegrator(i));
            if (f == nullptr) return false;
            sum += f->getPositionsVersion();
        }
        version = sum;
        return c->getNumIntegrators() > 0;
    }
    return false;
}

bool fastlmiConditions(OpenMM::Integrator& integrator, double& temperature, double& stepSize) {
    OpenMM::Integrator* cur = &integrator;
    if (auto* c = dynamic_cast<OpenMM::CompoundIntegrator*>(&integrator)) {
        if (c->getNumIntegrators() == 0) return false;
        cur = &c->getIntegrator(c->getCurrentIntegrator());
    }
    auto* f = FastLMI::LangevinMiddleIntegrator::cast(*cur);
    if (f == nullptr) return false;
    temperature = f->getTemperature();
    stepSize = f->getStepSize();
    return true;
}

}
