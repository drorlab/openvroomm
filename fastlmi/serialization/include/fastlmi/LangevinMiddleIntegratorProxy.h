#ifndef FASTLMI_LANGEVIN_MIDDLE_INTEGRATOR_PROXY_H_
#define FASTLMI_LANGEVIN_MIDDLE_INTEGRATOR_PROXY_H_

#include "openmm/serialization/SerializationProxy.h"

namespace FastLMI {

/** XmlSerializer support for FastLMI::LangevinMiddleIntegrator (registered when libFastLMI is loaded). */
class LangevinMiddleIntegratorProxy : public OpenMM::SerializationProxy {
public:
    LangevinMiddleIntegratorProxy();
    void serialize(const void* object, OpenMM::SerializationNode& node) const override;
    void* deserialize(const OpenMM::SerializationNode& node) const override;
};

} // namespace FastLMI

#endif
