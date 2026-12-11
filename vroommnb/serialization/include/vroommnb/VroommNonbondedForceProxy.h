#ifndef VROOMMNB_FORCE_PROXY_H_
#define VROOMMNB_FORCE_PROXY_H_

#include "openmm/serialization/SerializationProxy.h"

namespace VroommNB {

/** XmlSerializer support for VroommNonbondedForce (registered when libVroommNB is loaded). */
class VroommNonbondedForceProxy : public OpenMM::SerializationProxy {
public:
    VroommNonbondedForceProxy();
    void serialize(const void* object, OpenMM::SerializationNode& node) const override;
    void* deserialize(const OpenMM::SerializationNode& node) const override;
};

} // namespace VroommNB

#endif
