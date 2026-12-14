// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef FASTLMI_LANGEVIN_MIDDLE_INTEGRATOR_H_
#define FASTLMI_LANGEVIN_MIDDLE_INTEGRATOR_H_

#include "openmm/Integrator.h"
#include "openmm/Kernel.h"
#include "openmm/State.h"
#include <iosfwd>
#include <string>
#include <vector>

namespace FastLMI {




/**
 * A LangevinMiddle (BAOAB) integrator with a fused CUDA step kernel (FastLMI, extracted
 * from the NVIDIA cuPotential OpenMM plugin v0.3.5 integrator).
 *
 * It reproduces OpenMM's stock LangevinMiddleIntegrator math and precision
 * (single or mixed; double is not supported), with its own SETTLE/SHAKE
 * constraint kernels and counter-based Philox noise. Checkpoints preserve the
 * resolved noise seed and private step counter. Another intentional difference is
 * center-of-mass motion removal: instead of a separate CMMotionRemover force
 * running a two-pass reduction every step, this integrator removes the COM
 * velocity itself with a single-pass reduction, every comFrequency steps.  When
 * you use this integrator, remove any CMMotionRemover from the System before
 * creating a Context, or both will run.
 */
class LangevinMiddleIntegrator : public OpenMM::Integrator {
public:
    /**
     * @param temperature    heat-bath temperature (Kelvin)
     * @param frictionCoeff  friction coefficient coupling the system to the bath (1/ps)
     * @param stepSize       integration step size (ps)
     * @param comFrequency   remove center-of-mass motion every this many steps
     *                       (<=0 disables COM removal). Default 100.
     */
    LangevinMiddleIntegrator(double temperature, double frictionCoeff, double stepSize, int comFrequency = 100);

    /** Borrow the plugin type from an OpenMM Integrator; nullptr for other types. */
    static LangevinMiddleIntegrator* cast(OpenMM::Integrator& integrator);

    double getTemperature() const {
        return temperature;
    }
    void setTemperature(double temp);
    double getFriction() const {
        return friction;
    }
    void setFriction(double coeff);
    int getRandomNumberSeed() const {
        return randomNumberSeed;
    }
    void setRandomNumberSeed(int seed) {
        randomNumberSeed = seed;
    }
    /**
     * The position of the noise stream: how many steps' worth of Philox noise
     * (keyed on seed and this 64-bit counter) have been consumed. Once the
     * integrator is bound to a Context this reads the live device counter
     * (synchronizing); before that it returns the value a new Context will start
     * from. With an explicit random seed, copying it to a new integrator through
     * setNoiseCounter() (the XML serialization does so) continues the noise
     * stream instead of restarting it. With seed 0 each Context draws a fresh
     * seed, so the counter is carried but the stream differs anyway. Setting it
     * on an integrator already bound to a Context has no effect on that Context;
     * use checkpoints to rewind one.
     */
    unsigned long long getNoiseCounter() const;
    void setNoiseCounter(unsigned long long counter) {
        noiseCounter = counter;
    }
    /** Number of steps between center-of-mass motion removals (<=0 disables). */
    int getComFrequency() const {
        return comFrequency;
    }
    void setComFrequency(int frequency) {
        comFrequency = frequency;
    }
    /**
     * How many times the Context's positions were replaced from outside this integrator
     * (Context.setPositions, setState, loadCheckpoint; OpenMM reports each through stateChanged()).
     * VroommNonbondedForce's fixed-interval pair lists compare it between evaluations to notice that
     * positions were replaced, so no patched OpenMM is needed. Counts only; not saved in checkpoints.
     */
    unsigned long long getPositionsVersion() const {
        return positionsVersion;
    }
    /** Advance the simulation by taking a series of time steps. */
    void step(int steps);
protected:
    void initialize(OpenMM::ContextImpl& context);
    void cleanup();
    std::vector<std::string> getKernelNames();
    double computeKineticEnergy();
    bool kineticEnergyRequiresForce() const;
    void createCheckpoint(std::ostream& stream) const override;
    void loadCheckpoint(std::istream& stream) override;
    void stateChanged(OpenMM::State::DataType changed) override;
    double getVelocityTimeOffset() const {
        return 0.0;
    }
private:
    double temperature, friction;
    int randomNumberSeed;
    int comFrequency;
    unsigned long long noiseCounter = 0;
    unsigned long long positionsVersion = 0;
    bool kernelReady = false;
    OpenMM::Kernel kernel;
};

} // namespace FastLMI

#endif // FASTLMI_LANGEVIN_MIDDLE_INTEGRATOR_H_
