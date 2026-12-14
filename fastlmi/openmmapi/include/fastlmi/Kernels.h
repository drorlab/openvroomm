// The kernel interfaces and their documentation comments follow OpenMM
// olla/include/openmm/kernels.h:
// Copyright (c) 2008-2025 Stanford University and the Authors.
// Author: Peter Eastman.
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
// of the Software, and to permit persons to whom the Software is furnished to do
// so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS, CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
// OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
// FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
// IN THE SOFTWARE.
// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 AND MIT

#ifndef FASTLMI_KERNELS_H_
#define FASTLMI_KERNELS_H_

#include "fastlmi/LangevinMiddleIntegrator.h"
#include "openmm/Kernel.h"
#include "openmm/Platform.h"
#include "openmm/System.h"
#include "openmm/internal/ContextImpl.h"
#include <iosfwd>
#include <string>

namespace FastLMI {

// ---------------------------------------------------------------------------
// The `Nv` in the Name() strings below is LOAD-BEARING. Do not drop it to match
// the un-prefixed class names.
//
// The class names need no prefix because `FastLMI` disambiguates them from
// OpenMM's own CalcNonbondedForceKernel, ApplyMonteCarloBarostatKernel and
// IntegrateLangevinMiddleStepKernel at the language level. These strings get no
// such protection: they are keys in OpenMM's kernel-factory registry, which is a
// single flat map<string, KernelFactory*> shared with OpenMM and every other
// loaded plugin. A namespace cannot disambiguate a std::string.
//
// Registering under OpenMM's own names does not fail loudly -- our factory simply
// wins the key, and the next time OpenMM asks its registry for "CalcNonbondedForce"
// it gets ours and dynamic_casts it to its own kernel type. That surfaces as
// `std::bad_cast` out of Context construction, nowhere near the cause. (Observed:
// dropping the prefix here failed 126 of 141 plugin tests exactly this way.)
// ---------------------------------------------------------------------------

/**
 * This kernel is invoked by LangevinMiddleIntegrator to take one time step.
 */
class IntegrateLangevinMiddleStepKernel : public OpenMM::KernelImpl {
public:
    static std::string Name() {
        return "FastLMIIntegrateLangevinMiddleStep";
    }
    IntegrateLangevinMiddleStepKernel(std::string name, const OpenMM::Platform& platform)
        : OpenMM::KernelImpl(name, platform) {}

    /**
     * Initialize the kernel.
     *
     * @param system      the System this kernel will be applied to
     * @param integrator  the LangevinMiddleIntegrator this kernel is used for
     */
    virtual void initialize(const OpenMM::System& system, const LangevinMiddleIntegrator& integrator) = 0;

    /**
     * Execute the kernel to advance the simulation by one time step.
     *
     * @param context     the context in which to execute this kernel
     * @param integrator  the LangevinMiddleIntegrator this kernel is used for
     */
    virtual void execute(OpenMM::ContextImpl& context, const LangevinMiddleIntegrator& integrator) = 0;


    /**
     * Compute the kinetic energy.
     */
    virtual double computeKineticEnergy(OpenMM::ContextImpl& context, const LangevinMiddleIntegrator& integrator) = 0;
    /** Save/restore private integrator state not owned by OpenMM's platform. */
    virtual void createCheckpoint(std::ostream& stream) const = 0;
    /** The 64-bit noise step counter (blocking device read). */
    virtual unsigned long long getStepCounter() const = 0;
    virtual void loadCheckpoint(std::istream& stream) = 0;
};

} // namespace FastLMI

#endif // FASTLMI_KERNELS_H_
