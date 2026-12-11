#ifndef VROOMMNB_CUDA_KERNEL_H_
#define VROOMMNB_CUDA_KERNEL_H_

#include "vroommnb/Kernels.h"
#include "CudaContext.h"
#include <cuda_runtime.h>
#include <cufft.h>
#include <vector>

namespace VroommNB {

// Shared memory a kernel may use per block without opt-in (cudaFuncAttributeMaxDynamicSharedMemorySize): 48 KB on
// every CUDA GPU; the mesh kernels opt in to the device's larger limit.
constexpr int SHARED_MEM_LIMIT = 48 * 1024;

class CudaCalcVroommNonbondedForceKernel : public CalcVroommNonbondedForceKernel {
public:
    CudaCalcVroommNonbondedForceKernel(std::string name, const OpenMM::Platform& platform, OpenMM::CudaContext& cu)
        : CalcVroommNonbondedForceKernel(name, platform), cu(cu) {}
    ~CudaCalcVroommNonbondedForceKernel();
    void initialize(const OpenMM::System& system, const VroommNonbondedForce& force) override;
    double execute(OpenMM::ContextImpl& context, bool includeForces, bool includeEnergy) override;
    void setCharges(const std::vector<double>& charges, const std::vector<double>& chargeProds) override;
    void setSoftcoreValues(double lambda, double alpha) override;
    void setHybridValues(double lambdaCore, double lambdaInsert, double lambdaDelete, double alpha) override;
    bool setChargeOffsetTables(const VroommNonbondedForce& force) override;
    void setChargeParameterValues(const std::vector<double>& values) override;
private:
    // Alchemical group (VroommNonbondedForce::setSoftcore / setIntraLJ): its atoms' positions are gathered each step, then one
    // kernel loops every environment atom near the group (bounding-sphere cull) over the group's atoms (soft-core LJ),
    // and one evaluates the group's own pairs (intramolecular LJ). The main pair kernel is unchanged.
    void initAlchemical(const VroommNonbondedForce& force);
    void enqueueAlchemical(const void* params, cudaStream_t stream, const float4* posq, const int* atomIndex,
                           unsigned long long* forceBuf, bool includeEnergy);
    bool alchSoft = false, alchIntra = false, alchHyb = false, hybGapsys = true;
    // charge offsets on the device: entries (offset particles, then offset exceptions) in CSR form
    int nOffA = 0, nOffE = 0, *dOffIndex = nullptr, *dOffStart = nullptr, *dOffParam = nullptr;
    double *dOffScale = nullptr, *dOffBase = nullptr;
    std::vector<int> offStart, offParam;
    std::vector<double> offScale, offBase;
    double restSumQ = 0, restSumQ2 = 0;   // charges of the particles without offsets
    float4* dHybTab = nullptr;   // hybrid soft-core: per type (sigmaA, sqrt epsA, sigmaB, sqrt epsB), and flags
    int* dHybFlags = nullptr;
    int nS = 0, ntS = 0, ntI = 0, nSoftEx = 0;
    float softRs = 0, softInvSwW = 0, intraRs = 0, intraInvSwW = 0;
    int *dSlotOf = nullptr, *dSoftType = nullptr, *dAInt = nullptr, *dAType = nullptr, *dIntraType = nullptr;
    unsigned char *dInT = nullptr, *dExFlag = nullptr, *dIntraExcl = nullptr;
    int2* dSoftEx = nullptr;
    float2 *dSoftTab = nullptr, *dIntraAB = nullptr;
    float4* dAPos = nullptr;
    float* dSoftLam = nullptr;   // current lambda, alpha; hybrid: lambda core, insert, delete, alpha (device: read by the captured graphs)
    float4 *dAU = nullptr, *dCentre = nullptr, *dLPos = nullptr;   // unwrapped group, its sphere, the compacted environment
    int4* dLInfo = nullptr;
    int* dAlchCtl = nullptr;
    void setupGrid(const double box[9]);
    void freeGrid();
    void initReciprocal(const VroommNonbondedForce& force);
    void setupReciprocal(const double box[9]);
    double executeReciprocal(bool includeEnergy, cudaStream_t stream);
    static constexpr int TL2_REBUILD = 1, TL2_STEP = 2, TL2_PRUNE = 4;   // enqueueTl2's phases
    double enqueueTl2(const void* params, cudaStream_t stream, const float4* posq, const int* atomIndex,
                      unsigned long long* forceBuf, bool includeEnergy, int phases);
    double enqueue(const void* params, cudaStream_t stream, const float4* posq, const int* atomIndex,
                   unsigned long long* forceBuf, bool includeEnergy);
    void createCaptureStream();
    void instantiate(cudaGraphExec_t* exec, cudaGraph_t graph);
    OpenMM::CudaContext& cu;
    int split = 1;   // warps per i chunk (VROOMMNB_SPLIT)
    // Pair kernel. Default below 1.1 nm cutoffs: two-level tile lists (tl2Algo): outer lists at cutoff + listSkin, rebuilt with a frozen sort
    // order; inner lists at cutoff + pruneSkin, pruned from them; pairKernel2<..., LIST = true> streams the inner lists. The guaranteed
    // mode (tl2Safe) refreshes each list on the device when the two largest displacements could have closed its skin;
    // VROOMMNB_TL2_SAFE=0 uses fixed intervals (listEvery, pruneEvery steps). VROOMMNB_ALGO=fused: the per-step search
    // (pairKernel2), or pairKernelSub for more than 64 LJ types (VROOMMNB_SUBCHUNK=0/1 forces it). Triclinic boxes take
    // the same paths, with triRanges' image search in place of the rectangular stencil.
    int subChunkMode = -1;
    bool subChunks = false;
    bool tl2Algo = false, tl2Safe = true, listForceRebuild = true;
    int listEvery = 20, pruneEvery = 5;
    double listSkin = 0.3, pruneSkin = 0.1, tileCapScale = 2.0;   // best guaranteed-mode skins measured (MD, L4)
    long long listBuiltStep = -1, prunedStep = -1, tl2CheckedStep = -1, lastEvalStep = -1;
    int tileCap = 0, *dOuterList = nullptr, *dOuterCnt = nullptr, *dInnerList = nullptr, *dInnerCnt = nullptr, *dListOverflow = nullptr;
    float4 *dOff = nullptr, *dCPos = nullptr;            // per-atom image offsets of the frozen order; current positions in it
    float4 *dRefP = nullptr, *dRefB = nullptr, *dPart = nullptr;   // positions at the last prune / rebuild; trigger partials
    int* dCtl = nullptr;                                 // trigger flags and counts (see tl2Gather)
    const void* graphKeyTl2[4][5] = {{nullptr}};   // [energy + 2 * trigger graph of a fixed-interval force]
    const float4* pmePos = nullptr;   // positions the PME tiles read (sorted; tl2: the current ones in the frozen order)
    struct ReorderFlag : public OpenMM::ComputeContext::ReorderListener {
        bool* flag;
        explicit ReorderFlag(bool* f) : flag(f) {}
        void execute() override { *flag = true; }
    };
    // Interaction-group CustomNonbondedForces left in OpenMM (alchemical soft-core, intramolecular LJ) get a neighbour
    // list only when the context's NonbondedUtilities uses a cutoff (see setupGroupLists): then this kernel registers
    // an empty cutoff interaction and, before every evaluation, sets the lists' rebuild flag from a displacement check.
    void setupGroupLists(const OpenMM::System& system, const VroommNonbondedForce& force);
    void updateGroupListFlag();
    struct GroupListFlag : public OpenMM::ComputeContext::ForcePreComputation {
        CudaCalcVroommNonbondedForceKernel& k;
        explicit GroupListFlag(CudaCalcVroommNonbondedForceKernel& k) : k(k) {}
        void computeForceAndEnergy(bool, bool, int) override { k.updateGroupListFlag(); }
    };
    bool groupLists = false, groupForceRebuild = true;
    float groupHalfPad2 = 0.f;            // (half the group lists' padding)^2: rebuild when an atom moved farther
    float4* dGroupRef = nullptr;          // positions (per atom slot) at the last group-list rebuild
    double groupBox[9] = {};
    float* dSF = nullptr;                // pair forces, 3 x padded floats in sorted atom order (SoA), flushed once
    int nEx = 0;
    int2* dExPairs = nullptr;
    float* dExCP = nullptr;
    float2* dExLJ = nullptr;
    double dispersionCoefficient = 0;
    int* dInvSorted = nullptr;
    int n = 0, nt = 0, ncx = 0, ncy = 0, nzb = 0, ncol = 0, maxChunks = 0;
    double cutoff = 0, switchDistance = 0, alpha = 0, columnWidth = 0, gridBox[9] = {};
    bool triclinic = false;
    std::vector<int> stencil;
    size_t scanBytes = 0;
    void* dScan = nullptr;
    float* dCharge = nullptr;
    int *dTileBox = nullptr, *dType = nullptr, *dKey = nullptr, *dSType = nullptr, *dSInt = nullptr, *dCount = nullptr, *dKeyStart = nullptr,
        *dRank = nullptr /* each atom's slot within its sort bin (binAtoms -> scatterAtoms) */, *dColChunks = nullptr, *dColChunkStart = nullptr, *dChunkCol = nullptr;
    float2* dAB = nullptr;
    float2* dAB12 = nullptr;   // (12 C12, 6 C6) for pairKernel2
    float4 *dWrapped = nullptr, *dSPos = nullptr;
    int2* dChunk = nullptr;
    double* dEnergy = nullptr;
    // general long-range kernel (setLongRangeKernel) and its smooth-PME reciprocal space
    bool longRange = false, recip = false;
    std::vector<float> energyPoly, forcePoly;
    int gx = 0, gy = 0, gz = 0, order = 0, influence = 0, maxTileBytes = SHARED_MEM_LIMIT;
    int meshVariant = 7;      // mesh tile indexing (VROOMMNB_MESH_V bits, see PmeTile; 0 = the pre-2026-12 kernels)
    bool meshAutoSlab = true;   // triclinic boxes: slab height from the sheared footprint (VROOMMNB_MESH_AUTOSLAB)
    int meshCG = 2;           // mesh tile = meshCG x meshCG columns (VROOMMNB_MESH_CG, 1 or 2)
    int meshTBS = 256, meshTBG = 256;   // spread / gather threads per tile (VROOMMNB_MESH_TBS, VROOMMNB_MESH_TBG)
    double slabWidth = 3.0;   // nm of z per spreading/gathering tile (VROOMMNB_PME_SLAB)
    double u0 = 0, m2 = 0, dk = 0, sumQ = 0, sumQ2 = 0, energyOffset = 0, recipBox[9] = {};
    std::vector<double> tableH;
    bool plansMade = false, overlapPme = true;   // VROOMMNB_PME_OVERLAP=0: same stream as the pair kernel
    cudaStream_t pmeStream = nullptr, captureStream = nullptr;
    bool useGraphs = true;   // VROOMMNB_GRAPH=0: launch kernels one by one
    cudaGraphExec_t graphExec[4] = {nullptr, nullptr, nullptr, nullptr};
    const void* graphKey[2][3] = {};
    double graphBox[4][9] = {};
    cudaEvent_t sortedEvent = nullptr, pmeDoneEvent = nullptr;
    // barostat steps (fused path): grid buffers sized with headroom so that small box changes keep them
    // (capKeys/capCol/capChunks), the influence function built on the GPU from cached B-spline moduli, and graphs
    // updated in place (cudaGraphExecUpdate) instead of re-instantiated. tl2 rebuilds its lists on every box change.
    int capKeys = 0, capCol = 0, capChunks = 0;
    double *dModX = nullptr, *dModY = nullptr, *dModZ = nullptr, *dTableH = nullptr;
    cufftHandle planR2C = 0, planC2R = 0;
    float *dGrid = nullptr, *dPref = nullptr;
    cufftComplex* dGridC = nullptr;
};

} // namespace VroommNB

#endif
