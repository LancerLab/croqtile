#include "amdgpu_adapt.hpp"
#include "assert_site.hpp"
#include "codegen_prepare.hpp"
#include "gpu_target.hpp"
#include "hip_codegen.hpp"
#include "hip_dma_plan.hpp"
#include "io.hpp"
#include "memcheck.hpp"
#include "pipeline.hpp"
#include "sys_utils.hpp"
#include "target_registry.hpp"
#include "types.hpp"
#include "vector_layout.hpp"
#include <cstdlib>

using namespace Choreo;

namespace {

class AMDGPUTarget : public GPUTarget {
public:
  ~AMDGPUTarget() {}
  const std::string Name() const override { return "hip"; }
  static TargetID Id() { return reinterpret_cast<TargetID>(&id); }

  const char* GetSyncPrimitive(ParallelLevel level) const override {
    switch (level) {
    case ParallelLevel::BLOCK: return "__syncthreads()";
    case ParallelLevel::GROUP: return "__builtin_amdgcn_wave_barrier()";
    default: return nullptr;
    }
  }
  std::string HostCXXCompiler() const override { return "hipcc"; }

  bool IsAsmSupported(const ArchId&) const override { return true; }

  // AMDGPU exposes __ATOMIC_SEQ_CST through __builtin_amdgcn_fence, so the
  // default fence order is seq_cst and sync.fence.seq_cst is accepted.
  bool SupportsSeqCstFence(const ArchId&) const override { return true; }

  int DefaultOptLevel(const ArchId&) const override { return 3; }

  const std::set<SwizMode> SupportedSwizzleModes(const ArchId&) const override {
    return {};
  }

  const std::vector<ArchInfo> SupportedArchs() const override {
    return {
        {"gfx1030", "AMD RDNA 2 (Navi 21)"},
        {"gfx1100", "AMD RDNA 3 (Navi 31)"},
        {"gfx1200", "AMD RDNA 4 (Navi 44)"},
    };
  }

  const ArchId DefaultArch() const override { return "gfx1030"; }

  ArchId ResolveNativeArch() const override {
    if (auto* env_arch = std::getenv("CHOREO_NATIVE_ARCH")) {
      std::string resolved = env_arch;
      if (IsArchSupported(resolved)) return resolved;
    }
    std::string cfg_dir;
#ifdef __CHOREO_ROCM_DIR__
    cfg_dir = STRINGIZE(__CHOREO_ROCM_DIR__);
#endif
    auto hipcc = FindToolchain(cfg_dir, "hipcc");
    if (hipcc.empty()) return "";
    auto arch =
        CompileAndRun(hipcc,
                      "#include <cstdio>\n"
                      "#include <hip/hip_runtime.h>\n"
                      "int main(){hipDeviceProp_t p;"
                      "if(hipGetDeviceProperties(&p,0)!=hipSuccess)return 1;"
                      "printf(\"%s\",p.gcnArchName);return 0;}\n",
                      ".cpp");
    if (!arch.empty() && IsArchSupported(arch)) return arch;
    return "";
  }

  size_t GetMemCapacity(const Storage& sto, const ArchId& arch) const override {
    // arch -> {local, shared}
    static std::map<std::string, std::pair<size_t, size_t>> caps = {
        {"gfx1030", {1024, 64ull * 1024}},  // RDNA2: 64KB LDS per WGP
        {"gfx1100", {1024, 128ull * 1024}}, // RDNA3: 128KB LDS per WGP
    };
    if (sto == Storage::GLOBAL) return 16ull * 1024 * 1024 * 1024;
    auto it = caps.find(arch);
    auto& cap = (it != caps.end()) ? it->second : caps.at("gfx1030");
    if (sto == Storage::LOCAL) return cap.first;
    if (sto == Storage::SHARED) return cap.second;
    choreo_unreachable("unsupported memory level.");
    return 0;
  }

  size_t GetMaxThreadsPerBlock(const ArchId&) const override { return 1024; }

  size_t GetMemAlignmentByte(const Storage& sto, const ArchId&) const override {
    switch (sto) {
    case Storage::LOCAL: return 16;
    case Storage::SHARED: return 16;
    case Storage::GLOBAL: return 256;
    default: choreo_unreachable("Unsupported mem level.");
    }
    return 0;
  }

  const std::vector<FeatureToggle>
  SupportedFeatures(const ArchId&) const override {
    return {
        {STR(ChoreoFeature::DGMA), Description(ChoreoFeature::DGMA)},
        {STR(ChoreoFeature::MEMALLOC), Description(ChoreoFeature::MEMALLOC)},
        {STR(ChoreoFeature::SLML), Description(ChoreoFeature::SLML)},
        {STR(ChoreoFeature::EVENT), Description(ChoreoFeature::EVENT)},
        {STR(ChoreoFeature::BARRIER), Description(ChoreoFeature::BARRIER)},
        {STR(ChoreoFeature::FENCE), Description(ChoreoFeature::FENCE)},
        {STR(ChoreoFeature::COOPERATIVE_LAUNCH),
         Description(ChoreoFeature::COOPERATIVE_LAUNCH)},
    };
  }

  const std::set<BaseType> SupportedScalarTypes(const ArchId&) const override {
    return {
        BaseType::F64,  BaseType::F32, BaseType::F16, BaseType::BF16,
        BaseType::S64,  BaseType::U64, BaseType::S32, BaseType::U32,
        BaseType::S16,  BaseType::U16, BaseType::S8,  BaseType::U8,
        BaseType::BOOL,
    };
  }

  std::vector<AtomicCapability>
  SupportedAtomicOps(const ArchId&) const override {
    std::vector<AtomicCapability> caps;
    caps.push_back(
        {AtomicOp::ADD,
         {BaseType::S32, BaseType::U32, BaseType::U64, BaseType::F32}});
    caps.push_back({AtomicOp::SUB, {BaseType::S32, BaseType::U32}});
    caps.push_back(
        {AtomicOp::EXCH,
         {BaseType::S32, BaseType::U32, BaseType::U64, BaseType::F32}});
    caps.push_back(
        {AtomicOp::MIN,
         {BaseType::S32, BaseType::U32, BaseType::S64, BaseType::U64}});
    caps.push_back(
        {AtomicOp::MAX,
         {BaseType::S32, BaseType::U32, BaseType::S64, BaseType::U64}});
    caps.push_back(
        {AtomicOp::AND,
         {BaseType::S32, BaseType::U32, BaseType::S64, BaseType::U64}});
    caps.push_back(
        {AtomicOp::OR,
         {BaseType::S32, BaseType::U32, BaseType::S64, BaseType::U64}});
    caps.push_back(
        {AtomicOp::XOR,
         {BaseType::S32, BaseType::U32, BaseType::S64, BaseType::U64}});
    caps.push_back(
        {AtomicOp::CAS,
         {BaseType::S32, BaseType::U32, BaseType::U64, BaseType::U16}});
    return caps;
  }

  std::set<Storage> SupportedAtomicStorages(const ArchId&) const override {
    return {Storage::SHARED, Storage::GLOBAL};
  }

  // One native vector transaction is 16 bytes (dwordx4).
  size_t GetVectorRegisterBytes(const ArchId&) const override { return 16; }

  size_t GetMaxVectorizationFactor(const ArchId&) const override { return 128; }

  const std::set<BaseType> VectorizableTypes(const ArchId&) const override {
    return {BaseType::F32, BaseType::F16, BaseType::BF16, BaseType::S32,
            BaseType::U32};
  }

  bool EnforceVectorAlignment(const ArchId&) const override { return false; }

  // Explicit-vector lowering uses the shared choreo::vec value model and
  // aligned HIP vector transactions. As on CUTE, f32/f16/bf16/s32/u32
  // payloads and boolean masks are supported; masked/indirect memory still
  // requires dedicated lowerings.
  bool SupportsExplicitVector(const ArchId& arch) const override {
    return IsArchSupported(arch);
  }

  bool SupportsExplicitVectorMemory(
      const ArchId& arch, VectorAddressKind kind,
      ExplicitVectorMaskMode mask_mode) const override {
    return IsArchSupported(arch) && kind == VectorAddressKind::Contiguous &&
           mask_mode == ExplicitVectorMaskMode::Unmasked;
  }

  bool SupportsExplicitVectorType(const ArchId& arch, BaseType element_type,
                                  size_t lane_count) const override {
    if (element_type == BaseType::BOOL) return lane_count >= 2;
    if (element_type != BaseType::F32 && element_type != BaseType::F16 &&
        element_type != BaseType::BF16 && element_type != BaseType::S32 &&
        element_type != BaseType::U32)
      return false;
    return VectorRegisterLayout::Get(GetVectorRegisterBytes(arch),
                                     SizeOf(element_type), lane_count)
        .has_value();
  }

  ExplicitVectorTypeSupport GetExplicitVectorTypeSupport(
      const ArchId& arch, ExplicitVectorRole /*role*/, BaseType element_type,
      size_t lane_count, BaseType /*payload_element_type*/) const override {
    ExplicitVectorTypeSupport result;

    // Boolean vectors are represented as lane masks, independent of whether
    // they are consumed as a memory predicate or as an ordinary mask value.
    if (element_type == BaseType::BOOL) {
      if (lane_count < 2) {
        result.reason = "unsupported_predicate_type";
        return result;
      }
      result.legal = true;
      result.materializable_as_one_vector = true;
      result.element_bytes = sizeof(bool);
      result.logical_bytes = lane_count * sizeof(bool);
      result.physical_elements = lane_count;
      result.vector_register_count = 1;
      result.width_class = "predicate";
      result.reason = "supported";
      return result;
    }

    if (element_type != BaseType::F32 && element_type != BaseType::F16 &&
        element_type != BaseType::BF16 && element_type != BaseType::S32 &&
        element_type != BaseType::U32) {
      result.reason = "unsupported_vector_element_type";
      return result;
    }

    const size_t element_bytes = SizeOf(element_type);
    auto layout = GetVectorRegisterLayoutInfo(GetVectorRegisterBytes(arch),
                                              element_bytes, lane_count);
    if (!layout) {
      result.reason = "unsupported_vector_width";
      return result;
    }

    result.legal = true;
    result.materializable_as_one_vector = true;
    result.element_bytes = layout->element_bytes;
    result.logical_bytes = layout->logical_bytes;
    result.physical_elements = layout->physical_elements;
    result.vector_register_count = layout->vector_register_count;
    result.width_class = VectorWidthClassName(layout->width_class);
    result.is_partial = !layout->IsFullWidth();
    result.reason = "supported";
    return result;
  }

  bool IsArithBuiltinSupported(const ArchId& /*arch*/, const std::string& name,
                               bool is_vector,
                               BaseType element_type) const override {
    if (!is_vector) return true;
    const bool is_float = IsFloatType(element_type);
    if (name == "__min" || name == "__max")
      return is_float || element_type == BaseType::S32 ||
             element_type == BaseType::U32;
    if (!is_float) return false;
    // Float math builtins with a scalar or packed-pair runtime lowering.
    return name == "__exp2f" || name == "__sqrt" || name == "__rsqrt" ||
           name == "__fabs" || name == "__fmaf";
  }

  const std::vector<ParallelLevel>
  GetParallelLevels(const ArchId&) const override {
    return {ParallelLevel::SEQ, ParallelLevel::BLOCK, ParallelLevel::GROUP,
            ParallelLevel::THREAD};
  }

  bool SupportsMaxParallelByQuery(ParallelLevel pl,
                                  const ArchId&) const override {
    return pl == ParallelLevel::BLOCK || pl == ParallelLevel::GROUP ||
           pl == ParallelLevel::THREAD;
  }

  const std::unordered_map<std::string, std::string>
  ChoreoMacros(const ArchId& arch) const override {
    return {
        {"__CHOREO_TARGET_AMDGPU__", "1"},
        {"__CHOREO_AMDGPU_ARCH__", arch},
    };
  }

  bool PlanPreCodegenStages(ASTPipeline& p) const override {
    p.AddStage<CodegenPrepare>();
    p.AddStage<AMDGPUAdaptor>();
    return true;
  }

  bool PlanCodeGenStages(ASTPipeline& p) const override {
    errs() << "warning: AMDGPU target is experimental and not yet fully "
              "supported.\n";
    p.AddStage<AMDGPUAdaptor>();
    p.AddStage<HIP::HIPDMAPlan>();
    p.AddStage<MemUsageCheck>();
    p.AddStage<AssertSite>();
    p.AddStage<HIP::HIPCodeGen>();
    return true;
  }

private:
  static int id;
};

int AMDGPUTarget::id;
std::unique_ptr<Target> CreateAMDGPU() {
  return std::make_unique<AMDGPUTarget>();
}

} // end anonymous namespace

static bool registered = [] {
  TargetRegistry::Register(AMDGPUTarget::Id(), "hip",
                           "HIP target for AMD GPUs (RDNA 2+).", &CreateAMDGPU);
  return true;
}();
