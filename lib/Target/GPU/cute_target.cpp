#include "assert_site.hpp"
#include "codegen_prepare.hpp"
#include "cute_codegen.hpp"
#include "cute_device_codegen.hpp"
#include "dma_plan.hpp"
#include "dmaconf.hpp"
#include "fragment_layout_pass.hpp"
#include "gpu_adapt.hpp"
#include "gpu_target.hpp"
#include "memcheck.hpp"
#include "pipeline.hpp"
#include "resource_allocator.hpp"
#include "sys_utils.hpp"
#include "target_registry.hpp"
#include "types.hpp"
#include "vector_layout.hpp"
#include <cstdlib>

using namespace Choreo;

// Shared native-arch detection for all NVIDIA GPU targets.
ArchId NVGPUTarget::ResolveNativeArch() const {
  if (auto* env_arch = std::getenv("CHOREO_NATIVE_ARCH")) {
    std::string resolved = env_arch;
    if (IsArchSupported(resolved)) return resolved;
  }
  std::string cfg_dir;
#ifdef __CHOREO_CUDA_DIR__
  cfg_dir = STRINGIZE(__CHOREO_CUDA_DIR__);
#endif
  auto nvcc = FindToolchain(cfg_dir, "nvcc");
  if (nvcc.empty()) return "";
  auto cc =
      CompileAndRun(nvcc,
                    "#include <cstdio>\n"
                    "#include <cstring>\n"
                    "#include <cuda_runtime.h>\n"
                    "int main(){cudaDeviceProp p;"
                    "if(cudaGetDeviceProperties(&p,0)!=cudaSuccess)return 1;"
                    "if(p.major==9&&p.minor==0){"
                    "  const char*n=p.name;"
                    "  if(strstr(n,\"H100\")||strstr(n,\"H200\")"
                    "    ||strstr(n,\"H800\")||strstr(n,\"H20\")"
                    "    ||strstr(n,\"GH200\")||strstr(n,\"GH100\")"
                    "    ||strstr(n,\"B100\")||strstr(n,\"B200\")"
                    "    ||strstr(n,\"GB200\")||strstr(n,\"GB100\"))"
                    "    {printf(\"90a\");return 0;}}"
                    "printf(\"%d%d\",p.major,p.minor);return 0;}\n",
                    ".cu", "-lcudart");
  if (cc.empty()) return "";
  ArchId arch = "sm_" + cc;
  if (IsArchSupported(arch)) return arch;
  return "";
}

namespace {

class CuteTarget : public NVGPUTarget {
public:
  ~CuteTarget() {}
  const std::string Name() const override { return "cute"; }
  static TargetID Id() { return reinterpret_cast<TargetID>(&id); }
  std::string HostCXXCompiler() const override { return "nvcc"; }

  bool IsAsmSupported(const ArchId&) const override { return true; }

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
    if (element_type != BaseType::F32 && element_type != BaseType::S32 &&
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

    if (element_type != BaseType::F32 && element_type != BaseType::S32 &&
        element_type != BaseType::U32) {
      result.reason = "unsupported_vector_element_type";
      return result;
    }

    auto layout = GetVectorRegisterLayoutInfo(GetVectorRegisterBytes(arch),
                                              SizeOf(element_type), lane_count);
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
    if (name == "__min" || name == "__max")
      return element_type == BaseType::F32 || element_type == BaseType::S32 ||
             element_type == BaseType::U32;
    if (element_type != BaseType::F32) return false;
    // Lane-wise float math builtins with an available runtime implementation.
    return name == "__exp2f" || name == "__sqrt" || name == "__rsqrt" ||
           name == "__fabs" || name == "__fmaf";
  }

  // The fragment lowering reduces along the last dimension only, and it
  // implements max and sum. reduce_min / reduce_prod have no functor in the
  // runtime header, and the column direction has no layout mapping, so both
  // are diagnostics rather than statements lowered as something else.
  unsigned ReduceStatementDirections(const ArchId&) const override {
    return ReduceStatementBit("max", 1) | ReduceStatementBit("sum", 1);
  }

  int DefaultOptLevel(const ArchId&) const override { return 3; }

  const std::set<SwizMode>
  SupportedSwizzleModes(const ArchId& arch) const override {
    if (IsFeatureSupported(arch, STR(ChoreoFeature::TMA)))
      return {SwizMode::NONE, SwizMode::B32, SwizMode::B64, SwizMode::B128};
    else
      return {};
  }

  bool PlanPreCodegenStages(ASTPipeline& p) const override {
    p.AddStage<CodegenPrepare>();
    p.AddStage<GPUAdaptor>();
    return true;
  }

  bool PlanCodeGenStages(ASTPipeline& p) const override {
    p.AddStage<GPUAdaptor>();
    p.AddStage<FragmentLayoutPass>();
    p.AddStage<DMAPlan>();
    p.AddStage<MemUsageCheck>();
    p.AddStage<AssertSite>();
    p.AddStageIf<DmaResourceAllocation>(
        [] { return dma_alloc_mode || EventAllocEnabled(); });
    p.AddStage<Cute::CuteCodeGen>();
    return true;
  }

  std::unique_ptr<DeviceCodeGen> MakeDeviceCodeGen() const override {
    return std::make_unique<CuteDeviceCodeGen>();
  }

private:
  static int id;
};

// NVPTX target: lowers through MLIR GPU/NVVM/LLVM dialects to PTX.
// Does not use the classic AST pipeline.
class NVPTXTarget : public NVGPUTarget {
public:
  const std::string Name() const override { return "gpu"; }
  static TargetID Id() { return reinterpret_cast<TargetID>(&id); }

  bool PlanCodeGenStages(ASTPipeline&) const override {
    choreo_unreachable("NVPTX target uses CoIR pipeline, not AST codegen");
  }

private:
  static int id;
};

int CuteTarget::id;
int NVPTXTarget::id;

std::unique_ptr<Target> CreateCute() { return std::make_unique<CuteTarget>(); }
std::unique_ptr<Target> CreateNVPTX() {
  return std::make_unique<NVPTXTarget>();
}

} // end anonymous namespace

static bool registered = [] {
  TargetRegistry::Register(CuteTarget::Id(), "cute",
                           "CUDA Cute target for NVidia GPUs (sm_70+).",
                           &CreateCute);
  TargetRegistry::Register(NVPTXTarget::Id(), "gpu",
                           "GPU native target (CoIR -> PTX).", &CreateNVPTX);
  return true;
}();
