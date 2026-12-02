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

FenceSelection NVGPUTarget::SelectDMAFences(const ArchId& arch, Storage src,
                                            Storage dst) const {
  (void)arch; // B1 table is arch-invariant; gate on sm_90+ only if regressions.
  FenceSelection sel;
  if (src == Storage::GLOBAL && dst == Storage::SHARED) {
    // Producer: threads release global before the DMA engine reads it.
    sel.producer.push_back(
        FenceKind{Storage::GLOBAL, FenceEntity::THREADS, FenceOrder::RELEASE});
    // Consumer: threads acquire shared after the DMA engine writes it.
    sel.consumer.push_back(
        FenceKind{Storage::SHARED, FenceEntity::THREADS, FenceOrder::ACQUIRE});
  } else if (src == Storage::SHARED && dst == Storage::GLOBAL) {
    // S2G store: threads release shared before the engine reads it.
    sel.producer.push_back(
        FenceKind{Storage::SHARED, FenceEntity::THREADS, FenceOrder::RELEASE});
  }
  return sel;
}

namespace {

class CuteTarget : public NVGPUTarget {
public:
  ~CuteTarget() {}
  const std::string Name() const override { return "cute"; }
  static TargetID Id() { return reinterpret_cast<TargetID>(&id); }
  std::string HostCXXCompiler() const override { return "nvcc"; }

  bool IsAsmSupported(const ArchId&) const override { return true; }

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
