//===- CoIREmitterBase.cpp - Unified CoIR emitter base --------------------===//
//
// Shared implementations for all CoIR source-text emitters.
//
//===----------------------------------------------------------------------===//

#include "CodeGen/CoIREmitterBase.h"

#include "mlir/IR/BuiltinTypes.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Program.h"

using namespace mlir;
using namespace coir;

// ===== CodeGen static helpers (defined here to keep header-only) =====

namespace {

std::string shellQuote(llvm::StringRef value) {
  std::string quoted = "'";
  for (char c : value) {
    if (c == '\'')
      quoted += "'\\''";
    else
      quoted += c;
  }
  quoted += "'";
  return quoted;
}

} // namespace

int CoIR::CodeGen::Compile(mlir::ModuleOp module, llvm::StringRef arch,
                           llvm::StringRef outputPath) {
  int fd = -1;
  llvm::SmallString<128> scriptPath;
  std::error_code ec =
      llvm::sys::fs::createUniqueFile(".cocc-build-%%%%%%.sh", fd, scriptPath);
  if (ec) {
    llvm::errs() << "error: cannot create temporary build script: "
                 << ec.message() << "\n";
    return 1;
  }

  {
    llvm::raw_fd_ostream script(fd, /*shouldClose=*/true);
    if (EmitScript(module, arch, script) != 0) {
      script.close();
      llvm::sys::fs::remove(scriptPath);
      return 1;
    }
    std::string quotedOutput = shellQuote(outputPath);
    script << "\ncp -- \"$BINFILE\" " << quotedOutput << " && chmod +x -- "
           << quotedOutput << "\n";
  }

  auto bash = llvm::sys::findProgramByName("bash");
  if (!bash) {
    llvm::errs() << "error: cannot find bash to run generated build script\n";
    llvm::sys::fs::remove(scriptPath);
    return 1;
  }

  llvm::SmallVector<llvm::StringRef, 2> args{*bash, scriptPath};
  std::string errMsg;
  int rc = llvm::sys::ExecuteAndWait(*bash, args, /*Env=*/std::nullopt,
                                     /*Redirects=*/{}, /*SecondsToWait=*/0,
                                     /*MemoryLimit=*/0, &errMsg);
  llvm::sys::fs::remove(scriptPath);
  if (rc != 0) {
    llvm::errs() << "error: target compilation failed";
    if (!errMsg.empty()) llvm::errs() << ": " << errMsg;
    llvm::errs() << "\n";
    return 1;
  }
  return 0;
}

void CoIR::CodeGen::emitScriptPrologue(llvm::raw_ostream& os,
                                       llvm::StringRef comment,
                                       llvm::StringRef tmpSuffix) {
  auto& sctx = CoIR::ScriptContext::Get();
  bool has_embedded = sctx.types_header && sctx.runtime_header;

  os << "#!/usr/bin/env bash\n";
  os << "# CoIR generated script -- " << comment << "\n";
  os << "set -eo pipefail\n\n";

  os << "TMPDIR=$(mktemp -d /tmp/cocc" << tmpSuffix << "_XXXXXX)\n";
  os << "trap 'rm -rf $TMPDIR' EXIT\n\n";

  if (has_embedded) {
    os << "cat > \"$TMPDIR/choreo_types.h\" << '__COCC_TYPES_HEADER__'\n";
    os << sctx.types_header;
    os << "\n__COCC_TYPES_HEADER__\n\n";

    os << "cat > \"$TMPDIR/choreo.h\" << '__COCC_CHOREO_HEADER__'\n";
    os << sctx.runtime_header;
    os << "\n__COCC_CHOREO_HEADER__\n\n";

    if (sctx.types_cute_header) {
      os << "cat > \"$TMPDIR/choreo_types_cute.h\" "
            "<< '__COCC_TYPES_CUTE_HEADER__'\n";
      os << sctx.types_cute_header;
      os << "\n__COCC_TYPES_CUTE_HEADER__\n\n";
    }
    if (sctx.cute_header) {
      os << "cat > \"$TMPDIR/choreo_cute.h\" << '__COCC_CUTE_HEADER__'\n";
      os << sctx.cute_header;
      os << "\n__COCC_CUTE_HEADER__\n\n";
    }
  } else {
    os << "if [[ -z \"${CHOREO_ROOT:-}\" ]]; then\n";
    os << "  _coir_bin=$(which coir-codegen 2>/dev/null || true)\n";
    os << "  if [[ -n \"$_coir_bin\" ]]; then\n";
    os << "    CHOREO_ROOT=\"$(cd \"$(dirname \"$_coir_bin\")\" && "
          "git rev-parse --show-toplevel 2>/dev/null || true)\"\n";
    os << "  fi\n";
    os << "  if [[ -z \"${CHOREO_ROOT:-}\" ]]; then\n";
    os << "    CHOREO_ROOT=\"$(cd \"$(dirname \"${BASH_SOURCE[0]}\")\" && "
          "git rev-parse --show-toplevel 2>/dev/null || "
          "echo \"$(dirname \"${BASH_SOURCE[0]}\")\")\" \n";
    os << "  fi\n";
    os << "fi\n";
    os << "CHOREO_INC=\"${CHOREO_ROOT}/runtime\"\n\n";
  }

  if (!sctx.build_env.empty()) os << sctx.build_env;
  if (!sctx.target_setup.empty()) os << sctx.target_setup << "\n";
}

// ===== CoIREmitterBase -- CodeGen pipeline =====

int CoIREmitterBase::EmitSource(ModuleOp module, llvm::StringRef /*arch*/,
                                llvm::raw_ostream& os) {
  os_ = &os;
  resetState();
  emitModule(module, os);
  emitUserCppCode(module, os);
  return 0;
}

void CoIREmitterBase::resetState() {
  indent = 0;
  valueNames.clear();
  returnParamNames.clear();
  returnValues.clear();
  nextId = 0;
}

// ===== Indentation =====

std::string CoIREmitterBase::getIndent() {
  return std::string(indent * 2, ' ');
}

void CoIREmitterBase::incIndent() { indent++; }
void CoIREmitterBase::decIndent() {
  if (indent > 0) indent--;
}

// ===== Value naming =====

std::string CoIREmitterBase::getName(Value v) {
  auto it = valueNames.find(v);
  if (it != valueNames.end()) return it->second;
  std::string name = "v" + std::to_string(nextId++);
  valueNames[v] = name;
  return name;
}

// ===== Element type emission =====

std::string CoIREmitterBase::emitElementType(Type ty) {
  if (ty.isF16()) return "half";
  if (ty.isBF16()) return "__bf16";
  if (ty.isF32()) return "float";
  if (ty.isF64()) return "double";
  if (isa<mlir::Float8E4M3FNType>(ty)) return "choreo::f8_e4m3";
  if (isa<mlir::Float8E5M2Type>(ty)) return "choreo::f8_e5m2";
  if (isa<mlir::Float6E2M3FNType>(ty)) return "choreo::f6_e2m3";
  if (isa<mlir::Float6E3M2FNType>(ty)) return "choreo::f6_e3m2";
  if (isa<mlir::Float4E2M1FNType>(ty)) return "choreo::f4_e2m1";
  if (ty.isInteger(8)) return "uint8_t";
  if (ty.isInteger(16)) return "int16_t";
  if (ty.isInteger(32)) return "int32_t";
  if (ty.isInteger(64)) return "int64_t";
  if (ty.isInteger(1)) return "bool";
  llvm_unreachable("unsupported element type");
}

// ===== Tensor helpers =====

int64_t CoIREmitterBase::getTensorBytes(TensorType tty) {
  int64_t n = 1;
  for (auto d : tty.getShape()) {
    if (mlir::ShapedType::isDynamic(d)) return -1;
    n *= d;
  }
  Type eTy = tty.getElementType();
  int64_t elemSize = 4;
  if (eTy.isF16() || eTy.isBF16() || eTy.isInteger(16))
    elemSize = 2;
  else if (eTy.isF64() || eTy.isInteger(64))
    elemSize = 8;
  else if (eTy.isInteger(8) || isa<mlir::Float8E4M3FNType>(eTy) ||
           isa<mlir::Float8E5M2Type>(eTy) || isa<mlir::Float6E2M3FNType>(eTy) ||
           isa<mlir::Float6E3M2FNType>(eTy) || isa<mlir::Float4E2M1FNType>(eTy))
    elemSize = 1;
  return n * elemSize;
}

void CoIREmitterBase::emitLinearIndex(ValueRange indices, TensorType tty,
                                      Value tensor) {
  auto strides = tty.getStrides();
  auto shape = tty.getShape();
  if (indices.empty()) {
    os() << "0";
    return;
  }
  if (indices.size() == 1 && strides.empty()) {
    os() << getName(indices[0]);
    return;
  }

  // For dynamic shapes without explicit strides, emit row-major linearization
  // using runtime dim expressions from the tensor's defining op
  // (tensor.alloc or tensor.bind_dims) when available, falling back to
  // kernel index block arguments.
  if (strides.empty() && tty.hasDynamicShape()) {
    // Try SSA-based resolution first when a tensor value is provided.
    llvm::SmallVector<std::string> dimNames;
    if (tensor) {
      // Walk through tile ops to find the defining op.
      Value defVal = tensor;
      while (auto tileOp = defVal.getDefiningOp<TensorTileOp>())
        defVal = tileOp.getSource();

      auto resolveFromDynDims = [&](mlir::OperandRange dynDims) {
        unsigned dynIdx = 0;
        for (unsigned i = 0; i < shape.size(); ++i) {
          if (mlir::ShapedType::isDynamic(shape[i])) {
            assert(dynIdx < dynDims.size() &&
                   "bind_dims operand count mismatch");
            dimNames.push_back(getName(dynDims[dynIdx]));
            dynIdx++;
          }
        }
      };

      if (auto alloc = defVal.getDefiningOp<TensorAllocOp>())
        resolveFromDynDims(alloc.getDynamicDims());
      else if (auto bind = defVal.getDefiningOp<TensorBindDimsOp>())
        resolveFromDynDims(bind.getDynamicDims());
    }

    if (dimNames.empty())
      llvm_unreachable("emitLinearIndex: dynamic tensor has no tensor.alloc "
                       "or tensor.bind_dims defining op");

    for (unsigned i = 0; i < indices.size(); ++i) {
      if (i > 0) os() << " + ";
      os() << getName(indices[i]);
      // Multiply by the product of all inner dimensions
      for (unsigned j = i + 1; j < shape.size(); ++j) {
        if (mlir::ShapedType::isDynamic(shape[j])) {
          // Count which dynamic dim index this corresponds to
          unsigned dj = 0;
          for (unsigned k = 0; k < j; ++k)
            if (mlir::ShapedType::isDynamic(shape[k])) ++dj;
          if (dj < dimNames.size()) os() << " * " << dimNames[dj];
        } else {
          os() << " * " << shape[j];
        }
      }
    }
    return;
  }

  llvm::SmallVector<int64_t> effectiveStrides;
  if (!strides.empty()) {
    effectiveStrides.assign(strides.begin(), strides.end());
  } else {
    effectiveStrides.resize(shape.size());
    int64_t s = 1;
    for (int i = (int)shape.size() - 1; i >= 0; --i) {
      effectiveStrides[i] = s;
      s *= shape[i];
    }
  }
  for (unsigned i = 0; i < indices.size(); ++i) {
    if (i > 0) os() << " + ";
    if (i < effectiveStrides.size() && effectiveStrides[i] != 1)
      os() << getName(indices[i]) << " * " << effectiveStrides[i];
    else
      os() << getName(indices[i]);
  }
}

// ===== Return value prescan =====

void CoIREmitterBase::prescanReturnValues(KernelOp kernel) {
  auto& body = kernel.getBody();
  for (auto& op : body.front().getOperations()) {
    if (auto ret = dyn_cast<KernelReturnOp>(op)) {
      for (unsigned i = 0; i < ret.getOperands().size(); ++i) {
        returnValues.insert(ret.getOperands()[i]);
        valueNames[ret.getOperands()[i]] = returnParamNames[i];
      }
    }
  }
}

// ===== Op dispatch (visitor pattern) =====

void CoIREmitterBase::emitOp(Operation* op) {
  if (auto parallel = dyn_cast<ParallelOp>(op))
    emitParallel(parallel);
  else if (auto foreach_ = dyn_cast<ForeachOp>(op))
    emitForeach(foreach_);
  else if (auto loadElem = dyn_cast<TensorLoadElemOp>(op))
    emitTensorLoadElem(loadElem);
  else if (auto storeElem = dyn_cast<TensorStoreElemOp>(op))
    emitTensorStoreElem(storeElem);
  else if (auto fill = dyn_cast<MMAFillOp>(op))
    emitMMAFill(fill);
  else if (auto load = dyn_cast<MMALoadOp>(op))
    emitMMALoad(load);
  else if (auto exec = dyn_cast<MMAExecOp>(op))
    emitMMAExec(exec);
  else if (auto store = dyn_cast<MMAStoreOp>(op))
    emitMMAStore(store);
  else if (auto constDesc = dyn_cast<DMAConstDescOp>(op))
    emitDMAConstDesc(constDesc);
  else if (auto prefetch = dyn_cast<DMADescPrefetchOp>(op))
    emitDMAPrefetch(prefetch);
  else if (auto rtDesc = dyn_cast<DMADescRuntimeOp>(op))
    emitDMARuntimeDesc(rtDesc);
  else if (auto invoke = dyn_cast<DMAInvokeOp>(op))
    emitDMAInvoke(invoke);
  else if (auto dmaCopy = dyn_cast<DmaCopyOp>(op))
    emitDmaCopy(dmaCopy);
  else if (auto barrier = dyn_cast<BarrierOp>(op))
    emitBarrier(barrier);
  else if (auto fence = dyn_cast<FenceOp>(op))
    emitFence(fence);
  else if (auto bufferMap = dyn_cast<BufferMapOp>(op))
    emitBufferMap(bufferMap);
  else if (auto bufferRemap = dyn_cast<BufferRemapOp>(op))
    emitBufferRemap(bufferRemap);
  else if (auto bufferUnmap = dyn_cast<BufferUnmapOp>(op))
    emitBufferUnmap(bufferUnmap);
  else if (auto wait = dyn_cast<WaitOp>(op))
    emitWait(wait);
  else if (auto rotate = dyn_cast<FutureRotateOp>(op))
    emitFutureRotate(rotate);
  else if (auto asyncUndef = dyn_cast<AsyncUndefOp>(op))
    emitAsyncUndef(asyncUndef);
  else if (auto atomicOp = dyn_cast<AtomicOp>(op))
    emitAtomic(atomicOp);
  else if (auto reduceElem = dyn_cast<TensorReduceElemOp>(op))
    emitTensorReduceElem(reduceElem);
  else if (auto alloc = dyn_cast<TensorAllocOp>(op))
    emitTensorAlloc(alloc);
  else if (auto tile = dyn_cast<TensorTileOp>(op))
    emitTensorTile(tile);
  else if (auto bindDims = dyn_cast<TensorBindDimsOp>(op))
    emitTensorBindDims(bindDims);
  else if (auto ret = dyn_cast<KernelReturnOp>(op))
    emitKernelReturn(ret);
  else if (auto yield = dyn_cast<YieldOp>(op))
    emitYield(yield);
  else if (auto constOp = dyn_cast<arith::ConstantOp>(op))
    emitConstant(constOp);
  else if (auto indexCast = dyn_cast<arith::IndexCastOp>(op)) {
    auto inTy = indexCast.getIn().getType();
    auto resTy = indexCast.getResult().getType();
    if (emitType(inTy) == emitType(resTy))
      // Same C spelling (e.g. index -> i32 on 32-bit-index targets): alias.
      valueNames[indexCast.getResult()] = getName(indexCast.getIn());
    else
      os() << getIndent() << emitType(resTy) << " "
           << getName(indexCast.getResult()) << " = (" << emitType(resTy) << ")"
           << getName(indexCast.getIn()) << ";\n";
  } else if (auto extSI = dyn_cast<arith::ExtSIOp>(op)) {
    auto resTy = extSI.getResult().getType();
    os() << getIndent() << emitType(resTy) << " " << getName(extSI.getResult())
         << " = (" << emitType(resTy) << ")" << getName(extSI.getIn()) << ";\n";
  } else if (auto extUI = dyn_cast<arith::ExtUIOp>(op)) {
    auto resTy = extUI.getResult().getType();
    os() << getIndent() << emitType(resTy) << " " << getName(extUI.getResult())
         << " = (" << emitType(resTy) << ")" << getName(extUI.getIn()) << ";\n";
  } else if (auto truncI = dyn_cast<arith::TruncIOp>(op)) {
    auto resTy = truncI.getResult().getType();
    os() << getIndent() << emitType(resTy) << " " << getName(truncI.getResult())
         << " = (" << emitType(resTy) << ")" << getName(truncI.getIn())
         << ";\n";
  } else if (auto extF = dyn_cast<arith::ExtFOp>(op)) {
    auto resTy = extF.getResult().getType();
    os() << getIndent() << emitType(resTy) << " " << getName(extF.getResult())
         << " = (" << emitType(resTy) << ")" << getName(extF.getIn()) << ";\n";
  } else if (auto truncF = dyn_cast<arith::TruncFOp>(op)) {
    auto resTy = truncF.getResult().getType();
    os() << getIndent() << emitType(resTy) << " " << getName(truncF.getResult())
         << " = (" << emitType(resTy) << ")" << getName(truncF.getIn())
         << ";\n";
  } else if (auto ifOp = dyn_cast<mlir::scf::IfOp>(op))
    emitIfOp(ifOp);
  else if (auto whileOp = dyn_cast<mlir::scf::WhileOp>(op))
    emitWhileOp(whileOp);
  else if (auto coirWhile = dyn_cast<CoIRWhileOp>(op))
    emitCoIRWhileOp(coirWhile);
  else if (isa<CoIRWhileCondOp>(op))
    (void)op;
  else if (auto breakOp = dyn_cast<CoIRBreakOp>(op))
    emitBreak(breakOp);
  else if (auto contOp = dyn_cast<CoIRContinueOp>(op))
    emitContinue(contOp);
  else if (isa<mlir::scf::YieldOp>(op) || isa<mlir::scf::ConditionOp>(op))
    (void)op;
  else if (emitArithBinOp(op)) {
  } else if (emitCmpOp(op)) {
  } else if (auto selectOp = dyn_cast<arith::SelectOp>(op))
    emitSelect(selectOp);
  else if (isa<DMACheckOp>(op))
    (void)op;
  else if (auto asmOp = dyn_cast<AsmOp>(op))
    emitAsm(asmOp);
  else
    emitOpFallback(op);
}

// ===== Common op implementations =====

void CoIREmitterBase::emitConstant(arith::ConstantOp op) {
  std::string name = getName(op.getResult());
  if (auto intAttr = dyn_cast<IntegerAttr>(op.getValue())) {
    int64_t val = intAttr.getInt();
    if (val >= INT32_MIN && val <= INT32_MAX)
      os() << getIndent() << "const int " << name << " = " << val << ";\n";
    else
      os() << getIndent() << "const int64_t " << name << " = " << val
           << "LL;\n";
  } else if (auto floatAttr = dyn_cast<FloatAttr>(op.getValue())) {
    os() << getIndent() << "const " << emitElementType(op.getType()) << " "
         << name << " = ";
    llvm::SmallString<16> strVal;
    // Natural precision round-trips the APFloat; six digits can change even
    // f32 constants (for example 1e-12f) before the kernel executes.
    floatAttr.getValue().toString(strVal, 0, 0);
    os() << strVal << ";\n";
  } else {
    os() << getIndent() << "auto " << name << " = /* constant */;\n";
  }
}

static bool isFP8Type(mlir::Type ty) {
  return isa<mlir::Float8E4M3FNType>(ty) || isa<mlir::Float8E5M2Type>(ty);
}

bool CoIREmitterBase::emitArithBinOp(Operation* op) {
  llvm::StringRef opStr;
  if (isa<arith::AddIOp>(op) || isa<arith::AddFOp>(op))
    opStr = "+";
  else if (isa<arith::SubIOp>(op) || isa<arith::SubFOp>(op))
    opStr = "-";
  else if (isa<arith::MulIOp>(op) || isa<arith::MulFOp>(op))
    opStr = "*";
  else if (isa<arith::DivSIOp>(op) || isa<arith::DivFOp>(op))
    opStr = "/";
  else if (isa<arith::RemSIOp>(op))
    opStr = "%";
  else if (isa<arith::AndIOp>(op))
    opStr = "&";
  else if (isa<arith::OrIOp>(op))
    opStr = "|";
  else if (isa<arith::XOrIOp>(op))
    opStr = "^";
  else if (isa<arith::ShLIOp>(op))
    opStr = "<<";
  else if (isa<arith::ShRSIOp>(op) || isa<arith::ShRUIOp>(op))
    opStr = ">>";
  else
    return false;

  std::string name = getName(op->getResult(0));
  std::string lhs = getName(op->getOperand(0));
  std::string rhs = getName(op->getOperand(1));
  auto resTy = op->getResult(0).getType();

  // FP8 arithmetic operators in C++ return float; cast back if needed
  if (isFP8Type(resTy)) {
    os() << getIndent() << emitType(resTy) << " " << name << " = "
         << emitType(resTy) << "(" << lhs << " " << opStr << " " << rhs
         << ");\n";
  } else {
    os() << getIndent() << emitType(resTy) << " " << name << " = " << lhs << " "
         << opStr << " " << rhs << ";\n";
  }
  return true;
}

bool CoIREmitterBase::emitCmpOp(Operation* op) {
  if (auto cmpI = dyn_cast<arith::CmpIOp>(op)) {
    std::string name = getName(cmpI.getResult());
    std::string lhs = getName(cmpI.getLhs());
    std::string rhs = getName(cmpI.getRhs());
    llvm::StringRef opStr;
    switch (cmpI.getPredicate()) {
    case arith::CmpIPredicate::eq: opStr = "=="; break;
    case arith::CmpIPredicate::ne: opStr = "!="; break;
    case arith::CmpIPredicate::slt: opStr = "<"; break;
    case arith::CmpIPredicate::sle: opStr = "<="; break;
    case arith::CmpIPredicate::sgt: opStr = ">"; break;
    case arith::CmpIPredicate::sge: opStr = ">="; break;
    case arith::CmpIPredicate::ult: opStr = "<"; break;
    case arith::CmpIPredicate::ule: opStr = "<="; break;
    case arith::CmpIPredicate::ugt: opStr = ">"; break;
    case arith::CmpIPredicate::uge: opStr = ">="; break;
    }
    os() << getIndent() << "bool " << name << " = (" << lhs << " " << opStr
         << " " << rhs << ");\n";
    return true;
  }
  if (auto cmpF = dyn_cast<arith::CmpFOp>(op)) {
    std::string name = getName(cmpF.getResult());
    std::string lhs = getName(cmpF.getLhs());
    std::string rhs = getName(cmpF.getRhs());
    llvm::StringRef opStr;
    switch (cmpF.getPredicate()) {
    case arith::CmpFPredicate::OEQ: opStr = "=="; break;
    case arith::CmpFPredicate::OGT: opStr = ">"; break;
    case arith::CmpFPredicate::OGE: opStr = ">="; break;
    case arith::CmpFPredicate::OLT: opStr = "<"; break;
    case arith::CmpFPredicate::OLE: opStr = "<="; break;
    default: opStr = "!="; break;
    }
    os() << getIndent() << "bool " << name << " = (" << lhs << " " << opStr
         << " " << rhs << ");\n";
    return true;
  }
  return false;
}

void CoIREmitterBase::emitIfOp(mlir::scf::IfOp op) {
  for (auto res : op.getResults())
    os() << getIndent() << emitType(res.getType()) << " " << getName(res)
         << ";\n";

  os() << getIndent() << "if (" << getName(op.getCondition()) << ") {\n";
  incIndent();
  for (auto& bodyOp : op.getThenRegion().front().getOperations()) {
    if (auto yieldOp = dyn_cast<mlir::scf::YieldOp>(&bodyOp)) {
      for (unsigned i = 0; i < yieldOp.getNumOperands(); ++i)
        os() << getIndent() << getName(op.getResult(i)) << " = "
             << getName(yieldOp.getOperand(i)) << ";\n";
    } else {
      emitOp(&bodyOp);
    }
  }
  decIndent();
  os() << getIndent() << "}\n";
  if (!op.getElseRegion().empty()) {
    os() << getIndent() << "else {\n";
    incIndent();
    for (auto& bodyOp : op.getElseRegion().front().getOperations()) {
      if (auto yieldOp = dyn_cast<mlir::scf::YieldOp>(&bodyOp)) {
        for (unsigned i = 0; i < yieldOp.getNumOperands(); ++i)
          os() << getIndent() << getName(op.getResult(i)) << " = "
               << getName(yieldOp.getOperand(i)) << ";\n";
      } else {
        emitOp(&bodyOp);
      }
    }
    decIndent();
    os() << getIndent() << "}\n";
  }
}

void CoIREmitterBase::emitLoopCarriedAssignments(mlir::ValueRange values) {
  if (loopContextStack.empty())
    llvm_unreachable("break/continue outside of a loop");
  auto& vars = loopContextStack.back().carriedVars;
  if (vars.size() != values.size())
    llvm_unreachable("loop-carried value count mismatch on break/continue");
  for (unsigned i = 0; i < values.size(); ++i) {
    if (vars[i].empty())
      llvm_unreachable("missing loop-carried variable for break/continue");
    // Async token state is tracked separately by target emitters.
    if (mlir::isa<coir::AsyncTokenType>(values[i].getType())) continue;
    std::string val = getName(values[i]);
    if (vars[i] != val) os() << getIndent() << vars[i] << " = " << val << ";\n";
  }
}

void CoIREmitterBase::emitLoopCondReassign(mlir::Operation* op) { emitOp(op); }

void CoIREmitterBase::emitLoopCondRecompute() {
  if (loopContextStack.empty())
    llvm_unreachable("loop backedge outside of a loop");
  auto* condBlock = loopContextStack.back().condBlock;
  if (!condBlock) return;
  for (auto& cOp : condBlock->getOperations()) {
    if (isa<CoIRWhileCondOp>(&cOp)) continue;
    emitLoopCondReassign(&cOp);
  }
}

void CoIREmitterBase::emitBreak(CoIRBreakOp op) {
  emitLoopCarriedAssignments(op.getOperands());
  os() << getIndent() << "break;\n";
}

void CoIREmitterBase::emitContinue(CoIRContinueOp op) {
  emitLoopCarriedAssignments(op.getOperands());
  emitLoopCondRecompute();
  os() << getIndent() << "continue;\n";
}

void CoIREmitterBase::emitSelect(arith::SelectOp op) {
  std::string name = getName(op.getResult());
  os() << getIndent() << emitType(op.getResult().getType()) << " " << name
       << " = " << getName(op.getCondition()) << " ? "
       << getName(op.getTrueValue()) << " : " << getName(op.getFalseValue())
       << ";\n";
}

void CoIREmitterBase::emitTensorLoadElem(TensorLoadElemOp op) {
  std::string name = getName(op.getResult());
  std::string src = getElemAccessName(op.getSource());
  auto tty = cast<TensorType>(op.getSource().getType());
  os() << getIndent() << emitType(op.getResult().getType()) << " " << name
       << " = " << src << "[";
  emitLinearIndex(op.getIndices(), tty, op.getSource());
  os() << "];\n";
}

void CoIREmitterBase::emitTensorStoreElem(TensorStoreElemOp op) {
  std::string dst = getElemAccessName(op.getDest());
  std::string val = getName(op.getValue());
  auto tty = cast<TensorType>(op.getDest().getType());
  os() << getIndent() << dst << "[";
  emitLinearIndex(op.getIndices(), tty, op.getDest());
  os() << "] = " << val << ";\n";
}

// ===== Overridable ops with defaults =====

void CoIREmitterBase::emitWhileOp(mlir::scf::WhileOp op) {
  auto& beforeBlock = op.getBefore().front();
  auto condOp = dyn_cast<mlir::scf::ConditionOp>(beforeBlock.getTerminator());

  for (unsigned i = 0; i < op.getInits().size(); ++i)
    valueNames[beforeBlock.getArgument(i)] = getName(op.getInits()[i]);

  llvm::SmallVector<std::string> iterVarNames;
  for (unsigned i = 0; i < op.getInits().size(); ++i)
    iterVarNames.push_back(getName(op.getInits()[i]));

  for (auto& bodyOp : beforeBlock.getOperations()) {
    if (isa<mlir::scf::ConditionOp>(&bodyOp)) continue;
    emitOp(&bodyOp);
  }

  os() << getIndent() << "while (" << getName(condOp.getCondition()) << ") {\n";
  incIndent();

  auto& afterBlock = op.getAfter().front();
  for (unsigned i = 0; i < condOp.getArgs().size(); ++i)
    valueNames[afterBlock.getArgument(i)] = getName(condOp.getArgs()[i]);

  for (auto& bodyOp : afterBlock.getOperations()) {
    if (auto yieldOp = dyn_cast<mlir::scf::YieldOp>(&bodyOp)) {
      for (unsigned i = 0; i < yieldOp.getNumOperands(); ++i) {
        os() << getIndent() << iterVarNames[i] << " = "
             << getName(yieldOp.getOperand(i)) << ";\n";
        valueNames[beforeBlock.getArgument(i)] = getName(yieldOp.getOperand(i));
      }
      for (auto& bOp : beforeBlock.getOperations()) {
        if (isa<mlir::scf::ConditionOp>(&bOp)) continue;
        emitOp(&bOp);
      }
    } else {
      emitOp(&bodyOp);
    }
  }

  decIndent();
  os() << getIndent() << "}\n";

  for (unsigned i = 0; i < op.getNumResults(); ++i) {
    if (condOp && i < condOp.getArgs().size())
      valueNames[op.getResult(i)] = getName(condOp.getArgs()[i]);
  }
}

void CoIREmitterBase::emitCoIRWhileOp(CoIRWhileOp op) {
  auto& condBlock = op.getCondRegion().front();
  auto condOp = dyn_cast<CoIRWhileCondOp>(condBlock.getTerminator());

  for (unsigned i = 0; i < op.getInits().size(); ++i)
    valueNames[condBlock.getArgument(i)] = getName(op.getInits()[i]);

  llvm::SmallVector<std::string> iterVarNames;
  for (unsigned i = 0; i < op.getInits().size(); ++i)
    iterVarNames.push_back(getName(op.getInits()[i]));

  for (auto& bodyOp : condBlock.getOperations()) {
    if (isa<CoIRWhileCondOp>(&bodyOp)) continue;
    emitOp(&bodyOp);
  }

  os() << getIndent() << "while (" << getName(condOp.getCondition()) << ") {\n";
  incIndent();

  auto& bodyBlock = op.getBodyRegion().front();
  for (unsigned i = 0; i < condOp.getArgs().size(); ++i)
    valueNames[bodyBlock.getArgument(i)] = getName(condOp.getArgs()[i]);

  LoopEmitContext ctx;
  ctx.carriedVars = iterVarNames;
  ctx.condBlock = &condBlock;
  loopContextStack.push_back(std::move(ctx));
  for (auto& bodyOp : bodyBlock.getOperations()) {
    if (auto yieldOp = dyn_cast<YieldOp>(&bodyOp)) {
      emitLoopCarriedAssignments(yieldOp.getOperands());
      emitLoopCondRecompute();
      os() << getIndent() << "continue;\n";
    } else {
      emitOp(&bodyOp);
    }
  }
  loopContextStack.pop_back();

  decIndent();
  os() << getIndent() << "}\n";

  for (unsigned i = 0; i < op.getNumResults(); ++i) {
    if (condOp && i < condOp.getArgs().size())
      valueNames[op.getResult(i)] = getName(condOp.getArgs()[i]);
  }
}

void CoIREmitterBase::emitForeach(ForeachOp op) {
  auto& body = op.getBody();
  auto args = body.front().getArguments();
  auto iterArgs = op.getIterArgs();
  if (args.empty() || args.size() != iterArgs.size() + 1)
    llvm_unreachable("foreach body arguments do not match iter_args");
  std::string iv = getName(args[0]);
  std::string ub = getName(op.getUpperBound());

  llvm::SmallVector<std::string> carriedNames;
  for (unsigned i = 0; i < iterArgs.size(); ++i) {
    std::string iterName = getName(args[i + 1]);
    carriedNames.push_back(iterName);
    os() << getIndent() << "auto " << iterName << " = " << getName(iterArgs[i])
         << ";\n";
  }

  LoopEmitContext ctx;
  ctx.carriedVars = std::move(carriedNames);
  os() << getIndent() << "for (int " << iv << " = 0; " << iv << " < " << ub
       << "; ++" << iv << ") {\n";
  incIndent();
  loopContextStack.push_back(std::move(ctx));
  for (auto& bodyOp : body.front().getOperations()) emitOp(&bodyOp);
  loopContextStack.pop_back();
  decIndent();
  os() << getIndent() << "}\n";

  for (unsigned i = 0; i < op.getResults().size(); ++i)
    valueNames[op.getResult(i)] = getName(args[i + 1]);
}

void CoIREmitterBase::emitYield(YieldOp op) {
  auto* parentOp = op->getParentOp();
  if (auto foreachOp = dyn_cast<ForeachOp>(parentOp)) {
    auto args = foreachOp.getBody().front().getArguments();
    unsigned n = op.getOperands().size();
    if (n + 1 > args.size())
      llvm_unreachable("foreach yield has more operands than iter_args");

    llvm::SmallVector<std::string> iterArgNames;
    llvm::SmallVector<std::string> yieldValNames;
    iterArgNames.reserve(n);
    yieldValNames.reserve(n);
    for (unsigned i = 0; i < n; ++i) {
      iterArgNames.push_back(getName(args[i + 1]));
      yieldValNames.push_back(getName(op.getOperands()[i]));
    }

    // A swap/rotate yield reuses another iter_arg as its source. A plain
    // sequential `a = b; b = a;` would alias (b is overwritten before it is
    // read), so in that case stage every value in a temporary first.
    bool mayAlias = false;
    for (unsigned i = 0; i < n && !mayAlias; ++i)
      for (unsigned j = 0; j < n; ++j)
        if (i != j && yieldValNames[i] == iterArgNames[j]) {
          mayAlias = true;
          break;
        }

    if (!mayAlias) {
      for (unsigned i = 0; i < n; ++i)
        if (iterArgNames[i] != yieldValNames[i])
          os() << getIndent() << iterArgNames[i] << " = " << yieldValNames[i]
               << ";\n";
      return;
    }

    llvm::SmallVector<std::string> tmpNames;
    tmpNames.reserve(n);
    for (unsigned i = 0; i < n; ++i) {
      std::string tmpName = "v" + std::to_string(nextId++);
      os() << getIndent() << "auto " << tmpName << " = " << yieldValNames[i]
           << ";\n";
      tmpNames.push_back(tmpName);
    }
    for (unsigned i = 0; i < n; ++i)
      if (iterArgNames[i] != yieldValNames[i])
        os() << getIndent() << iterArgNames[i] << " = " << tmpNames[i] << ";\n";
  }
}

void CoIREmitterBase::emitTensorAlloc(TensorAllocOp op) {
  if (returnValues.count(op.getResult())) return;

  auto tensorTy = cast<TensorType>(op.getResult().getType());
  std::string name = getName(op.getResult());

  // Memory reuse: buffer is aliased into an SPM at a fixed offset.
  if (op.getReuseOffsetAttr()) {
    // Dynamic offset: use kernel parameter instead of constant.
    if (auto dynArgAttr =
            op->getAttrOfType<mlir::StringAttr>("dyn_offset_arg")) {
      if (!dynSpmEmitted) {
        os() << getIndent()
             << "extern __shared__ unsigned char __dyn_smem[];\n";
        lastSpmName = "__dyn_smem";
        dynSpmEmitted = true;
      }
      std::string offName = dynArgAttr.getValue().str();
      std::string eType = emitElementType(tensorTy.getElementType());
      os() << getIndent() << eType << "* " << name << " = (" << eType
           << "*)((unsigned char*)" << lastSpmName << " + " << offName
           << ");\n";
      return;
    }
    // Static offset.
    if (lastSpmName.empty()) {
      if (auto spmSizeAttr = op->getAttrOfType<mlir::IntegerAttr>("spm_size")) {
        int64_t spmBytes = spmSizeAttr.getInt();
        std::string qualifier = getAllocQualifier(tensorTy);
        lastSpmName = "__spm_" + std::to_string(nextId++);
        int align = needsTMAAlignment(tensorTy) ? 128 : 16;
        os() << getIndent() << "alignas(" << align << ") " << qualifier
             << "unsigned char " << lastSpmName << "[" << spmBytes << "];\n";
      }
    }
    int64_t offset = op.getReuseOffset().value_or(0);
    std::string eType = emitElementType(tensorTy.getElementType());
    os() << getIndent() << eType << "* " << name << " = (" << eType
         << "*)((unsigned char*)" << lastSpmName << " + " << offset << ");\n";
    return;
  }

  // SPM backing array (set by spm attr from a kept alloc).
  if (op->hasAttr("spm")) {
    int64_t totalBytes = 1;
    for (auto d : tensorTy.getShape()) totalBytes *= d;
    int64_t elemBits = tensorTy.getElementType().getIntOrFloatBitWidth();
    totalBytes *= (elemBits / 8);
    std::string qualifier = getAllocQualifier(tensorTy);
    int align = needsTMAAlignment(tensorTy) ? 128 : 16;
    os() << getIndent() << "alignas(" << align << ") " << qualifier
         << "unsigned char " << name << "[" << totalBytes << "];\n";
    lastSpmName = name;
    return;
  }

  // Dynamic shared memory: emit extern __shared__ with pointer arithmetic.
  if (tensorTy.hasDynamicShape() && tensorTy.getMemorySpace() == 1 /*shared*/) {
    std::string eType = emitElementType(tensorTy.getElementType());
    os() << getIndent() << "extern __shared__ unsigned char __dyn_smem[];\n";
    os() << getIndent() << eType << "* " << name << " = (" << eType
         << "*)__dyn_smem;\n";
    return;
  }

  int64_t totalElems = 1;
  for (auto d : tensorTy.getShape()) totalElems *= d;

  std::string qualifier = getAllocQualifier(tensorTy);
  if (needsTMAAlignment(tensorTy)) {
    int64_t totalBytes =
        totalElems * (tensorTy.getElementType().getIntOrFloatBitWidth() / 8);
    os() << getIndent() << "alignas(128) " << qualifier << "unsigned char "
         << name << "_storage[" << totalBytes << "];\n";
    os() << getIndent() << emitElementType(tensorTy.getElementType()) << "* "
         << name << " = (" << emitElementType(tensorTy.getElementType())
         << "*)(" << name << "_storage);\n";
  } else {
    os() << getIndent() << qualifier
         << emitElementType(tensorTy.getElementType()) << " " << name << "["
         << totalElems << "];\n";
  }
}

void CoIREmitterBase::emitTensorTile(TensorTileOp op) {
  std::string base = getName(op.getSource());
  std::string name = getName(op.getResult());
  auto tty = cast<TensorType>(op.getSource().getType());
  os() << getIndent() << "auto* " << name << " = &" << base << "[";
  emitLinearIndex(op.getIndices(), tty, op.getSource());
  os() << "];\n";
}

void CoIREmitterBase::emitTensorBindDims(TensorBindDimsOp op) {
  // bind_dims is a pure SSA annotation -- no code to emit.
  // Alias the source name so downstream uses resolve correctly.
  valueNames[op.getResult()] = getName(op.getSource());
}

// ===== Fallback =====

void CoIREmitterBase::emitOpFallback(Operation* op) {
  os() << getIndent() << "// [unhandled] " << op->getName().getStringRef()
       << "\n";
}

void CoIREmitterBase::emitAsm(AsmOp op) {
  std::string asmStr = op.getTemplateStr().str();
  bool isVolatile = op.getIsVolatile() && *op.getIsVolatile();

  os() << getIndent();
  if (isVolatile)
    os() << "__asm__ __volatile__";
  else
    os() << "__asm__";
  os() << " (\"" << asmStr << "\"";

  auto outConstraints = op.getOutConstraints();
  auto outSymbolicNames = op.getOutSymbolicNames();
  auto outOperands = op.getOutOperands();
  auto inConstraints = op.getInConstraints();
  auto inSymbolicNames = op.getInSymbolicNames();
  auto inOperands = op.getInOperands();
  auto clobbers = op.getClobbers();

  bool hasOuts = !outConstraints.empty();
  bool hasIns = !inConstraints.empty();
  bool hasClobbers = !clobbers.empty();
  bool hasAny = hasOuts || hasIns || hasClobbers;

  if (hasAny) os() << " :";

  // Output operands
  if (hasOuts) {
    for (unsigned i = 0; i < outConstraints.size(); ++i) {
      if (i > 0) os() << ",";
      os() << " ";
      if (i < outSymbolicNames.size()) {
        auto name =
            mlir::cast<mlir::StringAttr>(outSymbolicNames[i]).getValue();
        if (!name.empty()) os() << "[" << name << "] ";
      }
      os() << "\"" << mlir::cast<mlir::StringAttr>(outConstraints[i]).getValue()
           << "\"(" << getName(outOperands[i]) << ")";
    }
  }

  if (hasIns || hasClobbers) os() << " :";

  // Input operands
  if (hasIns) {
    for (unsigned i = 0; i < inConstraints.size(); ++i) {
      if (i > 0) os() << ",";
      os() << " ";
      if (i < inSymbolicNames.size()) {
        auto name = mlir::cast<mlir::StringAttr>(inSymbolicNames[i]).getValue();
        if (!name.empty()) os() << "[" << name << "] ";
      }
      os() << "\"" << mlir::cast<mlir::StringAttr>(inConstraints[i]).getValue()
           << "\"(" << getName(inOperands[i]) << ")";
    }
  }

  if (hasClobbers) os() << " :";

  // Clobbers
  if (hasClobbers) {
    for (unsigned i = 0; i < clobbers.size(); ++i) {
      if (i > 0) os() << ",";
      os() << " \"" << mlir::cast<mlir::StringAttr>(clobbers[i]).getValue()
           << "\"";
    }
  }

  os() << ");\n";

  // Map asm result values to output operand names so that subsequent
  // uses (e.g. return) refer to the correct variable names.
  for (unsigned i = 0; i < outOperands.size() && i < op->getNumResults(); ++i)
    valueNames[op->getResult(i)] = getName(outOperands[i]);
}

// ===== Alloc qualifier hooks =====

std::string CoIREmitterBase::getAllocQualifier(TensorType tty) {
  return tty.getMemorySpace() == 1 ? "__shared__ " : "";
}

bool CoIREmitterBase::needsTMAAlignment(TensorType /*tty*/) { return false; }
