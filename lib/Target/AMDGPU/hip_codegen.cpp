#include "hip_codegen.hpp"
#include "ast.hpp"
#include "codegen.hpp"
#include "context.hpp"
#include "hip_dma_plan.hpp"
#include "options.hpp"
#include "spanned_offset.hpp"
#include "types.hpp"

#include "choreo_header.inc"
#include "choreo_types_header.inc"
#include "choreo_vec_header.inc"

#include <cassert>
#include <filesystem>
#include <fstream>

using namespace Choreo;
using namespace Choreo::HIP;

// ============================================================================
// Line directive support
// ============================================================================

bool HIPCodeGen::ShouldEmitLineDirective(AST::Node& n) const {
  return isa<AST::WithBlock>(&n) || isa<AST::ForeachBlock>(&n) ||
         isa<AST::InThreadsBlock>(&n) || isa<AST::IfElseBlock>(&n) ||
         isa<AST::WhileBlock>(&n) || isa<AST::Assignment>(&n) ||
         isa<AST::ParallelBy>(&n) || isa<AST::DMA>(&n) || isa<AST::Wait>(&n) ||
         isa<AST::Trigger>(&n) || isa<AST::Break>(&n) ||
         isa<AST::Continue>(&n) || isa<AST::Rotate>(&n) ||
         isa<AST::Synchronize>(&n) || isa<AST::Call>(&n) ||
         isa<AST::VectorMemory>(&n) || isa<AST::NamedVariableDecl>(&n) ||
         isa<AST::Return>(&n);
}

void HIPCodeGen::EmitLineDirective(AST::Node& n) {
  if (!EnableLineDirective() || !ShouldEmitLineDirective(n)) return;

  auto loc = n.LOC();
  if (loc.begin.line <= 0) return;

  auto file = ResolveDebugLinePath(loc, CCtx().GetDebugLinePathMode());
  if (file.empty()) return;

  auto& line_state = IsHost() ? host_line_state : device_line_state;
  if (line_state.valid && line_state.line == loc.begin.line &&
      line_state.file == file)
    return;

  auto& os = IsHost() ? hs : ds;
  os << "#line " << loc.begin.line << " \"" << EscapeLinePathForDirective(file)
     << "\"\n";

  line_state.line = loc.begin.line;
  line_state.file = file;
  line_state.valid = true;
}

void HIPCodeGen::ResetLineDirectiveState() {
  host_line_state = {};
  device_line_state = {};
}

// ============================================================================
// Site-level assertion support
// ============================================================================

void HIPCodeGen::BuildSiteAssertionMap() {
  if (CCtx().DisableRuntimeCheck()) return;
  if (fname.empty()) return;

  for (const auto& ar : FCtx(fname).GetAssertions(AssessType::USE_SITE)) {
    if (!ar.enabled || !ar.EmitTarget()) continue;
    if (ar.emit_position == AssertionEmitPosition::BEFORE_NODE)
      pre_site_assertions[ar.EmitTarget()].push_back(ar);
    else
      post_site_assertions[ar.EmitTarget()].push_back(ar);
  }
}

void HIPCodeGen::EmitPreSiteAssertions(AST::Node& n) {
  if (CCtx().DisableRuntimeCheck()) return;
  auto it = pre_site_assertions.find(&n);
  if (it == pre_site_assertions.end()) return;

  for (const auto& ar : it->second) {
    IndStream() << "choreo::choreo_assert(" << ValueSTR(ar.expr, true) << ", \""
                << ar.message << ", " << ar.loc << "\");\n";
  }
}

void HIPCodeGen::EmitPostSiteAssertions(AST::Node& n) {
  if (CCtx().DisableRuntimeCheck()) return;
  auto it = post_site_assertions.find(&n);
  if (it == post_site_assertions.end()) return;

  for (const auto& ar : it->second) {
    IndStream() << "choreo::choreo_assert(" << ValueSTR(ar.expr, true) << ", \""
                << ar.message << ", " << ar.loc << "\");\n";
  }
}

// ============================================================================
// BeforeVisitImpl / InMidVisitImpl / AfterVisitImpl
// ============================================================================

bool HIPCodeGen::BeforeVisitImpl(AST::Node& n) {
  EmitPreSiteAssertions(n);
  EmitLineDirective(n);

  if (isa<AST::Program>(&n)) {
    EmitFixedHostHead();
    EmitFixedDeviceHead();
    ssm.EnterScope();
    levels.push(ParallelLevel::NONE);
    cooperative_stack_.push(false);
  } else if (isa<AST::ChoreoFunction>(&n)) {
    ResetChoreoFunctionStates();
    BuildSiteAssertionMap();
    device_fn = "__choreo_device_" + fname;
    fty = cast<FunctionType>(GetSymbolType(fname));
    ssm.EnterScope();
    levels.push(ParallelLevel::SEQ);
    cooperative_stack_.push(false);
  } else if (auto pb = dyn_cast<AST::ParallelBy>(&n)) {
    levels.push(pb->GetLevel());
    cooperative_stack_.push(pb->IsCooperative());
    bool is_outer = pb->IsOuter();
    if (is_outer) {
      parallel_idx += 1;
      cur_pb = pb;
      if (cgi.GetFunctionTrait(fname).multiple_parallelby)
        device_fn = "__choreo_device_" + fname + std::to_string(parallel_idx);
    }
  } else if (isa<AST::WithBlock>(&n)) {
    IndStream() << "{\n";
    IncrIndent();
  } else if (isa<AST::ForeachBlock>(&n)) {
    // handled in Visit
  }
  if (isa<AST::IfElseBlock>(&n) || isa<AST::NamedVariableDecl>(&n)) {
    emit_call = false;
  }
  return true;
}

bool HIPCodeGen::InMidVisitImpl(AST::Node& n) {
  if (auto ie = dyn_cast<AST::IfElseBlock>(&n)) {
    if (!ie->HasElse()) return true;
    DecrIndent();
    IndStream() << "} else {\n";
    IncrIndent();
  }
  return true;
}

bool HIPCodeGen::AfterVisitImpl(AST::Node& n) {
  EmitPostSiteAssertions(n);

  if (isa<AST::Program>(&n)) {
    ssm.LeaveScope();
    switch (CCtx().GetOutputKind()) {
    case OutputKind::TargetSourceCode:
    case OutputKind::DeviceSourceOnly: EmitSource(); break;
    case OutputKind::TargetModule:
    case OutputKind::TargetExecutable:
      if (!CompileWithScript(CCtx().GetOutputKind() == OutputKind::TargetModule
                                 ? "--compile-module"
                                 : "--compile-link")) {
        error_count++;
        return false;
      }
      break;
    case OutputKind::ShellScript: EmitScript(outs()); break;
    default:
      choreo_unreachable("outputkind: " + STR(CCtx().GetOutputKind()) +
                         " is not supported by amdgpu target.");
    }
  } else if (isa<AST::ChoreoFunction>(&n)) {
    ssm.LeaveScope();
    levels.pop();
    cooperative_stack_.pop();
    // ds: device kernel. hs: target launch entry (__hetero_* shim for hetero).
    code_segments.back() +=
        WrapDeviceCodeInNamespace(ds.str(), CCtx().GetDeviceNamespace()) +
        hs.str();
    ds.str("");
    hs.str("");
    return_stream.str("");
  } else if (auto pb = dyn_cast<AST::ParallelBy>(&n)) {
    levels.pop();
    cooperative_stack_.pop();
    if (pb->IsOuter()) {
      cur_pb = nullptr;
      DecrDeviceIndent();
      ds << d_indent << "}\n";

      hs << h_indent << "(void)hipDeviceSynchronize();\n";
      hs << h_indent << "choreo::verify_device_status();\n";

      for (auto& item : GetChoreoFuncIns(updating_cgi)) {
        if (auto sty = dyn_cast<SpannedType>(item.type)) {
          if (item.attr != ParamAttr::GLOBAL_INPUT && item.IsReference()) {
            auto oname = UnScopedName(item.name);
            hs << h_indent << "choreo::abend_true(hipMemcpy(" << oname
               << ".data(), " << oname << "__device, " << UnScopedSizeExpr(*sty)
               << ", hipMemcpyDeviceToHost));\n";
          }
        }
      }
    }
  } else if (isa<AST::WithBlock>(&n)) {
    DecrIndent();
    IndStream() << "}\n";
  } else if (isa<AST::IfElseBlock>(&n)) {
    DecrIndent();
    IndStream() << "}\n";
    emit_call = true;
  } else if (isa<AST::NamedVariableDecl>(&n)) {
    emit_call = true;
  } else if (auto fb = dyn_cast<AST::ForeachBlock>(&n)) {
    const auto& ranges = fb->GetRangeNodes();
    for (int j = ranges->Count() - 1; j >= 0; --j) {
      auto rng = cast<AST::RangeExpr>(ranges->ValueAt(j));

      if (IsActualBoundedIntegerType(rng->GetIV()->GetType())) {
        // Scalar canonicalized `foreach __iv_a = a(..)` or explicit local
        // `foreach c = a(..)`: the prologue emitted the loop directly over
        // the iteration variable, so close it here (no matcher reset).
        DecrIndent();
        IndStream() << "}\n";
        continue;
      }

      auto cname = rng->GetRVName();
      auto ivs = within_map.at(InScopeName(cname));
      for (auto iv_itr = ivs.rbegin(); iv_itr != ivs.rend(); ++iv_itr) {
        DecrIndent();
        IndStream() << "}\n";
        IndStream() << SSMName(*iv_itr, IsHost()) << " = 0;\n";
      }
    }
  } else if (isa<AST::WhileBlock>(&n)) {
    DecrIndent();
    IndStream() << "}\n";
  } else if (auto it = dyn_cast<AST::InThreadsBlock>(&n)) {
    DecrDeviceIndent();
    if (!it->stmts->None()) {
      ds << d_indent << "} // end inthreads";
      if (!it->async && it->outer) ds << "\n" << d_indent << "__syncthreads();";
      ds << "\n";
    }
  }
  return true;
}

// ============================================================================
// Visit methods
// ============================================================================

bool HIPCodeGen::Visit(AST::ParamList& n) {
  int index = 0;
  for (auto param : n.values) {
    auto ty = GetSymbolType(param->sym->name);
    if (isa<StreamType>(ty)) continue;
    SSTab().DefineSymbol(param->sym->name, ty);
    updating_cgi.AddSymbolDetail(fname, {InScopeName(param->sym->name),
                                         param->GetType(), param->pass_by_ref,
                                         index++, param->GetAttr()});
  }
  return true;
}
bool HIPCodeGen::Visit(AST::WithIn& n) {
  TraceEachVisit(n);

  const bool has_scalar_matcher =
      n.with && n.GetMatchers().size() == 1 &&
      IsActualBoundedIntegerType(
          cast<AST::Identifier>(n.GetMatchers()[0])->GetType());

  if (n.with)
    ssm.MapDeviceSymbol(InScopeName(n.with->name), "__iv_" + n.with->name);

  // A single-matcher `with` source (e.g. the desugared `foreach j in [N]`)
  // is scalar: keep the source mapped to its canonical `__iv_<source>` IV and
  // skip the synthetic matcher initializer; the foreach emits the loop
  // directly over `__iv_<source>`. Keep a zero-valued declaration for
  // pre-loop prologue statements (e.g. double-buffer prologues that read
  // the first tile before the loop starts); the foreach header shadows it.
  if (has_scalar_matcher) {
    const std::string iv_name = "__iv_" + n.with->name;
    if (IsHost()) {
      hs << h_indent << "int " << iv_name << " = 0;\n";
      updating_cgi.AddSymbolDetail(fname, {InScopeName(n.with->name),
                                           n.with->GetType(), true, -1,
                                           ParamAttr::NONE, "", true});
    } else {
      ds << d_indent << "int " << iv_name << " = 0;\n";
    }
    return true;
  }

  for (auto& v : n.GetMatchers()) {
    auto id = cast<AST::Identifier>(v);
    ssm.RemapDeviceSymbol(InScopeName(id->name), "__iv_" + id->name);
    ssm.RemapHostSymbol(InScopeName(id->name), "__iv_" + id->name);
    if (IsHost())
      hs << h_indent << "int __iv_" << id->name << " = 0;\n";
    else
      ds << d_indent << "int __iv_" << id->name << " = 0;\n";
  }
  return true;
}
bool HIPCodeGen::Visit(AST::WhereBind&) { return true; }
bool HIPCodeGen::Visit(AST::WithBlock&) { return true; }

bool HIPCodeGen::Visit(AST::MMA&) {
  choreo_unreachable("MMA is not yet supported by the HIP target.");
  return false;
}

bool HIPCodeGen::Visit(AST::Trigger& n) {
  TraceEachVisit(n);

  auto EmitDeviceEventTrigger = [&](auto fty, auto f, auto expr,
                                    bool is_array_ref) {
    auto ety_sto = [&]() {
      if (auto ea = dyn_cast<EventArrayType>(fty)) return ea->GetStorage();
      return cast<EventType>(fty)->GetStorage();
    }();
    switch (ety_sto) {
    case Storage::GLOBAL:
      ds << d_indent << "__threadfence();\n";
      [[fallthrough]];
    case Storage::SHARED:
    case Storage::LOCAL:
      if (auto ea = dyn_cast<EventArrayType>(fty)) {
        if (is_array_ref) {
          size_t lvl = AST::GetSubScriptLevel(*expr);
          auto bid = AST::GetArrayBaseSymbol(*expr);
          auto bty =
              cast<EventArrayType>(GetSymbolType(UnScopedName(bid->name)));
          GenerateSubscriptions(ds, d_indent + ExprSTR(f, false), " = true;\n",
                                bty->RemainderDimensions(lvl));
        } else
          GenerateSubscriptions(ds, d_indent + ExprSTR(f, false), " = true;\n",
                                ea->RemainderDimensions(0));
      } else {
        if (is_array_ref) {
          size_t lvl = AST::GetSubScriptLevel(*expr);
          auto bid = AST::GetArrayBaseSymbol(*expr);
          auto bty =
              cast<EventArrayType>(GetSymbolType(UnScopedName(bid->name)));
          GenerateSubscriptions(ds, d_indent + ExprSTR(f, false), " = true;\n",
                                bty->RemainderDimensions(lvl));
        } else
          ds << d_indent << ExprSTR(f, false) << " = true;\n";
      }
      break;
    default:
      choreo_unreachable("unsupported event storage '" + STR(ety_sto) +
                         "' to trigger.");
    }
  };

  for (auto& f : n.GetEvents()) {
    auto expr = cast<AST::Expr>(f);
    bool is_array_ref = (expr->op == Op::ElemOf);
    assert(IsSymbolOrArrayRef(*f) &&
           "expect either symbol or array reference.");
    auto fty = is_array_ref
                   ? GetSymbolType(AST::GetArrayBaseSymbol(*expr)->name)
                   : NodeType(*f);
    if (auto ety = dyn_cast<EventArrayType>(fty)) {
      if (IsHost()) {
        assert(ety->GetStorage() == Storage::GLOBAL);
        hs << h_indent << "choreo::abend_true(hipMemset(&" << ExprSTR(f, true)
           << ", 1, " << ety->ElemCount() << "));\n";
      } else {
        EmitDeviceEventTrigger(fty, f, expr, is_array_ref);
      }
    } else if (auto ety = dyn_cast<EventType>(fty)) {
      if (IsHost()) {
        assert(ety->GetStorage() == Storage::GLOBAL);
        hs << h_indent << "choreo::abend_true(hipMemset(&" << ExprSTR(f, true)
           << ", 1, 1));\n";
      } else {
        EmitDeviceEventTrigger(fty, f, expr, is_array_ref);
      }
    }
  }
  return true;
}

bool HIPCodeGen::Visit(AST::Rotate& n) {
  TraceEachVisit(n);
  auto& os = IsHost() ? hs : ds;
  auto& indent = IsHost() ? h_indent : d_indent;
  auto& ids = n.GetIds();
  auto Sym = [&](size_t i) {
    auto name = cast<AST::Identifier>(ids[i])->name;
    return SSMName(InScopeNameForRef(name), IsHost());
  };
  if (ids.size() == 2) {
    os << indent << "{ auto __tmp = " << Sym(0) << "; " << Sym(0) << " = "
       << Sym(1) << "; " << Sym(1) << " = __tmp; }\n";
  } else {
    os << indent << "{ auto __tmp = " << Sym(0) << ";\n";
    for (size_t i = 0; i + 1 < ids.size(); ++i)
      os << indent << "  " << Sym(i) << " = " << Sym(i + 1) << ";\n";
    os << indent << "  " << Sym(ids.size() - 1) << " = __tmp; }\n";
  }
  return true;
}

bool HIPCodeGen::Visit(AST::Yield& n) {
  TraceEachVisit(n);
  IndStream() << "return;\n";
  return true;
}

bool HIPCodeGen::Visit(AST::Break& n) {
  TraceEachVisit(n);
  IndStream() << "break;\n";
  return true;
}

bool HIPCodeGen::Visit(AST::AsmStmt& n) {
  TraceEachVisit(n);

  auto& tgt = CCtx().GetTarget();

  // Collect operands that need temp variables because they are not
  // simple C variable names (e.g., array accesses).  GCC extended
  // asm requires lvalue variable names, so we auto-lower non-
  // Identifier expressions through temporaries.
  struct TempOp {
    AST::ptr<AST::AsmOperand> op;
    std::string tempName;
    bool isOutput;    // in output operand list
    bool isReadWrite; // "+" constraint prefix
  };
  std::vector<TempOp> tempOps;

  auto CollectTemps = [&](AST::ptr<AST::AsmOperand>& op, bool isOutput) {
    if (!op->expression->GetSymbol()) {
      TempOp t;
      t.op = op;
      t.tempName = SymbolTable::GetAnonName();
      t.isOutput = isOutput;
      t.isReadWrite = !op->constraint.empty() && op->constraint[0] == '+';
      tempOps.push_back(t);
    }
  };

  for (auto& op : n.outputOperands) CollectTemps(op, true);
  for (auto& op : n.inputOperands) CollectTemps(op, false);

  // Emit compiler barrier before volatile asm
  if (n.isVolatile) IndStream() << "asm volatile(\"\" ::: \"memory\");\n";

  // Emit temp variable declarations with copy-in from the expression.
  for (auto& t : tempOps) {
    IndStream() << "auto " << t.tempName << " = "
                << ExprSTR(t.op->expression, false) << ";\n";
  }

  // Helper: get the C variable name to use for an operand.
  auto OpName = [&](AST::ptr<AST::AsmOperand>& op) -> std::string {
    for (auto& t : tempOps)
      if (t.op == op) return t.tempName;
    return tgt.LowerAsmOperand(ExprSTR(op->expression, false));
  };

  IndStream() << (n.isVolatile ? "asm volatile(" : "asm(");
  IndStream() << "\"" << n.templateStr << "\"";

  bool hasOutputs = !n.outputOperands.empty();
  bool hasInputs = !n.inputOperands.empty();
  bool hasClobbers = !n.clobbers.empty();
  bool hasAny = hasOutputs || hasInputs || hasClobbers;

  // Output operands (first colon section)
  if (hasAny) {
    IndStream() << "\n    :";
    if (hasOutputs) {
      IndStream() << " ";
      bool first = true;
      for (auto& op : n.outputOperands) {
        if (!first) IndStream() << ",\n      ";
        first = false;
        if (!op->symbolicName.empty())
          IndStream() << "[" << op->symbolicName << "] ";
        IndStream() << "\"" << op->constraint << "\"(" << OpName(op) << ")";
      }
    }
  }

  // Input operands (second colon section)
  if (hasInputs || hasClobbers) {
    IndStream() << "\n    :";
    if (hasInputs) {
      IndStream() << " ";
      bool first = true;
      for (auto& op : n.inputOperands) {
        if (!first) IndStream() << ",\n      ";
        first = false;
        if (!op->symbolicName.empty())
          IndStream() << "[" << op->symbolicName << "] ";
        IndStream() << "\"" << op->constraint << "\"(" << OpName(op) << ")";
      }
    }
  }

  // Clobbers (third colon section)
  if (hasClobbers) {
    IndStream() << "\n    : ";
    bool first = true;
    for (auto& c : n.clobbers) {
      if (!first) IndStream() << ", ";
      first = false;
      IndStream() << "\"" << c << "\"";
    }
  }

  IndStream() << ");\n";

  // Write back temps for output and read-write operands.
  for (auto& t : tempOps) {
    if (t.isOutput) {
      IndStream() << ExprSTR(t.op->expression, false) << " = " << t.tempName
                  << ";\n";
    }
  }

  // Emit compiler barrier after volatile asm
  if (n.isVolatile) IndStream() << "asm volatile(\"\" ::: \"memory\");\n";

  return true;
}

bool HIPCodeGen::Visit(AST::Continue& n) {
  TraceEachVisit(n);
  IndStream() << "continue;\n";
  return true;
}

bool HIPCodeGen::Visit(AST::NamedTypeDecl& n) {
  TraceEachVisit(n);
  auto nty = NodeType(n);
  auto sym = n.name_str;
  SSTab().DefineSymbol(sym, nty);
  auto sname = InScopeName(sym);
  if (!FCtx(fname).HasSymbolValues(sname))
    updating_cgi.AddSymbolDetail(fname, {sname, GetSymbolType(sym), false});

  if (auto mty = dyn_cast<MDSpanType>(nty)) {
    if (mty->Dims() <= 1 && mty->HasSufficientInfo()) {
      IndStream() << "int " << sym << " = "
                  << ValueSTR(mty->GetShape().ValueAt(0)) << ";\n";
    }
  }
  return true;
}

bool HIPCodeGen::Visit(AST::CppSourceCode& n) {
  TraceEachVisit(n);
  if (n.kind == AST::CppSourceCode::Inline) {
    Stream() << n.GetCode();
  } else if (Level() == ParallelLevel::NONE) {
    code_segments.push_back(n.GetCode());
  } else {
    Stream() << Indent() << n.code << "\n";
  }
  return true;
}

bool HIPCodeGen::Visit(AST::Synchronize& n) {
  TraceEachVisit(n);
  switch (n.Resource()) {
  case Storage::GLOBAL:
    hs << h_indent << "(void)hipDeviceSynchronize();\n";
    hs << h_indent << "choreo::verify_device_status();\n";
    break;
  case Storage::SHARED: ds << d_indent << "__syncthreads();\n"; break;
  case Storage::LOCAL: ds << d_indent << "__threadfence_block();\n"; break;
  default:
    choreo_unreachable(
        "unsupported synchronization type: " + STR(n.Resource()) + ".");
  }
  return true;
}

bool HIPCodeGen::Visit(AST::Barrier& n) {
  TraceEachVisit(n);

  switch (n.GetLevel()) {
  case ParallelLevel::THREAD:
    ds << d_indent << "__builtin_amdgcn_wave_barrier();\n";
    break;
  case ParallelLevel::GROUP:
    ds << d_indent << "__builtin_amdgcn_wave_barrier();\n";
    break;
  case ParallelLevel::BLOCK:
    if (!cooperative_stack_.empty() && cooperative_stack_.top()) {
      ds << d_indent << "cooperative_groups::this_grid().sync();\n";
    } else {
      ds << d_indent << "__syncthreads();\n";
    }
    break;
  default:
    choreo_unreachable("unsupported barrier level: " + STR(n.GetLevel()) + ".");
  }

  return true;
}

bool HIPCodeGen::Visit(AST::Fence& n) {
  TraceEachVisit(n);

  // GPU fences always cover shared+global; visibility distinguishes the scope.
  bool cta_scope;
  switch (n.GetVisibility()) {
  case ParallelLevel::THREAD:
  case ParallelLevel::GROUP:
  case ParallelLevel::GROUPx4:
    // Fence within CTA: shared + global memory.
    cta_scope = true;
    break;
  case ParallelLevel::BLOCK:
  case ParallelLevel::DEVICE:
    // Fence device-wide: global memory.
    cta_scope = false;
    break;
  default:
    choreo_unreachable(
        "unsupported fence visibility: " + STR(n.GetVisibility()) + ".");
  }

  // AMDGPU fences support directional ordering via __builtin_amdgcn_fence:
  // release publishes prior stores, acquire orders subsequent loads, acq_rel
  // keeps the historical full __threadfence* forms, and seq_cst (the target
  // default) is the sequentially-consistent fence.
  switch (n.GetOrder()) {
  case FenceOrder::RELEASE:
    ds << d_indent << "__builtin_amdgcn_fence(__ATOMIC_RELEASE, \""
       << (cta_scope ? "workgroup" : "agent") << "\");\n";
    break;
  case FenceOrder::ACQUIRE:
    ds << d_indent << "__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \""
       << (cta_scope ? "workgroup" : "agent") << "\");\n";
    break;
  case FenceOrder::ACQ_REL:
    ds << d_indent
       << (cta_scope ? "__threadfence_block();\n" : "__threadfence();\n");
    break;
  case FenceOrder::SEQ_CST:
    ds << d_indent << "__builtin_amdgcn_fence(__ATOMIC_SEQ_CST, \""
       << (cta_scope ? "workgroup" : "agent") << "\");\n";
    break;
  default:
    choreo_unreachable("unsupported fence order: " + STR(n.GetOrder()) + ".");
  }

  return true;
}

bool HIPCodeGen::Visit(AST::Wait& n) {
  TraceEachVisit(n);

  if (NeedLevelPred()) {
    ds << d_indent << LevelPred(Level()) << "{\n";
    IncrDeviceIndent();
  }

  for (auto& f : n.GetTargets()) {
    auto expr = cast<AST::Expr>(f);
    bool is_array_ref = (expr->op == Op::ElemOf);
    auto fty = is_array_ref
                   ? GetSymbolType(AST::GetArrayBaseSymbol(*expr)->name)
                   : NodeType(*f);
    if (isa<FutureType>(fty)) {
      assert(!IsHost());
      ds << d_indent << "while (!" << ExprSTR(f, false) << ") { /* spin */ }\n";
    } else if (auto ety = dyn_cast<EventArrayType>(fty)) {
      if (IsHost())
        choreo_unreachable("yet to support: wait global event in host.");
      switch (ety->GetStorage()) {
      case Storage::GLOBAL:
      case Storage::SHARED:
      case Storage::LOCAL: {
        ds << d_indent << "while (";
        if (is_array_ref) {
          size_t lvl = AST::GetSubScriptLevel(*expr);
          auto bid = AST::GetArrayBaseSymbol(*expr);
          auto bty =
              cast<EventArrayType>(GetSymbolType(UnScopedName(bid->name)));
          GenerateSubscriptions(ds, "!" + ExprSTR(f, false), " || ",
                                bty->RemainderDimensions(lvl));
        } else
          GenerateSubscriptions(ds, "!" + ExprSTR(f, false), " || ",
                                ety->RemainderDimensions(0));
        ds << "false) continue;\n";
        if (is_array_ref) {
          size_t lvl = AST::GetSubScriptLevel(*expr);
          auto bid = AST::GetArrayBaseSymbol(*expr);
          auto bty =
              cast<EventArrayType>(GetSymbolType(UnScopedName(bid->name)));
          GenerateSubscriptions(ds, d_indent + ExprSTR(f, false), " = false;\n",
                                bty->RemainderDimensions(lvl));
        } else
          GenerateSubscriptions(ds, d_indent + ExprSTR(f, false), " = false;\n",
                                ety->RemainderDimensions(0));
      } break;
      default:
        choreo_unreachable("unsupported event array storage '" +
                           STR(ety->GetStorage()) + "'.");
      }
    } else if (auto ety = dyn_cast<EventType>(fty)) {
      if (IsHost())
        choreo_unreachable("yet to support: wait global event in host.");
      switch (ety->GetStorage()) {
      case Storage::GLOBAL:
      case Storage::SHARED:
      case Storage::LOCAL: {
        ds << d_indent << "while (" << ExprSTR(f, false)
           << " == false) continue; // spinlock\n";
        if (is_array_ref) {
          size_t lvl = AST::GetSubScriptLevel(*expr);
          auto bid = AST::GetArrayBaseSymbol(*expr);
          auto bty =
              cast<EventArrayType>(GetSymbolType(UnScopedName(bid->name)));
          GenerateSubscriptions(ds, d_indent + ExprSTR(f, false), " = false;\n",
                                bty->RemainderDimensions(lvl));
        } else
          ds << d_indent << ExprSTR(f, false) << " = false; // reset event\n";
      } break;
      default:
        choreo_unreachable("unsupported event storage '" +
                           STR(ety->GetStorage()) + "'.");
      }
    }
  }

  if (NeedLevelPred()) {
    DecrDeviceIndent();
    ds << d_indent << "}\n";
    ds << d_indent << "__syncthreads();\n";
  }

  return true;
}

// ============================================================================
// FunctionDecl -- emit host function header, map parameters
// ============================================================================

void HIPCodeGen::EmitHostFuncDecl(std::ostringstream& os) {
  os << HostTypeStringify(*fty->out_ty, true) << " " << fname << "(";
  bool first = true;
  for (auto& item : GetChoreoFuncIns(cgi)) {
    if (!item.IsParameter()) continue;
    if (!first) os << ", ";
    os << HostTypeStringify(*item.type) << " " << UnScopedName(item.name);
    first = false;
  }
  os << ")";
}

void HIPCodeGen::EmitHostRuntimeCheck(const location& func_loc) {
  if (cgi.ParameterCount(fname) == 0) return;
  const bool emit_checks = !CCtx().DisableRuntimeCheck();
  bool has_required_check = false;

  struct Entry {
    size_t para_ordinal;
    size_t dim;
    std::string elem_name;
    bool is_stride;
  };
  std::map<std::string, std::vector<Entry>> ve_entries_map;

  size_t host_pindex = 0;
  for (const auto& item : GetChoreoFuncIns(cgi)) {
    assert((int)host_pindex == item.p_index);
    auto name = UnScopedName(item.name);
    if (auto sty = dyn_cast<SpannedType>(item.type)) {
      size_t dim_count = 0;
      for (auto vi : sty->GetShape().Value()) {
        auto elem_name = name + ".shape()[" + std::to_string(dim_count) + "]";
        if (auto vale = VIInt(vi)) {
          has_required_check = true;
          if (emit_checks) {
            hs << h_indent << "choreo::runtime_check(" << elem_name
               << " == " << *vale;
            hs << ", \"shape inconsistent on the " << Ordinal(host_pindex + 1)
               << " parameter (\'" << name << "\', dim: " << dim_count
               << "): expect: " << *vale << ", but got \" + std::to_string("
               << elem_name << ") + \".\");\n";
          }
        } else if (auto vale = VISym(vi))
          ve_entries_map[*vale].push_back(
              {host_pindex + 1, dim_count, elem_name, false});
        dim_count++;
      }
      size_t stride_count = 0;
      for (auto vi : sty->GetStrides()) {
        if (auto vale = VISym(vi)) {
          bool shape_symbol = false;
          for (auto si : sty->GetShape().Value())
            if (auto ssym = VISym(si); ssym && *ssym == *vale) {
              shape_symbol = true;
              break;
            }
          // Dense spans derive outer strides from extent symbols. Those are
          // already covered by the shape checks; only check explicit stride
          // symbols that are independent of this span's own shape.
          if (!shape_symbol)
            ve_entries_map[*vale].push_back(
                {host_pindex + 1, stride_count,
                 name + ".stride()[" + std::to_string(stride_count) + "]",
                 true});
        }
        stride_count++;
      }
    }
    host_pindex++;
  }

  for (const auto& [_, entries] : ve_entries_map) {
    for (size_t i = 1; i < entries.size(); ++i) {
      auto& entry0 = entries[i - 1];
      auto& entry1 = entries[i];
      has_required_check = true;
      if (emit_checks) {
        hs << h_indent << "choreo::runtime_check(" << entry0.elem_name
           << " == " << entry1.elem_name;
        if (!entry0.is_stride && !entry1.is_stride) {
          hs << ", \"The shapes of the " << Ordinal(entry0.para_ordinal)
             << " parameter (dim: " << entry0.dim << ") and the "
             << Ordinal(entry1.para_ordinal)
             << " parameter (dim: " << entry1.dim
             << ") are inconsistent.\");\n";
        } else if (entry0.is_stride && entry1.is_stride) {
          hs << ", \"The strides of the " << Ordinal(entry0.para_ordinal)
             << " parameter (dim: " << entry0.dim << ") and the "
             << Ordinal(entry1.para_ordinal)
             << " parameter (dim: " << entry1.dim
             << ") are inconsistent.\");\n";
        } else {
          hs << ", \"The shape and stride of the "
             << Ordinal(entry0.para_ordinal)
             << " parameter (dim: " << entry0.dim << ") and the "
             << Ordinal(entry1.para_ordinal)
             << " parameter (dim: " << entry1.dim
             << ") are inconsistent.\");\n";
        }
      }
    }
  }

  if (emit_checks) hs << "\n";

  for (const auto& rc : FCtx(fname).GetRtChecks()) {
    has_required_check = true;
    if (emit_checks) {
      hs << h_indent << "choreo::runtime_check(" << ValueSTR(sbe::sym(rc.lhs))
         << " " << rc.op << " " << ValueSTR(sbe::sym(rc.rhs)) << ", \""
         << rc.message << ", " << rc.loc << "\");\n";
    }
  }

  for (const auto& ar : FCtx(fname).GetAssertions(AssessType::ENTRY)) {
    if (!ar.enabled) continue;
    has_required_check = true;
    if (emit_checks) {
      hs << h_indent << "choreo::runtime_check(" << ValueSTR(ar.expr, true)
         << ", \"" << ar.message << ", " << ar.loc << "\");\n";
    }
  }
  if (!emit_checks && has_required_check)
    ReportSkippedRuntimeCheck(
        func_loc,
        "host parameter shape or consistency runtime checks are required");
}

bool HIPCodeGen::Visit(AST::FunctionDecl& n) {
  TraceEachVisit(n);
  assert(n.name == fname && "inconsistent function names.");
  assert(isa<FunctionType>(n.GetType()) && "unexpected type.");

  auto HandleSymDims = [this](const ptr<SpannedType>& sty,
                              const std::string& hp_name, size_t hp_index) {
    size_t dim_index = 0;
    for (auto vi : sty->GetShape().Value()) {
      if (auto vale = VISym(vi)) {
        auto dim_expr = hp_name + ".shape()[" + std::to_string(dim_index) + "]";
        if (symbolic_dimensions.count(*vale) == 0) {
          symbolic_dimensions[*vale] = {dim_expr, hp_index, dim_index};
          ssm.MapDeviceSymbolIfNotExist(*vale, UnScopedName(*vale));
        }
      }
      dim_index++;
    }
    size_t stride_index = 0;
    for (auto vi : sty->GetStrides()) {
      if (auto vale = VISym(vi)) {
        auto stride_expr =
            hp_name + ".stride()[" + std::to_string(stride_index) + "]";
        if (symbolic_dimensions.count(*vale) == 0) {
          symbolic_dimensions[*vale] = {stride_expr, hp_index, stride_index};
          ssm.MapDeviceSymbolIfNotExist(*vale, UnScopedName(*vale));
        }
      }
      stride_index++;
    }
  };

  size_t host_pindex = 0;
  for (auto& item : GetChoreoFuncIns(cgi)) {
    if (item.IsParameter()) {
      item.host_name = UnScopedName(item.name);
      if (auto sty = dyn_cast<SpannedType>(item.type)) {
        ssm.MapHostSymbol(item.name, item.host_name + ".data()");
        HandleSymDims(sty, item.host_name, host_pindex);
      } else {
        ssm.MapHostSymbol(item.name, item.host_name);
      }
    } else {
      item.host_name = UnScopedName(item.name);
    }
    item.h_name = "args[" + std::to_string(host_pindex) + "]";
    item.h_index = host_pindex;
    host_pindex++;
  }

  if (isa<VoidType>(fty->out_ty)) void_return = true;

  EmitHostFuncDecl(hs);
  hs << " {\n";
  IncrHostIndent();

  for (auto& item : symbolic_dimensions) {
    hs << h_indent << "auto &" << UnScopedName(item.first) << " = "
       << item.second.hsd_expr << ";\n";
    ssm.MapHostSymbol(item.first, UnScopedName(item.first));
  }

  EmitHostRuntimeCheck(n.LOC());

  if (NeedDeviceFunc()) {
    for (auto& item : GetChoreoFuncIns(cgi)) {
      if (auto sty = dyn_cast<SpannedType>(item.type)) {
        if (item.attr == ParamAttr::GLOBAL_INPUT) {
          ssm.MapHostSymbol(item.name + "__device",
                            UnScopedName(item.name) + ".data()");
          continue;
        }
        auto sym = UnScopedName(item.name);
        std::string bts = HIPNameBaseType(sty->ElementType());
        auto buf_sym = sym + "__device";
        hs << h_indent << bts << " * " << buf_sym << " = nullptr;\n";
        hs << h_indent << "choreo::abend_true(hipMalloc(&" << buf_sym << ", "
           << UnScopedSizeExpr(*sty) << "));\n";
        hs << h_indent << "choreo::abend_true(hipMemcpy(" << buf_sym << ", "
           << ssm.HostName(item.name) << ", " << UnScopedSizeExpr(*sty)
           << ", hipMemcpyHostToDevice));\n";
        ssm.MapHostSymbol(item.name + "__device", buf_sym);
      }
    }
  }
  return true;
}

bool HIPCodeGen::Visit(AST::ChoreoFunction& n) {
  TraceEachVisit(n);
  if (void_return) EmitHipFree();
  DecrHostIndent();
  hs << "}\n\n";
  return true;
}

// ============================================================================
// ParallelBy -- emit device kernel + launch
// ============================================================================

bool HIPCodeGen::Visit(AST::ParallelBy& n) {
  TraceEachVisit(n);

  // Map PV names to device expressions for every ParallelBy node (all levels).
  // Use IfNotExist to handle cases where BPV and SubPV(0) share a name.
  std::string dname[] = {"x", "y", "z"};
  switch (n.GetLevel()) {
  case ParallelLevel::BLOCK:
    for (size_t i = 0; i < n.AllSubPVs().size(); ++i)
      ssm.MapDeviceSymbolIfNotExist(InScopeName(n.GetSubPV(i)->name),
                                    "blockIdx." + dname[i]);
    if (n.AllSubPVs().size() == 1)
      ssm.MapDeviceSymbolIfNotExist(InScopeName(n.BPV()->name), "blockIdx.x");
    break;
  case ParallelLevel::GROUP: {
    std::string vid_pfx = "__vid_";
    if (n.AllSubPVs().size() == 1)
      ssm.MapDeviceSymbolIfNotExist(InScopeName(n.BPV()->name),
                                    vid_pfx + "gid_x");
    if (n.AllSubPVs().size() > 0)
      ssm.MapDeviceSymbolIfNotExist(InScopeName(n.GetSubPV(0)->name),
                                    vid_pfx + "gid_x");
    if (n.AllSubPVs().size() > 1)
      ssm.MapDeviceSymbolIfNotExist(InScopeName(n.GetSubPV(1)->name),
                                    vid_pfx + "gid_y");
    if (n.AllSubPVs().size() > 2)
      ssm.MapDeviceSymbolIfNotExist(InScopeName(n.GetSubPV(2)->name),
                                    vid_pfx + "gid_z");
  } break;
  case ParallelLevel::THREAD: {
    std::string vid_pfx = "__vid_";
    if (n.AllSubPVs().size() == 1)
      ssm.MapDeviceSymbolIfNotExist(InScopeName(n.BPV()->name),
                                    vid_pfx + "tid_x");
    if (n.AllSubPVs().size() > 0)
      ssm.MapDeviceSymbolIfNotExist(InScopeName(n.GetSubPV(0)->name),
                                    vid_pfx + "tid_x");
    if (n.AllSubPVs().size() > 1)
      ssm.MapDeviceSymbolIfNotExist(InScopeName(n.GetSubPV(1)->name),
                                    vid_pfx + "tid_y");
    if (n.AllSubPVs().size() > 2)
      ssm.MapDeviceSymbolIfNotExist(InScopeName(n.GetSubPV(2)->name),
                                    vid_pfx + "tid_z");
  } break;
  default: break;
  }

  if (!n.IsOuter()) {
    EmitDeviceVirtualIndices(&n);
    return true;
  }

  auto& launch_configs = cgi.GetFunctionLaunches(fname);
  assert(parallel_idx < (int)launch_configs.size());
  auto& lc = launch_configs[parallel_idx];

  auto vi_str = [this](const ValueItem& vi) -> std::string {
    return ValueSTR(vi);
  };
  auto block_str = [&vi_str](const ParallelCounts& pc) -> std::string {
    return "dim3(" + vi_str(pc.x) + ", " + vi_str(pc.y) + ", " + vi_str(pc.z) +
           ")";
  };

  auto grid_str = block_str(lc.block_count);
  auto bdim_str = [&]() -> std::string {
    auto gc = lc.group_count;
    auto tc = lc.thread_count;
    // The device side derives virtual thread/group indices from a flat
    // threadIdx.x (see EmitDeviceVirtualIndices), so flatten all group and
    // thread dimensions into blockDim.x.
    auto thr_total = gc.x * gc.y * gc.z * tc.x * tc.y * tc.z;
    return "dim3(" + vi_str(thr_total) + ", 1, 1)";
  }();

  ds << "\n__global__ ";
  if (n.HasLaunchBounds()) {
    auto& lb_args = n.GetLaunchBoundsArgs();
    auto arg0 = cast<AST::Expr>(lb_args->ValueAt(0));
    auto v0 = VIInt(arg0->Opts().GetVal());
    auto thr_count = lc.thread_count.x * lc.group_count.x * lc.thread_count.y *
                     lc.group_count.y * lc.thread_count.z * lc.group_count.z;
    std::string max_thr_str = (v0 && v0.value() > 0)
                                  ? ValueSTR(arg0->Opts().GetVal())
                                  : ValueSTR(thr_count);
    ds << "__launch_bounds__(" << max_thr_str;
    for (size_t i = 1; i < lb_args->Count(); ++i) {
      auto arg = cast<AST::Expr>(lb_args->ValueAt(i));
      ds << ", " << ValueSTR(arg->Opts().GetVal());
    }
    ds << ") ";
  }
  ds << "void " << device_fn << "(";
  bool first = true;
  for (auto& item : cgi.GetDeviceAllIns(fname)) {
    if (!first) ds << ", ";
    if (auto sty = dyn_cast<SpannedType>(item.type)) {
      ds << HIPNameBaseType(sty->ElementType()) << "* "
         << UnScopedName(item.name);
      ssm.MapDeviceSymbolIfNotExist(item.name, UnScopedName(item.name));
    } else if (auto scalar = dyn_cast<ScalarType>(item.type)) {
      ds << HIPNameBaseType(scalar->GetBaseType()) << " "
         << UnScopedName(item.name);
      ssm.MapDeviceSymbolIfNotExist(item.name, UnScopedName(item.name));
    } else if (CanYieldAnInteger(item.type)) {
      ds << "int " << UnScopedName(item.name);
      ssm.MapDeviceSymbolIfNotExist(item.name, UnScopedName(item.name));
    } else if (isa<EventArrayType>(item.type)) {
      ds << "bool * " << UnScopedName(item.name);
      ssm.MapDeviceSymbolIfNotExist(item.name, UnScopedName(item.name));
    } else if (auto et = dyn_cast<EventType>(item.type)) {
      if (et->GetStorage() == Storage::GLOBAL) {
        ds << "bool * " << UnScopedName(item.name);
      } else {
        ds << "bool " << UnScopedName(item.name);
      }
      ssm.MapDeviceSymbolIfNotExist(item.name, UnScopedName(item.name));
    } else {
      ds << HostTypeStringify(*item.type) << " " << UnScopedName(item.name);
      ssm.MapDeviceSymbolIfNotExist(item.name, UnScopedName(item.name));
    }
    first = false;
  }
  for (auto& item : symbolic_dimensions) {
    if (!first) ds << ", ";
    ds << "unsigned " << UnScopedName(item.first);
    ssm.MapDeviceSymbolIfNotExist(item.first, UnScopedName(item.first));
    first = false;
  }
  ds << ") {\n";
  IncrDeviceIndent();

  EmitDeviceVirtualIndices(&n);

  hs << h_indent << grid_str.substr(0, 4) << " __grid(" << grid_str.substr(5)
     << ";\n";
  hs << h_indent << "dim3 __block(" << bdim_str.substr(5) << ";\n";

  if (n.IsCooperative()) {
    // Emit hipLaunchCooperativeKernel with args array.
    size_t sym_idx = 0;
    for (auto& item : symbolic_dimensions) {
      hs << h_indent << "unsigned __hip_symarg" << sym_idx++ << " = "
         << UnScopedName(item.first) << ";\n";
    }
    hs << h_indent << "void* __" << fname << "_coop_args[] = {";
    first = true;
    for (auto& item : cgi.GetDeviceAllIns(fname)) {
      if (!first) hs << ", ";
      if (dyn_cast<SpannedType>(item.type)) {
        hs << "(void*)&" << ssm.HostName(item.name + "__device");
      } else if (isa<EventArrayType>(item.type) || isa<EventType>(item.type)) {
        hs << "(void*)&" << ssm.HostName(item.name);
      } else {
        hs << "(void*)&" << ssm.HostName(item.name);
      }
      first = false;
    }
    sym_idx = 0;
    for (const auto& item : symbolic_dimensions) {
      (void)item;
      if (!first) hs << ", ";
      hs << "(void*)&__hip_symarg" << sym_idx++;
      first = false;
    }
    hs << "};\n";
    hs << h_indent << "choreo::abend_true(hipLaunchCooperativeKernel((void*)"
       << QualifyDeviceFn(device_fn, CCtx().GetDeviceNamespace())
       << ", __grid, __block, __" << fname << "_coop_args, 0, 0));\n";
  } else {
    hs << h_indent << QualifyDeviceFn(device_fn, CCtx().GetDeviceNamespace())
       << "<<<__grid, __block>>>";
    hs << "(";
    first = true;
    for (auto& item : cgi.GetDeviceAllIns(fname)) {
      if (!first) hs << ", ";
      if (dyn_cast<SpannedType>(item.type)) {
        hs << ssm.HostName(item.name + "__device");
      } else if (isa<EventArrayType>(item.type) || isa<EventType>(item.type)) {
        hs << ssm.HostName(item.name);
      } else {
        hs << ssm.HostName(item.name);
      }
      first = false;
    }
    for (auto& item : symbolic_dimensions) {
      if (!first) hs << ", ";
      hs << UnScopedName(item.first);
      first = false;
    }
    hs << ");\n";
  }

  return true;
}

void HIPCodeGen::EmitDeviceVirtualIndices(AST::ParallelBy* pb) {
  auto sub_pvs = pb->AllSubPVs();
  if (sub_pvs.empty()) return;
  const auto& bvs = pb->BoundValues();
  auto pv_y = bvs.size() > 1 ? bvs.at(1) : sbe::nu(1);
  auto pv_z = bvs.size() > 2 ? bvs.at(2) : sbe::nu(1);

  auto MapPV = [&](size_t idx, const std::string& vid) {
    auto name = cast<AST::Identifier>(sub_pvs[idx])->name;
    ssm.MapDeviceSymbolIfNotExist(InScopeName(name), vid);
  };

  switch (pb->GetLevel()) {
  case ParallelLevel::BLOCK: {
    if (sub_pvs.size() == 1) {
      ds << d_indent << "int __vid_bid_x = blockIdx.x;\n";
      MapPV(0, "__vid_bid_x");
    } else if (sub_pvs.size() == 2) {
      ds << d_indent << "int __vid_bid_x = blockIdx.x;\n";
      ds << d_indent << "int __vid_bid_y = blockIdx.y;\n";
      MapPV(0, "__vid_bid_x");
      MapPV(1, "__vid_bid_y");
    } else if (sub_pvs.size() == 3) {
      ds << d_indent << "int __vid_bid_x = blockIdx.x;\n";
      ds << d_indent << "int __vid_bid_y = blockIdx.y;\n";
      ds << d_indent << "int __vid_bid_z = blockIdx.z;\n";
      MapPV(0, "__vid_bid_x");
      MapPV(1, "__vid_bid_y");
      MapPV(2, "__vid_bid_z");
    }
    break;
  }
  case ParallelLevel::GROUP: {
    if (pb->IsEnforced()) bdim_level = ParallelLevel::GROUP;
    if (sub_pvs.size() == 1) {
      ds << d_indent << "int __vid_gid_x = threadIdx.x / 32;\n";
      MapPV(0, "__vid_gid_x");
    } else if (sub_pvs.size() == 2) {
      ds << d_indent << "int __vid_gid = threadIdx.x / 32;\n";
      ds << d_indent << "int __vid_gid_x = __vid_gid / " << ValueSTR(pv_y)
         << ";\n";
      ds << d_indent << "int __vid_gid_y = __vid_gid % " << ValueSTR(pv_y)
         << ";\n";
      MapPV(0, "__vid_gid_x");
      MapPV(1, "__vid_gid_y");
    } else if (sub_pvs.size() == 3) {
      ds << d_indent << "int __vid_gid = threadIdx.x / 32;\n";
      ds << d_indent << "int __vid_gid_x = __vid_gid / " << ValueSTR(pv_y)
         << " / " << ValueSTR(pv_z) << ";\n";
      ds << d_indent << "int __vid_gid_y = __vid_gid / " << ValueSTR(pv_z)
         << " % " << ValueSTR(pv_y) << ";\n";
      ds << d_indent << "int __vid_gid_z = __vid_gid % " << ValueSTR(pv_z)
         << ";\n";
      MapPV(0, "__vid_gid_x");
      MapPV(1, "__vid_gid_y");
      MapPV(2, "__vid_gid_z");
    }
    break;
  }
  case ParallelLevel::THREAD: {
    std::string tidBase = (bdim_level == ParallelLevel::GROUP)
                              ? "threadIdx.x % 32"
                              : "threadIdx.x";
    if (sub_pvs.size() == 1) {
      ds << d_indent << "int __vid_tid_x = " << tidBase << ";\n";
      MapPV(0, "__vid_tid_x");
    } else if (sub_pvs.size() == 2) {
      ds << d_indent << "int __vid_tid = " << tidBase << ";\n";
      ds << d_indent << "int __vid_tid_x = __vid_tid / " << ValueSTR(pv_y)
         << ";\n";
      ds << d_indent << "int __vid_tid_y = __vid_tid % " << ValueSTR(pv_y)
         << ";\n";
      MapPV(0, "__vid_tid_x");
      MapPV(1, "__vid_tid_y");
    } else if (sub_pvs.size() == 3) {
      ds << d_indent << "int __vid_tid = " << tidBase << ";\n";
      ds << d_indent << "int __vid_tid_x = __vid_tid / " << ValueSTR(pv_y)
         << " / " << ValueSTR(pv_z) << ";\n";
      ds << d_indent << "int __vid_tid_y = __vid_tid / " << ValueSTR(pv_z)
         << " % " << ValueSTR(pv_y) << ";\n";
      ds << d_indent << "int __vid_tid_z = __vid_tid % " << ValueSTR(pv_z)
         << ";\n";
      MapPV(0, "__vid_tid_x");
      MapPV(1, "__vid_tid_y");
      MapPV(2, "__vid_tid_z");
    }
    break;
  }
  default: break;
  }
}

// ============================================================================
// DMA -- emit memory copies (copy / pad / transpose, sync / async)
// ============================================================================

bool HIPCodeGen::Visit(AST::DMA& n) {
  TraceEachVisit(n);

  auto nty = NodeType(n);

  if (isa<PlaceHolderType>(nty)) {
    if (!n.future.empty()) {
      auto& fbi = FCtx(fname).GetFutureBufferInfo();
      auto it = fbi.find(InScopeName(n.future));
      if (it != fbi.end() && !it->second.buffer.empty()) {
        auto buf = it->second.buffer;
        if (IsHost()) {
          auto host_buf = ssm.HostName(buf);
          ssm.MapHostSymbol(InScopeNameForRef(n.future), host_buf);
          ssm.MapHostSymbol(InScopeName(n.future + ".data"), host_buf);
        } else {
          auto dev_buf = ssm.HasDeviceName(InScopeName(buf))
                             ? ssm.DeviceName(InScopeName(buf))
                             : buf;
          ssm.MapDeviceSymbol(InScopeName(n.future), n.future);
          ssm.MapDeviceSymbol(InScopeName(n.future) + ".data", dev_buf);
        }
      }
    }
    return true;
  }

  const HIPDMALoweringDecision* dec = HIPDMAPlan::Lookup(&n);
  if (!dec) {
    choreo_unreachable("DMA plan must exist before HIPCodeGen emission.");
    return false;
  }

  auto from_expr = ExprSTR(n.GetFrom(), IsHost());
  auto to_expr = ExprSTR(n.GetTo(), IsHost());

  // If this DMA has a future name, map the future symbol to the destination
  // address (including any ChunkAt subview offset) so later "f.data"
  // references resolve correctly.
  if (!IsHost() && !n.future.empty() && isa<AST::ChunkAt>(n.GetTo())) {
    auto future_name = InScopeName(n.future);
    ssm.MapDeviceSymbolIfNotExist(future_name, to_expr);
    ssm.MapDeviceSymbolIfNotExist(future_name + ".data", to_expr);
  }

  bool is_async = dec->is_async;

  // Host-side DMA: hipMemcpy
  if (IsHost()) {
    auto to_sty = GetSpannedType(NodeType(*n.GetTo()));
    if (to_sty) {
      hs << h_indent << "(void)hipMemcpy(" << to_expr << ", " << from_expr
         << ", " << UnScopedSizeExpr(*to_sty) << ", hipMemcpyDefault);\n";
    }
    return true;
  }

  auto from_sty = GetSpannedType(NodeType(*n.GetFrom()));
  auto to_sty = GetSpannedType(NodeType(*n.GetTo()));
  if (!to_sty) return true;

  ds << d_indent << "// DMA " << dec->operation << " [" << STR(dec->strategy)
     << ", " << STR(dec->direction) << "]\n";
  if (dec->IsPad()) {
    EmitDMAPad(n, *dec, from_expr, to_expr, from_sty, to_sty);
  } else if (dec->IsTranspose()) {
    EmitDMATranspose(n, *dec, from_expr, to_expr, from_sty, to_sty);
  } else {
    EmitDMACopy(*dec, n.GetLevel(), from_expr, to_expr, from_sty, to_sty);
  }

  if (!is_async) ds << d_indent << "__syncthreads();\n";

  return true;
}

// A block/group copy is fulfilled cooperatively by the whole block, so every
// thread walks the transfer with a block-wide stride. A thread-level copy is
// per-lane data: each lane copies its own slice without striding the block.
void HIPCodeGen::EmitDMALoopHeader(ParallelLevel level,
                                   const std::string& count_expr) {
  bool per_lane = (level == ParallelLevel::THREAD);
  ds << d_indent << "for (size_t __i = " << (per_lane ? "0" : "threadIdx.x")
     << "; __i < " << count_expr << "; "
     << (per_lane ? "++__i" : "__i += blockDim.x") << ") {\n";
}

void HIPCodeGen::EmitDMACopy(const HIPDMALoweringDecision& dec,
                             ParallelLevel level, const std::string& from_expr,
                             const std::string& to_expr,
                             const ptr<SpannedType>& from_sty,
                             const ptr<SpannedType>& to_sty) {
  auto bt_name = HIPNameBaseType(dec.elem_type);
  auto to_size_expr = UnScopedSizeExpr(*to_sty);
  auto from_size_expr = UnScopedSizeExpr(*from_sty);
  const auto from_shape = from_sty->GetShape();
  const auto to_shape = to_sty->GetShape();
  const auto& from_strides = from_sty->GetStrides();
  const auto& to_strides = to_sty->GetStrides();
  const bool dense =
      IsFlatCopyLayout(from_shape, from_strides, to_shape, to_strides);

  auto EmitStridedCopyLoop = [&](const Shape& shape,
                                 const ValueList& dest_strides,
                                 bool zero = false) {
    // Avoid emitting division by a zero inner extent for an empty window.
    if (sbe::ceq(shape.ElementCountValue(), sbe::nu(0))) return;
    EmitDMALoopHeader(level, ValueSTR(shape.ElementCountValue()));
    ds << d_indent << "  size_t __rem = __i;\n";
    for (size_t d = 0; d < shape.Rank(); ++d) {
      if (d + 1 < shape.Rank()) {
        std::string divisor = ValueSTR(shape.ValueAt(d + 1));
        for (size_t k = d + 2; k < shape.Rank(); ++k)
          divisor = "(" + divisor + " * " + ValueSTR(shape.ValueAt(k)) + ")";
        ds << d_indent << "  size_t __d" << d << " = __rem / (" << divisor
           << ");\n";
        ds << d_indent << "  __rem = __rem % (" << divisor << ");\n";
      } else {
        ds << d_indent << "  size_t __d" << d << " = __rem;\n";
      }
    }
    auto MakeOff = [&](const ValueList& strides) {
      std::string expr;
      for (size_t d = 0; d < shape.Rank(); ++d) {
        std::string term = "__d" + std::to_string(d);
        if (d < strides.size() && !sbe::ceq(strides[d], sbe::nu(1)))
          term += " * " + ValueSTR(strides[d]);
        if (!expr.empty()) expr += " + ";
        expr += term;
      }
      return expr.empty() ? std::string("0") : expr;
    };
    std::string src_off = MakeOff(from_strides);
    std::string dst_off = MakeOff(dest_strides);
    if (zero)
      ds << d_indent << "  ((" << bt_name << "*)" << to_expr << ")[" << dst_off
         << "] = (" << bt_name << ")0;\n";
    else
      ds << d_indent << "  ((" << bt_name << "*)" << to_expr << ")[" << dst_off
         << "] = ((" << bt_name << "*)" << from_expr << ")[" << src_off
         << "];\n";
    ds << d_indent << "}\n";
  };

  auto EmitDenseLoop = [&](const std::string& count_expr,
                           const std::string& value) {
    EmitDMALoopHeader(level, count_expr);
    ds << d_indent << "  " << value << "\n";
    ds << d_indent << "}\n";
  };

  if (dec.is_zfill) {
    // The fill covers the entire destination, independently of the prefix.
    if (IsFlatContiguousLayout(to_shape, to_strides))
      EmitDenseLoop(to_size_expr + " / sizeof(" + bt_name + ")",
                    std::string("((") + bt_name + "*)" + to_expr +
                        ")[__i] = (" + bt_name + ")0;");
    else
      EmitStridedCopyLoop(to_shape, to_strides, true);
    ds << d_indent << "__syncthreads();\n";
  }
  // A plain copy writes only the source-shaped prefix; the destination high
  // side remains untouched.
  if (dense)
    EmitDenseLoop(from_size_expr + " / sizeof(" + bt_name + ")",
                  std::string("((") + bt_name + "*)" + to_expr + ")[__i] = ((" +
                      bt_name + "*)" + from_expr + ")[__i];");
  else
    EmitStridedCopyLoop(from_shape, to_strides);
}

void HIPCodeGen::EmitDMAPad(AST::DMA& n, const HIPDMALoweringDecision& dec,
                            const std::string& from_expr,
                            const std::string& to_expr,
                            const ptr<SpannedType>& from_sty,
                            const ptr<SpannedType>& to_sty) {
  auto bt_name = HIPNameBaseType(dec.elem_type);
  auto pad_cfg = dyn_cast<PadConfig>(n.config);
  assert(pad_cfg && "pad DMA must have PadConfig");

  std::string pad_val = "0";
  if (pad_cfg->GetPadValue()) pad_val = ExprSTR(pad_cfg->GetPadValue(), false);

  const auto to_shape = to_sty->GetShape();
  const auto& to_strides = to_sty->GetStrides();
  const bool dense =
      from_sty && from_sty->GetShape().Rank() == to_shape.Rank() &&
      IsFlatContiguousLayout(from_sty->GetShape(), from_sty->GetStrides()) &&
      IsFlatContiguousLayout(to_shape, to_strides);
  auto StrideAt = [](const ValueList& strides, size_t i) -> ValueItem {
    return i < strides.size() ? strides[i] : sbe::nu(1);
  };

  if (!dense) {
    // Fill the padded destination through its own logical layout.
    EmitDMALoopHeader(n.GetLevel(), ValueSTR(to_shape.ElementCountValue()));
    ds << d_indent << "  size_t __rem = __i;\n";
    for (size_t d = 0; d < to_shape.Rank(); ++d) {
      if (d + 1 < to_shape.Rank()) {
        std::string divisor = ValueSTR(to_shape.ValueAt(d + 1));
        for (size_t k = d + 2; k < to_shape.Rank(); ++k)
          divisor = "(" + divisor + " * " + ValueSTR(to_shape.ValueAt(k)) + ")";
        ds << d_indent << "  size_t __d" << d << " = __rem / (" << divisor
           << ");\n";
        ds << d_indent << "  __rem = __rem % (" << divisor << ");\n";
      } else {
        ds << d_indent << "  size_t __d" << d << " = __rem;\n";
      }
    }
    std::string dst_off;
    for (size_t d = 0; d < to_shape.Rank(); ++d) {
      if (!dst_off.empty()) dst_off += " + ";
      std::string term = "__d" + std::to_string(d);
      auto stride = StrideAt(to_strides, d);
      if (!sbe::ceq(stride, sbe::nu(1))) term += " * " + ValueSTR(stride);
      dst_off += term;
    }
    ds << d_indent << "  ((" << bt_name << "*)" << to_expr << ")["
       << (dst_off.empty() ? "0" : dst_off) << "] = (" << bt_name << ")"
       << pad_val << ";\n";
    ds << d_indent << "}\n";
    ds << d_indent << "__syncthreads();\n";
    if (!from_sty) return;

    const auto from_shape = from_sty->GetShape();
    const auto& from_strides = from_sty->GetStrides();
    const int rank = static_cast<int>(from_shape.Rank());
    std::vector<std::string> pad_low_vals;
    if (pad_cfg->pad_low) {
      for (size_t i = 0; i < pad_cfg->pad_low->Count(); ++i)
        pad_low_vals.push_back(ExprSTR(pad_cfg->pad_low->ValueAt(i), false));
    }
    while (static_cast<int>(pad_low_vals.size()) < rank)
      pad_low_vals.push_back("0");

    EmitDMALoopHeader(n.GetLevel(), ValueSTR(from_shape.ElementCountValue()));
    ds << d_indent << "  size_t __rem = __i;\n";
    for (int d = 0; d < rank; ++d) {
      if (d + 1 < rank) {
        std::string divisor = ValueSTR(from_shape.ValueAt(d + 1));
        for (int k = d + 2; k < rank; ++k)
          divisor =
              "(" + divisor + " * " + ValueSTR(from_shape.ValueAt(k)) + ")";
        ds << d_indent << "  size_t __d" << d << " = __rem / (" << divisor
           << ");\n";
        ds << d_indent << "  __rem = __rem % (" << divisor << ");\n";
      } else {
        ds << d_indent << "  size_t __d" << d << " = __rem;\n";
      }
    }
    std::string src_off, pad_dst_off;
    for (int d = 0; d < rank; ++d) {
      if (!src_off.empty()) src_off += " + ";
      std::string sterm = "__d" + std::to_string(d);
      auto sstride = StrideAt(from_strides, d);
      if (!sbe::ceq(sstride, sbe::nu(1))) sterm += " * " + ValueSTR(sstride);
      src_off += sterm;

      if (!pad_dst_off.empty()) pad_dst_off += " + ";
      std::string coord =
          "(__d" + std::to_string(d) + " + " + pad_low_vals[d] + ")";
      auto dstride =
          d < static_cast<int>(to_strides.size()) ? to_strides[d] : sbe::nu(1);
      if (!sbe::ceq(dstride, sbe::nu(1))) coord += " * " + ValueSTR(dstride);
      pad_dst_off += coord;
    }
    ds << d_indent << "  ((" << bt_name << "*)" << to_expr << ")["
       << (pad_dst_off.empty() ? "0" : pad_dst_off) << "] = ((" << bt_name
       << "*)" << from_expr << ")[" << (src_off.empty() ? "0" : src_off)
       << "];\n";
    ds << d_indent << "}\n";
    return;
  }

  auto to_size_expr = UnScopedSizeExpr(*to_sty);

  // Step 1: fill entire destination with pad value
  EmitDMALoopHeader(n.GetLevel(), to_size_expr + " / sizeof(" + bt_name + ")");
  ds << d_indent << "  ((" << bt_name << "*)" << to_expr << ")[__i] = ("
     << bt_name << ")" << pad_val << ";\n";
  ds << d_indent << "}\n";
  ds << d_indent << "__syncthreads();\n";

  // Step 2: copy source data into the padded inner region
  if (!from_sty) return;

  auto from_shape = from_sty->GetShape();
  int rank = from_shape.Rank();

  std::vector<std::string> pad_low_vals;
  if (pad_cfg->pad_low) {
    for (size_t i = 0; i < pad_cfg->pad_low->Count(); ++i)
      pad_low_vals.push_back(ExprSTR(pad_cfg->pad_low->ValueAt(i), false));
  }
  while ((int)pad_low_vals.size() < rank) pad_low_vals.push_back("0");

  auto from_size_expr = UnScopedSizeExpr(*from_sty);
  auto from_elem_count = from_size_expr + " / sizeof(" + bt_name + ")";

  auto from_vals = from_shape.Value();
  auto to_vals = to_shape.Value();
  std::vector<std::string> from_dim_strs, to_dim_strs;
  for (int i = 0; i < rank; ++i) {
    from_dim_strs.push_back(ValueSTR(from_vals[i]));
    to_dim_strs.push_back(ValueSTR(to_vals[i]));
  }

  EmitDMALoopHeader(n.GetLevel(), from_elem_count);

  // Decompose flat index __i into multi-dim coords using from_shape
  ds << d_indent << "  size_t __rem = __i;\n";
  for (int d = 0; d < rank; ++d) {
    std::string dim_name = "__d" + std::to_string(d);
    if (d < rank - 1) {
      // stride = product of remaining dimensions
      std::string stride_expr = from_dim_strs[d + 1];
      for (int k = d + 2; k < rank; ++k)
        stride_expr = "(" + stride_expr + " * " + from_dim_strs[k] + ")";
      ds << d_indent << "  size_t " << dim_name << " = __rem / (" << stride_expr
         << ");\n";
      ds << d_indent << "  __rem = __rem % (" << stride_expr << ");\n";
    } else {
      ds << d_indent << "  size_t " << dim_name << " = __rem;\n";
    }
  }

  // Compute destination flat index with pad_low offsets
  ds << d_indent << "  size_t __dst_idx = ";
  for (int d = 0; d < rank; ++d) {
    if (d > 0) ds << " + ";
    std::string coord =
        "(__d" + std::to_string(d) + " + " + pad_low_vals[d] + ")";
    if (d < rank - 1) {
      std::string stride_expr = to_dim_strs[d + 1];
      for (int k = d + 2; k < rank; ++k)
        stride_expr = "(" + stride_expr + " * " + to_dim_strs[k] + ")";
      ds << coord << " * (" << stride_expr << ")";
    } else {
      ds << coord;
    }
  }
  ds << ";\n";

  ds << d_indent << "  ((" << bt_name << "*)" << to_expr << ")[__dst_idx] = (("
     << bt_name << "*)" << from_expr << ")[__i];\n";
  ds << d_indent << "}\n";
}

void HIPCodeGen::EmitDMATranspose(AST::DMA& n,
                                  const HIPDMALoweringDecision& dec,
                                  const std::string& from_expr,
                                  const std::string& to_expr,
                                  const ptr<SpannedType>& from_sty,
                                  const ptr<SpannedType>& to_sty) {
  auto bt_name = HIPNameBaseType(dec.elem_type);
  if (!from_sty) return;

  const auto from_shape = from_sty->GetShape();
  const auto to_shape = to_sty->GetShape();
  const auto& from_strides = from_sty->GetStrides();
  const auto& to_strides = to_sty->GetStrides();
  int rank = from_shape.Rank();

  auto perm = dec.transpose_perm;
  if (perm.empty()) {
    for (int i = rank - 1; i >= 0; --i) perm.push_back(i);
  }

  auto StrideAt = [](const ValueList& strides, size_t i) -> ValueItem {
    return i < strides.size() ? strides[i] : sbe::nu(1);
  };
  const bool dense = from_shape.Rank() == to_shape.Rank() &&
                     IsFlatContiguousLayout(from_shape, from_strides) &&
                     IsFlatContiguousLayout(to_shape, to_strides);

  if (!dense) {
    EmitDMALoopHeader(n.GetLevel(), ValueSTR(from_shape.ElementCountValue()));
    ds << d_indent << "  size_t __rem = __i;\n";
    for (int d = 0; d < rank; ++d) {
      if (d < rank - 1) {
        std::string divisor = ValueSTR(from_shape.ValueAt(d + 1));
        for (int k = d + 2; k < rank; ++k)
          divisor =
              "(" + divisor + " * " + ValueSTR(from_shape.ValueAt(k)) + ")";
        ds << d_indent << "  size_t __d" << d << " = __rem / (" << divisor
           << ");\n";
        ds << d_indent << "  __rem = __rem % (" << divisor << ");\n";
      } else {
        ds << d_indent << "  size_t __d" << d << " = __rem;\n";
      }
    }
    std::string src_off, dst_off;
    for (int d = 0; d < rank; ++d) {
      if (!src_off.empty()) src_off += " + ";
      std::string sterm = "__d" + std::to_string(d);
      auto sstride = StrideAt(from_strides, d);
      if (!sbe::ceq(sstride, sbe::nu(1))) sterm += " * " + ValueSTR(sstride);
      src_off += sterm;

      if (!dst_off.empty()) dst_off += " + ";
      std::string coord = "__d" + std::to_string(perm[d]);
      auto dstride = StrideAt(to_strides, d);
      if (!sbe::ceq(dstride, sbe::nu(1))) coord += " * " + ValueSTR(dstride);
      dst_off += coord;
    }
    ds << d_indent << "  ((" << bt_name << "*)" << to_expr << ")["
       << (dst_off.empty() ? "0" : dst_off) << "] = ((" << bt_name << "*)"
       << from_expr << ")[" << (src_off.empty() ? "0" : src_off) << "];\n";
    ds << d_indent << "}\n";
    return;
  }

  auto from_size_expr = UnScopedSizeExpr(*from_sty);
  auto from_elem_count = from_size_expr + " / sizeof(" + bt_name + ")";

  auto from_vals = from_shape.Value();
  auto to_vals = to_shape.Value();
  std::vector<std::string> from_dim_strs, to_dim_strs;
  for (int i = 0; i < rank; ++i) {
    from_dim_strs.push_back(ValueSTR(from_vals[i]));
    to_dim_strs.push_back(ValueSTR(to_vals[i]));
  }

  EmitDMALoopHeader(n.GetLevel(), from_elem_count);

  // Decompose flat index into source multi-dim coords
  ds << d_indent << "  size_t __rem = __i;\n";
  for (int d = 0; d < rank; ++d) {
    std::string dim_name = "__d" + std::to_string(d);
    if (d < rank - 1) {
      std::string stride_expr = from_dim_strs[d + 1];
      for (int k = d + 2; k < rank; ++k)
        stride_expr = "(" + stride_expr + " * " + from_dim_strs[k] + ")";
      ds << d_indent << "  size_t " << dim_name << " = __rem / (" << stride_expr
         << ");\n";
      ds << d_indent << "  __rem = __rem % (" << stride_expr << ");\n";
    } else {
      ds << d_indent << "  size_t " << dim_name << " = __rem;\n";
    }
  }

  // Compute transposed destination flat index
  ds << d_indent << "  size_t __dst_idx = ";
  for (int d = 0; d < rank; ++d) {
    if (d > 0) ds << " + ";
    std::string coord = "__d" + std::to_string(perm[d]);
    if (d < rank - 1) {
      std::string stride_expr = to_dim_strs[d + 1];
      for (int k = d + 2; k < rank; ++k)
        stride_expr = "(" + stride_expr + " * " + to_dim_strs[k] + ")";
      ds << coord << " * (" << stride_expr << ")";
    } else {
      ds << coord;
    }
  }
  ds << ";\n";

  ds << d_indent << "  ((" << bt_name << "*)" << to_expr << ")[__dst_idx] = (("
     << bt_name << "*)" << from_expr << ")[__i];\n";
  ds << d_indent << "}\n";
}

bool HIPCodeGen::Visit(AST::BufferMap&) { return true; }

// ============================================================================
// Assignment
// ============================================================================

bool HIPCodeGen::Visit(AST::Assignment& n) {
  TraceEachVisit(n);

  auto nty = NodeType(n);
  auto sty = GetSpannedType(nty);

  if (!n.AssignToDataElement()) {
    auto name = n.GetName();
    bool ref = n.HasNote("ref");
    if (!SSTab().IsDeclared(name) && !isa<AST::SpanAs>(n.value))
      updating_cgi.AddSymbolDetail(
          fname, {InScopeName(name), GetSymbolType(name), ref});
  }

  if (isa<VectorType>(nty)) {
    assert(!IsHost() && "explicit vectors are device-side values.");
    if (n.AssignToDataElement())
      choreo_unreachable("explicit vector stores use vec.store.");
    auto name = n.GetName();
    auto scoped_name = InScopeName(name);
    ds << d_indent;
    if (ssm.HasDeviceName(scoped_name)) {
      ds << SSMName(scoped_name, false);
    } else {
      ds << VectorTypeSTR(nty) << " " << name;
      ssm.MapDeviceSymbolIfNotExist(scoped_name, name);
    }
    ds << " = " << ExprSTR(n.value, false) << ";\n";
    return true;
  }

  auto& os = Stream();
  auto& indent = Indent();

  if (n.AssignToDataElement()) {
    os << indent << ExprSTR(n.da, IsHost()) << " = "
       << ExprSTR(n.value, IsHost()) << ";\n";
    return true;
  }

  if (sty && sty->GetStorage() == Storage::REG && n.HasNote("update")) {
    os << indent << ExprSTR(n.da, IsHost()) << " = "
       << ExprSTR(n.value, IsHost()) << ";\n";
    return true;
  }

  if (auto sa = dyn_cast<AST::SpanAs>(n.value)) {
    assert(!IsHost() && "span-as should be on device side.");
    auto name = n.GetName();
    auto scoped_name = InScopeName(name);
    ds << d_indent << "auto* " << name << " = ";
    auto tty = GetSymbolType(sa->id->name);
    if (isa<FutureType>(tty))
      ds << SSMName(InScopeNameForRef(sa->id->name), false) << ".data();\n";
    else
      ds << SSMName(InScopeNameForRef(sa->id->name), false) << ";\n";
    ssm.MapDeviceSymbolIfNotExist(scoped_name, name);
    return true;
  }

  auto name = n.GetName();
  auto scoped_name = InScopeName(name);

  bool already_declared = (IsHost() ? ssm.HasHostName(scoped_name)
                                    : ssm.HasDeviceName(scoped_name));

  if (already_declared) {
    os << indent << SSMName(scoped_name, IsHost()) << " = "
       << ExprSTR(n.value, IsHost()) << ";\n";
    return true;
  }

  if (auto s = dyn_cast<AST::Select>(n.value)) {
    size_t val_count = s->expr_list->Count();
    std::string arr = name + "_select_array__";
    if (isa<FutureType>(nty)) {
      os << indent << "bool * " << arr << "[] = {";
      for (size_t i = 0; i < val_count; i++) {
        if (i > 0) os << ", ";
        os << "&" << ExprSTR(s->expr_list->ValueAt(i), IsHost());
      }
      os << "};\n";
      os << indent << "bool & " << name << " = *" << arr << "["
         << ExprSTR(s->select_factor, IsHost()) << "];\n";
    } else if (sty) {
      auto bts = HIPNameBaseType(sty->ElementType());
      os << indent << bts << " * " << arr << "[] = {";
      for (size_t i = 0; i < val_count; i++) {
        if (i > 0) os << ", ";
        os << ExprSTR(s->expr_list->ValueAt(i), IsHost());
      }
      os << "};\n";
      os << indent << bts << " *& " << name << " = " << arr << "["
         << ExprSTR(s->select_factor, IsHost()) << "];\n";
    } else {
      os << indent << "auto " << name << " = " << ExprSTR(n.value, IsHost())
         << ";\n";
    }
    if (IsHost())
      ssm.MapHostSymbol(scoped_name, name);
    else
      ssm.MapDeviceSymbolIfNotExist(scoped_name, name);
    return true;
  }

  if (isa<FutureType>(nty)) { return true; }

  if (auto scalar = dyn_cast<ScalarType>(nty)) {
    os << indent << HIPNameBaseType(scalar->GetBaseType()) << " " << name
       << " = " << ExprSTR(n.value, IsHost()) << ";\n";
    if (IsHost())
      ssm.MapHostSymbol(scoped_name, name);
    else
      ssm.MapDeviceSymbolIfNotExist(scoped_name, name);
    return true;
  }

  if (CanYieldAnInteger(nty)) {
    os << indent << "int " << name << " = " << ExprSTR(n.value, IsHost())
       << ";\n";
    if (IsHost())
      ssm.MapHostSymbol(scoped_name, name);
    else
      ssm.MapDeviceSymbolIfNotExist(scoped_name, name);
    return true;
  }

  os << indent << "auto " << name << " = " << ExprSTR(n.value, IsHost())
     << ";\n";
  if (IsHost())
    ssm.MapHostSymbol(scoped_name, name);
  else
    ssm.MapDeviceSymbolIfNotExist(scoped_name, name);

  return true;
}

// ============================================================================
// Explicit vector support
// ============================================================================

const std::string HIPCodeGen::VectorTypeSTR(const ptr<Type>& ty) const {
  auto vty = dyn_cast<VectorType>(ty);
  assert(vty && "expecting a vector type.");
  auto lanes = std::to_string(vty->ElemCount());
  if (vty->ElemType() == BaseType::BOOL)
    return "choreo::vec::mask<" + lanes + ">";
  return std::string("choreo::vec::simd<") + HIPNameBaseType(vty->ElemType()) +
         ", " + lanes + ">";
}

std::string HIPCodeGen::VectorLaneIndexSTR(const ptr<AST::Node>& index,
                                           size_t lane) const {
  ptr<AST::Node> ref = index;
  if (auto expr = dyn_cast<AST::Expr>(index); expr && expr->IsReference())
    ref = expr->GetReference();

  if (auto vi = dyn_cast<AST::VectorIndex>(ref)) {
    if (vi->IsSplat()) return OpExprSTR(vi->Start(), "", true, false);
    if (vi->HasAffineArgs()) {
      auto start = OpExprSTR(vi->Start(), "", true, false);
      auto stride = OpExprSTR(vi->Stride(), "", true, false);
      return "(" + start + ") + " + std::to_string(lane) + " * (" + stride +
             ")";
    }
    return std::to_string(lane);
  }

  auto value = OpExprSTR(index, "", true, false);
  if (isa<VectorType>(NodeType(*index)))
    return value + "[" + std::to_string(lane) + "]";
  return value;
}

size_t HIPCodeGen::VectorMemoryLaneCount(const AST::DataAccess& address) const {
  for (const auto& index : address.GetIndices())
    if (auto vty = dyn_cast<VectorType>(NodeType(*index)))
      return vty->ElemCount();
  return 0;
}

std::string HIPCodeGen::VectorMemoryAddressSTR(const AST::DataAccess& address,
                                               size_t lane) const {
  if (address.AccessArrayElement())
    choreo_unreachable("explicit vector span-array access is not supported.");

  auto sty = GetSpannedType(GetSymbolType(address.GetDataName()));
  assert(sty && "explicit vector memory requires a spanned buffer.");
  auto base = "(" + std::string(HIPNameBaseType(sty->ElementType())) + " *)" +
              ExprSTR(address.data, false);
  const auto& strides = sty->GetStrides();
  assert(strides.size() == address.GetIndices().size() &&
         "explicit vector memory requires one stride per address coordinate.");

  std::ostringstream offset;
  size_t dim = 0;
  for (const auto& index : address.GetIndices()) {
    auto value = VectorLaneIndexSTR(index, lane);
    auto stride = strides[dim];
    if (!sbe::ceq(stride, sbe::nu(1)))
      offset << " + (" << value << ") * " << ValueSTR(stride);
    else
      offset << " + (" << value << ")";
    ++dim;
  }
  return "(" + base + offset.str() + ")";
}

std::string HIPCodeGen::VectorMemoryLoadSTR(AST::VectorMemory& memory) const {
  assert(memory.IsLoad() && "expecting a vector load.");
  auto vty = dyn_cast<VectorType>(NodeType(memory));
  if (!vty) choreo_unreachable("explicit vector load without a vector type.");
  auto lanes = VectorMemoryLaneCount(*memory.Address());
  if (!lanes || lanes != vty->ElemCount())
    choreo_unreachable("explicit vector load lane count mismatch.");

  auto addr = VectorMemoryAddressSTR(*memory.Address(), 0);
  std::ostringstream oss;
  oss << "choreo::vec::native_load<" << HIPNameBaseType(vty->ElemType()) << ", "
      << lanes << ">(" << addr << ")";
  return oss.str();
}

bool HIPCodeGen::Visit(AST::VectorMemory& n) {
  TraceEachVisit(n);
  if (n.IsLoad()) return true;
  assert(!IsHost() && "explicit vector stores are device-side operations.");

  auto address = n.Address();
  auto lanes = VectorMemoryLaneCount(*address);
  if (!lanes) choreo_unreachable("explicit vector store without a lane count.");

  auto value_ty = NodeType(*n.Value());
  auto elem_ty = ScalarOrVectorElementType(value_ty);
  std::string value = ExprSTR(n.Value(), false);
  if (!isa<VectorType>(value_ty))
    value = "choreo::vec::splat<" + std::string(HIPNameBaseType(elem_ty)) +
            ", " + std::to_string(lanes) + ">(" + value + ")";
  ds << d_indent << "choreo::vec::native_store<" << HIPNameBaseType(elem_ty)
     << ", " << lanes << ">(" << VectorMemoryAddressSTR(*address, 0) << ", "
     << value << ");\n";
  return true;
}

// ============================================================================
// NamedVariableDecl
// ============================================================================

bool HIPCodeGen::Visit(AST::NamedVariableDecl& n) {
  TraceEachVisit(n);

  auto nty = NodeType(n);
  auto sym = n.name_str;

  SSTab().DefineSymbol(sym, nty);

  ptr<AST::SpanAs> sa = nullptr;
  if (auto e = dyn_cast<AST::Expr>(n.init_expr))
    sa = dyn_cast<AST::SpanAs>(e->GetReference());

  bool ref = n.HasNote("ref");
  auto sname = InScopeName(sym);
  if (!FCtx(fname).HasSymbolValues(sname))
    updating_cgi.AddSymbolDetail(fname, {sname, GetSymbolType(sym), true});
  else
    updating_cgi.AddSymbolDetail(fname, {sname, GetSymbolType(sym), ref});

  if (isa<VectorType>(nty)) {
    assert(!IsHost() && "explicit vectors are device-side values.");
    ds << d_indent << VectorTypeSTR(nty) << " " << sym;
    if (n.init_expr)
      ds << " = " << ExprSTR(n.init_expr, false);
    else
      ds << " = {}";
    ds << ";\n";
    ssm.MapDeviceSymbolIfNotExist(sname, sym);
    return true;
  }

  if (auto sty = dyn_cast<SpannedType>(nty)) {
    auto sto = sty->GetStorage();

    if (IsHost() && sto == Storage::GLOBAL) {
      auto bts = HIPNameBaseType(sty->ElementType());
      auto buf_sym = sym + "__device";
      auto shape = sty->GetShape();

      if (sa) {
        auto src_buf = ssm.HostName(InScopeName(sa->id->name) + "__device");
        hs << h_indent << bts << " * " << buf_sym << " = " << src_buf << ";\n";
      } else if (IsChoreoOutput(sname)) {
        hs << h_indent << "auto " << sym
           << " = choreo::make_spandata<choreo::" << STR(sty->e_type) << ", "
           << shape.Rank() << ">({"
           << ShapeSTR(shape, false, ", ", BaseType::U64) << "});\n";
        hs << h_indent << bts << " * " << buf_sym << " = nullptr;\n";
        hs << h_indent << "choreo::abend_true(hipMalloc(&" << buf_sym << ", "
           << UnScopedSizeExpr(*sty) << "));\n";
      } else {
        hs << h_indent << bts << " * " << buf_sym << " = nullptr;\n";
        hs << h_indent << "choreo::abend_true(hipMalloc(&" << buf_sym << ", "
           << UnScopedSizeExpr(*sty) << "));\n";
      }
      ssm.MapHostSymbol(sname + "__device", buf_sym);
      ssm.MapHostSymbol(sname, buf_sym);
      ssm.MapDeviceSymbolIfNotExist(sname, sym);
      if (!sa) global_buffers.insert(buf_sym);
      return true;
    }

    if (!IsHost()) {
      if (sa) {
        auto base_dev = ssm.DeviceName(InScopeName(sa->id->name));
        ds << d_indent << "auto* " << sym << " = " << base_dev << ";\n";
        ssm.MapDeviceSymbolIfNotExist(sname, sym);
        return true;
      }
      if (sto == Storage::SHARED) {
        ds << d_indent;
        if (n.HasNote("alignment"))
          ds << "alignas(" << n.GetNote("alignment") << ") ";
        ds << "__shared__ ";
        ds << HIPNameBaseType(sty->ElementType()) << " " << sym << "["
           << UnScopedSizeExpr(*sty) << " / sizeof("
           << HIPNameBaseType(sty->ElementType()) << ")];\n";
        ssm.MapDeviceSymbolIfNotExist(sname, sym);
        return true;
      }
      if (sto == Storage::LOCAL || sto == Storage::REG) {
        ds << d_indent;
        if (n.HasNote("alignment"))
          ds << "alignas(" << n.GetNote("alignment") << ") ";
        ds << HIPNameBaseType(sty->ElementType()) << " " << sym << "["
           << UnScopedSizeExpr(*sty) << " / sizeof("
           << HIPNameBaseType(sty->ElementType()) << ")];\n";
        ssm.MapDeviceSymbolIfNotExist(sname, sym);
        return true;
      }
    }
  }

  if (auto scalar = dyn_cast<ScalarType>(nty)) {
    auto& os = Stream();
    auto& indent = Indent();
    auto tname = HIPNameBaseType(scalar->GetBaseType());
    if (n.init_expr) {
      os << indent << tname << " " << sym << " = "
         << ExprSTR(n.init_expr, IsHost()) << ";\n";
    } else {
      os << indent << tname << " " << sym << " = 0;\n";
    }
    if (IsHost())
      ssm.MapHostSymbol(sname, sym);
    else
      ssm.MapDeviceSymbolIfNotExist(sname, sym);
    return true;
  }

  if (CanYieldAnInteger(nty)) {
    auto& os = Stream();
    auto& indent = Indent();
    if (n.init_expr) {
      os << indent << "int " << sym << " = " << ExprSTR(n.init_expr, IsHost())
         << ";\n";
    } else {
      os << indent << "int " << sym << " = 0;\n";
    }
    if (IsHost())
      ssm.MapHostSymbol(sname, sym);
    else
      ssm.MapDeviceSymbolIfNotExist(sname, sym);
    return true;
  }

  if (auto ety = dyn_cast<EventArrayType>(nty)) {
    auto eaname = UniqueDeviceName(n.name_str);
    switch (ety->GetStorage()) {
    case Storage::GLOBAL: {
      assert(IsHost());
      auto buf_sym = eaname + "__device";
      hs << h_indent << "bool * " << buf_sym << " = nullptr;\n";
      hs << h_indent << "choreo::abend_true(hipMalloc(&" << buf_sym << ", "
         << ety->ElemCount() << "));\n";
      hs << h_indent << "choreo::abend_true(hipMemset(" << buf_sym << ", 0, "
         << ety->ElemCount() << "));\n";
      ssm.MapHostSymbol(sname, buf_sym);
      ssm.MapDeviceSymbol(sname, eaname);
      global_buffers.insert(buf_sym);
      event_global_buffers.push_back(buf_sym);
    } break;
    case Storage::SHARED:
    case Storage::LOCAL: {
      assert(!IsHost());
      auto mem_qual =
          (ety->GetStorage() == Storage::SHARED) ? "__shared__ " : "";
      ds << d_indent << mem_qual << "__volatile__ bool " << eaname;
      ety->PrintAsCArray(ds);
      ds << "; // " << STR(ety->GetStorage()) << " event\n";
      if (ety->GetStorage() == Storage::SHARED)
        ds << d_indent << "if (__CHOREO_BLOCK_SINGLE__) {\n";
      GenerateSubscriptions(ds, "  " + d_indent + eaname, " = false;\n",
                            ety->Dimensions());
      if (ety->GetStorage() == Storage::SHARED) {
        ds << d_indent << "}\n";
        ds << d_indent << "__syncthreads();\n";
      }
      ssm.MapDeviceSymbolIfNotExist(sname, eaname);
    } break;
    default: break;
    }
    return true;
  }

  if (auto ety = dyn_cast<EventType>(nty)) {
    auto ename = UniqueDeviceName(n.name_str);
    switch (ety->GetStorage()) {
    case Storage::GLOBAL: {
      assert(IsHost());
      auto buf_sym = ename + "__device";
      hs << h_indent << "bool * " << buf_sym << " = nullptr;\n";
      hs << h_indent << "choreo::abend_true(hipMalloc(&" << buf_sym
         << ", 1));\n";
      hs << h_indent << "choreo::abend_true(hipMemset(" << buf_sym
         << ", 0, 1));\n";
      ssm.MapHostSymbol(sname, buf_sym);
      ssm.MapDeviceSymbol(sname, "(*" + ename + ")");
      global_buffers.insert(buf_sym);
      event_global_buffers.push_back(buf_sym);
    } break;
    case Storage::SHARED:
    case Storage::LOCAL: {
      assert(!IsHost());
      auto mem_qual =
          (ety->GetStorage() == Storage::SHARED) ? "__shared__ " : "";
      ds << d_indent << mem_qual << "__volatile__ bool " << ename << "; // "
         << STR(ety->GetStorage()) << " event\n";
      if (ety->GetStorage() == Storage::SHARED)
        ds << d_indent << "if (__CHOREO_BLOCK_SINGLE__) {\n";
      ds << d_indent << (ety->GetStorage() == Storage::SHARED ? "  " : "")
         << ename << " = false;\n";
      if (ety->GetStorage() == Storage::SHARED) {
        ds << d_indent << "}\n";
        ds << d_indent << "__syncthreads();\n";
      }
      ssm.MapDeviceSymbolIfNotExist(sname, ename);
    } break;
    default: break;
    }
    return true;
  }

  if (isa<FutureType>(nty)) {
    auto& os = Stream();
    auto& indent = Indent();
    if (auto s = dyn_cast<AST::Select>(n.init_expr)) {
      size_t val_count = s->expr_list->Count();
      std::string arr = sym + "_select_array__";
      os << indent << "bool * " << arr << "[] = {";
      for (size_t i = 0; i < val_count; i++) {
        if (i > 0) os << ", ";
        os << "&" << ExprSTR(s->expr_list->ValueAt(i), IsHost());
      }
      os << "};\n";
      os << indent << "bool & " << sym << " = *" << arr << "["
         << ExprSTR(s->select_factor, IsHost()) << "];\n";
    } else {
      os << indent << "bool " << sym << " = false;\n";
    }
    if (IsHost())
      ssm.MapHostSymbol(sname, sym);
    else
      ssm.MapDeviceSymbolIfNotExist(sname, sym);
    return true;
  }

  return true;
}

// ============================================================================
// Control flow
// ============================================================================

bool HIPCodeGen::Visit(AST::ForeachBlock& n) {
  TraceEachVisit(n);

  int unroll_factor = 0;
  const bool has_unroll = AST::HasUnrollHint(n, unroll_factor);
  if (has_unroll) {
    if (unroll_factor > 0)
      IndStream() << "#pragma unroll " << unroll_factor << "\n";
    else
      IndStream() << "#pragma unroll\n";
  }

  for (auto& rn : n.GetRanges()) {
    auto rng = cast<AST::RangeExpr>(rn);

    if (IsActualBoundedIntegerType(rng->GetIV()->GetType())) {
      auto iv_scoped = InScopeName(rng->GetIVName());
      // Scalar canonicalized `foreach __iv_a = a(..)` or explicit local
      // `foreach c = a(..)`: emit the loop directly over the iteration
      // variable; its bounded type carries the exact (lb, ub, step).
      assert(rng->iv && "foreach range must carry a canonical iteration "
                        "variable after normalization.");
      auto iv_bty = cast<BoundedType>(rng->GetIV()->GetType());
      auto iv_name = UnScopedName(iv_scoped);
      ssm.RemapDeviceSymbol(iv_scoped, iv_name);
      ssm.RemapHostSymbol(iv_scoped, iv_name);
      auto lb = UnScopedExpr(ValueSTR(iv_bty->GetLowerBound()));
      auto ub = UnScopedExpr(ValueSTR(iv_bty->GetUpperBound()));
      auto step = iv_bty->GetStep();
      IndStream() << "for (int " << iv_name << " = " << lb << "; " << iv_name
                  << (step != 1 ? " <= " : " < ") << ub << "; "
                  << (step != 1 ? (iv_name + " += " + std::to_string(step))
                                : ("++" + iv_name))
                  << ") {\n";
      IncrIndent();
      continue;
    }
    // Multi-dim source (e.g. `foreach index` over a tuple with-name): fall
    // through to the matcher path below, which expands nested scalar loops.

    auto cname = rng->GetRVName();
    for (auto iv_name : within_map.at(InScopeName(cname))) {
      auto iv_ty = GetSymbolType(UnScopedName(iv_name));
      assert(IsActualBoundedIntegerType(iv_ty));
      auto iv_bty = cast<BoundedType>(iv_ty);
      IndStream() << "for (" << SSMName(iv_name, IsHost()) << " = "
                  << (rng->lb_mutator
                          ? ("(" + ExprSTR(rng->lb_mutator, IsHost()) + ")")
                          : "0")
                  << "; " << SSMName(iv_name, IsHost()) << " < "
                  << UnScopedExpr(ValueSTR(iv_bty->GetUpperBound()))
                  << (rng->ub_mutator
                          ? (" + " + ExprSTR(rng->ub_mutator, IsHost()))
                          : "")
                  << "; ++" << SSMName(iv_name, IsHost()) << ") {\n";
      IncrIndent();
    }
  }
  return true;
}

bool HIPCodeGen::Visit(AST::InThreadsBlock& n) {
  TraceEachVisit(n);
  assert(!IsHost());
  if (!n.stmts->None()) {
    auto pred_str = ExprSTR(n.pred, false);
    ds << d_indent << "if (" << pred_str << ") {"
       << (n.async ? " // inthreads.async" : "") << "\n";
  }
  IncrDeviceIndent();
  return true;
}

bool HIPCodeGen::Visit(AST::IfElseBlock& n) {
  TraceEachVisit(n);
  if (auto c = dyn_cast<AST::Call>(n.pred->GetReference()))
    IndStream() << "if (" << CallSTR(*c) << ") {\n";
  else
    IndStream() << "if (" << ExprSTR(n.pred, IsHost()) << ") {\n";
  IncrIndent();
  emit_call = true;
  return true;
}

bool HIPCodeGen::Visit(AST::WhileBlock& n) {
  TraceEachVisit(n);
  auto& os = Stream();
  auto& indent = Indent();
  os << indent << "while (" << ExprSTR(n.GetPredicate(), IsHost()) << ") {\n";
  IncrIndent();
  return true;
}

// ============================================================================
// Call
// ============================================================================

bool HIPCodeGen::Visit(AST::Call& n) {
  TraceEachVisit(n);
  if (!emit_call) return true;

  auto& os = IsHost() ? hs : ds;
  auto& indent = IsHost() ? h_indent : d_indent;

  if (n.IsBIF()) {
    const auto func_name = n.function->name;
    if (func_name == "assert") {
      auto args = n.arguments;
      os << indent << "choreo::choreo_assert("
         << ExprSTR(args->ValueAt(0), IsHost()) << ", \"assertion failed\");\n";
      return true;
    }
    if (func_name == "print" || func_name == "println") {
      os << indent << "printf(";
      auto args = n.arguments;
      for (size_t i = 0; i < args->Count(); i++) {
        if (i > 0) os << ", ";
        os << ExprSTR(args->ValueAt(i), IsHost());
      }
      os << ");\n";
      if (func_name == "println") os << indent << "printf(\"\\n\");\n";
      return true;
    }
    if (func_name == "croq::cuda::setreg_inc" ||
        func_name == "croq::cuda::setreg_dec") {
      errs() << "warning: '" << func_name
             << "' is NVIDIA-only and has no effect on AMDGPU target.\n";
      return true;
    }
    if (n.IsArith()) {         /* fall through to CallSTR emission below */
    } else if (n.IsAtomic()) { /* fall through to CallSTR emission below */
    } else
      choreo_unreachable("builtin '" + func_name +
                         "' not supported by amdgpu.");
  }

  if (!n.IsExpr()) os << indent << CallSTR(n) << ";\n";
  return true;
}

// ============================================================================
// Return
// ============================================================================

bool HIPCodeGen::Visit(AST::Return& n) {
  TraceEachVisit(n);

  if (!void_return && NeedDeviceFunc()) {
    if (auto id = AST::GetIdentifier(*n.value)) {
      auto sym = id->name;
      auto vty = NodeType(*n.value);
      auto sty = dyn_cast<SpannedType>(vty);
      if (sty) {
        auto sname = InScopeName(sym);
        hs << h_indent << "choreo::abend_true(hipMemcpy(" << sym << ".data(), "
           << ssm.HostName(sname + "__device") << ", " << UnScopedSizeExpr(*sty)
           << ", hipMemcpyDeviceToHost));\n";
      }
    } else if (auto expr = dyn_cast<AST::Expr>(n.value);
               expr &&
               (expr->GetOp() == Op::DataOf || expr->GetOp() == Op::MDataOf)) {
      if (auto fid = cast<AST::Expr>(expr->GetR())->GetSymbol()) {
        auto vty = GetSymbolType(fid->name);
        auto sty = GetSpannedType(vty);
        if (sty) {
          auto buf_sym = fid->name + "__buf__";
          hs << h_indent << "choreo::abend_true(hipMemcpy(" << buf_sym
             << ".data(), " << buf_sym << "__device, " << UnScopedSizeExpr(*sty)
             << ", hipMemcpyDeviceToHost));\n";
        }
      }
    }
    EmitHipFree();
    auto ret_name = cgi.GetReturnSymbol(fname);
    hs << h_indent << "return " << UnScopedName(ret_name) << ";\n";
  } else if (!NeedDeviceFunc() && !void_return) {
    hs << h_indent << "return " << ExprSTR(n.value, true) << ";\n";
  } else {
    EmitHipFree();
  }
  return true;
}

void HIPCodeGen::EmitHipFree() {
  for (auto& item : cgi.GetDeviceAllocIns(fname)) {
    if (auto sty = dyn_cast<SpannedType>(item.type)) {
      (void)sty;
      if (item.attr == ParamAttr::GLOBAL_INPUT) continue;
      auto sym = UnScopedName(item.name);
      hs << h_indent << "(void)hipFree(" << sym << "__device);\n";
    }
  }
  // Free internally allocated global buffers (NamedVariableDecl with
  // Storage::GLOBAL) that are not already covered by GetDeviceAllocIns.
  std::set<std::string> freed;
  for (auto& item : cgi.GetDeviceAllocIns(fname))
    if (auto sty = dyn_cast<SpannedType>(item.type))
      freed.insert(UnScopedName(item.name) + "__device");
  for (auto& buf : global_buffers)
    if (!freed.count(buf)) hs << h_indent << "(void)hipFree(" << buf << ");\n";
  for (auto& buf : event_global_buffers)
    hs << h_indent << "(void)hipFree(" << buf << ");\n";
}

// ============================================================================
// ChunkAt subview element offset (linear index into base span)
// ============================================================================

std::string HIPCodeGen::GenOffset(const AST::ptr<AST::ChunkAt>& ca) const {
  if (!ca || ca->NoOperation()) return "0";
  return ValueSTR(ComputeChunkOffset(*ca));
}

// ============================================================================
// Expression stringification
// ============================================================================

const std::string HIPCodeGen::ExprSTR(AST::ptr<AST::Node> n,
                                      bool is_host) const {
  if (!n) return "";

  if (auto vm = dyn_cast<AST::VectorMemory>(n)) {
    if (is_host)
      choreo_unreachable("explicit vector memory cannot be emitted on host.");
    if (!vm->IsLoad())
      choreo_unreachable("vector store cannot be used as an expression.");
    return VectorMemoryLoadSTR(*vm);
  }
  if (auto vi = dyn_cast<AST::VectorIndex>(n)) {
    if (is_host)
      choreo_unreachable("explicit vector index cannot be emitted on host.");
    auto vty = cast<VectorType>(NodeType(*vi));
    auto elem = HIPNameBaseType(vty->ElemType());
    auto lanes = std::to_string(vty->ElemCount());
    if (vi->IsSplat()) {
      return std::string("choreo::vec::splat<") + elem + ", " + lanes + ">(" +
             ExprSTR(vi->Start(), is_host) + ")";
    }
    auto start =
        vi->HasAffineArgs() ? ExprSTR(vi->Start(), is_host) : std::string("0");
    auto stride =
        vi->HasAffineArgs() ? ExprSTR(vi->Stride(), is_host) : std::string("1");
    return std::string("choreo::vec::iota<") + elem + ", " + lanes + ">(" +
           start + ", " + stride + ")";
  }

  if (auto lit = dyn_cast<AST::IntLiteral>(n))
    return std::visit([](auto v) { return std::to_string(v); }, lit->value);
  if (auto lit = dyn_cast<AST::FloatLiteral>(n)) { return lit->SourceSTR(); }
  if (auto id = dyn_cast<AST::Identifier>(n)) {
    auto sname = InScopeNameForRef(id->name);
    if (within_map.count(sname) && within_map.at(sname).size() > 1) {
      std::string r;
      size_t i = 0;
      for (auto& iv_name : within_map.at(sname)) {
        if (i++ > 0) r += ", ";
        r += UnScopedName(SSMName(iv_name, is_host));
      }
      return r;
    }
    if (is_host && ssm.HasHostName(sname)) return ssm.HostName(sname);
    if (!is_host && ssm.HasDeviceName(sname)) return ssm.DeviceName(sname);
    auto sname2 = InScopeName(id->name);
    if (is_host && ssm.HasHostName(sname2)) return ssm.HostName(sname2);
    if (!is_host && ssm.HasDeviceName(sname2)) return ssm.DeviceName(sname2);
    return id->name;
  }
  if (auto ce = dyn_cast<AST::CastExpr>(n)) {
    if (isa<VectorType>(NodeType(*ce->GetR()))) {
      if (ce->IsForeignCast())
        choreo_unreachable(
            "foreign casts are not supported on explicit vectors.");
      return std::string("choreo::vec::cast<") + HIPNameBaseType(ce->ToType()) +
             ">(" + ExprSTR(ce->GetR(), is_host) + ")";
    }
    if (ce->IsForeignCast())
      return "((" + ce->ForeignType() + ")" + ExprSTR(ce->GetR(), is_host) +
             ")";
    return std::string("static_cast<") + HIPNameBaseType(ce->ToType()) + ">(" +
           ExprSTR(ce->GetR(), is_host) + ")";
  }
  if (auto expr = dyn_cast<AST::Expr>(n)) {
    auto op = expr->GetOp();
    if (expr->IsUnary() && op == Op::Cast) {
      return ExprSTR(expr->GetR(), is_host);
    }
    if (op == Op::SizeOf) {
      auto se = expr->Opts().GetSize();
      if (IsValidValueItem(se)) return ValueSTR(se);
      return "sizeof(" + ExprSTR(expr->GetR(), is_host) + ")";
    }
    if (op == Op::PreInc) return "++" + ExprSTR(expr->GetR(), is_host);
    if (op == Op::PreDec) return "--" + ExprSTR(expr->GetR(), is_host);
    if (op == Op::PostInc) return ExprSTR(expr->GetR(), is_host) + "++";
    if (op == Op::PostDec) return ExprSTR(expr->GetR(), is_host) + "--";
    if (op == Op::BitNot) return "(~" + ExprSTR(expr->GetR(), is_host) + ")";
    if (op == Op::LogicNot) return "(!" + ExprSTR(expr->GetR(), is_host) + ")";
    if (op == Op::AddrOf) {
      if (auto id = AST::GetIdentifier(expr->GetR()))
        return ExprSTR(id, is_host);
      return "&(" + ExprSTR(expr->GetR(), is_host) + ")";
    }
    if (op == Op::GetIth) return ExprSTR(expr->GetR(), is_host);
    if (op == Op::GetUBound) {
      auto rty = cast<BoundedType>(NodeType(*expr->GetR()));
      if (rty->Dims() == 1) return ValueSTR(rty->GetUpperBound());
    }
    if (expr->IsUnary()) {
      return Choreo::STR(expr->op) + "(" + ExprSTR(expr->GetR(), is_host) + ")";
    }
    if (op == Op::CeilDiv) {
      return "((" + ExprSTR(expr->GetL(), is_host) + " + " +
             ExprSTR(expr->GetR(), is_host) + " - 1) / " +
             ExprSTR(expr->GetR(), is_host) + ")";
    }
    if (op == Op::ElemOf) {
      if (AST::IsEventGenerationAt(*expr)) {
        auto event_array = cast<EventArrayType>(NodeType(*expr->GetL()));
        auto extent = VIInt(event_array->Dimension(0));
        assert(extent && *extent > 0);
        return ExprSTR(expr->GetL(), is_host) + "[(" +
               ExprSTR(expr->GetR(), is_host) + ") % " +
               std::to_string(*extent) + "]";
      }
      return ExprSTR(expr->GetL(), is_host) + "[" +
             ExprSTR(expr->GetR(), is_host) + "]";
    }
    if (expr->IsTernary()) {
      if (isa<VectorType>(NodeType(*expr->GetC()))) {
        auto result_ty = cast<VectorType>(NodeType(*expr));
        auto result_elem = result_ty->ElemType();
        auto lanes = std::to_string(result_ty->ElemCount());
        auto ArmSTR = [&](const ptr<AST::Node>& arm) {
          auto arm_ty = NodeType(*arm);
          auto value = OpExprSTR(arm, "", true, is_host);
          if (auto vty = dyn_cast<VectorType>(arm_ty)) {
            if (vty->ElemType() == result_elem) return value;
            return std::string("choreo::vec::cast<") +
                   HIPNameBaseType(result_elem) + ">(" + value + ")";
          }
          return std::string("choreo::vec::splat<") +
                 HIPNameBaseType(result_elem) + ", " + lanes + ">(" + value +
                 ")";
        };
        return "choreo::vec::select(" +
               OpExprSTR(expr->GetC(), "", true, is_host) + ", " +
               ArmSTR(expr->GetL()) + ", " + ArmSTR(expr->GetR()) + ")";
      }
      return "(" + ExprSTR(expr->GetC(), is_host) + " ? " +
             ExprSTR(expr->GetL(), is_host) + " : " +
             ExprSTR(expr->GetR(), is_host) + ")";
    }
    if (expr->IsBinary()) {
      return "(" + ExprSTR(expr->GetL(), is_host) + " " +
             Choreo::STR(expr->op) + " " + ExprSTR(expr->GetR(), is_host) + ")";
    }
    if (op == Op::UBound) {
      auto lty = NodeType(*expr->GetL());
      if (IsActualBoundedIntegerType(lty))
        return ValueSTR(cast<BoundedType>(lty)->GetUpperBound());
      return "(" + ExprSTR(expr->GetL(), is_host) + " * " +
             ExprSTR(expr->GetR(), is_host) + ")";
    }
    if (op == Op::UBoundAdd || op == Op::UBoundSub)
      return ExprSTR(expr->GetL(), is_host);
    if (expr->IsBinary()) {
      return "(" + ExprSTR(expr->GetL(), is_host) + " " +
             Choreo::STR(expr->op) + " " + ExprSTR(expr->GetR(), is_host) + ")";
    }
    if (op == Op::DataOf || op == Op::MDataOf) {
      if (auto id = cast<AST::Expr>(expr->GetR())->GetSymbol()) {
        auto sname = InScopeName(id->name) + ".data";
        if (!is_host && ssm.HasDeviceName(sname)) return ssm.DeviceName(sname);
        return id->name;
      }
    }
    if (auto ref = expr->GetReference()) return ExprSTR(ref, is_host);
  }
  if (auto ca = dyn_cast<AST::ChunkAt>(n)) {
    auto sym_name = ca->RefSymbol();
    auto sname = InScopeName(sym_name);
    std::string base_expr;
    if (is_host && ssm.HasHostName(sname))
      base_expr = ssm.HostName(sname);
    else if (!is_host && ssm.HasDeviceName(sname))
      base_expr = ssm.DeviceName(sname);
    else
      base_expr = sym_name;

    if (ca->NoOperation()) return base_expr;

    auto offset_str = GenOffset(ca);
    if (offset_str == "0") return base_expr;

    auto sty = GetSpannedType(NodeType(*ca));
    assert(sty && "ChunkAt with span operations expects a SpannedType.");
    auto bt_name = HIPNameBaseType(sty->ElementType());
    return std::string("((") + bt_name + "*)(" + base_expr + ") + " +
           offset_str + ")";
  }
  if (auto da = dyn_cast<AST::DataAccess>(n)) {
    auto sym = da->GetDataName();
    auto sname = InScopeNameForRef(sym);
    std::string base = UnScopedName(SSMName(sname, is_host));
    if (da->AccessElement()) {
      auto sty = GetSpannedType(GetSymbolType(sym));
      if (sty) {
        std::ostringstream oss;
        oss << "*((" << HIPNameBaseType(sty->ElementType()) << "*)" << base;
        auto shape = sty->GetShape();
        const auto& strides = sty->GetStrides();
        if (IsFlatContiguousLayout(shape, strides)) {
          size_t idx = 0;
          for (auto item : da->GetIndices()) {
            if (auto id_node = AST::GetIdentifier(item)) {
              auto id_sname = InScopeNameForRef(id_node->name);
              if (within_map.count(id_sname) &&
                  within_map.at(id_sname).size() > 1) {
                for (auto& iv : within_map.at(id_sname)) {
                  auto offset_vi = sbe::sym(iv);
                  if (shape.Rank() > idx + 1)
                    offset_vi =
                        offset_vi * shape.TrimDims(idx + 1).ElementCountValue();
                  SimplifyExpression(offset_vi);
                  if (!sbe::ceq(offset_vi, sbe::nu(0)))
                    oss << " + " << ValueSTR(offset_vi);
                  ++idx;
                }
                continue;
              }
            }
            oss << " + ";
            if (shape.Rank() > idx + 1)
              oss << ExprSTR(item, is_host) << " * "
                  << ValueSTR(shape.TrimDims(idx + 1).ElementCountValue());
            else
              oss << ExprSTR(item, is_host);
            ++idx;
          }
        } else {
          auto stride_at = [&](size_t i) -> ValueItem {
            return i < strides.size() ? strides[i] : sbe::nu(1);
          };
          auto append_offset = [&](ValueItem offset_vi) {
            offset_vi = SimplifyExpression(offset_vi);
            if (!sbe::ceq(offset_vi, sbe::nu(0)))
              oss << " + " << ValueSTR(offset_vi);
          };
          size_t idx = 0;
          for (auto item : da->GetIndices()) {
            if (auto id_node = AST::GetIdentifier(item)) {
              auto id_sname = InScopeNameForRef(id_node->name);
              if (within_map.count(id_sname) &&
                  within_map.at(id_sname).size() > 1) {
                for (auto& iv : within_map.at(id_sname)) {
                  append_offset(sbe::sym(iv) * stride_at(idx));
                  ++idx;
                }
              } else {
                append_offset(sbe::sym(id_sname) * stride_at(idx));
                ++idx;
              }
            } else if (auto int_lit = AST::GetIntLiteral(*item)) {
              append_offset(sbe::nu(int_lit->Val()) * stride_at(idx));
              ++idx;
            } else {
              if (!sbe::ceq(stride_at(idx), sbe::nu(1)))
                oss << " + (" << ExprSTR(item, is_host) << ") * "
                    << ValueSTR(stride_at(idx));
              else
                oss << " + (" << ExprSTR(item, is_host) << ")";
              ++idx;
            }
          }
        }
        oss << ")";
        return oss.str();
      }
    }
    return base;
  }
  if (auto np = dyn_cast<AST::Nullptr>(n)) return "nullptr";
  if (auto bl = dyn_cast<AST::BoolLiteral>(n))
    return bl->value ? "true" : "false";
  if (auto sl = dyn_cast<AST::StringLiteral>(n)) return sl->EscapedVal();
  if (auto ii = dyn_cast<AST::IntIndex>(n)) return ExprSTR(ii->value, is_host);
  if (auto it = dyn_cast<AST::IntTuple>(n)) {
    std::string r = "{";
    int i = 0;
    for (auto& v : it->GetValues()->AllValues()) {
      if (i++ > 0) r += ", ";
      r += ExprSTR(v, is_host);
    }
    return r + "}";
  }
  if (auto call = dyn_cast<AST::Call>(n)) return CallSTR(*call);
  if (auto mv = dyn_cast<AST::MultiValues>(n)) {
    if (mv->Count() == 1) return ExprSTR(mv->ValueAt(0), is_host);
  }

  choreo_unreachable("unsupported expression in HIP codegen: " + PSTR(n));
}

const std::string HIPCodeGen::OpExprSTR(AST::ptr<AST::Node> n,
                                        const std::string&, bool,
                                        bool is_host) const {
  return ExprSTR(n, is_host);
}

const std::string HIPCodeGen::CallSTR(AST::Call& n) const {
  if (n.IsAtomic()) {
    static const std::unordered_map<std::string, std::string> atomic_map = {
        {"__atomic_add", "atomicAdd"},   {"__atomic_sub", "atomicSub"},
        {"__atomic_exch", "atomicExch"}, {"__atomic_min", "atomicMin"},
        {"__atomic_max", "atomicMax"},   {"__atomic_and", "atomicAnd"},
        {"__atomic_or", "atomicOr"},     {"__atomic_xor", "atomicXor"},
        {"__atomic_cas", "atomicCAS"}};
    auto it = atomic_map.find(n.function->name);
    assert(it != atomic_map.end());
    std::string result = it->second + "(";
    size_t i = 0;
    for (auto& a : n.GetArguments()) {
      if (i > 0) result += ", ";
      if (i == 0)
        result += "&(" + OpExprSTR(a, "", true, IsHost()) + ")";
      else
        result += OpExprSTR(a, "", true, IsHost());
      ++i;
    }
    result += ")";
    return result;
  }

  if (n.IsArith()) {
    static const std::unordered_map<std::string, std::string> arith_map = {
        {"__sqrt", "sqrtf"},
        {"__rsqrt", "rsqrtf"},
        {"__exp", "expf"},
        {"__exp2f", "exp2f"},
        {"__expm1", "expm1f"},
        {"__log", "logf"},
        {"__log1p", "log1pf"},
        {"__pow", "powf"},
        {"__sin", "sinf"},
        {"__cos", "cosf"},
        {"__tan", "tanf"},
        {"__asin", "asinf"},
        {"__acos", "acosf"},
        {"__atan", "atanf"},
        {"__atan2", "atan2f"},
        {"__sinh", "sinhf"},
        {"__cosh", "coshf"},
        {"__tanh", "tanhf"},
        {"__ceil", "ceilf"},
        {"__floor", "floorf"},
        {"__round", "roundf"},
        {"__abs", "fabsf"},
        {"__fabs", "fabsf"},
        {"__fmod", "fmodf"},
        {"__fmax", "fmaxf"},
        {"__fmin", "fminf"},
        {"__fmaf", "fmaf"},
        {"__frcp_rn", "__frcp_rn"},
        {"__isfinite", "isfinite"},
        {"__sign", "__fsignbit"},
        {"__gelu", "__gelu"},
        {"__sigmoid", "__sigmoid"},
        {"__softplus", "__softplus"},
    };

    const auto& args = n.GetArguments();
    const auto result_ty = n.GetType();
    const auto result_vty = dyn_cast<VectorType>(result_ty);
    const auto elem_type = result_vty ? result_vty->ElemType()
                                      : ScalarOrVectorElementType(result_ty);
    const bool is_minmax =
        n.function->name == "__min" || n.function->name == "__max";
    const auto mapped_name = [&]() -> std::string {
      auto it = arith_map.find(n.function->name);
      return (it != arith_map.end()) ? it->second : n.function->name;
    };
    const auto combine_minmax = [&](const std::string& lhs,
                                    const std::string& rhs) -> std::string {
      const bool is_min = n.function->name == "__min";
      if (elem_type == BaseType::F32 || elem_type == BaseType::F64) {
        const bool f64 = elem_type == BaseType::F64;
        auto fn = is_min ? (f64 ? "fmin" : "fminf") : (f64 ? "fmax" : "fmaxf");
        return std::string(fn) + "(" + lhs + ", " + rhs + ")";
      }
      return "((" + lhs + ")" + (is_min ? " < " : " > ") + "(" + rhs + ") ? (" +
             lhs + ") : (" + rhs + "))";
    };

    if (result_vty) {
      auto result_type = "choreo::vec::simd<" +
                         std::string(HIPNameBaseType(result_vty->ElemType())) +
                         ", " + std::to_string(result_vty->ElemCount()) + ">";
      if (elem_type == BaseType::F16 || elem_type == BaseType::BF16) {
        const auto* elem = HIPNameBaseType(result_vty->ElemType());
        const auto lanes = std::to_string(result_vty->ElemCount());
        auto arg_ref = [&](size_t i) -> std::string {
          std::string ref = "a" + std::to_string(i);
          if (auto arg_vty = dyn_cast<VectorType>(NodeType(*args[i]))) {
            if (arg_vty->ElemType() != result_vty->ElemType())
              ref = "choreo::vec::cast<" + std::string(elem) + ">(" + ref + ")";
          } else {
            ref = "choreo::vec::splat<" + std::string(elem) + ", " + lanes +
                  ">(" + ref + ")";
          }
          return ref;
        };
        auto fold = [&](const std::string& fn) -> std::string {
          std::string expr = arg_ref(0);
          for (size_t i = 1; i < args.size(); ++i)
            expr = "choreo::vec::" + fn + "(" + expr + ", " + arg_ref(i) + ")";
          return expr;
        };
        std::string body;
        const auto& fname = n.function->name;
        if (args.empty()) {
          // No arguments: leave body empty and use the generic path.
        } else if (fname == "__min" || fname == "__max") {
          body = fold(fname == "__min" ? "min" : "max");
        } else if (fname == "__fmaf" && args.size() == 3) {
          body = "choreo::vec::fma(" + arg_ref(0) + ", " + arg_ref(1) + ", " +
                 arg_ref(2) + ")";
        } else if (fname == "__fabs" && args.size() == 1) {
          body = "choreo::vec::abs(" + arg_ref(0) + ")";
        } else if (fname == "__exp2f" && args.size() == 1) {
          body = "choreo::vec::exp2(" + arg_ref(0) + ")";
        } else if (fname == "__sqrt" && args.size() == 1) {
          body = "choreo::vec::sqrt(" + arg_ref(0) + ")";
        } else if (fname == "__rsqrt" && args.size() == 1) {
          body = "choreo::vec::rsqrt(" + arg_ref(0) + ")";
        }
        if (!body.empty()) {
          std::ostringstream expr;
          expr << "[](";
          for (size_t i = 0; i < args.size(); ++i) {
            if (i) expr << ", ";
            expr << "auto&& a" << i;
          }
          expr << ") -> " << result_type << " { return " << body << "; }(";
          for (size_t i = 0; i < args.size(); ++i) {
            if (i) expr << ", ";
            expr << OpExprSTR(args[i], "", true, IsHost());
          }
          expr << ")";
          return expr.str();
        }
      }
      auto lane_arg = [&](size_t arg_index, size_t lane) -> std::string {
        std::string value = "a" + std::to_string(arg_index);
        if (isa<VectorType>(NodeType(*args[arg_index])))
          value += "[" + std::to_string(lane) + "]";
        return value;
      };
      auto scalar_lane_expr = [&](size_t lane) -> std::string {
        if (is_minmax) {
          assert(!args.empty() && "__min/__max expects arguments");
          std::string value = lane_arg(0, lane);
          for (size_t i = 1; i < args.size(); ++i)
            value = combine_minmax(value, lane_arg(i, lane));
          return value;
        }
        std::ostringstream call;
        call << mapped_name() << "(";
        for (size_t i = 0; i < args.size(); ++i) {
          if (i) call << ", ";
          call << lane_arg(i, lane);
        }
        call << ")";
        return call.str();
      };

      std::ostringstream lanes;
      lanes << "[](";
      for (size_t i = 0; i < args.size(); ++i) {
        if (i) lanes << ", ";
        lanes << "auto&& a" << i;
      }
      lanes << ") -> " << result_type << " { return " << result_type << "{{";
      for (size_t lane = 0; lane < result_vty->ElemCount(); ++lane) {
        if (lane) lanes << ", ";
        lanes << scalar_lane_expr(lane);
      }
      lanes << "}}; }(";
      for (size_t i = 0; i < args.size(); ++i) {
        if (i) lanes << ", ";
        lanes << OpExprSTR(args[i], "", true, IsHost());
      }
      lanes << ")";
      return lanes.str();
    }

    if (is_minmax) {
      assert(!args.empty() && "__min/__max expects arguments");
      if (args.size() == 1) return OpExprSTR(args[0], "", true, IsHost());
      std::ostringstream call;
      call << "[](";
      for (size_t i = 0; i < args.size(); ++i) {
        if (i) call << ", ";
        call << "auto a" << i;
      }
      call << ") { return ";
      std::string value = "a0";
      for (size_t i = 1; i < args.size(); ++i)
        value = combine_minmax(value, "a" + std::to_string(i));
      call << value << "; }(";
      for (size_t i = 0; i < args.size(); ++i) {
        if (i) call << ", ";
        call << OpExprSTR(args[i], "", true, IsHost());
      }
      call << ")";
      return call.str();
    }

    std::string func = mapped_name();
    std::string result = func + "(";
    if (n.arguments) {
      for (size_t i = 0; i < n.arguments->Count(); i++) {
        if (i > 0) result += ", ";
        result += OpExprSTR(n.arguments->ValueAt(i), "", true, IsHost());
      }
    }
    result += ")";
    return result;
  }

  std::string result = n.function->name + "(";
  if (n.arguments) {
    for (size_t i = 0; i < n.arguments->Count(); i++) {
      if (i > 0) result += ", ";
      result += ExprSTR(n.arguments->ValueAt(i), IsHost());
    }
  }
  result += ")";
  return result;
}

const std::string HIPCodeGen::ValueSTR(const ValueItem& vi, bool, bool) const {
  if (!IsValidValueItem(vi)) choreo_unreachable("invalid value item.");
  if (auto iv = VIInt(vi))
    return std::to_string(*iv);
  else if (auto sv = VISym(vi)) {
    auto res = UnScopedExpr(SSMName(sv.value(), IsHost()));
    return res;
  } else if (auto bo = VIBop(vi)) {
    std::string op = OpCodeToStr(bo->GetOpCode());
    return "(" + ValueSTR(bo->GetLeft()) + " " + op + " " +
           ValueSTR(bo->GetRight()) + ")";
  } else if (auto uo = VIUop(vi)) {
    std::string op = OpCodeToStr(uo->GetOpCode());
    return op + "(" + ValueSTR(uo->GetOperand()) + ")";
  }
  return PSTR(vi);
}

const std::string HIPCodeGen::ValueSTR(const ValueList& vl, bool ll, bool shp,
                                       const std::string& sep) const {
  std::string result;
  for (size_t i = 0; i < vl.size(); i++) {
    if (i > 0) result += sep;
    result += ValueSTR(vl[i], ll, shp);
  }
  return result;
}

const std::string HIPCodeGen::ShapeSTR(const Shape& s, bool ll,
                                       const std::string& sep, BaseType) const {
  return ValueSTR(s.Value(), ll, false, sep);
}

// ============================================================================
// Emit headers and source
// ============================================================================

void HIPCodeGen::EmitFixedHostHead() {
  std::ostringstream oss;
  oss << R"(
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#define __CHOREO_TARGET_AMDGPU__ 1
#include "choreo.h"

#include <hip/hip_cooperative_groups.h>
#include <hip/hip_runtime.h>

)";
  code_segments.push_back(oss.str());
}

void HIPCodeGen::EmitFixedDeviceHead() {
  // No separate device head needed for HIP (single-source model)
}

void HIPCodeGen::EmitSource() {
  for (auto& code : code_segments) {
    if (EnableLineDirective())
      outs() << PinLineDirectivePerGeneratedLine(code) << "\n";
    else
      outs() << code << "\n";
  }
}

void HIPCodeGen::EmitScript(std::ostream& os, const std::string& exe_fn) {
  auto filename = RemoveDirectoryPrefix(
      RemoveSuffix(OptionRegistry::GetInstance().GetInputFileName(), ".co"));

  os << R"script(#!/usr/bin/env bash

# Choreo-generated bash script to compile HIP code for AMD GPU
# ROCm/HSA requires sufficient locked memory; raise if permitted.
ulimit -l unlimited 2>/dev/null || true
)script";

  if (RequiresE2ECompilation(CCtx().GetOutputKind())) {
#ifdef __CHOREO_ROCM_DIR__
    os << "\nif [ -z \"${ROCM_HOME}\" ]; then";
    os << "\n  export ROCM_HOME=" << STRINGIZE(__CHOREO_ROCM_DIR__);
    os << "\nfi\n";
#endif
  }

  os << R"script(
if [ -z "${ROCM_HOME}" ]; then
  if [ -d "/opt/rocm" ]; then
    export ROCM_HOME=/opt/rocm
  else
    echo "failed to find the ROCm installation."
    echo "install ROCm or set ROCM_HOME to the ROCm installation directory."
    exit 1
  fi
fi

if [ ! -f ${ROCM_HOME}/bin/hipcc ]; then
  echo "failed to find hipcc in ${ROCM_HOME}/bin."
  exit 1
fi

HIPCC=${ROCM_HOME}/bin/hipcc

)script";

  std::string build_path = CreateUniquePath();
  auto cc_file = build_path + "/__choreo_hip_" + filename + ".hip";
  auto exe_file = exe_fn;
  if (exe_file.empty())
    exe_file = build_path + "/__choreo_hip_" + filename + ".exe";
  os << "rm -fr " << build_path << "\n";
  os << "mkdir -p " << build_path << "\n\n";

  os << "cat <<'EOF' > " << build_path << "/choreo.h\n";
  os << __choreo_header_as_string << "\nEOF\n\n";
  os << "cat <<'EOF' > " << build_path << "/choreo_types.h\n";
  os << __choreo_types_header_as_string << "\nEOF\n\n";
  os << "cat <<'EOF' > " << build_path << "/choreo_vec.h\n";
  os << __choreo_vec_header_as_string << "\nEOF\n\n";

  os << "cat <<'EOF' > " << cc_file << "\n";
  for (auto& code : code_segments) {
    if (EnableLineDirective())
      os << PinLineDirectivePerGeneratedLine(code) << "\n";
    else
      os << code << "\n";
  }
  os << "\nEOF\n\n";

  auto arch_str = ToLower(CCtx().GetArch());
  os << "amdgpu_arch=" << arch_str << "\n";

  os << R"script(
show_usage() {
  echo "  Usage: $0 <actions>"
  echo ""
  echo "  Options:"
  echo "   --execute,           Compile and execute"
  echo "   --compile-link,      Compile and link"
  echo "   --compile-module,    Compile to object"
  echo ""
}

action_compile_module() {
)script";
  os << "  ${HIPCC} -c --offload-arch=${amdgpu_arch} -std=c++17 -I"
     << build_path << " " << cc_file << " -o " << build_path << "/__choreo_hip_"
     << filename << ".o\n";
  os << "}\n\n";

  os << "action_compile_link() {\n";
  os << "  ${HIPCC} --offload-arch=${amdgpu_arch} -std=c++17 -I" << build_path
     << " " << cc_file << " -o " << exe_file << "\n";
  os << "}\n\n";

  os << "action_execute() {\n";
  os << "  action_compile_link\n";
  os << "  " << exe_file << "\n";
  os << "}\n\n";

  os << R"script(
case "${1:-}" in
  --execute)        action_execute ;;
  --compile-link)   action_compile_link ;;
  --compile-module) action_compile_module ;;
  *)                show_usage ;;
esac
)script";
}

bool HIPCodeGen::CompileWithScript(const std::string& action) {
  std::string script_path = cmp_dir + "/__choreo_hip_compile.sh";
  std::filesystem::create_directories(cmp_dir);

  {
    std::ofstream ofs(script_path);
    if (!ofs) {
      errs() << "Failed to create compile script at " << script_path << "\n";
      return false;
    }
    auto out_fn = OptionRegistry::GetInstance().GetOutputFileName();
    EmitScript(ofs, out_fn.empty() ? "" : out_fn);
  }

  std::string cmd = "bash " + script_path + " " + action + " 2>&1";
  int ret = std::system(cmd.c_str());
  if (ret != 0) {
    errs() << "HIP compilation failed (exit code " << ret << ").\n";
    return false;
  }
  return true;
}
