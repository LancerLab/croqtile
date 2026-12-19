#ifndef __CHOREO_EARLY_SEMANTICS_CHECK_HPP__
#define __CHOREO_EARLY_SEMANTICS_CHECK_HPP__

// This apply the type check and symbol table generation

#include <unordered_set>

#include "derivation.hpp"
#include "typeresolve.hpp"
#include "visitor.hpp"

namespace Choreo {

struct EarlySemantics : public VisitorWithScope {
private:
  TypeConstraints type_equals{this, true};

  AttributeDeriver mutables{this, "mutables"};
  AttributeDeriver diverges{this, "diverges"};
  AttributeDeriver vector_units{this, "vector-units"};
  std::vector<ptr<AST::DeviceFunctionDecl>> device_functions;

private:
  bool in_decl =
      false; // we need context to judge if it is declaration or reference
  bool allow_named_dim = false;   // tolerate same symbols (mdspan param only)
  bool in_template_param = false; // we are visiting template parameter list
  std::string assign_id;
  bool requires_return =
      false; // only void function does not require return value
  bool found_return = false;
  bool return_deduction = false;
  int pl_depth = 0;
  std::vector<int> pl_depths;
  bool explicit_pl = false;
  std::stack<ParallelLevel> explicit_pl_stk;
  bool allow_auto_threading = false;
  bool inside_loop = false;

  std::vector<int> inthreads_levels;

  std::unordered_set<std::string>
      with_syms; // symbol defined in with-in statement
  // Vector types need their width before shape inference. Track only immutable
  // integer constant bindings; never treat a runtime scalar as a lane count.
  std::unordered_map<std::string, int64_t> integer_constants;
  std::optional<int64_t> IntegerConstant(const ptr<AST::Node>&);
  void RecordIntegerConstant(const std::string&, std::optional<int64_t>);
  std::unordered_set<std::string> mma_fragment_symbols;
  std::unordered_set<const AST::DataAccess*> vector_memory_addresses;

  std::unordered_set<std::string> optional_global_params;
  struct OptionalGuardFrame {
    std::unordered_set<std::string> then_guard;
    std::unordered_set<std::string> else_guard;
    std::unordered_set<std::string> active_guard;
    bool presence_test = false;
  };
  std::vector<OptionalGuardFrame> optional_guard_frames;
  int in_optional_presence_pred = 0;

  // Intrinsic passthrough: prefixes registered via __pragma_croq_intrinsic
  // are stored in CCtx() and checked via CCtx().MatchIntrinsicPrefix().
  bool MatchIntrinsicPrefix(const std::string& name) const {
    return CCtx().MatchIntrinsicPrefix(name);
  }

  FutureBufferInfo& FBInfo() { return FCtx(fname).GetFutureBufferInfo(); }

private:
  bool BeforeVisitImpl(AST::Node&) override;
  bool AfterVisitImpl(AST::Node&) override;
  bool InMidVisitImpl(AST::Node&) override;

  ptr<AST::Identifier> GetOptionalPresenceId(const ptr<AST::Expr>&,
                                             bool&) const;
  bool IsOptionalGuarded(const std::string&) const;

  bool ReportErrorWhenUseBeforeDefine(const location&, const std::string&);
  bool ReportErrorWhenViolateODR(const location&, const std::string&,
                                 const char*, int,
                                 const ptr<Type>& = MakeUnknownType());

  void MutateNodeType(AST::Node& n, const ptr<Type>& ty, bool mutate) {
    if (mutate)
      n.SetType(MutateType(ty));
    else
      n.SetType(ty);
    if (debug_visit)
      VST_DEBUG(dbgs() << "Set type of "; n.InlinePrint(dbgs());
                dbgs() << " as " << PSTR(n.GetType()) << "\n");
  }
  void SetNodeType(AST::Node& n, const ptr<Type>& ty) {
    n.SetType(ty);
    VST_DEBUG(dbgs() << "Set type of "; n.InlinePrint(dbgs());
              dbgs() << " as " << PSTR(n.GetType()) << "\n");
  }
  void ModifySymbolType(const std::string& n, const ptr<Type>& ty) {
    SSTab().ModifySymbolType(n, ty);
    VST_DEBUG(dbgs() << "Modify type of " << n << " as " << PSTR(ty) << "\n");
  }

  virtual void TraceEachVisit(AST::Node& n, bool detail = false,
                              const std::string& m = "") const {
    if (!trace_visit) return;
    dbgs() << m;
    if (detail)
      n.InlinePrint(dbgs());
    else
      dbgs() << n.TypeNameString();
    dbgs() << "\n";
  }

private:
  // shared routine for declarations inside NameVariableDecl and Assignment
  bool CheckInitializerType(const ptr<Type>&, const std::string&,
                            const location&);
  using DeviceTemplateParam = AST::DeviceFunctionDecl::DeviceTemplateParam;
  bool ParseTemplateParams(std::string input,
                           std::vector<DeviceTemplateParam>& template_params);

public:
  EarlySemantics() : VisitorWithScope("sema") {
    //    if (trace_visit) debug_visit = true; // force debug when tracing
    if (debug_visit) {
      trace_visit = true;
      type_equals.SetDebug(true);
    }
  }
  ~EarlySemantics() {}

  bool Visit(AST::MultiNodes&) override;
  bool Visit(AST::MultiValues&) override;
  bool Visit(AST::IntLiteral&) override;
  bool Visit(AST::FloatLiteral&) override;
  bool Visit(AST::StringLiteral&) override;
  bool Visit(AST::BoolLiteral&) override;
  bool Visit(AST::Expr&) override;
  bool Visit(AST::CastExpr&) override;
  bool Visit(AST::AttributeExpr&) override;
  bool Visit(AST::MultiDimSpans&) override;
  bool Visit(AST::NamedTypeDecl&) override;
  bool Visit(AST::NamedVariableDecl&) override;
  bool Visit(AST::IntTuple&) override;
  bool Visit(AST::DataAccess&) override;
  bool Visit(AST::VectorIndex&) override;
  bool Visit(AST::VectorMemory&) override;
  bool Visit(AST::VectorCursor&) override;
  bool Visit(AST::VectorCursorMemory&) override;
  bool Visit(AST::VectorCursorStride&) override;
  bool Visit(AST::Assignment&) override;
  bool Visit(AST::IntIndex&) override;
  bool Visit(AST::DataType&) override;
  bool Visit(AST::Identifier&) override;
  bool Visit(AST::Parameter&) override;
  bool Visit(AST::ParamList&) override;
  bool Visit(AST::ParallelBy&) override;
  bool Visit(AST::WhereBind&) override;
  bool Visit(AST::WithIn&) override;
  bool Visit(AST::WithBlock&) override;
  bool Visit(AST::Memory&) override;
  bool Visit(AST::SpanAs&) override;
  bool Visit(AST::DMA&) override;
  bool Visit(AST::BufferMap&) override;
  bool Visit(AST::MMA&) override;
  bool Visit(AST::ChunkAt&) override;
  bool Visit(AST::Wait&) override;
  bool Visit(AST::Trigger&) override;
  bool Visit(AST::Break&) override;
  bool Visit(AST::Yield&) override;
  bool Visit(AST::Call&) override;
  bool Visit(AST::AsmStmt&) override;
  bool Visit(AST::Rotate&) override;
  bool Visit(AST::Synchronize&) override;
  bool Visit(AST::Select&) override;
  bool Visit(AST::Return&) override;
  bool Visit(AST::RangeExpr&) override;
  bool Visit(AST::ForeachBlock&) override;
  bool Visit(AST::InThreadsBlock&) override;
  bool Visit(AST::WhileBlock&) override;
  bool Visit(AST::IfElseBlock&) override;
  bool Visit(AST::FunctionDecl&) override;
  bool Visit(AST::ChoreoFunction&) override;
  bool Visit(AST::CppSourceCode&) override;
  bool Visit(AST::DeviceFunctionDecl&) override;
  bool Visit(AST::Program&) override;
};
} // end namespace Choreo

#endif // __CHOREO_EARLY_SEMANTICS_CHECK_HPP__
