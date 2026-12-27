#ifndef __CHOREO_VISITOR_HPP__
#define __CHOREO_VISITOR_HPP__

#include <cstring>
#include <unistd.h>
#include <unordered_set>

#include "ast.hpp"
#include "choreo_template.hpp"
#include "colors.hpp"
#include "infra_utils.hpp"
#include "loc.hpp"
#include "static_check_info.hpp"

namespace Choreo {

// Debug macro used for all Visitors
#define VST_DEBUG(X)                                                           \
  do {                                                                         \
    if (DebugIsEnabled()) { X; }                                               \
  } while (false)

struct Visitor {
  static constexpr const char* SprT = "*******************";
  static constexpr const char* NewL = "\n";

  virtual bool BeforeVisit(AST::Node& n) {
    if (auto f = dyn_cast<AST::ChoreoFunction>(&n)) { // per-function print
      if (print_ahead) {
        dbgs() << NewL << SprT << " Before " << name << ": " << f->name
               << " (Begin) " << SprT << NewL;
        n.Print(dbgs(), "", prt_node_ty);
        dbgs() << NewL;
        dbgs() << SprT << " Before " << name << ": " << f->name << " (End) "
               << SprT << NewL;
      }
    }
    return true;
  }

  virtual bool InMidVisit(AST::Node&) = 0; // not used by all

  virtual bool AfterVisit(AST::Node& n) {
    if (auto f = dyn_cast<AST::ChoreoFunction>(&n)) { // by function print
      if (print_after) {
        dbgs() << NewL << SprT << " After " << name << ": " << f->name
               << " (Begin) " << SprT << NewL;
        n.Print(dbgs(), "", prt_node_ty);
        dbgs() << NewL;
        dbgs() << SprT << " After " << name << ": " << f->name << " (End) "
               << SprT << NewL;
      }
      if (dsyms_after) {
        dbgs() << NewL << SprT << " Symbol Table Dump (After " << name << ") "
               << SprT << NewL;
        if (SymTab()) SymTab()->Print(dbgs());
        dbgs() << SprT << SprT << NewL;
      }
    }
    return true;
  }

  // For any visitor, it should implement all the necessary steps
  virtual bool Visit(AST::MultiNodes&) = 0;
  virtual bool Visit(AST::CompilerDirective&) = 0;
  virtual bool Visit(AST::MultiValues&) = 0;
  virtual bool Visit(AST::Nullptr&) = 0;
  virtual bool Visit(AST::NoValue&) = 0;
  virtual bool Visit(AST::IntLiteral&) = 0;
  virtual bool Visit(AST::FloatLiteral&) = 0;
  virtual bool Visit(AST::StringLiteral&) = 0;
  virtual bool Visit(AST::BoolLiteral&) = 0;
  virtual bool Visit(AST::Expr&) = 0;
  virtual bool Visit(AST::CastExpr&) = 0;
  virtual bool Visit(AST::AttributeExpr&) = 0;
  virtual bool Visit(AST::MultiDimSpans&) = 0;
  virtual bool Visit(AST::NamedTypeDecl&) = 0;
  virtual bool Visit(AST::NamedVariableDecl&) = 0;
  virtual bool Visit(AST::IntTuple&) = 0;
  virtual bool Visit(AST::DataAccess&) = 0;
  virtual bool Visit(AST::VectorIndex&) = 0;
  virtual bool Visit(AST::VectorMemory&) = 0;
  virtual bool Visit(AST::VectorCursor&) = 0;
  virtual bool Visit(AST::VectorCursorMemory&) = 0;
  virtual bool Visit(AST::VectorCursorStride&) = 0;
  virtual bool Visit(AST::Assignment&) = 0;
  virtual bool Visit(AST::IntIndex&) = 0;
  virtual bool Visit(AST::DataType&) = 0;
  virtual bool Visit(AST::Identifier&) = 0;
  virtual bool Visit(AST::Parameter&) = 0;
  virtual bool Visit(AST::ParamList&) = 0;
  virtual bool Visit(AST::ParallelBy&) = 0;
  virtual bool Visit(AST::WhereBind&) = 0;
  virtual bool Visit(AST::WithIn&) = 0;
  virtual bool Visit(AST::WithBlock&) = 0;
  virtual bool Visit(AST::Memory&) = 0;
  virtual bool Visit(AST::SpanAs&) = 0;
  virtual bool Visit(AST::DMA&) = 0;
  virtual bool Visit(AST::BufferMap&) = 0;
  virtual bool Visit(AST::MMA&) = 0;
  virtual bool Visit(AST::ApplyBlock&) = 0;
  virtual bool Visit(AST::FragTransfer&) = 0;
  virtual bool Visit(AST::FragReduce&) = 0;
  virtual bool Visit(AST::ChunkAt&) = 0;
  virtual bool Visit(AST::Wait&) = 0;
  virtual bool Visit(AST::Trigger&) = 0;
  virtual bool Visit(AST::Break&) = 0;
  virtual bool Visit(AST::Continue&) = 0;
  virtual bool Visit(AST::Yield&) = 0;
  virtual bool Visit(AST::Call&) = 0;
  virtual bool Visit(AST::Rotate&) = 0;
  virtual bool Visit(AST::Synchronize&) = 0;
  virtual bool Visit(AST::Barrier&) = 0;
  virtual bool Visit(AST::Fence&) = 0;
  virtual bool Visit(AST::Select&) = 0;
  virtual bool Visit(AST::Return&) = 0;
  virtual bool Visit(AST::RangeExpr&) = 0;
  virtual bool Visit(AST::ForeachBlock&) = 0;
  virtual bool Visit(AST::AsmStmt&) { return true; }
  virtual bool Visit(AST::InThreadsBlock&) = 0;
  virtual bool Visit(AST::WhileBlock&) = 0;
  virtual bool Visit(AST::IfElseBlock&) = 0;
  virtual bool Visit(AST::FunctionDecl&) = 0;
  virtual bool Visit(AST::ChoreoFunction&) = 0;
  virtual bool Visit(AST::CppSourceCode&) = 0;
  virtual bool Visit(AST::DeviceFunctionDecl&) = 0;
  virtual bool Visit(AST::Program&) = 0;

protected:
  // scoped variable handling
  ScopedSymbolTable scoped_symtab;
  bool use_global_symtab = false;

  std::string lvl_pfx;

protected:
  std::string name;
  bool trace_visit = false;
  bool debug_visit = false;
  bool print_ahead = false;
  bool print_after = false;
  bool dsyms_after = false;
  bool abend_after = false;
  bool prt_visitor = false;
  bool prt_node_ty = false;
  bool resolve_fns = false;
  bool disabled = false;
  mutable size_t error_count = 0;

  static std::unordered_set<std::string> AllVisitors;
  static std::unordered_set<std::string> MatchedEnvPasses;
  static std::unordered_set<std::string> KnownPassNames;

public:
  Visitor(const std::string& n, const ptr<SymbolTable>& s_tab = nullptr,
          bool ugs = false)
      : scoped_symtab(s_tab), use_global_symtab(ugs), name(ToUpper(n)) {
    if (name.empty()) choreo_unreachable("a visitor must be named.");

    KnownPassNames.insert(name);

    // to be deprecated. currently it is only used for quick debug
    if (std::getenv("TRACE")) {
      auto trace = ToUpper(std::string(std::getenv("TRACE")));
      if (ContainsExact(trace, name)) trace_visit = true;
    }

    if (std::getenv("CHOREO_TRACE_VISITOR")) {
      auto trace = ToUpper(std::string(std::getenv("CHOREO_TRACE_VISITOR")));
      if (ContainsExact(trace, name)) {
        SetTraceVisit(true);
        MatchedEnvPasses.insert("CHOREO_TRACE_VISITOR:" + name);
      }
    }

    if (std::getenv("CHOREO_DEBUG_VISITOR")) {
      auto debug = ToUpper(std::string(std::getenv("CHOREO_DEBUG_VISITOR")));
      if (ContainsExact(debug, name)) {
        SetDebugVisit(true);
        MatchedEnvPasses.insert("CHOREO_DEBUG_VISITOR:" + name);
      }
    }

    if (std::getenv("CHOREO_PRINT_BEFORE")) {
      auto before = ToUpper(std::string(std::getenv("CHOREO_PRINT_BEFORE")));
      if (ContainsExact(before, "ALLPASSES")) print_ahead = true;
      if (ContainsExact(before, name)) {
        print_ahead = true;
        MatchedEnvPasses.insert("CHOREO_PRINT_BEFORE:" + name);
      }
    }

    if (std::getenv("CHOREO_PRINT_AFTER")) {
      auto after = ToUpper(std::string(std::getenv("CHOREO_PRINT_AFTER")));
      if (ContainsExact(after, "ALLPASSES")) print_after = true;
      if (ContainsExact(after, name)) {
        print_after = true;
        MatchedEnvPasses.insert("CHOREO_PRINT_AFTER:" + name);
      }
    }

    if (std::getenv("CHOREO_DUMP_SYMTAB_AFTER")) {
      auto dump = ToUpper(std::string(std::getenv("CHOREO_DUMP_SYMTAB_AFTER")));
      if (ContainsExact(dump, name)) {
        dsyms_after = true;
        MatchedEnvPasses.insert("CHOREO_DUMP_SYMTAB_AFTER:" + name);
      }
    }

    if (std::getenv("CHOREO_STOP_AFTER_PASS")) {
      auto abend = ToUpper(std::string(std::getenv("CHOREO_STOP_AFTER_PASS")));
      if (ContainsExact(abend, name)) {
        abend_after = true;
        MatchedEnvPasses.insert("CHOREO_STOP_AFTER_PASS:" + name);
      }
    }

    if (std::getenv("CHOREO_DISABLE_VISIT")) {
      auto disable = ToUpper(std::string(std::getenv("CHOREO_DISABLE_VISIT")));
      if (ContainsExact(disable, name)) {
        disabled = true;
        MatchedEnvPasses.insert("CHOREO_DISABLE_VISIT:" + name);
      }
    }

    if (std::getenv("CHOREO_PRINT_PASSES")) prt_visitor = true;

    if (std::getenv("CHOREO_PRINT_NODETYPE")) prt_node_ty = true;

    if (std::getenv("CHOREO_ANALYZE_DEVICE_FUNCTIONS")) resolve_fns = true;
  }

  static void ValidatePassEnvVars();

  virtual ~Visitor() {}

  virtual bool DebugIsEnabled() const { return debug_visit; }
  virtual bool TraceIsEnabled() const { return trace_visit; }

  virtual void SetTraceVisit(bool t) { trace_visit = t; }
  virtual void SetDebugVisit(bool d) { debug_visit = d; }

  // simple reference to the symbol table
  virtual ScopedSymbolTable& SSTab() { return scoped_symtab; }
  virtual const ScopedSymbolTable& SSTab() const { return scoped_symtab; }

  virtual const ptr<SymbolTable> SymTab() const {
    if (auto st = scoped_symtab.GlobalSymbolTable()) return st;
    choreo_unreachable("Retrieving an invalid symbol table.");
    return nullptr;
  }

  virtual const std::string& GetName() { return name; }
  const std::string& GetNameConst() const { return name; }
  virtual const std::string& CurrentFunctionName() const {
    static const std::string empty;
    return empty;
  }

  virtual void CollectNames(std::vector<std::string>& names) const {
    names.push_back(name);
  }

  virtual void SetLevelPrefix(const std::string& pfx) { lvl_pfx = pfx; }
  const std::string LevelPrefix() const { return lvl_pfx; }

  virtual bool RunOnProgram(AST::Node& root) = 0;
  virtual bool IsAllowed(AST::Node&) const { return true; }

  virtual bool RunOnProgramImpl(AST::Node& root) {
    if (!isa<AST::Program>(&root)) {
      Error(root.LOC(), "Not running a choreo program.");
      return false;
    }

    root.accept(*this);

    if (HasError() || abend_after) return false;

    return true;
  }

public:
  // The node type can only be used when symbol table is constructed or under
  // construction
  virtual ptr<Type> NodeType(const AST::Node& n) const {
    if (auto id = dyn_cast<AST::Identifier>(&n))
      return GetSymbolType(id->name);
    else if (auto expr = dyn_cast<AST::Expr>(&n)) {
      if (auto id = expr->GetSymbol()) {
        return GetSymbolType(id->name);
      } else if (expr->op == Op::DataOf || expr->op == Op::MDataOf) {
        if (auto id = cast<AST::Expr>(expr->GetR())->GetSymbol()) {
          if (!GetSymbolType(id->name)) {
            // TODO: make NodeType be used properly
            // choreo_unreachable("\"dataof\" operation refers undefined symbol
            // '" + id->name + "'.");
            return nullptr;
          }
          return GetSymbolType(id->name +
                               (expr->op == Op::MDataOf ? ".mdata" : ".data"));
        }
      }
    }
    return n.GetType();
  }

protected:
  size_t CountMultiValues(const ptr<AST::MultiValues>& mv) {
    size_t count = 0;
    for (auto v : mv->AllValues()) {
      auto vty = NodeType(*v);
      assert((vty->Dims() != 0) && IsValidRank(vty->Dims()));
      count += vty->Dims();
    }
    return count;
  }

  // simple dependence runner
  template <typename VisitorType>
  std::unique_ptr<VisitorType> GetResult(AST::Node& root) const {
    auto v = std::make_unique<VisitorType>();
    v->SetLevelPrefix(LevelPrefix());
    if (DebugIsEnabled()) v->SetDebugVisit(true);
    if (TraceIsEnabled()) v->SetTraceVisit(true);
    v->RunOnProgram(root);
    return v;
  }

public:
  static bool should_use_colors() { return color::stderrHasColor(); }

public:
  virtual const ptr<Type> GetSymbolType(const std::string& n) const {
    return scoped_symtab.LookupSymbol(n);
  }

private:
  static constexpr const char* color_red = color::kRed;
  static constexpr const char* color_yellow = color::kYellow;
  static constexpr const char* color_blue = color::kBlue;
  static constexpr const char* color_reset = color::kReset;

protected:
  void ShowSourceLocation(const location& l) const {
    if (!CCtx().ShowSourceLocation()) return;

    std::string error_line = CCtx().GetSourceLine(l.begin.line);
    if (!error_line.empty()) {
      errs() << "  " << error_line << "\n";

      int col = CCtx().MapExpandedColToOriginal(l.begin.line, l.begin.column);
      errs() << "  ";
      for (int i = 1; i < col; ++i) errs() << " ";
      errs() << "^"
             << "\n";
    }
  }

public:
  void Error(const location& loc, const std::string& message) const {
    RecordStaticCheckError(loc.begin.get_filename(), loc.begin.get_line(),
                           loc.begin.get_column(), message);
    errs() << loc << ": " << (should_use_colors() ? color_red : "")
           << "error: " << (should_use_colors() ? color_reset : "");
    errs() << message << "\n";
    ShowSourceLocation(loc);
  }

  void Warning(const location& loc, const std::string& message) const {
    if (CCtx().InhibitWarning()) return;
    if (CCtx().WarningAsError()) {
      Error1(loc, message);
      return;
    }
    errs() << loc << ": " << (should_use_colors() ? color_yellow : "")
           << "warning: " << (should_use_colors() ? color_reset : "");
    errs() << message << "\n";
    ShowSourceLocation(loc);
  }

  // Report a correctness precondition whose runtime check is not emitted at
  // the current -rtc level. Strict builds reject the compilation instead of
  // silently accepting an unchecked precondition.
  void ReportSkippedRuntimeCheck(const location& loc,
                                 const std::string& requirement) const {
    std::string msg = requirement +
                      "; the required runtime check is not enabled by the "
                      "current -rtc level";
    if (CCtx().RequireRuntimeChecks()) {
      Error1(loc,
             msg + " (strict runtime-check mode requires --runtime-check=all)");
    } else {
      Warning(loc, msg + " (use --runtime-check=all to enable it, or "
                         "--require-runtime-checks to reject this build)");
    }
  }

  void Note(const location& loc, const std::string& message) const {
    if (CCtx().InhibitWarning()) return;
    errs() << loc << ": " << ((should_use_colors()) ? color_blue : "")
           << "info: " << (should_use_colors() ? color_reset : "");
    errs() << message << "\n";
    ShowSourceLocation(loc);
  }

  // short-hand: emit error with the error count incremented by 1
  void Error1(const location& loc, const std::string& message) const {
    Error(loc, message);
    if (auto* instance = FindChoreoTemplateInstance(CurrentFunctionName())) {
      Note(location(instance->filename,
                    static_cast<int>(instance->request_line),
                    static_cast<int>(instance->request_column)),
           "in instantiation of Choreo template '" + instance->display_name +
               "' requested here");
    }
    error_count++;
  }

  virtual int Status() { return error_count; }
  int ErrorCount() const { return error_count; }
  virtual bool HasError() const {
    if (error_count > 0) {
      dbgs() << "Totally " << error_count << " errors have been detected.\n";
      return true;
    }
    return false;
  }
};

// A visitor with simple symbol auto scoping functionality
struct VisitorWithScope : public Visitor {
protected:
  // for the derived classes
  virtual bool BeforeVisitImpl(AST::Node&) = 0;
  virtual bool AfterVisitImpl(AST::Node&) = 0;
  virtual bool InMidVisitImpl(AST::Node&) { return true; }

  // Tricky: sometimes it requires action before entering the scope
  virtual bool BeforeBeforeVisit(AST::Node&) { return true; }

  // When true, the visitor progressively registers symbol names into the
  // scoped symtab as they are encountered during traversal. This enables
  // InScopeNameForRef to correctly resolve declaration order (a variable
  // is not visible to its own initializer). Late passes that use an
  // immutable global symtab should set this to true.
  bool auto_declare_symbols = false;

  // special to within: map 'with' to its 'with-matchers'
  std::unordered_map<std::string, std::vector<std::string>> within_map;
  // similar for parallel-by
  std::unordered_map<std::string, std::vector<std::string>> pb_map;
  // all bounded variable mapping, including within and parallel-by
  std::unordered_map<std::string, std::vector<std::string>> bv_map;

  std::string fname; // current function name

private:
  int pb_count = 0; // counting for parallel_by
  int wi_count = 0; // counting for with_in
  int fe_count = 0; // counting for foreach
  int it_count = 0; // counting for inthreads
  int wl_count = 0; // counting for while
  int ie_count = 0; // counting for ifelse

  void Reset() {
    pb_count = 0;
    wi_count = 0;
    fe_count = 0;
    it_count = 0;
    wl_count = 0;
  }

public:
  bool BeforeVisit(AST::Node& n) final {
    BeforeBeforeVisit(n);
    Visitor::BeforeVisit(n);
    if (isa<AST::Program>(&n)) {
      Reset();
      SSTab().EnterScope(""); // global scope
      // fixed symbol definition
      SSTab().DefineSymbol("__choreo_no_tiling__",
                           MakeBoundedITupleType(MultiBounds(1, 1)));
      SSTab().DefineSymbol("@__choreo_no_tiling__", MakeIntegerType());
      SSTab().DefineSymbol("__choreo_parent_dim__", MakeIntegerType());
    } else if (auto f = dyn_cast<AST::ChoreoFunction>(&n)) {
      SSTab().EnterScope(f->name);
      fname = f->name;
      if (auto_declare_symbols)
        for (const auto& param : f->f_decl.params->values)
          if (param->HasSymbol()) SSTab().DeclareSymbolName(param->sym->name);
    } else if (auto p = dyn_cast<AST::ParallelBy>(&n)) {
      SSTab().EnterScope("paraby_" + std::to_string(pb_count++));
      std::string scope_name = scoped_symtab.ScopeName();
      std::vector<std::string> matchers;
      // map the parallel variable to its matchers
      if (p->HasSubPVs()) {
        for (auto v : p->AllSubPVs())
          matchers.push_back(scope_name + cast<AST::Identifier>(v)->name);
      } else
        matchers.push_back(scope_name + p->BPV()->name); // only map to itself
      pb_map.emplace(scope_name + p->BPV()->name, matchers);
      bv_map.emplace(scope_name + p->BPV()->name, matchers);
      // map the sub parallel variables to their matchers
      for (auto v : p->AllSubPVs()) {
        auto name = scope_name + cast<AST::Identifier>(v)->name;
        std::vector<std::string> matchers;
        matchers.push_back(name);
        pb_map.emplace(name, matchers);
        bv_map.emplace(name, matchers);
      }
      if (auto_declare_symbols) {
        SSTab().DeclareSymbolName(p->BPV()->name);
        for (auto v : p->AllSubPVs())
          SSTab().DeclareSymbolName(cast<AST::Identifier>(v)->name);
      }
    } else if (auto wb = dyn_cast<AST::WithBlock>(&n)) {
      SSTab().EnterScope("within_" + std::to_string(wi_count++));
      if (auto_declare_symbols)
        for (const auto& item : wb->withins->values) {
          auto w = cast<AST::WithIn>(item);
          // errs() << "Processing at scope: " << SSTab().ScopeName() << "\n";
          if (w->with) {
            // errs() << "Declaring with symbol: " << w->with->name << "\n";
            SSTab().DeclareSymbolName(w->with->name);
          }
          if (w->with_matchers)
            for (auto v : w->GetMatchers())
              SSTab().DeclareSymbolName(cast<AST::Identifier>(v)->name);
        }
    } else if (isa<AST::ForeachBlock>(&n)) {
      SSTab().EnterScope("foreach_" + std::to_string(fe_count++));
    } else if (auto ab = dyn_cast<AST::ApplyBlock>(&n)) {
      SSTab().EnterScope("apply_" + std::to_string(fe_count++));
      for (auto& p : ab->iterators) SSTab().DefineSymbol(p, MakeIntegerType());
    } else if (isa<AST::InThreadsBlock>(&n)) {
      SSTab().EnterScope("inthreads_" + std::to_string(it_count++));
    } else if (isa<AST::WhileBlock>(&n)) {
      SSTab().EnterScope("while_" + std::to_string(wl_count++));
    } else if (isa<AST::IfElseBlock>(&n)) {
      SSTab().EnterScope("cond_if_" + std::to_string(ie_count++));
    } else if (auto w = dyn_cast<AST::WithIn>(&n)) {
      std::string scope_name = scoped_symtab.ScopeName();
      if (w->with) {
        std::vector<std::string> matchers;
        if (w->with_matchers) {
          for (auto v : w->GetMatchers())
            matchers.push_back(scope_name + cast<AST::Identifier>(v)->name);
        } else
          matchers.push_back(scope_name + w->with->name); // only map to itself
        within_map.emplace(scope_name + w->with->name, matchers);
        bv_map.emplace(scope_name + w->with->name, matchers);
        if (auto_declare_symbols) SSTab().DeclareSymbolName(w->with->name);
      }
      if (w->with_matchers) {
        for (auto v : w->GetMatchers()) {
          auto sname = scope_name + cast<AST::Identifier>(v)->name;
          within_map.emplace(
              sname, std::vector<std::string>{sname}); // always map to itself
          bv_map.emplace(sname, std::vector<std::string>{sname});
          if (auto_declare_symbols)
            SSTab().DeclareSymbolName(cast<AST::Identifier>(v)->name);
        }
      }
    }
    return BeforeVisitImpl(n); // derived class to customize
  }

  bool InMidVisit(AST::Node& n) final {
    // this is very specialized code
    if (isa<AST::IfElseBlock>(&n)) {
      SSTab().LeaveScope();
      SSTab().EnterScope("cond_else" + std::to_string(ie_count));
    }
    return InMidVisitImpl(n);
  }

  bool AfterVisit(AST::Node& n) final {
    AfterVisitImpl(n); // derived class to customize

    // Register variable/type names after their Visit completes, so that
    // InScopeNameForRef respects declaration order (the name is not
    // visible to its own initializer, preventing self-shadowing).
    if (auto_declare_symbols) {
      if (auto nvd = dyn_cast<AST::NamedVariableDecl>(&n))
        SSTab().DeclareSymbolName(nvd->name_str);
      else if (auto ntd = dyn_cast<AST::NamedTypeDecl>(&n))
        SSTab().DeclareSymbolName(ntd->name_str);
    }

    if (isa<AST::Program>(&n)) {
      Reset();
      SSTab().LeaveScope();
      assert(SSTab().ScopeDepth() == 0 && "internal error: scope is not zero.");
    } else if (isa<AST::ChoreoFunction>(&n)) {
      fname = "";
      SSTab().LeaveScope();
    } else if (isa<AST::ParallelBy>(&n) || isa<AST::WithBlock>(&n) ||
               isa<AST::ForeachBlock>(&n) || isa<AST::InThreadsBlock>(&n) ||
               isa<AST::WhileBlock>(&n) || isa<AST::IfElseBlock>(&n) ||
               isa<AST::ApplyBlock>(&n)) {
      SSTab().LeaveScope();
    }

    return Visitor::AfterVisit(n);
  }

  const std::string& CurrentFunctionName() const override { return fname; }

public:
  VisitorWithScope(const std::string& n,
                   const ptr<SymbolTable>& s_tab = nullptr, bool ugs = false)
      : Visitor(n, s_tab, ugs) {
    Reset();
  }
  ~VisitorWithScope() {}

  virtual const std::string InScopeName(const std::string& sym) const {
    return scoped_symtab.InScopeName(sym);
  }

  virtual const std::string UnScopedName(const std::string& name) const {
    return scoped_symtab.UnScopedName(name);
  }

  virtual const std::string GetScope(const std::string& name) const {
    return scoped_symtab.GetScope(name);
  }

  bool RunOnProgram(AST::Node& root) final {
    if (!IsAllowed(root) || disabled) return true;
    if (use_global_symtab)
      scoped_symtab.UpdateGlobal(CCtx().GetGlobalSymbolTable());
    if (prt_visitor) dbgs() << LevelPrefix() << "|- " << GetName() << NewL;
    return RunOnProgramImpl(root);
  }

public:
  // provide the defaults
  bool Visit(AST::MultiNodes&) override { return true; }
  bool Visit(AST::CompilerDirective&) override { return true; }
  bool Visit(AST::MultiValues&) override { return true; }
  bool Visit(AST::Nullptr&) override { return true; }
  bool Visit(AST::NoValue&) override { return true; }
  bool Visit(AST::IntLiteral&) override { return true; }
  bool Visit(AST::FloatLiteral&) override { return true; }
  bool Visit(AST::StringLiteral&) override { return true; }
  bool Visit(AST::BoolLiteral&) override { return true; }
  bool Visit(AST::Expr&) override { return true; }
  bool Visit(AST::CastExpr&) override { return true; }
  bool Visit(AST::AttributeExpr&) override { return true; }
  bool Visit(AST::MultiDimSpans&) override { return true; }
  bool Visit(AST::NamedTypeDecl&) override { return true; }
  bool Visit(AST::NamedVariableDecl&) override { return true; }
  bool Visit(AST::IntTuple&) override { return true; }
  bool Visit(AST::DataAccess&) override { return true; }
  bool Visit(AST::VectorIndex&) override { return true; }
  bool Visit(AST::VectorMemory&) override { return true; }
  bool Visit(AST::VectorCursor&) override { return true; }
  bool Visit(AST::VectorCursorMemory&) override { return true; }
  bool Visit(AST::VectorCursorStride&) override { return true; }
  bool Visit(AST::Assignment&) override { return true; }
  bool Visit(AST::IntIndex&) override { return true; }
  bool Visit(AST::DataType&) override { return true; }
  bool Visit(AST::Identifier&) override { return true; }
  bool Visit(AST::Parameter&) override { return true; }
  bool Visit(AST::ParamList&) override { return true; }
  bool Visit(AST::ParallelBy&) override { return true; }
  bool Visit(AST::WhereBind&) override { return true; }
  bool Visit(AST::WithIn&) override { return true; }
  bool Visit(AST::WithBlock&) override { return true; }
  bool Visit(AST::Memory&) override { return true; }
  bool Visit(AST::SpanAs&) override { return true; }
  bool Visit(AST::DMA&) override { return true; }
  bool Visit(AST::BufferMap&) override { return true; }
  bool Visit(AST::MMA&) override { return true; }
  bool Visit(AST::ApplyBlock&) override { return true; }
  bool Visit(AST::FragTransfer&) override { return true; }
  bool Visit(AST::FragReduce&) override { return true; }
  bool Visit(AST::ChunkAt&) override { return true; }
  bool Visit(AST::Wait&) override { return true; }
  bool Visit(AST::Trigger&) override { return true; }
  bool Visit(AST::Break&) override { return true; }
  bool Visit(AST::Continue&) override { return true; }
  bool Visit(AST::Yield&) override { return true; }
  bool Visit(AST::Call&) override { return true; }
  bool Visit(AST::Rotate&) override { return true; }
  bool Visit(AST::Synchronize&) override { return true; }
  bool Visit(AST::Barrier&) override { return true; }
  bool Visit(AST::Fence&) override { return true; }
  bool Visit(AST::Select&) override { return true; }
  bool Visit(AST::Return&) override { return true; }
  bool Visit(AST::RangeExpr&) override { return true; }
  bool Visit(AST::ForeachBlock&) override { return true; }
  bool Visit(AST::InThreadsBlock&) override { return true; }
  bool Visit(AST::WhileBlock&) override { return true; }
  bool Visit(AST::IfElseBlock&) override { return true; }
  bool Visit(AST::FunctionDecl&) override { return true; }
  bool Visit(AST::ChoreoFunction&) override { return true; }
  bool Visit(AST::CppSourceCode&) override { return true; }
  bool Visit(AST::DeviceFunctionDecl&) override { return true; }
  bool Visit(AST::Program&) override { return true; }
};

// This accepts static symbol table and provide symbol lookup capability
// Caution: must be used when symbol table does not change.
struct VisitorWithSymTab : public VisitorWithScope {
protected:
  const std::string InScopeName(const std::string& sym) const final {
    auto removeLastLevel = [](const std::string& input) -> std::string {
      size_t lastPos = input.rfind("::");
      if (lastPos == std::string::npos) {
        return input; // No "::" found, return the original string
      }

      // Find the second-to-last "::" by searching up to the last found
      // position
      size_t secondLastPos = input.rfind("::", lastPos - 1);
      if (secondLastPos == std::string::npos) return input;
      return input.substr(0,
                          secondLastPos + 2); // Include the "::" in the result
    };
    std::string scope_name = scoped_symtab.ScopeName();
    while (true) {
      std::string scoped_name = scope_name + sym;
      if (SymTab()->Exists(scoped_name)) return scoped_name;
      std::string stripped_scope = removeLastLevel(scope_name);
      if (stripped_scope == scope_name) break;
      scope_name = stripped_scope;
    }

    choreo_unreachable("unable to find symbol `" + sym +
                       "' in the symbol table.");
    return "";
  }

  const std::string UnScopedName(const std::string& name) const override {
    return scoped_symtab.UnScopedName(name);
  }

  // Declaration-order-aware name resolution for identifier references.
  // Checks the live scoped table first (only contains symbols whose
  // declarations have been visited so far), then falls back to the
  // global symbol table walk.
  const std::string InScopeNameForRef(const std::string& sym) const {
    if (PrefixedWith(sym, "::")) return sym; // already fully scoped
    auto usname = UnScopedName(sym);
    auto scoped = scoped_symtab.NameInScopeOrNull(usname);
    if (scoped) return *scoped;
    return InScopeName(usname);
  }

public:
  // use the immutable symbol table directly
  const ptr<Type> GetSymbolType(const std::string& n) const override {
    return SymTab()->GetSymbol(InScopeName(n))->GetType();
  }

  virtual ptr<Type> GetScopedSymbolType(const std::string& n) const {
    assert(PrefixedWith(n, "::") && "expected a scoped symbol.");
    return SymTab()->GetSymbol(n)->GetType();
  }

public:
  VisitorWithSymTab(const std::string& n, const ptr<SymbolTable>& s_tab,
                    bool ugs = false)
      : VisitorWithScope(n, s_tab, ugs) {}
  // utilize the global symbol table
  VisitorWithSymTab(const std::string& n)
      : VisitorWithScope(n, nullptr, true) {}
  ~VisitorWithSymTab() {}
};

struct TracedVisitorWithSymTab : public VisitorWithSymTab {
public:
  TracedVisitorWithSymTab(const std::string& n, const ptr<SymbolTable>& s_tab)
      : VisitorWithSymTab(n, s_tab) {}
  TracedVisitorWithSymTab(const std::string& n) : VisitorWithSymTab(n) {}
  ~TracedVisitorWithSymTab() {}

public:
  virtual void TraceEachVisit(AST::Node& n, bool show_detail = false,
                              const std::string& prefix = "") {
    if (!trace_visit) return;
    if (show_detail)
      dbgs() << prefix << STR(n) << "\n";
    else
      dbgs() << prefix << n.TypeNameString() << "\n";
  }

  // delegate to VisitNode
  bool Visit(AST::MultiNodes& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::CompilerDirective& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::MultiValues& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::Nullptr& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::NoValue& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::IntLiteral& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::FloatLiteral& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::StringLiteral& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::BoolLiteral& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::Expr& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::CastExpr& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::AttributeExpr& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::MultiDimSpans& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::NamedTypeDecl& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::NamedVariableDecl& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::IntTuple& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::DataAccess& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::VectorIndex& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::VectorMemory& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::VectorCursor& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::VectorCursorMemory& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::VectorCursorStride& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::Assignment& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::IntIndex& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::DataType& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::Identifier& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::Parameter& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::ParamList& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::ParallelBy& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::WhereBind& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::WithIn& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::WithBlock& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::Memory& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::SpanAs& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::DMA& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::BufferMap& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::MMA& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::ChunkAt& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::Wait& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::Trigger& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::Break& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::Yield& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::Call& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::Rotate& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::Synchronize& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::Barrier& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::Fence& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::Select& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::Return& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::RangeExpr& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::ForeachBlock& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::InThreadsBlock& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::WhileBlock& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::IfElseBlock& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::FunctionDecl& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::ChoreoFunction& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::CppSourceCode& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }
  bool Visit(AST::Program& n) final {
    TraceEachVisit(n);
    return VisitNode(n);
  }

public:
  // provide default
  virtual bool VisitNode(AST::MultiNodes&) { return true; }
  virtual bool VisitNode(AST::CompilerDirective&) { return true; }
  virtual bool VisitNode(AST::MultiValues&) { return true; }
  virtual bool VisitNode(AST::Nullptr&) { return true; }
  virtual bool VisitNode(AST::NoValue&) { return true; }
  virtual bool VisitNode(AST::IntLiteral&) { return true; }
  virtual bool VisitNode(AST::FloatLiteral&) { return true; }
  virtual bool VisitNode(AST::StringLiteral&) { return true; }
  virtual bool VisitNode(AST::BoolLiteral&) { return true; }
  virtual bool VisitNode(AST::Expr&) { return true; }
  virtual bool VisitNode(AST::CastExpr&) { return true; }
  virtual bool VisitNode(AST::AttributeExpr&) { return true; }
  virtual bool VisitNode(AST::MultiDimSpans&) { return true; }
  virtual bool VisitNode(AST::NamedTypeDecl&) { return true; }
  virtual bool VisitNode(AST::NamedVariableDecl&) { return true; }
  virtual bool VisitNode(AST::IntTuple&) { return true; }
  virtual bool VisitNode(AST::DataAccess&) { return true; }
  virtual bool VisitNode(AST::VectorIndex&) { return true; }
  virtual bool VisitNode(AST::VectorMemory&) { return true; }
  virtual bool VisitNode(AST::VectorCursor&) { return true; }
  virtual bool VisitNode(AST::VectorCursorMemory&) { return true; }
  virtual bool VisitNode(AST::VectorCursorStride&) { return true; }
  virtual bool VisitNode(AST::Assignment&) { return true; }
  virtual bool VisitNode(AST::IntIndex&) { return true; }
  virtual bool VisitNode(AST::DataType&) { return true; }
  virtual bool VisitNode(AST::Identifier&) { return true; }
  virtual bool VisitNode(AST::Parameter&) { return true; }
  virtual bool VisitNode(AST::ParamList&) { return true; }
  virtual bool VisitNode(AST::ParallelBy&) { return true; }
  virtual bool VisitNode(AST::WhereBind&) { return true; }
  virtual bool VisitNode(AST::WithIn&) { return true; }
  virtual bool VisitNode(AST::WithBlock&) { return true; }
  virtual bool VisitNode(AST::Memory&) { return true; }
  virtual bool VisitNode(AST::SpanAs&) { return true; }
  virtual bool VisitNode(AST::DMA&) { return true; }
  virtual bool VisitNode(AST::BufferMap&) { return true; }
  virtual bool VisitNode(AST::MMA&) { return true; }
  virtual bool VisitNode(AST::ApplyBlock&) { return true; }
  virtual bool VisitNode(AST::ChunkAt&) { return true; }
  virtual bool VisitNode(AST::Wait&) { return true; }
  virtual bool VisitNode(AST::Trigger&) { return true; }
  virtual bool VisitNode(AST::Break&) { return true; }
  virtual bool VisitNode(AST::Yield&) { return true; }
  virtual bool VisitNode(AST::Call&) { return true; }
  virtual bool VisitNode(AST::Rotate&) { return true; }
  virtual bool VisitNode(AST::Synchronize&) { return true; }
  virtual bool VisitNode(AST::Barrier&) { return true; }
  virtual bool VisitNode(AST::Fence&) { return true; }
  virtual bool VisitNode(AST::Select&) { return true; }
  virtual bool VisitNode(AST::Return&) { return true; }
  virtual bool VisitNode(AST::RangeExpr&) { return true; }
  virtual bool VisitNode(AST::ForeachBlock&) { return true; }
  virtual bool VisitNode(AST::InThreadsBlock&) { return true; }
  virtual bool VisitNode(AST::WhileBlock&) { return true; }
  virtual bool VisitNode(AST::IfElseBlock&) { return true; }
  virtual bool VisitNode(AST::FunctionDecl&) { return true; }
  virtual bool VisitNode(AST::ChoreoFunction&) { return true; }
  virtual bool VisitNode(AST::CppSourceCode&) { return true; }
  virtual bool VisitNode(AST::Program&) { return true; }
};

struct LoopVisitor : public VisitorWithSymTab {
protected:
  ptr<Loop> cur_loop;

  void TraceEachVisit(const AST::Node& n) {
    if (trace_visit) { dbgs() << n.TypeNameString() << "\n"; }
  }

  virtual bool AfterBeforeVisitImpl(AST::Node&) { return true; }
  virtual bool BeforeAfterVisitImpl(AST::Node&) { return true; }

  bool BeforeVisitImpl(AST::Node& n) override {
    if (trace_visit) dbgs() << "before visiting " << n.TypeNameString() << "\n";
    if (auto fb = dyn_cast<AST::ForeachBlock>(&n)) {
      cur_loop = fb->loop;
      assert(cur_loop != nullptr && "internal error: loop is null.");
    }
    AfterBeforeVisitImpl(n);
    return true;
  }

  bool AfterVisitImpl(AST::Node& n) override {
    if (trace_visit) dbgs() << "after visiting " << n.TypeNameString() << "\n";
    BeforeAfterVisitImpl(n);
    if (isa<AST::ForeachBlock>(&n)) { cur_loop = cur_loop->GetParentLoop(); }
    return true;
  }

  bool InLoop() { return cur_loop != nullptr; }
  std::string LoopName() { return cur_loop ? cur_loop->LoopName() : ""; }

public:
  LoopVisitor(const ptr<SymbolTable> s_tab, const std::string& pn)
      : VisitorWithSymTab(pn, s_tab), cur_loop(nullptr) {}
  LoopVisitor(const std::string& pn)
      : VisitorWithSymTab(pn), cur_loop(nullptr) {}
};

class VisitorGroup : public Visitor {
private:
  std::vector<Visitor*> members;

public:
  VisitorGroup();

  template <typename... Visitors>
  VisitorGroup(const std::string& n, Visitors&... visitors)
      : Visitor(n, nullptr, false) {
    (members.push_back(&visitors), ...); // C++17 fold expression
  }

  void CollectNames(std::vector<std::string>& names) const override {
    names.push_back(GetNameConst());
    for (auto* v : members) v->CollectNames(names);
  }

  bool RunOnProgram(AST::Node& root) final {
    if (!IsAllowed(root) || disabled) return true;
    if (prt_visitor) dbgs() << LevelPrefix() << "|-+- " << GetName() << NewL;

    // Run in sequence
    for (auto& v : members) {
      v->SetLevelPrefix(LevelPrefix() + "  ");
      if (DebugIsEnabled()) v->SetDebugVisit(true);
      if (TraceIsEnabled()) v->SetTraceVisit(true);
      if (!v->RunOnProgram(root)) return false;
    }

    if (abend_after) return false;

    return true;
  }

  int Status() override {
    int total = error_count;
    for (auto* v : members) total += v->ErrorCount();
    return total;
  }

private:
  // disable the interfaces
  bool InMidVisit(AST::Node&) final { return true; }
  bool Visit(AST::MultiNodes&) final { return true; }
  bool Visit(AST::CompilerDirective&) final { return true; }
  bool Visit(AST::MultiValues&) final { return true; }
  bool Visit(AST::Nullptr&) final { return true; }
  bool Visit(AST::NoValue&) final { return true; }
  bool Visit(AST::IntLiteral&) final { return true; }
  bool Visit(AST::FloatLiteral&) final { return true; }
  bool Visit(AST::StringLiteral&) final { return true; }
  bool Visit(AST::BoolLiteral&) final { return true; }
  bool Visit(AST::Expr&) final { return true; }
  bool Visit(AST::CastExpr&) final { return true; }
  bool Visit(AST::AttributeExpr&) final { return true; }
  bool Visit(AST::MultiDimSpans&) final { return true; }
  bool Visit(AST::NamedTypeDecl&) final { return true; }
  bool Visit(AST::NamedVariableDecl&) final { return true; }
  bool Visit(AST::IntTuple&) final { return true; }
  bool Visit(AST::DataAccess&) final { return true; }
  bool Visit(AST::VectorIndex&) final { return true; }
  bool Visit(AST::VectorMemory&) final { return true; }
  bool Visit(AST::VectorCursor&) final { return true; }
  bool Visit(AST::VectorCursorMemory&) final { return true; }
  bool Visit(AST::VectorCursorStride&) final { return true; }
  bool Visit(AST::Assignment&) final { return true; }
  bool Visit(AST::IntIndex&) final { return true; }
  bool Visit(AST::DataType&) final { return true; }
  bool Visit(AST::Identifier&) final { return true; }
  bool Visit(AST::Parameter&) final { return true; }
  bool Visit(AST::ParamList&) final { return true; }
  bool Visit(AST::ParallelBy&) final { return true; }
  bool Visit(AST::WhereBind&) final { return true; }
  bool Visit(AST::WithIn&) final { return true; }
  bool Visit(AST::WithBlock&) final { return true; }
  bool Visit(AST::Memory&) final { return true; }
  bool Visit(AST::SpanAs&) final { return true; }
  bool Visit(AST::DMA&) final { return true; }
  bool Visit(AST::BufferMap&) final { return true; }
  bool Visit(AST::MMA&) final { return true; }
  bool Visit(AST::ApplyBlock&) final { return true; }
  bool Visit(AST::FragTransfer&) final { return true; }
  bool Visit(AST::FragReduce&) final { return true; }
  bool Visit(AST::ChunkAt&) final { return true; }
  bool Visit(AST::Wait&) final { return true; }
  bool Visit(AST::Trigger&) final { return true; }
  bool Visit(AST::Break&) final { return true; }
  bool Visit(AST::Continue&) final { return true; }
  bool Visit(AST::Yield&) final { return true; }
  bool Visit(AST::Call&) final { return true; }
  bool Visit(AST::Rotate&) final { return true; }
  bool Visit(AST::Synchronize&) final { return true; }
  bool Visit(AST::Barrier&) final { return true; }
  bool Visit(AST::Fence&) final { return true; }
  bool Visit(AST::Select&) final { return true; }
  bool Visit(AST::Return&) final { return true; }
  bool Visit(AST::RangeExpr&) final { return true; }
  bool Visit(AST::ForeachBlock&) final { return true; }
  bool Visit(AST::InThreadsBlock&) final { return true; }
  bool Visit(AST::WhileBlock&) final { return true; }
  bool Visit(AST::IfElseBlock&) final { return true; }
  bool Visit(AST::FunctionDecl&) final { return true; }
  bool Visit(AST::ChoreoFunction&) final { return true; }
  bool Visit(AST::CppSourceCode&) final { return true; }
  bool Visit(AST::DeviceFunctionDecl&) final { return true; }
  bool Visit(AST::Program&) final { return true; }
}; // VisitorGroup

inline std::set<std::string> ReferredSymbols(const AST::ptr<AST::Node>& n,
                                             const VisitorWithScope* v);

inline const std::set<std::string>
ReferredSymbols(AST::Node* n, const VisitorWithScope* v = nullptr) {
  std::set<std::string> res;
  if (n == nullptr) {
    // nothing to do
  } else if (auto id = dyn_cast<AST::Identifier>(n)) {
    if (v)
      res.insert(v->InScopeName(id->name));
    else
      res.insert(id->name);
  } else if (auto expr = dyn_cast<AST::Expr>(n)) {
    auto r = ReferredSymbols(expr->GetR().get(), v);
    auto l = ReferredSymbols(expr->GetL().get(), v);
    auto c = ReferredSymbols(expr->GetC().get(), v);
    res.insert(r.begin(), r.end());
    res.insert(l.begin(), l.end());
    res.insert(c.begin(), c.end());
  } else if (auto mv = dyn_cast<AST::MultiValues>(n)) {
    for (auto sv : mv->AllValues()) {
      auto r = ReferredSymbols(sv.get(), v);
      res.insert(r.begin(), r.end());
    }
  } else if (auto ca = dyn_cast<AST::ChunkAt>(n)) {
    // Base data symbol, present even for operation-less ChunkAt.
    if (v)
      res.insert(v->InScopeName(ca->RefSymbol()));
    else
      res.insert(ca->RefSymbol());
    // Array subscript indices.
    auto r_idx = ReferredSymbols(ca->indices.get(), v);
    res.insert(r_idx.begin(), r_idx.end());
    // Every span operation contributes its referred nodes (tiling factors,
    // subspan, indices, strides, steps, offsets, and reshape shapes).
    for (auto& sop : ca->AllOperations())
      for (auto& rn : sop->ReferredNodes()) {
        auto r = ReferredSymbols(rn.get(), v);
        res.insert(r.begin(), r.end());
      }
  } else if (auto c = dyn_cast<AST::Call>(n)) {
    auto rf = ReferredSymbols(c->function.get(), v);
    res.insert(rf.begin(), rf.end());
    auto ra = ReferredSymbols(c->arguments.get(), v);
    res.insert(ra.begin(), ra.end());
    auto rt = ReferredSymbols(c->template_args.get(), v);
    res.insert(rt.begin(), rt.end());
  } else if (auto da = dyn_cast<AST::DataAccess>(n)) {
    auto rd = ReferredSymbols(da->data.get(), v);
    res.insert(rd.begin(), rd.end());
    auto ri = ReferredSymbols(da->indices.get(), v);
    res.insert(ri.begin(), ri.end());
  } else if (auto vi = dyn_cast<AST::VectorIndex>(n)) {
    auto collect = [&](const auto& operand) {
      auto refs = ReferredSymbols(operand, v);
      res.insert(refs.begin(), refs.end());
    };
    collect(vi->LaneCountExpr());
    collect(vi->Start());
    collect(vi->Stride());
  } else if (auto vm = dyn_cast<AST::VectorMemory>(n)) {
    auto collect = [&](const auto& operand) {
      auto refs = ReferredSymbols(operand, v);
      res.insert(refs.begin(), refs.end());
    };
    collect(vm->Address());
    collect(vm->Value());
    collect(vm->Mask());
    collect(vm->Other());
  } else if (auto vc = dyn_cast<AST::VectorCursor>(n)) {
    auto collect = [&](const auto& operand) {
      auto refs = ReferredSymbols(operand, v);
      res.insert(refs.begin(), refs.end());
    };
    collect(vc->Address());
    collect(vc->Stride());
    for (const auto& stride : vc->ExtraStrides()) collect(stride);
  } else if (auto vcm = dyn_cast<AST::VectorCursorMemory>(n)) {
    auto collect = [&](const auto& operand) {
      auto refs = ReferredSymbols(operand, v);
      res.insert(refs.begin(), refs.end());
    };
    collect(vcm->Cursor());
    collect(vcm->Value());
  } else if (auto vcs = dyn_cast<AST::VectorCursorStride>(n)) {
    auto refs = ReferredSymbols(vcs->Cursor(), v);
    res.insert(refs.begin(), refs.end());
  } else if (auto ii = dyn_cast<AST::IntIndex>(n)) {
    auto rv = ReferredSymbols(ii->Val().get(), v);
    res.insert(rv.begin(), rv.end());
  } else if (auto it = dyn_cast<AST::IntTuple>(n)) {
    auto rv = ReferredSymbols(it->GetValues().get(), v);
    res.insert(rv.begin(), rv.end());
  } else if (auto ms = dyn_cast<AST::MultiDimSpans>(n)) {
    if (!ms->ref_name.empty()) {
      if (v)
        res.insert(v->InScopeName(ms->ref_name));
      else
        res.insert(ms->ref_name);
    }
    auto rl = ReferredSymbols(ms->list.get(), v);
    res.insert(rl.begin(), rl.end());
  }

  return res;
}

inline std::set<std::string> ReferredSymbols(const AST::ptr<AST::Node>& n,
                                             const VisitorWithScope* v) {
  return ReferredSymbols(n.get(), v);
}

} // end namespace Choreo

#endif // __CHOREO_VISITOR_HPP__
