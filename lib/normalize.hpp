#ifndef __CHOREO_NORMALIZATION_HPP__
#define __CHOREO_NORMALIZATION_HPP__

// This applies 'normalization' or 'canonicalization' of AST for easier handling
// in later visiting passes.

#include <tuple>

#include "loop_vectorize.hpp"
#include "pbtree.hpp"
#include "symtab.hpp"
#include "target_registry.hpp"
#include "target_utils.hpp"
#include "types.hpp"
#include "vector_pattern.hpp"
#include "visitor.hpp"

namespace Choreo {

static inline std::string GenerateLoopName() {
  static int loop_count = 0;
  return "loop" + std::to_string(++loop_count);
}

struct NormBase : public VisitorWithScope {
  void TraceEachVisit(const AST::Node& n) {
    if (trace_visit) {
      dbgs() << n.TypeNameString();
      if (!n.IsBlock()) dbgs() << ": " << STR(n);
      dbgs() << "\n";
    }
  }
  NormBase(const std::string& name) : VisitorWithScope(name) {}
};

// Canonicalize the legacy range-source sugar `foreach a(lb:ub[:step])` into an
// explicit iteration variable `__iv_a`. In the sugar form `a` doubles as both
// the range source (the within-declared bounded variable) and the iteration
// variable; canonicalization splits the two roles:
//   - assign a fresh iteration variable `__iv_<name>` to the range
//   - rewrite body *value* references to `<name>` into `__iv_<name>`
//   - keep bound-access forms that read `<name>`'s bound (`<name>(-1)`,
//     `ubound(<name>)`, `#<name>`, `<name> #+ ...`, `<name> #- ...`, etc.)
//     referring to the range source `<name>`; the binary `#`
//     (`L * ubound(R) + R`) is NOT a bound access - both operands are plain
//     values and are rewritten
struct ForeachCanon final : public NormBase {
private:
  // Rewrite contexts (range-source name -> iteration-variable name), one per
  // enclosing sugar foreach; the innermost active context is last.
  std::vector<std::pair<std::string, std::string>> ctx;
  // Number of contexts pushed per ForeachBlock, for balanced pops.
  std::vector<size_t> pops;
  // Bound operands of in-flight bound-access expressions. These keep the
  // range-source name (they refer to the bound, not the iteration variable).
  std::unordered_set<const AST::Node*> bound_operands;
  // Range source identifiers are metadata references, not body uses. They are
  // visited before RangeExpr itself, so protect them before generic rewriting.
  std::unordered_set<const AST::Node*> range_sources;
  // Multi-dimensional range sources declared by the enclosing `with` blocks.
  // LoopNorm expands these into nested matcher ranges, where it assigns the
  // canonical iteration variables. Canonicalizing them here would rewrite the
  // body to an IV that is not part of the expanded loop hierarchy. Scalar
  // (1-dim) sources are canonicalized here instead. One set per active `with`
  // block so identically named sources in sibling scopes (or other functions)
  // do not mask one another.
  std::vector<std::unordered_set<std::string>> multi_dim_scope_stack;

  // Return the bound operand of a bound-access expression, or nullptr when the
  // expression is not a bound access. The bound operand keeps the range-source
  // name; any other operand is a plain value and is rewritten.
  static ptr<AST::Node> BoundOperand(const AST::Expr& e) {
    return e.GetBoundOperand();
  }

public:
  ForeachCanon() : NormBase("foreach-canon") {}

  bool BeforeVisitImpl(AST::Node& n) override {
    if (isa<AST::WithBlock>(&n)) multi_dim_scope_stack.emplace_back();

    // Protect range-source identifiers before their range subtree is visited.
    // A nested `with`/foreach shares the source Identifier node with its
    // RangeExpr (see parser.yy), so an enclosing foreach's rewrite context
    // must not rename it; otherwise the nested source would be re-prefixed.
    if (auto fb = dyn_cast<AST::ForeachBlock>(&n))
      for (auto& rn : fb->GetRanges())
        if (auto rng = dyn_cast<AST::RangeExpr>(rn))
          range_sources.insert(rng->GetRV().get());

    auto e = dyn_cast<AST::Expr>(&n);
    if (!e) return true;

    if (auto bound = BoundOperand(*e)) {
      bound_operands.insert(bound.get());
      // `bound` is usually a `ref(<name>)` Expr wrapping the Identifier, so
      // mark the underlying symbol too. Otherwise the Identifier's own Visit
      // (which never goes through BeforeVisit) would rewrite it.
      if (auto bexpr = dyn_cast<AST::Expr>(bound))
        if (auto sym = bexpr->GetSymbol()) bound_operands.insert(sym.get());
      return true;
    }
    if (bound_operands.count(&n)) return true; // bound operand: keep name
    if (ctx.empty()) return true;

    if (auto sym = e->GetSymbol()) {
      for (auto it = ctx.rbegin(); it != ctx.rend(); ++it) {
        if (sym->name == it->first) {
          sym->name = it->second;
          break;
        }
      }
    }
    return true;
  }

  // Bare Identifiers (e.g. ChunkAt indices, which are stored directly as
  // Identifiers rather than wrapped in an Expr reference) still denote value
  // references to the loop variable and must be rewritten too. Unlike Expr,
  // Identifier::accept only dispatches Visit, so handle the rewrite here.
  bool Visit(AST::Identifier& n) override {
    if (bound_operands.count(&n) || range_sources.count(&n)) return true;
    if (ctx.empty()) return true;
    for (auto it = ctx.rbegin(); it != ctx.rend(); ++it) {
      if (n.name == it->first) {
        n.name = it->second;
        break;
      }
    }
    return true;
  }

  // ChunkAt::accept visits only `sa` and the bare `indices` field; the
  // SpannedOperations (Chunk/ChunkAt/SubSpan/...) live in `operations` and
  // must be traversed explicitly so their indices and tiling factors get the
  // same rewrite treatment as any other body expression.
  bool Visit(AST::ChunkAt& n) override {
    for (auto op : n.AllOperations()) op->accept(*this);
    return true;
  }

  bool AfterVisitImpl(AST::Node& n) override {
    if (auto e = dyn_cast<AST::Expr>(&n)) {
      if (auto bound = BoundOperand(*e)) bound_operands.erase(bound.get());
    } else if (isa<AST::ForeachBlock>(&n) && !pops.empty()) {
      size_t count = pops.back();
      pops.pop_back();
      while (count-- > 0) ctx.pop_back();
    } else if (isa<AST::WithBlock>(&n) && !multi_dim_scope_stack.empty()) {
      multi_dim_scope_stack.pop_back();
    }
    return true;
  }

  // Record `with` variables whose dimensionality is > 1. LoopNorm expands
  // those into nested matcher foreaches (assigning the canonical matcher IVs);
  // canonicalizing them here would rewrite the body to an IV not part of the
  // expanded loop hierarchy. Scalar (1-dim) with-sources still get a canonical
  // scalar `__iv_<name>` here. Dimensionality is read from the bounded type,
  // which EarlySemantics already resolved (BoundedIntegerType => 1 dim,
  // BoundedITupleType => dims > 1).
  bool Visit(AST::WithIn& n) override {
    if (!n.with || multi_dim_scope_stack.empty()) return true;
    if (auto bty = dyn_cast<BoundedType>(n.with->GetType()))
      if (bty->Dims() > 1) multi_dim_scope_stack.back().insert(n.with->name);
    return true;
  }

  bool Visit(AST::ForeachBlock& n) override {
    size_t pushed = 0;
    for (auto& rn : n.GetRanges()) {
      auto rng = cast<AST::RangeExpr>(rn);
      if (rng->HasExplicitIV()) continue;

      // LoopNorm canonicalizes all `with` sources after matcher expansion.
      // Skip sources declared multi-dimensional by an enclosing `with` block;
      // their IVs are assigned during matcher expansion. The per-block sets
      // keep identically named sources in other scopes from masking scalars.
      const std::string src = rng->GetIVName();
      bool multi_dim = false;
      for (auto& scope : multi_dim_scope_stack)
        if (scope.count(src)) {
          multi_dim = true;
          break;
        }
      if (multi_dim) continue;

      const std::string name = rng->GetIVName();
      const std::string fresh = "__iv_" + name;

      auto iv = AST::Make<AST::Identifier>(rng->LOC(), fresh);
      auto placeholder = MakeUnknownBoundedIntegerType();
      iv->SetType(placeholder);
      SSTab().DefineSymbol(fresh, placeholder);
      rng->iv = iv;

      ctx.emplace_back(name, fresh);
      ++pushed;
    }
    if (pushed > 0) pops.push_back(pushed);
    return true;
  }
};

struct LoopNorm final : public NormBase {
public:
  std::map<std::string, ptr<AST::MultiValues>> matcher_map; // map of with-in

private:
  struct MatcherIVCanon final : public VisitorWithScope {
    std::map<std::string, std::string> names;

    explicit MatcherIVCanon(const std::map<std::string, std::string>& names)
        : VisitorWithScope("loopnorm-matcher-iv"), names(names) {}

    bool BeforeVisitImpl(AST::Node& n) override {
      if (auto e = dyn_cast<AST::Expr>(&n)) {
        if (auto sym = e->GetSymbol()) {
          auto it = names.find(sym->name);
          if (it != names.end()) sym->name = it->second;
        }
      }
      return true;
    }

    bool AfterVisitImpl(AST::Node&) override { return true; }

    bool Visit(AST::Identifier& n) override {
      auto it = names.find(n.name);
      if (it != names.end()) n.name = it->second;
      return true;
    }

    // ChunkAt stores its chained spanned operations separately from the
    // regular child nodes. Traverse them here so matcher-IV canonicalization
    // also updates indices in `.At(...)`, `.chunkat(...)`, and related
    // operations.
    bool Visit(AST::ChunkAt& n) override {
      for (auto op : n.AllOperations()) op->accept(*this);
      return true;
    }
  };

public:
  LoopNorm() : NormBase("loopnorm") {}
  bool BeforeVisitImpl(AST::Node& n) override {
    if (trace_visit) dbgs() << "before visiting " << n.TypeNameString() << "\n";
    return true;
  }
  bool AfterVisitImpl(AST::Node& n) override {
    if (trace_visit) dbgs() << "after visiting " << n.TypeNameString() << "\n";
    return true;
  }

  bool Visit(AST::WithIn& n) override {
    if (n.with && n.with_matchers) {
      matcher_map[n.with->name] = n.with_matchers;
    }
    return true;
  }

  bool Visit(AST::MultiNodes& n) override {
    for (size_t idx = 0; idx < n.Count(); ++idx) {
      if (auto fb = dyn_cast<AST::ForeachBlock>(n.SubAt(idx))) {
        std::vector<ptr<AST::ForeachBlock>> loops;

        auto rng = cast<AST::RangeExpr>(fb->ranges->ValueAt(0));
        auto cname = rng->GetRVName();
        if (fb->ranges->Count() == 1 && matcher_map.count(cname)) {
          // single range, multiple loops (range dim > 1)
          std::map<std::string, std::string> canonical_matchers;
          // ForeachCanon may already have split a scalar source into a
          // canonical IV (for example `r` -> `__iv_r`). LoopNorm then expands
          // the same source into matcher components (`r__elem__0`, ...).
          // Rewrite that pre-expansion IV as well, otherwise body references
          // keep naming a placeholder that is no longer part of the loop
          // hierarchy and later shape inference sees an unknown type.
          const auto pre_expansion_iv = rng->GetIVName();
          bool map_pre_expansion_iv = pre_expansion_iv.rfind("__iv_", 0) == 0;
          for (auto matcher : matcher_map[cname]->values) {
            auto matcher_iv = AST::GetIdentifier(matcher);
            auto iv_ty = matcher_iv->GetType();
            auto iv_name = matcher_iv->name;
            auto canonical_iv_name = "__iv_" + iv_name;
            canonical_matchers[iv_name] = canonical_iv_name;
            // Scalar with-sources may have been flattened to a single
            // `name__elem__0` matcher after ForeachCanon ran. References in
            // the original body then still use the old `__iv_name` spelling;
            // carry that spelling through the expansion too.
            const auto elem_marker = iv_name.rfind("__elem__");
            if (elem_marker != std::string::npos)
              canonical_matchers["__iv_" + iv_name.substr(0, elem_marker)] =
                  canonical_iv_name;
            if (map_pre_expansion_iv) {
              canonical_matchers[pre_expansion_iv] = canonical_iv_name;
              map_pre_expansion_iv = false;
            }
            auto new_iv =
                AST::Make<AST::Identifier>(rng->LOC(), canonical_iv_name);
            new_iv->SetType(iv_ty);
            auto ranges = AST::Make<AST::MultiValues>(fb->ranges->LOC());
            auto new_rng = AST::Make<AST::RangeExpr>(rng->LOC(), matcher_iv);
            new_rng->iv = new_iv;
            ranges->Append(new_rng);
            auto stmts = AST::Make<AST::MultiNodes>(fb->stmts->LOC());
            auto new_fb =
                AST::Make<AST::ForeachBlock>(fb->LOC(), ranges, stmts);
            auto loop =
                std::make_shared<Loop>(GenerateLoopName(), iv_ty, fb->LOC());
            new_fb->loop = loop;
            loops.push_back(new_fb);
          }
          MatcherIVCanon canon(canonical_matchers);
          fb->stmts->accept(canon);
        } else if (fb->ranges->Count() > 1) {
          // multiple ranges, multiple loops (unless automap keeps flat
          // iteration)
          bool has_automap = false;
          if (fb->suffixs) {
            for (auto& suffix : fb->suffixs->values) {
              if (auto attr_expr = dyn_cast<AST::AttributeExpr>(suffix)) {
                if (attr_expr->AttrName() == "automap") {
                  has_automap = true;
                  break;
                }
              }
            }
          }
          if (has_automap) {
            auto first_rng = cast<AST::RangeExpr>(fb->ranges->ValueAt(0));
            auto loop = std::make_shared<Loop>(
                GenerateLoopName(), first_rng->GetIV()->GetType(), fb->LOC());
            fb->loop = loop;
            continue;
          }
          const auto& ranges = fb->GetRangeNodes();
          for (size_t i = 0; i < ranges->Count(); ++i) {
            auto rng = cast<AST::RangeExpr>(ranges->ValueAt(i));
            auto ranges = AST::Make<AST::MultiValues>(rng->LOC());
            ranges->Append(rng);
            auto stmts = AST::Make<AST::MultiNodes>(fb->stmts->LOC());
            auto new_fb =
                AST::Make<AST::ForeachBlock>(fb->LOC(), ranges, stmts);
            auto loop = AST::Make<Loop>(GenerateLoopName(),
                                        rng->GetRV()->GetType(), fb->LOC());
            new_fb->loop = loop;
            loops.push_back(new_fb);
          }
        } else if (fb->ranges->Count() == 1 && !matcher_map.count(cname)) {
          // single range, single loop
          auto loop = std::make_shared<Loop>(
              GenerateLoopName(), rng->GetRV()->GetType(), fb->LOC());
          fb->loop = loop;
          continue;
        } else {
          Error1(fb->LOC(), "invalid range of foreach block: " + STR(fb));
          continue;
        }
        // construct the loop hierarchy
        size_t loop_level = 0;
        for (; loop_level < loops.size() - 1; ++loop_level) {
          assert(loops[loop_level]->stmts);
          loops[loop_level]->stmts->Append(loops[loop_level + 1]);
        }
        // apply suffixes to the correct loop level
        auto suffixs = fb->suffixs;
        if (suffixs && suffixs->Count() > 0) {
          for (auto& suffix : suffixs->values) {
            auto attr_expr = dyn_cast<AST::AttributeExpr>(suffix);

            if (attr_expr->AttrName() == "vectorize") {
              auto arg_id = AST::GetIdentifier(attr_expr->AttrValueAt(0));
              assert(arg_id && "expect identifier as the argument.");
              bool found = false;
              for (size_t j = 0; j < loops.size(); ++j) {
                auto sub_fb = loops[j];
                assert(sub_fb->ranges->Count() == 1 &&
                       "expect only one range in the loop hierarchy.");
                if (arg_id->name ==
                    dyn_cast<AST::RangeExpr>(sub_fb->GetRanges()[0])
                        ->GetRVName()) {
                  found = true;
                  sub_fb->suffixs = suffixs;
                }
              }
              // suffixes are not matched to any loop index variable
              if (!found) {
                Error(attr_expr->LOC(),
                      "suffix expr '" + PSTR(suffix) +
                          "' does not match any loop index variable.");
              }
            }
          }
        }

        loops[loop_level]->stmts = fb->stmts;
        // replace the original node with the new loop hierarchy
        n.values[idx] = loops[0];
      }
    }
    return true;
  }

  bool IsAllowed(AST::Node& root) const override {
    if (CCtx().NoVectorize()) return false;

    auto vhc = GetResult<VectorizationHintChecker>(root);
    if (vhc->HasError()) return false;

    return (CCtx().LoopNorm() || CCtx().Vectorize() ||
            vhc->HasVectorizationHint());
  }
};

struct CompoundNorm : public NormBase {
private:
  bool changed = false;

  std::string old;
  size_t count = 0; // name suffix of runtime int values

  // within_map
  std::set<std::string> within_norm_iv;

  bool handle_parameter = false;
  ptr<AST::Expr> list_ref = nullptr;
  void SetListReference(const location& l, const std::string& r) {
    list_ref = AST::MakeIdExpr(l, r);
  }
  void ResetListReference() { list_ref = nullptr; }

  // for node hoisting
  using NodeInsertInfo =
      std::vector<std::tuple<int, ptr<AST::Node>, std::string>>;
  std::stack<AST::MultiNodes*> multi_nodes;
  std::stack<int> cur_node_indices;
  int GetNodeIndex() const { return cur_node_indices.top(); }
  int GetValidNodeIndex() const {
    assert(cur_node_indices.top() != -1 && "invalid node index.");
    return cur_node_indices.top();
  }
  void SetNodeIndex(int i) {
    cur_node_indices.pop();
    cur_node_indices.push(i);
  }
  void PushNodeIndex(int i) { cur_node_indices.push(i); }
  void PopNodeIndex() { cur_node_indices.pop(); }
  std::map<AST::MultiNodes*, NodeInsertInfo> mnodes_insertions;

  void InsertNode(int index, const ptr<AST::Node>& n, const std::string& name) {
    assert(index >= 0);
    mnodes_insertions[multi_nodes.top()].emplace_back(
        std::make_tuple(index, n, name));
  }

  // Hoist an expression value into a statement-local scalar declaration.
  ptr<AST::Expr> HoistExpr(const location& loc, const ptr<AST::Node>& value) {
    auto ty = NodeType(*value);
    int index =
        GetValidNodeIndex() + mnodes_insertions[multi_nodes.top()].size();
    auto name = SymbolTable::GetAnonName();
    auto assign = AST::Make<AST::Assignment>(loc, name, value);
    assign->SetType(ty);
    assign->da->SetType(ty->Clone());
    assign->SetDecl();
    InsertNode(index, assign, name);

    auto id = AST::Make<AST::Identifier>(loc, name);
    id->SetType(ty->Clone());
    auto ref = AST::Make<AST::Expr>(loc, id);
    ref->SetType(ty->Clone());
    return ref;
  }

  // Hoist a bound expression into a statement-local scalar declaration. A
  // symbol bound and the base of a `GetIth` bound are kept in place. Literals
  // are only hoisted when `hoist_literals` is true.
  ptr<AST::Expr> HoistBoundExpr(const ptr<AST::Expr>& bound_expr,
                                bool hoist_literals = true) {
    if (!bound_expr) return bound_expr;
    if (bound_expr->GetSymbol()) return bound_expr;
    if (!hoist_literals && bound_expr->GetInt()) return bound_expr;
    if (bound_expr->op == Op::GetIth) {
      if (auto lexpr = dyn_cast<AST::Expr>(bound_expr->GetL());
          lexpr && !lexpr->GetSymbol()) {
        if (hoist_literals || !lexpr->GetInt())
          bound_expr->SetL(HoistExpr(lexpr->LOC(), lexpr));
      }
      return bound_expr;
    }
    return HoistExpr(bound_expr->LOC(), bound_expr);
  }

  std::string GetInternalValueString() { return "$" + std::to_string(count++); }

  ptr<AST::CastExpr> GenCastExprNode(BaseType to, BaseType from,
                                     ptr<AST::Node> to_cast) {
    auto ce = AST::Make<AST::CastExpr>(to_cast->LOC(), to_cast);
    if (auto vty = dyn_cast<VectorType>(to_cast->GetType())) {
      ce->SetType(MakeVectorType(to, vty->ElemCount()));
      ce->SetFrom(from, vty->ElemCount());
      ce->SetTo(to, vty->ElemCount());
    } else {
      ce->SetType(MakeScalarType(to, true));
      ce->SetFrom(from);
      ce->SetTo(to);
    }
    // Broadcast the converted scalar, never the input of a scalar cast.
    MoveBroadcastLanes(*to_cast, *ce);
    return ce;
  }

  AST::NodeList DesugarMMABufferForm(AST::MMA& mma) {
    auto& op = *mma.GetOperation();
    assert(op.IsBufferForm());

    auto to_chunk = [](const ptr<AST::Expr>& operand) {
      auto ref = operand->GetReference();
      if (auto chunk = dyn_cast<AST::ChunkAt>(ref))
        return cast<AST::ChunkAt>(chunk->Clone());
      if (operand->op == Op::ElemOf) {
        auto indices = AST::Make<AST::MultiValues>(operand->LOC());
        ptr<AST::Expr> current = operand;
        while (current && current->op == Op::ElemOf) {
          indices->Insert(current->GetR()->Clone(), 0);
          current = dyn_cast<AST::Expr>(current->GetL());
        }
        auto base = AST::GetArrayBaseSymbol(*operand);
        return AST::Make<AST::ChunkAt>(
            operand->LOC(), cast<AST::Identifier>(base->Clone()), indices);
      }
      auto id = cast<AST::Identifier>(ref);
      return AST::Make<AST::ChunkAt>(operand->LOC(),
                                     cast<AST::Identifier>(id->Clone()));
    };

    auto acc_name = SymbolTable::GetAnonName() + "__mma_acc";
    auto lhs_name = SymbolTable::GetAnonName() + "__mma_lhs";
    auto rhs_name = SymbolTable::GetAnonName() + "__mma_rhs";
    auto acc = AST::MakeIdExpr(mma.LOC(), acc_name);
    auto lhs = AST::MakeIdExpr(mma.LOC(), lhs_name);
    auto rhs = AST::MakeIdExpr(mma.LOC(), rhs_name);

    auto dst_type = cast<SpannedType>(op.ExecOperand(0)->GetType());
    auto fill_op = AST::Make<AST::MMAOperation>(
        acc, AST::MakeIntExpr(mma.LOC(), 0), true, dst_type->ElementType());
    auto lhs_load_op =
        AST::Make<AST::MMAOperation>(to_chunk(op.ExecOperand(1)), lhs);
    auto rhs_load_op =
        AST::Make<AST::MMAOperation>(to_chunk(op.ExecOperand(2)), rhs);
    auto exec_op = AST::Make<AST::MMAOperation>(op.GetMethod(), acc, lhs, rhs);
    exec_op->SetIssueOrder(op.IssueOrder());
    auto store_op =
        AST::Make<AST::MMAOperation>(acc, to_chunk(op.ExecOperand(0)));

    AST::NodeList expanded = {AST::Make<AST::MMA>(mma.LOC(), fill_op),
                              AST::Make<AST::MMA>(mma.LOC(), lhs_load_op),
                              AST::Make<AST::MMA>(mma.LOC(), rhs_load_op),
                              AST::Make<AST::MMA>(mma.LOC(), exec_op),
                              AST::Make<AST::MMA>(mma.LOC(), store_op)};
    for (auto& node : expanded) node->AddNote("mma_buffer_form");
    return expanded;
  }

  void TraceEachVisit(const AST::Node& n) {
    if (trace_visit) {
      dbgs() << n.TypeNameString();
      if (!n.IsBlock()) dbgs() << ": " << STR(n);
      dbgs() << "\n";
    }
  }

public:
  // it does not require a symbol table
  CompoundNorm() : NormBase("comp_n") {}

  bool BeforeVisitImpl(AST::Node& n) override {
    if (auto* b = dyn_cast<AST::MultiDimSpans>(&n)) {
      if (b->ref_name != "") {
        SetListReference(n.LOC(), b->ref_name);
        return true;
      }

      if (b->list) return true;
      if (!handle_parameter) return true;

      assert(IsValidRank(b->Rank()));

      // append the node that have multiple dynamic values
      auto mvals = AST::Make<AST::MultiValues>(n.LOC());
      for (size_t i = 0; i < b->Rank(); ++i)
        mvals->Append(AST::Make<AST::IntLiteral>(n.LOC()));
      b->list = mvals;
      changed = true;
    } else if (auto* b = dyn_cast<AST::IntTuple>(&n)) {
      if (b->ref_name != "") SetListReference(n.LOC(), b->ref_name);
    } else if (auto p = dyn_cast<AST::Parameter>(&n)) {
      handle_parameter = true;
      old = AST::STR(*p->type);
      changed = false;
    } else if (auto m = dyn_cast<AST::MultiNodes>(&n)) {
      multi_nodes.push(m);
      PushNodeIndex(0);
    } else if (isa<AST::DMA>(&n) || isa<AST::NamedVariableDecl>(&n) ||
               isa<AST::Assignment>(&n) || isa<AST::Return>(&n) ||
               isa<AST::ForeachBlock>(&n) || isa<AST::ChunkAt>(&n) ||
               isa<AST::ParallelBy>(&n) || isa<AST::MMA>(&n)) {
      auto idx = multi_nodes.top()->GetIndex(&n);
      if (idx != -1) SetNodeIndex(idx);
    }
    return true;
  }

  bool AfterVisitImpl(AST::Node& n) override {
    if (auto* b = dyn_cast<AST::MultiDimSpans>(&n)) {
      ResetListReference();
      b->ref_name = ""; // no reference is required
    } else if (isa<AST::IntTuple>(&n)) {
      ResetListReference();
    } else if (auto p = dyn_cast<AST::Parameter>(&n)) {
      handle_parameter = false;
      VST_DEBUG(if (changed) dbgs()
                << "Name dims of `" << STR(*p->sym) << "': " << old << " ---> "
                << STR(*p->type) << "\n");
      old.clear();
      changed = false;
    } else if (isa<AST::ChoreoFunction>(&n)) {
      count = 0;
    } else if (isa<AST::Return>(&n)) {
      SetNodeIndex(-1);
    } else if (auto wb = dyn_cast<AST::WithBlock>(&n)) {
      for (const auto& node : wb->withins->AllSubs()) {
        auto wi = cast<AST::WithIn>(node);
        for (const auto& val : wi->with_matchers->AllValues()) {
          auto iv = AST::GetIdentifier(val);
          if (iv && within_norm_iv.count(iv->name))
            within_norm_iv.erase(iv->name);
        }
      }
    }
    return true;
  }

  bool Visit(AST::MultiNodes& n) override {
    TraceEachVisit(n);

    // insert the node at the given place
    assert(&n == multi_nodes.top());
    for (auto item : mnodes_insertions[multi_nodes.top()]) {
      auto& index = std::get<0>(item);
      auto& pnode = std::get<1>(item);
      // auto& name = std::get<2>(item);

      n.values.insert(n.values.begin() + index, pnode);
      VST_DEBUG(dbgs() << "Hoisted: " << PSTR(pnode) << "\n");
    }

    AST::NodeList desugared;
    for (auto& node : n.values) {
      auto mma = dyn_cast<AST::MMA>(node);
      if (!mma || !mma->GetOperation()->IsBufferForm()) {
        desugared.push_back(node);
        continue;
      }
      auto expanded = DesugarMMABufferForm(*mma);
      desugared.insert(desugared.end(), expanded.begin(), expanded.end());
      VST_DEBUG(dbgs() << "Desugared buffer-form MMA: " << PSTR(node) << "\n";);
    }
    n.values = std::move(desugared);

    mnodes_insertions.erase(&n);
    multi_nodes.pop();
    PopNodeIndex();

    return true;
  }

  bool Visit(AST::MultiValues& n) override {
    TraceEachVisit(n);
    if (list_ref) { // desugar the list reference
      for (size_t i = 0; i < n.values.size(); ++i) {
        if (auto expr = dyn_cast<AST::Expr>(n.values[i])) {
          if (auto ref = expr->GetReference()) {
            if (isa<AST::IntIndex>(ref.get())) {
              // apply desugaring a {(0), 1} -> {a(0), 1}
              auto new_expr = AST::Make<AST::Expr>(
                  expr->LOC(), Op::DimOf, list_ref->Clone(), ref->Clone());
              VST_DEBUG(dbgs() << "Desugar ref: " << STR(*expr) << " ---> "
                               << STR(*new_expr) << "\n");
              new_expr->SetType(MakeIntegerType());
              n.values[i] = new_expr;
            }
          }
        }
      }
    }

    if (handle_parameter) { // make runtime values of "?" to be named
      for (size_t i = 0; i < n.values.size(); ++i) {
        if (auto il = dyn_cast<AST::IntLiteral>(n.values[i])) {
          if (!IsUnKnownInteger(il->Val())) continue;
          auto new_il =
              AST::Make<AST::Identifier>(il->LOC(), GetInternalValueString());

          changed = true;
          n.values[i] = new_il;
        }
      }
    }

    return true;
  }

  bool Visit(AST::Expr& n) override {
    TraceEachVisit(n);
    if (n.IsUnary() && n.op == Op::Sub) {
      // Multiplication by a same-type -1 preserves signed zero, unlike 0 - x.
      // Lower here so both classic codegen and CoIR reuse numeric arithmetic.
      auto elem = ScalarOrVectorElementType(n.GetType());
      ptr<AST::Node> factor = AST::Make<AST::IntLiteral>(n.LOC(), -1);
      if (elem == BaseType::F32)
        factor = AST::Make<AST::FloatLiteral>(n.LOC(), -1.0f);
      else if (elem == BaseType::F64)
        factor = AST::Make<AST::FloatLiteral>(n.LOC(), -1.0);
      else if (elem != BaseType::S32) {
        factor = AST::MakeExpr(factor);
        auto cast = GenCastExprNode(elem, BaseType::S32, factor);
        cast->SetExplicit();
        factor = cast;
      }
      if (auto vty = dyn_cast<VectorType>(n.GetType()))
        SetBroadcastLanes(*factor, vty->ElemCount());
      n.SetL(factor);
      n.SetForm(AST::Expr::Binary);
      n.op = Op::Mul;
    }
    if (list_ref) { // could be with syntax sugar
      auto Apply = [this](const ptr<AST::Expr>& expr) -> ptr<AST::Expr> {
        if (!expr) return nullptr;
        if (auto ref = expr->GetReference()) {
          if (!isa<AST::IntIndex>(ref.get())) return nullptr;

          // apply desugaring a {(0), 1} -> {a(0), 1}
          auto ret = AST::Make<AST::Expr>(expr->LOC(), Op::DimOf,
                                          list_ref->Clone(), ref->Clone());
          ret->SetType(MakeIntegerType()); // must be integer

          VST_DEBUG(dbgs() << "Desugaring expression node: " << PSTR(expr)
                           << " --->" << PSTR(ret) << "\n";);

          changed = true;

          return ret;
        }
        return nullptr;
      };

      if (auto new_value = Apply(n.GetC())) n.SetC(new_value);
      if (auto lv = dyn_cast<AST::Expr>(n.GetL()))
        if (auto new_value = Apply(lv)) n.SetL(new_value);
      if (auto rv = dyn_cast<AST::Expr>(n.GetR())) {
        if (auto new_value = Apply(rv)) n.SetR(new_value);
      }

      return true;
    }

    if (n.op == Op::SizeOf && isa<SpannedType>(n.GetR())) {
      auto id = cast<AST::Expr>(n.GetR())->GetSymbol();
      assert(!SuffixedWith(id->name, ".span"));
      VST_DEBUG(dbgs() << "Desugaring sizeof: " << id->name << " ->");
      id->name += ".span";
      VST_DEBUG(dbgs() << id->name << ".\n");
    }

    if (n.IsReference()) {
      auto ref = n.GetReference();
      auto nty = n.GetType();
      if (auto call = dyn_cast<AST::Call>(ref)) {
        auto func_name = call->function->name;
        if (func_name == "__alignup" || func_name == "__aligndown") {
          auto arg0 = call->GetArguments()[0];
          auto arg1 = call->GetArguments()[1];
          ptr<AST::Expr> new_expr = nullptr;
          if (func_name == "__alignup") {
            // __alignup(a, b) -> (a + b - 1) / b * b
            auto il = AST::MakeIntExpr(n.LOC(), 1);
            il->SetType(nty);
            auto add = AST::Make<AST::Expr>(n.LOC(), Op::Add, arg0, arg1);
            add->SetType(nty);
            auto sub = AST::Make<AST::Expr>(n.LOC(), Op::Sub, add, il);
            sub->SetType(nty);
            auto div = AST::Make<AST::Expr>(n.LOC(), Op::Div, sub, arg1);
            div->SetType(nty);
            new_expr = AST::Make<AST::Expr>(n.LOC(), Op::Mul, div, arg1);
            new_expr->SetType(nty);
          } else if (func_name == "__aligndown") {
            // __aligndown(a, b) -> a / b * b
            auto div = AST::Make<AST::Expr>(n.LOC(), Op::Div, arg0, arg1);
            div->SetType(nty);
            new_expr = AST::Make<AST::Expr>(n.LOC(), Op::Mul, div, arg1);
            new_expr->SetType(nty);
          }
          VST_DEBUG(dbgs() << "Desugar " << STR(n) << " -> " << PSTR(new_expr)
                           << "\n");
          n.OverWrite(*new_expr);
        }
      }
    } else if (n.IsBinary() || n.IsTernary()) {
      // Explicit vector inference chooses the common operand element type.
      // Materialize that conversion before either target pipeline consumes it;
      // comparisons retain their boolean result type.
      auto lhs_elem = ScalarOrVectorElementType(n.GetL()->GetType());
      auto rhs_elem = ScalarOrVectorElementType(n.GetR()->GetType());
      if (isa<VectorType>(n.GetType()) &&
          (IsIntegerType(lhs_elem) || IsFloatType(lhs_elem)) &&
          (IsIntegerType(rhs_elem) || IsFloatType(rhs_elem))) {
        auto promoted = PromoteType(lhs_elem, rhs_elem);
        if (lhs_elem != promoted.lty)
          n.SetL(GenCastExprNode(promoted.lty, lhs_elem, n.GetL()));
        if (rhs_elem != promoted.rty)
          n.SetR(GenCastExprNode(promoted.rty, rhs_elem, n.GetR()));
        return true;
      }
      if (n.IsBinary())
        if (!(n.IsArith() && !n.IsUBArith())) return true;

      auto l = n.GetL();
      auto r = n.GetR();
      auto lty = l->GetType();
      auto rty = r->GetType();

      auto lsty = dyn_cast<ScalarType>(lty);
      auto rsty = dyn_cast<ScalarType>(rty);
      if (!lsty || !rsty) return true;

      auto lbty = lsty->GetBaseType();
      auto rbty = rsty->GetBaseType();

      auto promote_res = PromoteType(lbty, rbty);

      if (lbty != promote_res.lty) {
        n.SetL(GenCastExprNode(promote_res.lty, lbty, l));
        n.SetType(MakeScalarType(promote_res.lty, true));
        VST_DEBUG({
          dbgs() << "Promote '" << PSTR(l) << "' at " << l->LOC() << "\n\t'"
                 << STR(lbty) << "' => '" << STR(promote_res.lty) << "'\n";
        });
      }
      if (rbty != promote_res.rty) {
        n.SetR(GenCastExprNode(promote_res.rty, rbty, r));
        n.SetType(MakeScalarType(promote_res.rty, true));
        VST_DEBUG({
          dbgs() << "Promote '" << PSTR(r) << "' at " << r->LOC() << "\n\t'"
                 << STR(rbty) << "' => '" << STR(promote_res.rty) << "'\n";
        });
      }
    }

    return true;
  }

  bool Visit(AST::VectorMemory& n) override {
    auto elem = ScalarOrVectorElementType(n.Address()->GetType());
    if (n.Value()) {
      auto from = ScalarOrVectorElementType(n.Value()->GetType());
      if (from != elem) n.SetValue(GenCastExprNode(elem, from, n.Value()));
    }
    if (n.Other()) {
      auto from = ScalarOrVectorElementType(n.Other()->GetType());
      if (from != elem) n.SetOther(GenCastExprNode(elem, from, n.Other()));
    }
    return true;
  }

  bool Visit(AST::VectorCursorMemory& n) override {
    if (!n.Value()) return true;
    auto cty = dyn_cast<VectorCursorType>(GetSymbolType(n.Cursor()->name));
    if (!cty) return true;
    auto elem = cty->ElemType();
    auto from = ScalarOrVectorElementType(n.Value()->GetType());
    if (from != elem) n.SetValue(GenCastExprNode(elem, from, n.Value()));
    return true;
  }

  bool Visit(AST::NamedVariableDecl& n) override {
    TraceEachVisit(n);

    if (n.mem && (n.mem->Get() == Storage::DEFAULT)) {
      // Should this be set by target?
      n.mem->Set(Storage::GLOBAL);

      VST_DEBUG(dbgs() << "Place storage of '" << n.name_str
                       << "': DEFAULT ---> GLOBAL\n");
    }

    if (!n.init_expr) return true;
    if (!n.type) return true;
    if (isa<AST::Call>(n.init_expr)) {
      auto init_ty = n.init_expr->GetType();
      n.init_expr = AST::Make<AST::Expr>(n.init_expr->LOC(), n.init_expr);
      n.init_expr->SetType(init_ty);
    }
    // insert CastExpr node if needed
    auto r = n.init_expr;
    auto lty = n.type->GetType();
    auto rty = r->GetType();
    auto lsty = dyn_cast<ScalarType>(lty);
    auto rsty = dyn_cast<ScalarType>(rty);
    if (!lsty || !rsty) return true;
    auto lbty = lsty->GetBaseType();
    auto rbty = rsty->GetBaseType();
    if (lbty == rbty) return true;
    // need to do type casting
    auto casted = GenCastExprNode(lbty, rbty, n.init_expr);
    VST_DEBUG({
      dbgs() << "Cast '" << PSTR(n.init_expr) << "' at " << n.init_expr->LOC()
             << "\n\t'" << STR(rbty) << "' => '" << STR(lbty) << "'\n";
    });
    n.init_expr = casted;

    return true;
  }
  bool Visit(AST::IntTuple& n) override {
    bool replace_mv = false;
    auto mv = AST::Make<AST::MultiValues>(n.GetValues()->LOC(), ",");
    for (auto& v : n.GetValues()->AllValues()) {
      if (isa<AST::IntLiteral>(v)) {
        mv->Append(v->Clone());
        continue;
      }
      auto expr = cast<AST::Expr>(v);
      if (auto itt = dyn_cast<ITupleType>(expr->GetType())) {
        VST_DEBUG(dbgs() << "Replace " << PSTR(expr) << " in " << STR(n)
                         << " with:\n");
        for (size_t idx = 0; idx < itt->dim_count; ++idx) {
          auto ii = AST::Make<AST::IntIndex>(
              expr->LOC(), AST::Make<AST::IntLiteral>(
                               expr->LOC(), static_cast<int64_t>(idx)));
          ii->SetType(MakeIndexType());
          auto new_expr =
              AST::Make<AST::Expr>(expr->LOC(), Op::DimOf, expr->Clone(), ii);
          new_expr->SetType(MakeIntegerType());
          mv->Append(new_expr);
          VST_DEBUG(dbgs() << "\t" << PSTR(new_expr) << "\n");
          replace_mv = true;
        }
      } else {
        mv->Append(v);
      }
    }
    if (replace_mv) {
      n.vlist = mv;
      n.SetType(MakeITupleType(n.vlist->Count()));
    }
    return true;
  }
  bool Visit(AST::Assignment& n) override {
    auto l = n.da;
    auto r = n.value;
    auto lty = l->GetType();
    auto rty = r->GetType();

    auto lsty = dyn_cast<ScalarType>(lty);
    auto rsty = dyn_cast<ScalarType>(rty);
    if (!lsty || !rsty) return true;

    auto lbty = lsty->GetBaseType();
    auto rbty = rsty->GetBaseType();

    if (lbty == rbty) return true;

    // need to do type casting

    auto casted = GenCastExprNode(lbty, rbty, n.value);
    VST_DEBUG({
      dbgs() << "Cast '" << PSTR(n.value) << "'\n\t from type '" << STR(rbty)
             << "'\n\t to type '" << STR(lbty) << "'\n";
    });
    n.value = casted;

    return true;
  }

  bool Visit(AST::WithIn& n) override {
    TraceEachVisit(n);

    if (isa<ScalarIntegerType>(n.in->GetType())) {
      auto mv = AST::Make<AST::MultiValues>(n.in->LOC(), ",");
      mv->Append(n.in);
      n.in = AST::Make<AST::MultiDimSpans>(n.in->LOC(), "", mv, 1);
      n.with->SetType(MakeBoundedITupleType(Shape(1)));
    }

    if (n.with_matchers) return true;
    assert(n.with && "must have with statement.");

    auto wty = n.with->GetType();
    assert(isa<BoundedITupleType>(wty) && "expect a bounded ituple type.");

    auto mval = AST::Make<AST::MultiValues>(n.LOC(), ",");
    auto bity = cast<BoundedITupleType>(wty);
    // fill the with-matchers
    for (size_t i = 0; i < wty->Dims(); ++i) {
      auto name = n.with->name + "__elem__" + std::to_string(i);
      if (within_norm_iv.count(name))
        name += "_" + SymbolTable::GetAnonName();
      else
        within_norm_iv.insert(name);
      mval->Append(AST::Make<AST::Identifier>(n.with->LOC(), name));
      if (bity->HasValidBound())
        mval->ValueAt(i)->SetType(
            MakeBoundedIntegerType(bity->GetUpperBound(i)));
      else
        mval->ValueAt(i)->SetType(MakeUnknownBoundedIntegerType());
    }

    n.with_matchers = mval;

    VST_DEBUG(dbgs() << "Generate with-matchers for '" << n.with->name
                     << "': " << STR(mval) << "\n");

    return true;
  }

  bool Visit(AST::DMA& n) override {
    if (n.operation == ".any") return true;

    if (n.operation == ".pad") {
      auto pc = cast<PadConfig>(n.GetConfig());
      auto span_bty = GetUnderlyingType(n.from->GetType());
      auto pv_bty = GetUnderlyingType(pc->GetPadValue()->GetType());
      if (span_bty != pv_bty) {
        auto casted = GenCastExprNode(span_bty, pv_bty, pc->GetPadValue());
        VST_DEBUG({
          dbgs() << "Cast '" << PSTR(pc->GetPadValue()) << "' at "
                 << pc->GetPadValue()->LOC() << "\n\t'" << STR(pv_bty)
                 << "' => '" << STR(span_bty) << "'\n";
        });
        pc->SetPadValue(casted);
      }
      for (auto& mv : {pc->pad_high, pc->pad_low, pc->pad_mid}) {
        int idx = 0;
        for (auto& v : mv->AllValues()) {
          auto pv_bty = GetUnderlyingType(v->GetType());
          if (pv_bty != BaseType::U32)
            if (auto r = AST::Ref(v); r && !AST::IsLiteral(*r)) {
              auto casted = GenCastExprNode(BaseType::U32, pv_bty, v);
              // The pad extent array is a compiler-owned API representation;
              // the user-authored extent expression is not an implicit cast.
              casted->SetExplicit(true);
              VST_DEBUG({
                dbgs() << "Cast '" << PSTR(v) << "' at " << v->LOC() << "\n\t'"
                       << STR(pv_bty) << "' => '" << STR(BaseType::U32)
                       << "'\n";
              });
              mv->SetValueAt(idx, casted);
            }
          ++idx;
        }
      }
    }

    if (!isa<AST::Select>(n.to)) return true;

    auto anon_sym = SymbolTable::GetAnonName();
    // hoist the select to multinodes
    int index =
        GetValidNodeIndex() + mnodes_insertions[multi_nodes.top()].size();
    cast<AST::Select>(n.to)->inDMA = false;
    auto assign = AST::Make<AST::Assignment>(n.to->LOC(), anon_sym, n.to);
    assign->SetType(n.to->GetType()->Clone());
    assign->da->SetType(n.to->GetType()->Clone());
    assign->SetDecl();
    InsertNode(index, assign, anon_sym);
    VST_DEBUG(dbgs() << n.TypeNameString() << ": replace-0 " << PSTR(n.to)
                     << " with " << anon_sym << "(" << PSTR(assign->GetType())
                     << ".\n");

    n.to = AST::Make<AST::ChunkAt>(
        n.to->LOC(), AST::Make<AST::Identifier>(n.to->LOC(), anon_sym));
    return true;
  }

  bool Visit(AST::ChunkAt& n) override {
    TraceEachVisit(n);

    if (n.sa) {
      // hoist the span_as to multinodes
      int index =
          GetValidNodeIndex() + mnodes_insertions[multi_nodes.top()].size();
      auto assign =
          AST::Make<AST::Assignment>(n.sa->LOC(), n.sa->nid->name, n.sa);
      assign->SetType(n.sa->GetType()->Clone());
      assign->da->SetType(n.sa->GetType()->Clone());
      assign->SetDecl();
      InsertNode(index, assign, n.sa->nid->name);
      VST_DEBUG(dbgs() << n.TypeNameString() << ": replace-1 " << PSTR(n.sa)
                       << " with " << n.sa->nid->name << "("
                       << PSTR(assign->GetType()) << ")\n");
      n.sa.reset();
    }

    // Hoist index and view-offset expressions into statement-local scalars.
    // Memory reads cannot be value-numbered directly by shape inference.
    for (auto tsi : n.AllOperations()) {
      auto offsets = tsi->GetOffsets();
      auto positions = offsets ? offsets : tsi->GetIndices();
      std::vector<std::pair<int, ptr<AST::Node>>> repls;
      int i = -1;
      for (auto& v : offsets ? tsi->OffsetNodes() : tsi->IndexNodes()) {
        ++i;
        auto expr = cast<AST::Expr>(v);
        if (expr->op == Op::GetIth) {
          // 'getith' must be kept.
          if (auto lexpr = dyn_cast<AST::Expr>(expr->GetL())) {
            if (!lexpr->GetSymbol()) {
              // hoist the non-getith part
              int index = GetValidNodeIndex() +
                          mnodes_insertions[multi_nodes.top()].size();
              auto nname = SymbolTable::GetAnonName();
              auto assign = AST::Make<AST::Assignment>(expr->GetL()->LOC(),
                                                       nname, expr->GetL());
              assign->SetType(expr->GetL()->GetType()->Clone());
              assign->da->SetType(expr->GetL()->GetType()->Clone());
              assign->SetDecl();
              InsertNode(index, assign, nname);
              VST_DEBUG(dbgs()
                        << n.TypeNameString() << ": replace-2 "
                        << PSTR(expr->GetL()) << " with " << nname << "\n");
              expr->SetL(AST::Make<AST::Identifier>(v->LOC(), nname));
              VST_DEBUG(dbgs() << PSTR(expr->GetL()) << ".\n");
            }
          }
          continue;
        } else if (expr->GetSymbol() || expr->GetInt()) {
          // do not hoist symbol or integer reference
          continue;
        }

        // else, hoist the arith out
        int index =
            GetValidNodeIndex() + mnodes_insertions[multi_nodes.top()].size();
        auto nname = SymbolTable::GetAnonName();
        auto assign = AST::Make<AST::Assignment>(v->LOC(), nname, v);
        assign->SetType(v->GetType()->Clone());
        assign->da->SetType(v->GetType()->Clone());
        assign->SetDecl();
        InsertNode(index, assign, nname);
        repls.emplace_back(i, AST::MakeIdExpr(v->LOC(), nname));
        VST_DEBUG(dbgs() << n.TypeNameString() << ": replace-3 " << PSTR(v)
                         << " with " << nname << "(" << PSTR(assign->GetType())
                         << ")\n");
      }
      for (auto& repl : repls) {
        VST_DEBUG(dbgs() << n.TypeNameString() << ": replace "
                         << PSTR(positions->ValueAt(repl.first)) << " with ");

        positions->SetValueAt(repl.first, repl.second);

        VST_DEBUG(dbgs() << PSTR(positions->ValueAt(repl.first)) << "("
                         << PSTR(repl.second->GetType()) << ").\n");
      }
    }
    return true;
  }

  bool Visit(AST::Call& n) override {
    TraceEachVisit(n);
    if (n.IsArith() && n.IsBIF()) {
      if ((n.function->name == "__min" || n.function->name == "__max") &&
          std::all_of(n.arguments->AllValues().begin(),
                      n.arguments->AllValues().end(), [](const auto& arg) {
                        return CanYieldAnInteger(arg->GetType());
                      })) {
        return true;
      }

      auto normalized_args =
          AST::Make<AST::MultiValues>(n.arguments->LOC(), ", ");
      bool normalized = false;
      ptr<Type> normalized_ty = nullptr;
      BaseType normalized_base = BaseType::UNKNOWN;
      size_t vector_lanes = 0;
      for (size_t i = 0; i < n.arguments->Count(); ++i) {
        auto arg = n.arguments->ValueAt(i);
        auto arg_ty = arg->GetType();
        if (auto vty = dyn_cast<VectorType>(arg_ty)) {
          assert((!vector_lanes || vector_lanes == vty->ElemCount()) &&
                 "vector lane mismatch should fail in early semantics");
          vector_lanes = vty->ElemCount();
        }

        auto arg_base = ScalarOrVectorElementType(arg_ty);
        if (IsFloatType(arg_base)) {
          if (normalized_base == BaseType::UNKNOWN) {
            normalized_base = arg_base;
            continue;
          }
          if (arg_base != normalized_base &&
              IsLossyCast(arg_base, normalized_base))
            normalized_base = arg_base;
        } else
          normalized_base = BaseType::F32;
      }

      assert(normalized_base != BaseType::UNKNOWN &&
             "must have a type to normalize to");
      if (vector_lanes)
        normalized_ty = MakeVectorType(normalized_base, vector_lanes);
      else
        normalized_ty = MakeScalarFloatType(normalized_base);
      for (size_t i = 0; i < n.arguments->Count(); ++i) {
        auto arg = n.arguments->ValueAt(i);
        auto arg_ty = arg->GetType();
        auto arg_base = ScalarOrVectorElementType(arg_ty);
        if (arg_base == normalized_base) {
          normalized_args->Append(arg->Clone());
          continue;
        }
        if (auto casted = GenCastExprNode(normalized_base, arg_base, arg)) {
          normalized_args->Append(casted);
          normalized = true;
        } else
          choreo_unreachable("unable to normalize argument type: " +
                             STR(*arg_ty) + " to " + STR(*normalized_ty));
      }

      n.SetType(normalized_ty);
      if (normalized) { n.arguments = normalized_args; }
    }
    return true;
  }

  bool Visit(AST::Return& n) override {
    TraceEachVisit(n);

    return true;
  }
  bool Visit(AST::ForeachBlock& n) override {
    auto handle_bounds = [this, &n](auto get_bound, auto set_bound) {
      std::vector<std::pair<int, ptr<AST::Node>>> repls;
      int i = -1;
      for (auto& v : n.GetRanges()) {
        ++i;
        auto lr = cast<AST::RangeExpr>(v);
        auto& bound = get_bound(lr);
        if (bound == nullptr) continue;

        auto bound_expr = cast<AST::Expr>(bound);
        auto nb = HoistBoundExpr(bound_expr);
        if (nb.get() != bound_expr.get()) repls.emplace_back(i, nb);
      }

      for (auto& repl : repls) {
        VST_DEBUG(dbgs() << n.TypeNameString() << ": "
                         << "replace "
                         << PSTR(n.GetRangeNodes()->ValueAt(repl.first))
                         << " with ");
        auto lr = cast<AST::RangeExpr>(n.GetRangeNodes()->values[repl.first]);
        set_bound(lr, repl.second);
        VST_DEBUG(dbgs() << PSTR(n.GetRangeNodes()->ValueAt(repl.first))
                         << ".\n");
      }
    };

    handle_bounds([](auto lr) -> auto& { return lr->lb_mutator; },
                  [](auto lr, auto val) { lr->lb_mutator = val; });

    handle_bounds([](auto lr) -> auto& { return lr->ub_mutator; },
                  [](auto lr, auto val) { lr->ub_mutator = val; });

    return true;
  }

  bool Visit(AST::ParallelBy& n) override {
    TraceEachVisit(n);
    if (n.HasSubPVs()) {
      if (auto bes = n.BoundExprs()) {
        for (auto& v : bes->values) {
          auto e = cast<AST::Expr>(v);
          auto ne = HoistBoundExpr(e, /*hoist_literals=*/false);
          if (ne.get() != e.get()) v = ne;
        }
      }
    } else if (auto be = n.BoundExpr()) {
      n.SetBoundExpr(HoistBoundExpr(be, /*hoist_literals=*/false));
    }
    return true;
  }
};

// Try to amend the missing parallel-by levels that are unspecified.
//
// It always fill the parallel-by level to its target.
struct ParaByFiller : public NormBase {
private:
  bool changed = false;
  bool must_abend = false;

  // analyze the parallel-by structure
  std::vector<AST::ParallelBy*> pb_stack;
  PBTree pb_tree;

  std::unique_ptr<Target> active_device_target;
  int device_target_depth = 0;

  // Note: post-visiting each parallel-by
  //
  //  ...
  //   pb <- literal_depth
  //    pb <- ddepth
  //     ...
  //      pb <- max_depth
  //
  //

  enum FillType { Inner, Outer, AppendInner, LastInner };
  struct FillInfo {
    AST::ParallelBy* pb;
    FillType ft;
    ParallelLevel lvl;
    size_t ubound;
    FillInfo(AST::ParallelBy* p, FillType t, ParallelLevel l, size_t ub = 1)
        : pb(p), ft(t), lvl(l), ubound(ub) {}
  };
  std::vector<FillInfo> fill_info;

private:
  const char* Name(FillType fty) const {
    switch (fty) {
    case Inner: return "Inner";
    case Outer: return "Outer";
    case AppendInner: return "AppendInner";
    case LastInner: return "LastInner";
    default: choreo_unreachable("unsupported fill type.");
    }
    return "";
  }

  bool ExplicitLevel(AST::ParallelBy* pb) const {
    assert(pb != nullptr);
    auto pl = pb->GetLevel();
    assert(pl != ParallelLevel::UNKNOWN);
    return pl != ParallelLevel::NONE;
  }

  bool DeviceTargetHasLevel(ParallelLevel pl) const {
    if (!active_device_target) return TargetHasLevel(pl);
    auto arch = active_device_target->DefaultArch();
    for (auto l : active_device_target->GetParallelLevels(arch))
      if (l == pl) return true;
    return false;
  }

  // Query level for variables declared directly from a max-parallel-by call,
  // keyed by scoped symbol name.
  std::map<std::string, ParallelLevel> var_query_levels;
  // Query level of each parallel-by bound, consumed when inferring its level.
  std::map<AST::ParallelBy*, ParallelLevel> query_levels;

  ParallelLevel QueryLevelOf(const ptr<AST::Node>& node) const {
    if (!node) return ParallelLevel::NONE;
    if (auto call = dyn_cast<AST::Call>(node))
      return GetMaxParallelByQueryLevel(call->function->name);
    auto e = dyn_cast<AST::Expr>(node);
    if (!e || !e->IsReference()) return ParallelLevel::NONE;
    if (auto call = dyn_cast<AST::Call>(e->GetReference()))
      return GetMaxParallelByQueryLevel(call->function->name);
    if (auto id = dyn_cast<AST::Identifier>(e->GetReference())) {
      auto scoped = SSTab().NameInScopeOrNull(id->name);
      if (!scoped) return ParallelLevel::NONE;
      auto found = var_query_levels.find(*scoped);
      if (found != var_query_levels.end()) return found->second;
    }
    return ParallelLevel::NONE;
  }

  ParallelLevel QueryLevelOfBound(AST::ParallelBy* pb) const {
    if (!pb->HasSubPVs()) {
      if (auto be = pb->BoundExpr()) return QueryLevelOf(be);
      return ParallelLevel::NONE;
    }
    ParallelLevel lvl = ParallelLevel::NONE;
    if (auto bes = pb->BoundExprs()) {
      for (auto& v : bes->values) {
        auto l = QueryLevelOf(v);
        if (l == ParallelLevel::NONE) continue;
        if (lvl != ParallelLevel::NONE && lvl != l) return ParallelLevel::NONE;
        lvl = l;
      }
    }
    return lvl;
  }

public:
  ParaByFiller() : NormBase("pbfill") { auto_declare_symbols = true; }

  AST::ParallelBy& InsertInnerLevel(AST::ParallelBy& pb, ParallelLevel pl,
                                    size_t ub) {
    // may fill gap only for a single level
    VST_DEBUG(dbgs() << "Replace `"; pb.InlinePrint(dbgs());
              dbgs() << "` by\n  +-");

    auto new_pb = AST::MakeSimpleParallelBy(pb.LOC(), pb.stmts, ub);
    new_pb->SetOuter(false);
    new_pb->SetLevel(pl);
    new_pb->SetEnforced(false);
    new_pb->SetAllocatedWidth(
        pl == ParallelLevel::THREAD &&
                (pb.GetLevel() == ParallelLevel::GROUP ||
                 pb.GetLevel() == ParallelLevel::GROUPx4) &&
                pb.IsEnforced()
            ? CCtx().GetLevelWidth(pb.GetLevel())
            : 0);
    pb.stmts = AST::Make<AST::MultiNodes>(pb.LOC(), new_pb);

    VST_DEBUG(pb.InlinePrint(dbgs()); dbgs() << "\n   +-";
              new_pb->InlinePrint(dbgs()); dbgs() << "\n");

    return *new_pb;
  }

  AST::ParallelBy& AppendInnerLevel(AST::ParallelBy& pb, ParallelLevel pl,
                                    size_t ub) {
    VST_DEBUG(dbgs() << "Replace `"; pb.InlinePrint(dbgs());
              dbgs() << "` by\n  +-");

    auto new_pb = AST::MakeSimpleParallelBy(pb.LOC(), nullptr, ub);
    new_pb->SetLevel(pl);
    new_pb->SetEnforced(false);
    new_pb->SetAllocatedWidth(
        pl == ParallelLevel::THREAD &&
                (pb.GetLevel() == ParallelLevel::GROUP ||
                 pb.GetLevel() == ParallelLevel::GROUPx4) &&
                pb.IsEnforced()
            ? CCtx().GetLevelWidth(pb.GetLevel())
            : 0);
    pb.stmts->Append(new_pb);

    VST_DEBUG(pb.InlinePrint(dbgs()));

    return pb;
  }

  AST::ParallelBy& InsertLastInnerLevel(AST::ParallelBy& pb, ParallelLevel pl,
                                        size_t ub) {
    // may fill gap only for a single level
    VST_DEBUG(dbgs() << "Replace `"; pb.InlinePrint(dbgs());
              dbgs() << "` by\n  +-");

    auto lpb = cast<AST::ParallelBy>(pb.stmts->Last());
    auto new_pb = AST::MakeSimpleParallelBy(
        pb.LOC(), AST::Make<AST::MultiNodes>(pb.LOC(), lpb), ub);
    new_pb->SetLevel(pl);
    new_pb->SetEnforced(false);
    new_pb->SetAllocatedWidth(
        pl == ParallelLevel::THREAD &&
                (pb.GetLevel() == ParallelLevel::GROUP ||
                 pb.GetLevel() == ParallelLevel::GROUPx4) &&
                pb.IsEnforced()
            ? CCtx().GetLevelWidth(pb.GetLevel())
            : 0);
    pb.stmts->PopBack();
    pb.stmts->Append(new_pb);

    VST_DEBUG(pb.InlinePrint(dbgs()));

    return pb;
  }

  AST::ParallelBy& InsertOuterLevel(AST::ParallelBy& pb, ParallelLevel pl) {
    VST_DEBUG(dbgs() << "Replace `"; pb.InlinePrint(dbgs());
              dbgs() << "` by\n  +-");

    auto new_pb = cast<AST::ParallelBy>(pb.Clone());
    new_pb->SetOuter(false);
    new_pb->ClearTargetFunctionAttributes();
    // pb is now the outer level
    pb.SetLevel(pl);
    pb.SetEnforced(false);
    pb.SetAllocatedWidth(0);
    pb.SetStream(nullptr);
    pb.SetDeviceEntry(pl == ParallelLevel::BLOCK ||
                      pl == ParallelLevel::CLUSTER);

    // convert current pb to be simple
    auto anon_sym = SymbolTable::GetAnonPBName();
    auto pv = AST::Make<AST::Identifier>(new_pb->LOC(), anon_sym);
    pv->SetType(MakeBoundedITupleType(Shape(1, 1)));
    pb.SetPV(pv);

    // elements
    auto spv = AST::Make<AST::MultiValues>(new_pb->LOC(), ", ");
    auto epv =
        AST::Make<AST::Identifier>(new_pb->LOC(), anon_sym + "__elem__x");
    epv->SetType(MakeBoundedIntegerType(sbe::nu(1)));
    spv->Append(epv);
    pb.SetSubPVs(spv);

    // bound
    auto p_bound = AST::MakeIntExpr(new_pb->LOC(), 1);
    p_bound->SetType(MakeIntegerType());
    pb.SetBoundExpr(p_bound);

    // element-bounds
    auto spv_bounds = AST::Make<AST::MultiValues>(new_pb->LOC(), ", ");
    spv_bounds->Append(p_bound->Clone());
    spv_bounds->SetType(MakeITupleType(1));
    pb.SetBoundExprs(spv_bounds);

    // add the pb level
    pb.stmts = AST::Make<AST::MultiNodes>(pb.LOC(), new_pb);

    VST_DEBUG(pb.InlinePrint(dbgs()); dbgs() << "\n   +-";
              new_pb->InlinePrint(dbgs()); dbgs() << "\n");

    return pb;
  }

  void Reset() {
    pb_tree.Clear();
    active_device_target.reset();
    device_target_depth = 0;
    must_abend = false;
    query_levels.clear();
    var_query_levels.clear();
  }

  void FillPB(AST::ParallelBy* pb, FillType ty, ParallelLevel pl, int v = 1) {
    VST_DEBUG(dbgs() << "[PB-Fill] " << Name(ty) << "(" << STR(pl) << "): ";
              pb->InlinePrint(dbgs()); dbgs() << "\n");
    fill_info.emplace_back(pb, ty, pl, v);
  }

  bool BeforeVisitImpl(AST::Node& n) override {
    if (auto decl = dyn_cast<AST::NamedVariableDecl>(&n)) {
      if (auto lvl = QueryLevelOf(decl->init_expr); lvl != ParallelLevel::NONE)
        var_query_levels[SSTab().ScopedName(decl->name_str)] = lvl;
    } else if (auto asgn = dyn_cast<AST::Assignment>(&n)) {
      if (!asgn->AssignToDataElement()) {
        if (asgn->IsDecl()) {
          auto name = asgn->GetName();
          if (auto lvl = QueryLevelOf(asgn->value);
              lvl != ParallelLevel::NONE) {
            SSTab().DeclareSymbolName(name);
            var_query_levels[SSTab().ScopedName(name)] = lvl;
          }
        } else if (auto scoped = SSTab().NameInScopeOrNull(asgn->GetName())) {
          var_query_levels.erase(*scoped);
        }
      }
    }
    if (isa<AST::ChoreoFunction>(&n)) {
      Reset();
    } else if (auto pb = dyn_cast<AST::ParallelBy>(&n)) {
      // Record query-derived bounds before normal PB analysis.
      if (auto lvl = QueryLevelOfBound(pb); lvl != ParallelLevel::NONE)
        query_levels[pb] = lvl;
      if (pb->GetLevel() == ParallelLevel::DEVICE)
        FCtx(fname).SetHasDeviceParallel(true);
      if (pb->HasDeviceTarget() && !active_device_target) {
        active_device_target =
            TargetRegistry::CreateByDeviceName(pb->DeviceTargetName());
        device_target_depth = 1;
      } else if (active_device_target) {
        device_target_depth++;
      }
      pb_stack.push_back(pb);
      if (pb_stack.size() > 1)
        pb_tree.AddChild(*(pb_stack.rbegin() + 1), pb_stack.back());
      else
        pb_tree.AddSingle(pb);
    }
    return true;
  }

  // When DEVICE is in the target's levels but not explicitly used in the
  // current parallel tree, implicit inference and depth checks should behave
  // as if DEVICE doesn't exist.  Returns the effective max depth for inference.
  int EffectiveMaxDepth(AST::ParallelBy* pb) const {
    if (active_device_target) {
      auto arch = active_device_target->DefaultArch();
      auto levels = active_device_target->GetParallelLevels(arch);
      return (int)levels.size();
    }
    if (!TargetHasLevel(ParallelLevel::DEVICE)) return TargetMaxDepth();
    auto* cur = pb;
    while (!pb_tree.IsRoot(cur)) cur = pb_tree.GetParent(cur);
    if (cur && cur->GetLevel() == ParallelLevel::DEVICE)
      return TargetMaxDepth();
    return TargetMaxDepth() - 1;
  }

  size_t EffectiveLiteralDepth(AST::ParallelBy* pb) const {
    if (!active_device_target) return pb_tree.GetDepth(pb) + 1;
    auto* cur = pb;
    size_t depth = 0;
    while (!pb_tree.IsRoot(cur)) {
      cur = pb_tree.GetParent(cur);
      depth++;
      if (cur->HasDeviceTarget()) return depth;
    }
    return pb_tree.GetDepth(pb) + 1;
  }

  bool AfterVisitImpl(AST::Node& n) override {
    if (must_abend) return false;
    if (isa<AST::ChoreoFunction>(&n)) {
      for (auto fi : fill_info) {
        if (fi.ft == Outer)
          InsertOuterLevel(*fi.pb, fi.lvl);
        else if (fi.ft == Inner)
          InsertInnerLevel(*fi.pb, fi.lvl, fi.ubound);
        else if (fi.ft == AppendInner)
          AppendInnerLevel(*fi.pb, fi.lvl, fi.ubound);
        else {
          assert(fi.ft == LastInner);
          InsertLastInnerLevel(*fi.pb, fi.lvl, fi.ubound);
        }
      }
      fill_info.clear();
      return true;
    }
    if (!isa<AST::ParallelBy>(&n)) return true;
    pb_stack.pop_back();
    auto pb = cast<AST::ParallelBy>(&n);

    // A bound derived from `__max_parallel_by<level>()` ties the parallel-by
    // to that level. Reject an explicit mismatch; otherwise infer the level.
    if (auto it = query_levels.find(pb); it != query_levels.end()) {
      auto lvl = it->second;
      query_levels.erase(it);
      if (ExplicitLevel(pb) && pb->GetLevel() != lvl) {
        Error1(pb->LOC(), "parallel-by level '" + STR(pb->GetLevel()) +
                              "' does not match '__max_parallel_by<" +
                              STR(lvl) + ">()'.");
        must_abend = true;
      } else if (!ExplicitLevel(pb)) {
        pb->SetLevel(lvl);
      }
    }

    if (ExplicitLevel(pb) && pb->GetLevel() != ParallelLevel::DEVICE &&
        !DeviceTargetHasLevel(pb->GetLevel())) {
      Error1(pb->LOC(),
             STR(pb->GetLevel()) +
                 " level is not supported by the target architecture: " +
                 CCtx().GetArch() + ".");
      must_abend = true;
    }

    if (pb->GetLevel() == ParallelLevel::DEVICE && pb->HasDeviceTarget()) {
      if (active_device_target) {
        device_target_depth--;
        if (device_target_depth == 0) active_device_target.reset();
      }
      return true;
    }

    auto eff_max = EffectiveMaxDepth(pb);
    auto literal_depth = EffectiveLiteralDepth(pb);

    if (active_device_target) {
      device_target_depth--;
      if (device_target_depth == 0) active_device_target.reset();
    }

    if (literal_depth > (size_t)eff_max) {
      Error1(pb->LOC(),
             "too many parallel-by levels: " + std::to_string(literal_depth) +
                 " > " + std::to_string(eff_max) + ".");
      return true;
    }

    // no more processing
    if (must_abend) return false;

    if (!ExplicitLevel(pb)) InferImplicitLevel(pb, eff_max);

    auto pl = pb->GetLevel();

    // Record the fixed lane width separately from the declared count. 0 means
    // virtual (an inserted placeholder) or adaptive (e.g. subthreads per
    // group); in the adaptive case the launch uses the declared count.
    if ((pl == ParallelLevel::GROUP || pl == ParallelLevel::GROUPx4) &&
        pb->IsEnforced()) {
      pb->SetAllocatedWidth(CCtx().GetLevelWidth(pl));
    } else if (pl == ParallelLevel::THREAD && pb->SubPVCount() == 1) {
      // Only user-written levels exist at this point, so the direct parent is
      // the user's group / group-4 when one was written.
      auto* parent = pb_tree.GetParent(pb);
      if (parent && parent->IsEnforced() &&
          (parent->GetLevel() == ParallelLevel::GROUP ||
           parent->GetLevel() == ParallelLevel::GROUPx4))
        pb->SetAllocatedWidth(CCtx().GetLevelWidth(parent->GetLevel()));
      else
        pb->SetAllocatedWidth(0);
    } else {
      pb->SetAllocatedWidth(0);
    }

    if (pl == ParallelLevel::BLOCK || pl == ParallelLevel::CLUSTER) {
      auto parent_level = pb_tree.IsRoot(pb)
                              ? ParallelLevel::SEQ
                              : pb_tree.GetParent(pb)->GetLevel();
      if (parent_level != ParallelLevel::CLUSTER) pb->SetDeviceEntry();
    }

    FillMissingLevels(pb);

    return true;
  }

  bool InferImplicitLevel(AST::ParallelBy* pb, int eff_max) const {
    auto InferAs = [this, &pb](ParallelLevel pl) {
      VST_DEBUG(dbgs() << "[PB-Infer] " << STR(pl) << ": ";
                pb->InlinePrint(dbgs()); dbgs() << "\n";);
      pb->SetLevel(pl);
    };

    // When any ancestor pb has DEVICE level, all levels must be explicit --
    // implicit inference is not supported for device parallelism.
    {
      auto* cur = pb;
      while (!pb_tree.IsRoot(cur)) cur = pb_tree.GetParent(cur);
      if (cur && cur->GetLevel() == ParallelLevel::DEVICE) {
        Error1(pb->LOC(),
               "all parallel-by levels must be explicitly annotated when "
               "the 'device' level is used (e.g. ': device', "
               "': block', ': thread').");
        return true;
      }
    }

    if (pb_tree.IsLeaf(pb)) {
      // if not annotated, the inner-most is always thread level
      InferAs(ParallelLevel::THREAD);
      return true;
    }

    assert(pb_tree.GetDepth(pb) < (size_t)eff_max);
    auto literal_depth = pb_tree.GetDepth(pb) + 1;

    auto& children = pb_tree.GetChildren(pb);
    auto& child = children.front();

    auto child_level = child->GetLevel();
    assert(child_level != ParallelLevel::UNKNOWN);
    if (child_level == ParallelLevel::NONE) return true;

    auto max_literal_depth = pb_tree.GetDepth(pb) + pb_tree.GetHeight(pb);

    // Maintain this table for easier code check:
    // +--------------------------+------------------------+
    // | LEVEL and LITERAL DEPTH  |     PARENT LEVELS      |
    // +--------------+-----+-----+-------+-------+--------+
    // |    CHILD     | MAX | P.. | N = 2 | N = 3 | N = 4  |
    // +----------+---+-----+-----+-------+-------+--------+
    // | THREAD   | 2 |  2  |  1  | BLOCK | BLOCK | BLOCK  |
    // | GROUP    | 2 |  2  |  1  | error | BLOCK | BLOCK  |
    // | GROUPx4  | 2 |  2  |  1  | error | BLOCK | BLOCK  |
    // | BLOCK    | 2 |  2  |  1  | error | error | error  |
    // +----------+---+-----+-----+-------+-------+--------+
    // | THREAD   | 2 |  3  |  1  |   -   | error | error  |
    // | GROUP    | 2 |  3  |  1  |   -   | BLOCK | BLOCK  |
    // | GROUPx4  | 2 |  3  |  1  |   -   | BLOCK | BLOCK  |
    // | BLOCK    | 2 |  3  |  1  |   -   | error | error  |
    // +----------+---+-----+-----+-------+-------+--------+
    // | THREAD   | 3 |  3  |  2  |   -   | GROUP | GROUP  |
    // | GROUP    | 3 |  3  |  2  |   -   | error | GROUPx4|
    // | GROUPx4  | 3 |  3  |  2  |   -   | error | error  |
    // | BLOCK    | 3 |  3  |  2  |   -   | error | error  |
    // +----------+---+-----+-----+-------+-------+--------+
    // | THREAD   | 2 |  4  |  1  |   -   |   -   | error  |
    // | GROUP    | 2 |  4  |  1  |   -   |   -   | error  |
    // | GROUPx4  | 2 |  4  |  1  |   -   |   -   | BLOCK  |
    // | BLOCK    | 2 |  4  |  1  |   -   |   -   | error  |
    // +----------+---+-----+-----+-------+-------+--------+
    // | THREAD   | 3 |  4  |  2  |   -   |   -   | error  |
    // | GROUP    | 3 |  4  |  2  |   -   |   -   | GROUPx4|
    // | GROUPx4  | 3 |  4  |  2  |   -   |   -   | error  |
    // | BLOCK    | 3 |  4  |  2  |   -   |   -   | error  |
    // +----------+---+-----+-----+-------+-------+--------+
    // | THREAD   | 4 |  4  |  3  |   -   |   -   | GROUP  |
    // | GROUP    | 4 |  4  |  3  |   -   |   -   | error  |
    // | GROUPx4  | 4 |  4  |  3  |   -   |   -   | error  |
    // | BLOCK    | 4 |  4  |  3  |   -   |   -   | error  |
    // +----------+---+-----+-----+-------+-------+--------+

    if (max_literal_depth == 2) {
      assert(literal_depth == 1);
      switch (child_level) {
      case ParallelLevel::THREAD: {
        InferAs(ParallelLevel::BLOCK);
      } break;
      case ParallelLevel::GROUP: {
        if (eff_max == 2)
          Error1(pb->LOC(), "the parallel level can not be inferred.");
        else
          InferAs(ParallelLevel::BLOCK);
      } break;
      case ParallelLevel::GROUPx4: {
        if (eff_max == 2)
          Error1(pb->LOC(), "the parallel level can not be inferred.");
        else
          InferAs(ParallelLevel::BLOCK);
      } break;
      case ParallelLevel::BLOCK: {
        Error1(pb->LOC(), "the parallel level can not be inferred.");
      } break;
      default: choreo_unreachable("unsupported parallel level.");
      }
    } else if (max_literal_depth == 3) {
      if (literal_depth == 1) {
        switch (child_level) {
        case ParallelLevel::THREAD: {
          if (eff_max == 3 || eff_max == 4)
            Error1(pb->LOC(), "the parallel level can not be inferred.");
          else
            InferAs(ParallelLevel::BLOCK);
        } break;
        case ParallelLevel::GROUP: {
          InferAs(ParallelLevel::BLOCK);
        } break;
        case ParallelLevel::GROUPx4: {
          InferAs(ParallelLevel::BLOCK);
        } break;
        case ParallelLevel::BLOCK: {
          Error1(pb->LOC(), "the parallel level can not be inferred.");
        } break;
        default: choreo_unreachable("unsupported parallel level.");
        }
      } else if (literal_depth == 2) {
        switch (child_level) {
        case ParallelLevel::THREAD: {
          if (eff_max == 2)
            Error1(pb->LOC(), "the parallel level can not be inferred.");
          else
            InferAs(ParallelLevel::GROUP);
        } break;
        case ParallelLevel::GROUP: {
          if (eff_max <= 3)
            Error1(pb->LOC(), "the parallel level can not be inferred.");
          else
            InferAs(ParallelLevel::GROUPx4);
        } break;
        case ParallelLevel::GROUPx4: {
          InferAs(ParallelLevel::BLOCK);
        } break;
        case ParallelLevel::BLOCK: {
          Error1(pb->LOC(), "the parallel level can not be inferred.");
        } break;
        default: choreo_unreachable("unsupported parallel level.");
        }
      } else
        choreo_unreachable("unsupported literal depth: " +
                           std::to_string(literal_depth));
    } else if (max_literal_depth == 4) {
      if (child_level == ParallelLevel::GROUPx4 && literal_depth == 1)
        InferAs(ParallelLevel::BLOCK);
      else if (child_level == ParallelLevel::GROUP && literal_depth == 2)
        InferAs(ParallelLevel::GROUPx4);
      else if (child_level == ParallelLevel::THREAD && literal_depth == 3)
        InferAs(ParallelLevel::GROUP);
      else
        Error1(pb->LOC(), "the parallel level can not be inferred.");
    }
    return true;
  }

  bool FillMissingLevels(AST::ParallelBy* pb) {
    for (auto& child : pb_tree.GetChildren(pb)) {
      auto cd = TargetDepth(child->GetLevel());
      auto pd = TargetDepth(pb->GetLevel());
      if (pd >= cd) {
        Error1(pb->LOC(), "unable to infer the parallel-by level(s) between " +
                              STR(pb->GetLevel()) + " and " +
                              STR(child->GetLevel()) + ".");
      } else if (cd - pd > 1)
        FillMissingBetweens(pb, child);
    }

    if (pb_tree.IsLeaf(pb)) FillMissingInners(pb);
    if (pb_tree.IsRoot(pb)) FillMissingOuters(pb);

    return true;
  }

  // Fill the missing levels between parent and child
  bool FillMissingBetweens(AST::ParallelBy* pb, AST::ParallelBy* child) {
    bool support_group = TargetHasLevel(ParallelLevel::GROUP);
    bool support_4x_group = TargetHasLevel(ParallelLevel::GROUPx4);

    auto pl = pb->GetLevel();
    auto cl = child->GetLevel();

    assert(pl != ParallelLevel::UNKNOWN);
    assert(cl != ParallelLevel::UNKNOWN);
    assert(TargetDepth(pl) < TargetDepth(cl));

    switch (cl) {
    case ParallelLevel::THREAD: {
      switch (pl) {
      case ParallelLevel::DEVICE: {
        FillPB(child, Outer, ParallelLevel::BLOCK);
        if (support_group) FillPB(child, Outer, ParallelLevel::GROUP);
        if (support_4x_group) FillPB(child, Outer, ParallelLevel::GROUPx4);
      } break;
      case ParallelLevel::BLOCK: {
        if (support_group) FillPB(child, Outer, ParallelLevel::GROUP);
        if (support_4x_group) FillPB(child, Outer, ParallelLevel::GROUPx4);
      } break;
      case ParallelLevel::GROUPx4: {
        if (support_group) FillPB(child, Outer, ParallelLevel::GROUP);
      } break;
      case ParallelLevel::GROUP: break;
      case ParallelLevel::THREAD:
      default:
        Error1(pb->LOC(), "unable to infer the parallel-by level(s) between  " +
                              STR(pl) + " and " + STR(cl) + ".");
        break;
      }
    } break;
    case ParallelLevel::GROUP: {
      switch (pl) {
      case ParallelLevel::DEVICE: {
        FillPB(child, Outer, ParallelLevel::BLOCK);
        if (support_4x_group) FillPB(child, Outer, ParallelLevel::GROUPx4);
      } break;
      case ParallelLevel::BLOCK: {
        if (support_4x_group) FillPB(child, Outer, ParallelLevel::GROUPx4);
      } break;
      case ParallelLevel::GROUPx4: {
      } break;
      case ParallelLevel::GROUP:
      case ParallelLevel::THREAD:
      default:
        Error1(pb->LOC(), "unable to infer the parallel-by level(s) between  " +
                              STR(pl) + " and " + STR(cl) + ".");
        break;
      }
    } break;
    case ParallelLevel::GROUPx4: {
      switch (pl) {
      case ParallelLevel::BLOCK: {
        // no-fill
      } break;
      case ParallelLevel::GROUPx4:
      case ParallelLevel::GROUP:
      case ParallelLevel::THREAD:
      default:
        Error1(pb->LOC(), "unable to infer the parallel-by level(s) between  " +
                              STR(cl) + " and " + STR(pl) + ".");
        break;
      }
    } break;
    case ParallelLevel::BLOCK: {
      switch (pl) {
      case ParallelLevel::DEVICE: break;
      default:
        Error1(pb->LOC(), "unable to infer the parallel-by level(s) between  " +
                              STR(pl) + " and " + STR(cl) + ".");
        break;
      }
    } break;
    default:
      Error1(pb->LOC(), "unable to infer the parallel-by level(s) between  " +
                            STR(pl) + " and " + STR(cl) + ".");
    }
    return true;
  }

  bool FillMissingInners(AST::ParallelBy* pb) {
    assert(pb_tree.IsLeaf(pb) && "can not fill non-leaf inners.");
    auto level = pb->GetLevel();
    assert(level != ParallelLevel::UNKNOWN);
    bool support_group = TargetHasLevel(ParallelLevel::GROUP);
    bool support_4x_group = TargetHasLevel(ParallelLevel::GROUPx4);

    switch (level) {
    case ParallelLevel::DEVICE:
    case ParallelLevel::CLUSTER: break;
    case ParallelLevel::BLOCK: {
      FillPB(pb, AppendInner, ParallelLevel::THREAD);
      if (support_4x_group) {
        FillPB(pb, LastInner, ParallelLevel::GROUP);
        FillPB(pb, LastInner, ParallelLevel::GROUPx4);
      } else if (support_group)
        FillPB(pb, LastInner, ParallelLevel::GROUP);
    } break;
    case ParallelLevel::GROUPx4: {
      // Materialize the thread count from the fixed width (or one when the
      // group-4 width is adaptive/unavailable).
      size_t threads = CCtx().GetLevelWidth(ParallelLevel::GROUPx4);
      FillPB(pb, AppendInner, ParallelLevel::THREAD, threads ? threads : 1);
      if (support_group) FillPB(pb, LastInner, ParallelLevel::GROUP);
    } break;
    case ParallelLevel::GROUP: {
      size_t threads = CCtx().GetLevelWidth(ParallelLevel::GROUP);
      FillPB(pb, AppendInner, ParallelLevel::THREAD, threads ? threads : 1);
    } break;
    case ParallelLevel::THREAD: break;
    default:
      Error1(pb->LOC(), "unable to infer the parallel-by level(s) inside " +
                            STR(level) + ".");
      break;
    }
    return true;
  }

  bool FillMissingOuters(AST::ParallelBy* pb,
                         ParallelLevel min_lvl = ParallelLevel::SEQ) {
    auto level = pb->GetLevel();
    assert(level != ParallelLevel::UNKNOWN);
    bool support_group = TargetHasLevel(ParallelLevel::GROUP);
    bool support_4x_group = TargetHasLevel(ParallelLevel::GROUPx4);
    switch (level) {
    case ParallelLevel::DEVICE: break;
    case ParallelLevel::CLUSTER: break;
    case ParallelLevel::BLOCK: {
    } break;
    case ParallelLevel::GROUPx4: {
      if (TargetDepth(min_lvl) < TargetDepth(ParallelLevel::BLOCK))
        FillPB(pb, Outer, ParallelLevel::BLOCK);
    } break;
    case ParallelLevel::GROUP: {
      if (support_4x_group &&
          (TargetDepth(min_lvl) < TargetDepth(ParallelLevel::GROUPx4)))
        FillPB(pb, Outer, ParallelLevel::GROUPx4);
      if (TargetDepth(min_lvl) < TargetDepth(ParallelLevel::BLOCK))
        FillPB(pb, Outer, ParallelLevel::BLOCK);
    } break;
    case ParallelLevel::THREAD: {
      if (support_group &&
          (TargetDepth(min_lvl) < TargetDepth(ParallelLevel::GROUP)))
        FillPB(pb, Outer, ParallelLevel::GROUP);
      if (support_4x_group &&
          (TargetDepth(min_lvl) < TargetDepth(ParallelLevel::GROUPx4)))
        FillPB(pb, Outer, ParallelLevel::GROUPx4);
      if (TargetDepth(min_lvl) < TargetDepth(ParallelLevel::BLOCK))
        FillPB(pb, Outer, ParallelLevel::BLOCK);
    } break;
    default:
      Error1(pb->LOC(),
             "unable to infer parallel-by level outside " + STR(level) + ".");
      break;
    }

    return true;
  }

  bool NormPB(AST::ParallelBy& n) {
    // fill the sub elements
    if (!n.HasSubPVs()) {
      // `parallel p by 2`  ==> `parallel p={p__elem__x} by [2]`
      auto spv = AST::Make<AST::MultiValues>(n.LOC(), ", ");
      spv->Append(AST::Make<AST::Identifier>(n.BPV()->LOC(),
                                             n.BPV()->name + "__elem__x"));
      n.SetSubPVs(spv);
      auto sub = AST::Make<AST::MultiValues>(n.LOC(), ", ");
      sub->Append(n.BoundExpr()->Clone());
      n.SetBoundExprs(sub);
      n.SubPVs()->ValueAt(0)->SetType(NodeType(*n.BPV()));
      n.SubPVs()->SetType(NodeType(*n.BPV()));
      VST_DEBUG(dbgs() << "Generate cmpt_bpvs in parallelby for '"
                       << PSTR(n.BPV()) << "': " << STR(n.SubPVs()) << "\n");
    }
    return true;
  }

  bool Visit(AST::ParallelBy& pb) override { return NormPB(pb); }
};

// Hoist any data access out of pred
struct PredNorm : public NormBase {
private:
  bool changed = false;

private:
  using NodeInsertInfo =
      std::vector<std::tuple<int, ptr<AST::Node>, std::string>>;
  std::stack<AST::MultiNodes*> multi_nodes;
  std::stack<int> cur_node_indices;
  int GetNodeIndex() const { return cur_node_indices.top(); }
  int GetValidNodeIndex() const {
    assert(cur_node_indices.top() != -1 && "invalid node index.");
    return cur_node_indices.top();
  }
  void SetNodeIndex(int i) {
    cur_node_indices.pop();
    cur_node_indices.push(i);
  }
  void PushNodeIndex(int i) { cur_node_indices.push(i); }
  void PopNodeIndex() { cur_node_indices.pop(); }
  std::map<AST::MultiNodes*, NodeInsertInfo> mnodes_insertions;
  void InsertNode(int index, const ptr<AST::Node>& n, const std::string& name) {
    assert(index >= 0);
    mnodes_insertions[multi_nodes.top()].emplace_back(
        std::make_tuple(index, n, name));
  }

public:
  // it does not require a symbol table
  PredNorm() : NormBase("pred-norm") {}

  bool BeforeVisitImpl(AST::Node& n) override {
    if (auto m = dyn_cast<AST::MultiNodes>(&n)) {
      multi_nodes.push(m);
      PushNodeIndex(0);
    }

    auto block = dyn_cast<AST::Block>(&n);
    if (!block || !block->HasPredicate()) return true;

    auto idx = multi_nodes.top()->GetIndex(&n);
    assert(idx != -1 && "unexpected node index.");
    SetNodeIndex(idx);

    int index =
        GetValidNodeIndex() + mnodes_insertions[multi_nodes.top()].size();
    NormExpr(block->GetPredicate(), index);

    return true;
  }

  bool AfterVisitImpl(AST::Node&) override { return true; }

  bool Visit(AST::MultiNodes& n) override {
    TraceEachVisit(n);

    // insert the node at the given place
    assert(&n == multi_nodes.top());
    for (auto item : mnodes_insertions[multi_nodes.top()]) {
      auto& index = std::get<0>(item);
      auto& pnode = std::get<1>(item);
      // auto& name = std::get<2>(item);

      n.values.insert(n.values.begin() + index, pnode);
      VST_DEBUG(dbgs() << "[PredNorm] Hoisted: " << PSTR(pnode) << "\n");
    }

    mnodes_insertions.erase(&n);
    multi_nodes.pop();
    PopNodeIndex();

    return true;
  }

  void NormExpr(const ptr<AST::Node>& n, int index) {
    auto e = dyn_cast<AST::Expr>(n);
    if (!e) return;

    if (e->IsUnary())
      NormExpr(e->GetR(), index);
    else if (e->IsBinary()) {
      NormExpr(e->GetL(), index);
      NormExpr(e->GetR(), index);
    } else if (e->IsTernary()) {
      NormExpr(e->GetL(), index);
      NormExpr(e->GetR(), index);
      NormExpr(e->GetC(), index);
    } else if (e->IsReference()) {
      auto ref = e->GetReference();
      if (auto da = dyn_cast<AST::DataAccess>(ref)) {
        auto nname = SymbolTable::GetAnonName();
        auto assign =
            AST::Make<AST::Assignment>(da->LOC(), nname, AST::MakeExpr(da));
        auto bty = da->GetType();
        assign->SetType(bty->Clone());
        assign->da->SetType(bty->Clone());
        assign->SetDecl();
        InsertNode(index, assign, nname);
        auto id = AST::Make<AST::Identifier>(da->LOC(), nname);
        id->SetType(bty->Clone());
        e->SetR(id);
        changed = true;
      }
    }
  }
};

class Normalizer : public VisitorGroup {
private:
  ForeachCanon fcanon;
  CompoundNorm comp;
  ParaByFiller filler;
  LoopNorm ln;
  PredNorm pn;

public:
  Normalizer() : VisitorGroup("norm", fcanon, comp, filler, ln, pn) {}
};

} // end namespace Choreo

#endif // __CHOREO_NORMALIZATION_HPP__
