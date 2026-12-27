#include "buffer_access_analysis.hpp"

#include "ast.hpp"
#include "aux.hpp"
#include "io.hpp"
#include "types.hpp"

using namespace Choreo;

// ---------- Scope / parallel-level tracking ----------

bool BufferAccessAnalyzer::BeforeVisitImpl(AST::Node& n) {
  if (isa<AST::Program>(&n))
    pl_stack_.push_back(ParallelLevel::SEQ);
  else if (isa<AST::ChoreoFunction>(&n))
    pl_stack_.push_back(ParallelLevel::SEQ);
  else if (auto pb = dyn_cast<AST::ParallelBy>(&n)) {
    ParallelLevel lvl = pb->GetLevel();
    pl_stack_.push_back(lvl == ParallelLevel::NONE ? CurrentLevel() : lvl);
  }
  if (report_mode_) {
    if (auto pred = dyn_cast<AST::PredBlock>(&n))
      RecordAll(AccessKind::READ, &n,
                GetAllSymbolicOperands(pred->GetPredicate().get()),
                AccessEntity::THREADS);
    if (auto ret = dyn_cast<AST::Return>(&n); ret && ret->value)
      RecordAll(AccessKind::READ, &n, GetAllSymbolicOperands(ret->value.get()),
                AccessEntity::THREADS);
  }
  return true;
}

bool BufferAccessAnalyzer::AfterVisitImpl(AST::Node& n) {
  if (isa<AST::Program>(&n)) {
    auto& log = CCtx().GetBufferAccessLog();
    log.events = std::move(events_);
    log.future_buffers = tracker_.future_buffers;
    log.future_producers = std::move(future_producers_);
  } else if (isa<AST::ChoreoFunction>(&n) || isa<AST::ParallelBy>(&n)) {
    pl_stack_.pop_back();
  }
  return true;
}

// ---------- Name resolution ----------

BufferAccessAnalyzer::VarSet
BufferAccessAnalyzer::ResolveBuffers(const std::string& name) const {
  VarSet result;
  VarSet visited;

  // Alias and binding edges can be interleaved. For example:
  //
  //   av = a.span_as([N]);
  //   bv = b.span_as([N]);
  //   tile = select(which, av, bv);
  //
  // A write through `tile` must be attributed to `a` and `b`, not to the
  // intermediate aliases `av` and `bv`. Resolve to storage-owning leaves
  // transitively so later DMA dependency queries see the intervening thread
  // write. Keep a visited set because rotate/select relationships may cycle.
  std::function<void(const std::string&)> resolve =
      [&](const std::string& candidate) {
        std::string current = tracker_.ResolveNoStorageAlias(candidate);
        if (!visited.insert(current).second) return;

        // A DMA future's `.data` denotes the destination buffer only. The
        // source is read directly by the DMA and never through the future.
        if (auto it = tracker_.future_buffers.find(current);
            it != tracker_.future_buffers.end()) {
          for (const auto& [src, dst] : it->second)
            if (!dst.empty()) resolve(dst);
          return;
        }

        if (auto it = tracker_.alias_.find(current);
            it != tracker_.alias_.end()) {
          resolve(it->second);
          return;
        }

        if (auto it = tracker_.bindings_.find(current);
            it != tracker_.bindings_.end()) {
          for (const auto& member : it->second) resolve(member);
          return;
        }

        result.insert(current);
      };

  resolve(Scoped(name));
  return result;
}

Storage BufferAccessAnalyzer::StorageOf(const std::string& scoped_name) const {
  if (!SymTab()->Exists(scoped_name)) return Storage::NONE;
  auto sty = GetSpannedType(SymTab()->GetSymbol(scoped_name)->GetType());
  if (!sty) return Storage::NONE;
  return sty->GetStorage();
}

void BufferAccessAnalyzer::Record(AccessKind kind, AST::Node* stmt,
                                  const std::string& name,
                                  AccessEntity entity) {
  if (name.empty()) return;
  // `.data` is the accessor of a future's destination buffer, not part of the
  // symbol name (e.g. `f.data.at(i)` resolves to the future `f`).
  std::string stripped = RemoveSuffix(name, ".data");
  for (const auto& buf : ResolveBuffers(stripped)) {
    Storage sto = StorageOf(buf);
    if (sto == Storage::NONE || sto == Storage::REG) continue;
    events_.push_back({kind, stmt, buf, sto, entity, CurrentLevel(), order_++});
  }
}

void BufferAccessAnalyzer::RecordAll(AccessKind kind, AST::Node* stmt,
                                     const VarSet& names, AccessEntity entity) {
  for (const auto& name : names) Record(kind, stmt, name, entity);
}

// ---------- Visit handlers ----------

void BufferAccessAnalyzer::HandleSelect(AST::Node& n, AST::Select& select) {
  std::string name;
  if (auto nvd = dyn_cast<AST::NamedVariableDecl>(&n))
    name = nvd->name_str;
  else if (auto assignment = dyn_cast<AST::Assignment>(&n))
    name = assignment->GetName();
  else
    choreo_unreachable("select binding requires a declaration or assignment");

  for (const auto& item : select.expr_list->AllValues()) {
    VarSet operands;
    if (auto id = AST::GetIdentifier(*item))
      operands.insert(id->name);
    else
      operands = GetAllSymbolicOperands(item.get());

    for (const auto& operand : operands) {
      tracker_.AddBinding(name, operand);
      auto scoped_operand = Scoped(operand);
      auto future_it = tracker_.future_buffers.find(scoped_operand);
      if (future_it == tracker_.future_buffers.end()) continue;
      for (const auto& buffer_info : future_it->second)
        tracker_.AddFut2Buffers(name, buffer_info);
    }
  }
}

bool BufferAccessAnalyzer::Visit(AST::NamedVariableDecl& n) {
  if (auto select = dyn_cast<AST::Select>(n.init_expr)) {
    HandleSelect(n, *select);
    return true;
  }
  auto ty = GetSymbolType(n.name_str);
  if (auto sty = dyn_cast<SpannedType>(ty)) {
    if (!IsRef(n)) {
      // A storage-bearing buffer is produced (allocated/initialized) here.
      size_t first = events_.size();
      Record(AccessKind::WRITE, &n, n.name_str, AccessEntity::THREADS);
      for (; first < events_.size(); ++first) {
        events_[first].allocation = true;
        events_[first].initializes_whole_buffer = !!n.init_value;
      }
      return true;
    }
    // Reference: resolve to the aliased source buffer.
    assert(n.init_expr && "expecting the init_expr is not nullptr.");
    auto e = dyn_cast<AST::Expr>(n.init_expr);
    assert(e && "expecting the init_expr is an expr.");
    if (auto sa = dyn_cast<AST::SpanAs>(e->GetR())) {
      tracker_.AddAlias(n.name_str, sa->id->name);
    } else if (e->GetOp() == Op::ElemOf) {
      std::string base_array = AST::GetArrayBaseSymbol(*e)->name;
      tracker_.AddAlias(n.name_str, base_array);
    } else if (report_mode_) {
      for (const auto& operand : GetAllSymbolicOperands(n.init_expr.get()))
        tracker_.AddBinding(n.name_str, operand);
    }
  }
  if (report_mode_ && isa<AST::Expr>(n.init_expr) && !GetSpannedType(ty))
    RecordAll(AccessKind::READ, &n, GetAllSymbolicOperands(n.init_expr.get()),
              AccessEntity::THREADS);
  return true;
}

bool BufferAccessAnalyzer::Visit(AST::Assignment& n) {
  if (!n.da->AccessElement()) {
    if (auto chunk = dyn_cast<AST::ChunkAt>(AST::Ref(n.value))) {
      tracker_.AddAlias(n.GetName(), chunk->RefSymbol());
      return true;
    }
  }
  if (auto select = dyn_cast<AST::Select>(n.value)) {
    HandleSelect(n, *select);
    return true;
  }
  if (auto sa = dyn_cast<AST::SpanAs>(n.value)) {
    tracker_.AddAlias(n.GetName(), sa->id->name);
    return true;
  }
  if (n.AssignToDataElement()) {
    // buffer.at(i) = expr : a WRITE to the buffer.
    Record(AccessKind::WRITE, &n, n.GetDataArrayName(), AccessEntity::THREADS);
  }
  // The value expression is read (covers `x = buffer.at(i)` and any buffer
  // operands of the right-hand side).
  if (isa<AST::Expr>(n.value))
    RecordAll(AccessKind::READ, &n, GetAllSymbolicOperands(n.value.get()),
              AccessEntity::THREADS);
  return true;
}

bool BufferAccessAnalyzer::Visit(AST::VectorMemory& n) {
  auto operands = GetAllSymbolicOperands(&n);
  operands.erase(Scoped(n.Address()->GetDataName()));
  RecordAll(AccessKind::READ, &n, operands, AccessEntity::THREADS);
  Record(n.IsLoad() ? AccessKind::READ : AccessKind::WRITE, &n,
         n.Address()->GetDataName(), AccessEntity::THREADS);
  return true;
}

bool BufferAccessAnalyzer::Visit(AST::VectorCursorMemory& n) {
  auto cursor_id = n.Cursor();
  auto operands = GetAllSymbolicOperands(&n);
  auto cty = cursor_id
                 ? dyn_cast<VectorCursorType>(GetSymbolType(cursor_id->name))
                 : nullptr;
  if (!cty) {
    RecordAll(AccessKind::READ, &n, operands, AccessEntity::THREADS);
    return true;
  }
  const auto data_name = cty->DataName();
  operands.erase(Scoped(cursor_id->name));
  operands.erase(Scoped(data_name));
  RecordAll(AccessKind::READ, &n, operands, AccessEntity::THREADS);
  Record(n.IsLoad() ? AccessKind::READ : AccessKind::WRITE, &n, data_name,
         AccessEntity::THREADS);
  return true;
}

bool BufferAccessAnalyzer::Visit(AST::DMA& n) {
  if (n.IsDummy()) return true; // `.any` future has no source/destination.

  AccessEntity entity = n.IsTMA() ? AccessEntity::TMA : AccessEntity::DMA;
  std::string src = n.FromSymbol();
  std::string dst = n.ToSymbol();
  // An auto-inferred destination (e.g. `=> shared` / `=> local`) has no named
  // buffer: the future itself is the handle for the destination, and its
  // storage comes from the future's type.
  if (dst.empty() && !n.future.empty()) dst = n.future;

  Record(AccessKind::READ, &n, src, entity);
  size_t first_write = events_.size();
  if (!dst.empty()) Record(AccessKind::WRITE, &n, dst, entity);
  if (report_mode_) {
    auto chunk = dyn_cast<AST::ChunkAt>(n.to);
    // Views and array slots conservatively do not initialize their entire
    // root. A whole-symbol plain copy initializes the whole destination only
    // when its source and destination shapes are provably equal; a shorter
    // source writes just its prefix. Explicit .zfill, dma.pad, and dma.transp
    // cover the full declared destination window.
    bool whole_symbol = chunk && chunk->NoOperation() &&
                        (!chunk->indices || chunk->indices->Count() == 0);
    bool covers_all = n.IsDstInferred();
    if (!covers_all && whole_symbol) {
      covers_all = n.IsOOBZeroFill() || n.operation == ".pad" ||
                   n.operation == ".transp";
      if (!covers_all) {
        auto f_sty = GetSpannedType(NodeType(*n.GetFrom()));
        auto t_sty = GetSpannedType(NodeType(*n.GetTo()));
        covers_all = f_sty && t_sty && f_sty->GetShape() == t_sty->GetShape();
      }
    }
    bool whole = (whole_symbol && covers_all) || n.IsDstInferred();
    for (; first_write < events_.size(); ++first_write)
      events_[first_write].initializes_whole_buffer =
          whole &&
          (n.ToSymbol().empty() || events_[first_write].buffer == Scoped(dst));
  }

  if (!n.future.empty()) {
    // Only a named destination needs a future -> buffer mapping; an
    // auto-inferred destination already resolves to the future itself.
    if (!n.ToSymbol().empty())
      tracker_.AddFut2Buffers(n.future, DMABufInfo{src, n.ToSymbol()});
    future_producers_[InScopeNameForRef(n.future)] = &n;
  }
  return true;
}

bool BufferAccessAnalyzer::Visit(AST::BufferMap& n) {
  if (!n.result.empty() && n.source) {
    auto srcOps = GetAllSymbolicOperands(n.source.get());
    for (const auto& src : srcOps) tracker_.AddNoStorageAlias(n.result, src);
  }
  return true;
}

bool BufferAccessAnalyzer::Visit(AST::MMA& n) {
  // Only the buffer <-> fragment transfers touch a storage-bearing buffer:
  // Load/LoadR read the source buffer, Store writes the destination buffer.
  // Fill / Exec / Scale operate on REG fragments, which are filtered out.
  auto op = n.GetOperation();
  switch (op->Tag()) {
  case AST::MMAOperation::Scale: {
    RecordAll(AccessKind::READ, &n, GetAllSymbolicOperands(op->ScaleA().get()),
              AccessEntity::MMA);
    RecordAll(AccessKind::READ, &n, GetAllSymbolicOperands(op->ScaleB().get()),
              AccessEntity::MMA);
  } break;
  case AST::MMAOperation::Exec: {
    if (CCtx().TargetSupportMMAUKernel() && n.HasNote("mma_buffer_form")) {
      auto acc = AST::FragName(op->ExecOperand(0));
      tracker_.AddBinding(acc, AST::FragName(op->ExecOperand(1)));
      tracker_.AddBinding(acc, AST::FragName(op->ExecOperand(2)));
    }
    RecordAll(AccessKind::READ, &n,
              GetAllSymbolicOperands(op->ExecOperand(1).get()),
              AccessEntity::MMA);
    RecordAll(AccessKind::READ, &n,
              GetAllSymbolicOperands(op->ExecOperand(2).get()),
              AccessEntity::MMA);
  } break;
  case AST::MMAOperation::Store: {
    if (CCtx().TargetSupportMMAUKernel() && n.HasNote("mma_buffer_form"))
      Record(AccessKind::READ, &n, AST::FragName(op->StoreFrom()),
             AccessEntity::MMA);
    RecordAll(AccessKind::WRITE, &n,
              GetAllSymbolicOperands(op->StoreTo().get()), AccessEntity::MMA);
  } break;
  case AST::MMAOperation::Load:
  case AST::MMAOperation::LoadR: {
    if (CCtx().TargetSupportMMAUKernel() && n.HasNote("mma_buffer_form") &&
        op->LoadTo())
      tracker_.AddNoStorageAlias(AST::FragName(op->LoadTo()),
                                 op->LoadFrom()->RefSymbol());
    RecordAll(AccessKind::READ, &n,
              GetAllSymbolicOperands(op->LoadFrom().get()), AccessEntity::MMA);
  } break;
  default: break;
  }
  return true;
}

bool BufferAccessAnalyzer::Visit(AST::FragReduce& n) {
  // The buffer-form reduction has the same synchronous contract as
  // `__lib_reduce_*`: it reads the source view and writes the destination
  // before the next statement runs. Recording both edges is what lets fence
  // insertion see the reduction as a consumer of the source DMA and a
  // producer of the destination DMA.
  if (n.IsAllReduce()) {
    RecordAll(AccessKind::READ, &n, GetAllSymbolicOperands(n.src.get()),
              AccessEntity::THREADS);
    return true;
  }
  RecordAll(AccessKind::READ, &n, GetAllSymbolicOperands(n.src.get()),
            AccessEntity::THREADS);
  RecordAll(AccessKind::WRITE, &n, GetAllSymbolicOperands(n.dst.get()),
            AccessEntity::THREADS);
  return true;
}

bool BufferAccessAnalyzer::Visit(AST::Call& n) {
  if (n.IsFill() && n.arguments && n.arguments->Count() == 2) {
    RecordAll(AccessKind::READ, &n,
              GetAllSymbolicOperands(n.arguments->ValueAt(1).get()),
              AccessEntity::THREADS);
    RecordAll(AccessKind::WRITE, &n,
              GetAllSymbolicOperands(n.arguments->ValueAt(0).get()),
              AccessEntity::THREADS);
    return true;
  }
  if (n.IsLibCall() &&
      CCtx().GetTarget().IsSynchronousReduceLibCall(n.function->name) &&
      n.arguments->Count() == 5) {
    // The builtin has a known synchronous buffer contract. In particular its
    // result is a thread write consumed by a later DMA, not an opaque read of
    // an uninitialized output. A row reduction need not fill its whole buffer.
    for (size_t i = 1; i < n.arguments->Count(); ++i)
      RecordAll(AccessKind::READ, &n,
                GetAllSymbolicOperands(n.arguments->ValueAt(i).get()),
                AccessEntity::THREADS);
    RecordAll(AccessKind::WRITE, &n,
              GetAllSymbolicOperands(n.arguments->ValueAt(0).get()),
              AccessEntity::THREADS);
    return true;
  }
  size_t first = events_.size();
  bool opaque =
      report_mode_ && !n.IsArith() && !n.CompileTimeEval() && !n.IsAnno();
  for (const auto& arg : n.GetArguments()) {
    auto operands = GetAllSymbolicOperands(arg.get());
    RecordAll(AccessKind::READ, &n, operands, AccessEntity::THREADS);
    if (opaque)
      RecordAll(AccessKind::WRITE, &n, operands, AccessEntity::THREADS);
  }
  if (opaque)
    for (; first < events_.size(); ++first) events_[first].opaque_effect = true;
  return true;
}

bool BufferAccessAnalyzer::Visit(AST::Rotate& n) {
  for (const auto& item : n.GetIds()) {
    auto id = cast<AST::Identifier>(item);
    auto sname = InScopeName(id->name);
    for (const auto& other : n.GetIds()) {
      auto other_id = cast<AST::Identifier>(other);
      auto other_sname = InScopeName(other_id->name);
      if (other_sname == sname) continue;
      for (const auto& buf_info : tracker_.future_buffers[other_sname])
        tracker_.AddFut2Buffers(id->name, buf_info);
    }
  }
  return true;
}
