#ifndef __CHOREO_ATTRIBUTE_DERIVATION_HPP__
#define __CHOREO_ATTRIBUTE_DERIVATION_HPP__

#include "visitor.hpp"

namespace Choreo {

struct AttributeDeriver {
private:
  std::unordered_set<std::string> symbols;
  std::unordered_set<AST::Node*> nodes;

  VisitorWithScope* vws = nullptr;
  std::string name;
  bool use_sstab = true;
  bool debug = false;

public:
  AttributeDeriver(VisitorWithScope* v, const std::string& n, bool us = true,
                   bool d = false)
      : vws(v), name(n), use_sstab(us), debug(d) {}

  void Add(const std::string& sym) {
    if (!PrefixedWith(sym, "::"))
      choreo_unreachable("expect a scoped symbol: " + sym + ".");
    if (symbols.count(sym))
      choreo_unreachable("already contains the symbol: " + sym + ".");
    symbols.insert(sym);

    if (debug) dbgs() << "[" << name << "] added symbol: " << sym << ".\n";
  }

  void Add(AST::Node& n) {
    nodes.insert(&n);

    if (debug) dbgs() << "[" << name << "] added expr: " << STR(n) << ".\n";
  }

  void Remove(const std::string& sym) { symbols.erase(sym); }

  const std::unordered_set<std::string>& GetSymbols() const { return symbols; }

  void Insert(AST::Node& n) {
    Add(n);
    if (auto pname = AST::GetName(n)) Add(vws->InScopeName(*pname));
  }

  bool Contains(const ptr<AST::Node>& n) {
    if (n == nullptr) return false; // handle nullptr for easier processing

    if (auto pname = AST::GetName(*n)) {
      if (!use_sstab || vws->SSTab().IsDeclared(*pname)) {
        return symbols.count(vws->InScopeName(*pname));
      }
    } else if (isa<AST::Expr>(n))
      return nodes.count(n.get());
    else if (auto it = dyn_cast<AST::IntTuple>(n))
      return nodes.count(it->vlist.get());
    else if (auto mds = dyn_cast<AST::MultiDimSpans>(n))
      return nodes.count(mds->list.get());
    else if (auto mds = dyn_cast<AST::DataAccess>(n))
      return nodes.count(mds->indices.get());
    else if (auto sl = dyn_cast<AST::Select>(n))
      return nodes.count(sl.get());
    else if (auto vi = dyn_cast<AST::VectorIndex>(n)) {
      bool result = nodes.count(vi.get());
      result |= Contains(vi->LaneCountExpr());
      result |= Contains(vi->Start());
      result |= Contains(vi->Stride());
      return result;
    } else if (AST::IsLiteral(*n) || isa<AST::IntIndex>(n) ||
               isa<AST::SpanAs>(n) || isa<AST::ChunkAt>(n) ||
               isa<AST::NoValue>(n) || isa<AST::DataType>(n) ||
               isa<AST::MMA>(n))
      return false;
    else if (auto vm = dyn_cast<AST::VectorMemory>(n)) {
      bool result = Contains(vm->Address());
      result |= Contains(vm->Value());
      result |= Contains(vm->Mask());
      result |= Contains(vm->Other());
      return result;
    } else if (auto vc = dyn_cast<AST::VectorCursor>(n)) {
      bool result = Contains(vc->Address());
      result |= Contains(vc->Stride());
      for (const auto& stride : vc->ExtraStrides()) result |= Contains(stride);
      return result;
    } else if (auto vcm = dyn_cast<AST::VectorCursorMemory>(n)) {
      bool result = Contains(vcm->Cursor());
      result |= Contains(vcm->Value());
      return result;
    } else if (auto vcs = dyn_cast<AST::VectorCursorStride>(n)) {
      return Contains(vcs->Cursor());
    } else if (auto c = dyn_cast<AST::Call>(n))
      return nodes.count(c.get());
    else if (auto mv = dyn_cast<AST::MultiValues>(n)) {
      bool res = false;
      for (const auto& v : mv->AllValues()) res |= Contains(v);
      return res;
    } else
      choreo_unreachable("unsupported node: " + n->TypeNameString() + ": " +
                         PSTR(n) + ".");
    return false;
  }
};

} // end namespace Choreo

#endif // __CHOREO_ATTRIBUTE_DERIVATION_HPP__
