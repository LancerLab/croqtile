#ifndef __CHOREO_AST_HPP__
#define __CHOREO_AST_HPP__

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include "context.hpp"
#include "dmaconf.hpp"
#include "loc.hpp"
#include "loop_utils.hpp"
#include "opcode.hpp"
#include "symtab.hpp"
#include "symvals.hpp"
#include "vector_access.hpp"

extern Choreo::SymbolTable symtab;

namespace Choreo {
struct Visitor;
struct VisitorWithScope;

namespace AST {

// Marks the generation-aware event access produced by `event.at(order)`.
// The expression remains an ElemOf node so existing array-reference analyses
// can recover its base symbol, while code generation uses the event extent to
// derive both the physical slot and the barrier generation.
inline constexpr char event_generation_at_note[] = "event_generation_at";

// short hands
template <typename T>
using ptr = Choreo::ptr<T>;

// Utility to generate shared_ptr<Node>
template <typename T, typename... Args>
inline ptr<T> Make(Args&&... args) {
  return std::make_shared<T>(std::forward<Args>(args)...);
}

//------------------------- AST Node Fundamentals ----------------------------//

struct Identifier;
struct DataType;
struct MultiNodes;
struct CompilerDirective;
struct Node;
struct VectorIndex;
struct VectorMemory;
struct VectorCursor;
struct VectorCursorMemory;
struct VectorCursorStride;

using NodeList = std::vector<ptr<Node>>;

// interface class for all AST nodes
struct Node {
  location loc;
  ptr<Type> pty = MakeUnknownType();
  using NoteMapType = std::unordered_map<std::string, std::string>;

private:
  NoteMapType note;
  DiversityShape dshape;

protected:
  ParallelLevel level = ParallelLevel::NONE; // belongs to a specific level

public:
  Node(const location& l, const ptr<Type>& p = MakeUnknownType())
      : loc(l), pty(p) {}

  virtual bool TypeUnknown() const { return isa<UnknownType>(pty.get()); }

  virtual void SetType(const ptr<Type>& t) { pty = t; }
  virtual const ptr<Type>& GetType() const { return pty; }
  virtual const location& LOC() const { return loc; }
  virtual void SetLOC(const location& l) { loc = l; }
  virtual void SetDiversityShape(const DiversityShape ds) { dshape = ds; }
  virtual DiversityShape GetDiversityShape() const { return dshape; }
  virtual ~Node() = default;

  virtual const NoteMapType& Note() const { return note; }
  virtual bool HasNote(const std::string& k) const { return note.count(k); }
  virtual const std::string& GetNote(const std::string& k) const {
    return note.at(k);
  }
  virtual void AddNote(const std::string& k, const std::string& v = {}) {
    note[k] = v;
  }
  virtual void DelNote(const std::string& k) { note.erase(k); }

  virtual void SetLevel(ParallelLevel l) { level = l; }
  virtual ParallelLevel GetLevel() const { return level; }

  virtual bool IsBlock() const { return false; }
  virtual bool HasBody() const { return false; }
  virtual const ptr<MultiNodes> GetBody() const { return nullptr; }

  virtual void OverWrite(const Node& other) {
    SetType(other.GetType());
    SetLevel(other.GetLevel());
    SetDiversityShape(other.GetDiversityShape());
    note = other.Note();
  }

  virtual ptr<Node> CloneImpl() const = 0;
  virtual ptr<Node> Clone() const {
    auto n = CloneImpl();
    n->SetType(GetType());
    n->SetLevel(GetLevel());
    n->SetDiversityShape(GetDiversityShape());
    for (const auto& kv : note) n->AddNote(kv.first, kv.second);
    return n;
  }
  virtual void Print(std::ostream& os, const std::string& prefix = {},
                     bool with_type = false) const = 0;
  virtual void accept(Visitor& visitor) = 0;

  virtual void InlinePrint(std::ostream& os, const std::string& prefix = {},
                           bool with_type = false) const {
    if (!IsBlock())
      Print(os, prefix, with_type);
    else
      os << TypeNameString();
  }

  __UDT_TYPE_INFO_BASE__(Node)
};

struct Expr;
struct Block : public Node, public TypeIDProvider<Block> {
  ptr<MultiNodes> stmts = nullptr;

  explicit Block(const location& l, const ptr<MultiNodes>& s = nullptr)
      : Node(l), stmts(s) {}

  bool IsBlock() const override { return true; }
  bool HasBody() const override { return stmts != nullptr; }
  const ptr<MultiNodes> GetBody() const override { return stmts; }
  void SetBody(const ptr<MultiNodes>& s) { stmts = s; }

  virtual bool Contains(const ptr<Node>& n) const;
  virtual bool Contains(Node& n) const;

  virtual bool HasPredicate() const { return false; }
  virtual const ptr<Expr> GetPredicate() const { return nullptr; }
  virtual void SetPredicate(const ptr<Expr>&) {}

  virtual void SetScopePredicate(const ValueItem&) {}
  virtual const ValueItem GetScopePredicate() const { return sbe::bl(true); }
  virtual bool HasScopePredicate() const { return false; }

  // Thread mask: scope_thread_mask[tid] = true iff thread tid is active.
  // Empty vector means not computed or unpredictable.
  std::vector<bool> scope_thread_mask;

  bool HasScopeThreadMask() const { return !scope_thread_mask.empty(); }
  int64_t ScopeThreadDim() const { return (int64_t)scope_thread_mask.size(); }
  int64_t ScopeActiveThreadCount() const {
    int64_t c = 0;
    for (bool b : scope_thread_mask)
      if (b) ++c;
    return c;
  }
  const std::vector<bool>& GetScopeThreadMask() const {
    return scope_thread_mask;
  }
  void SetScopeThreadMask(const std::vector<bool>& m) { scope_thread_mask = m; }

protected:
  void CloneBlockStateTo(Block& copied) const {
    copied.stmts = CloneP(stmts);
    copied.scope_thread_mask = scope_thread_mask;
  }

public:
  ptr<Node> CloneImpl() const override = 0;
  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override = 0;
  void accept(Visitor& visitor) override = 0;

  __UDT_TYPE_INFO__(Node, Block)
};

struct PredBlock : public Block, public TypeIDProvider<PredBlock> {
  ptr<Expr> pred = nullptr;
  ValueItem scope_predicate = GetInvalidValueItem();

  explicit PredBlock(const location& l, const ptr<MultiNodes>& s = nullptr,
                     const ptr<Expr>& p = nullptr)
      : Block(l, s), pred(p) {}

  bool HasPredicate() const override { return pred != nullptr; }
  const ptr<Expr> GetPredicate() const override { return pred; }
  void SetPredicate(const ptr<Expr>& p) override { pred = p; }

  void SetScopePredicate(const ValueItem& p) override {
    assert(IsValidValueItem(p));
    scope_predicate = p;
  }
  const ValueItem GetScopePredicate() const override { return scope_predicate; }
  bool HasScopePredicate() const override {
    return IsValidValueItem(scope_predicate);
  }

protected:
  void ClonePredBlockStateTo(PredBlock& copied) const {
    CloneBlockStateTo(copied);
    copied.pred = CloneP(pred);
    copied.scope_predicate = scope_predicate;
  }

public:
  ptr<Node> CloneImpl() const override = 0;
  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override = 0;
  void accept(Visitor& visitor) override = 0;

  __UDT_TYPE_INFO__(Block, PredBlock)
};

// utility functions
template <typename T>
bool istypeof(const Node* n) {
  return isa<T>(n->GetType());
}
template <typename T>
bool istypeof(const std::shared_ptr<Node>& n) {
  return n && istypeof<T>(n.get());
}
inline std::string STR(const Node& n) {
  std::ostringstream oss;
  n.Print(oss);
  return oss.str();
}
inline std::string STR(const std::shared_ptr<AST::Node>& n) { return STR(*n); }
inline std::string TYPE_STR(const AST::Node& n) { return STR(*n.GetType()); }
inline std::string TYPE_STR(const std::shared_ptr<AST::Node>& n) {
  return STR(*n->GetType());
}

//---------------------------------------------------------------------------//

// A group of nodes
//
// It is normally used for a non-terminal node that comprises multiple nodes,
// i.e.:
//
//   non-term : non-term term_1 | term_2
//
struct MultiNodes : public Node, public TypeIDProvider<MultiNodes> {
  NodeList values;
  std::string delimiter;

  MultiNodes() = delete;

  explicit MultiNodes(const location& l, std::string d = "")
      : Node(l), delimiter(d) {}

  template <typename... Tys>
  explicit MultiNodes(const location& l, Tys&&... args)
      : Node(l), delimiter(", ") {
    (Append(std::forward<Tys>(args)), ...);
  }

  void Append(const ptr<Node>& m) {
    assert(m != nullptr && "Unexpected: null pointer.");
    values.push_back(m);
  }
  void Insert(const ptr<Node>& m, size_t index) {
    assert(m != nullptr && "Unexpected: null pointer.");
    assert(index <= values.size());
    values.insert(values.begin() + index, m);
  }

  void PopBack() { values.pop_back(); }

  size_t Count() const { return values.size(); }
  bool None() const { return Count() == 0; }

  void SetDelimiter(const std::string& d) { delimiter = d; }

  NodeList AllSubs() { return values; }

  ptr<Node> SubAt(const size_t idx) const {
    assert(idx < this->Count() &&
           "Out-of-bound error when querying MultiNodes\n");
    return values[idx];
  }

  const ptr<Node> Last() { return values.back(); }
  const ptr<Node> First() { return values.front(); }

  // retrieve the index if the element is inside the MultiNodes
  int GetIndex(Node* n) const {
    for (size_t i = 0; i < values.size(); ++i) {
      if (values[i].get() == n) return i;
    }
    return -1;
  }

  bool Contains(const ptr<Node>& n) const {
    return std::find(values.begin(), values.end(), n) != values.end();
  }

  bool Contains(Node& n) const {
    for (auto& p : values)
      if (p.get() == &n) return true;
    return false;
  }

  ptr<Node> CloneImpl() const override {
    auto mv = Make<MultiNodes>(LOC(), delimiter);
    for (auto v : values) mv->Append(CloneP(v));
    return mv;
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    if (delimiter != "" && values.size() > 1) {
      auto i = values.begin();
      auto e = values.end();
      (*i)->Print(os, prefix, with_type);
      ++i;
      for (; i != e; ++i) {
        os << delimiter;
        (*i)->Print(os, prefix, with_type);
      }
    } else {
      for (auto& v : values) v->Print(os, prefix, with_type);
    }
  }

  void accept(Visitor& visitor) override;

  __UDT_TYPE_INFO__(Node, MultiNodes)
};

struct CompilerDirective : public Node,
                           public TypeIDProvider<CompilerDirective> {
  enum Kind { IntrinsicPrefix, IntrinsicNamespace };
  Kind kind;
  std::string value;

  CompilerDirective(const location& l, Kind k, std::string v)
      : Node(l), kind(k), value(std::move(v)) {}

  ptr<Node> CloneImpl() const override {
    return Make<CompilerDirective>(LOC(), kind, value);
  }

  void Print(std::ostream&, const std::string& = {},
             bool = false) const override {
    // Side effects already applied in the parser; nothing to emit.
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, CompilerDirective)
};

inline bool Block::Contains(const ptr<Node>& n) const {
  return stmts->Contains(n);
}
inline bool Block::Contains(Node& n) const {
  for (auto& p : stmts->AllSubs())
    if (p.get() == &n) return true;
  return false;
}

struct MultiValues : public Node, public TypeIDProvider<MultiValues> {
  NodeList values;
  std::string delimiter;

private:
  OptimizedValues opt_vals;

public:
  explicit MultiValues(const location& l, std::string d = "")
      : Node(l), delimiter(d) {}

  explicit MultiValues(const location& l, size_t len, const ptr<Node>& v,
                       std::string d = "")
      : Node(l), delimiter(d) {
    for (size_t i = 0; i < len; ++i) Append(v->Clone());
  }

  template <typename... T>
  explicit MultiValues(const location& l, std::string d, T... args)
      : Node(l), delimiter(d) {
    (Append(args), ...);
  }

  void Append(const ptr<Node>& m) {
    assert(m != nullptr && "Unexpected: null pointer.");
    values.push_back(m);
  }

  void Insert(const ptr<Node>& m, size_t index) {
    assert(m != nullptr && "Unexpected: null pointer.");
    assert(index <= values.size());
    values.insert(values.begin() + index, m);
  }

  size_t Count() const { return values.size(); }
  bool None() const { return values.empty(); }

  OptimizedValues& Opts() { return opt_vals; }
  const OptimizedValues& Opts() const { return opt_vals; }

  void SetDelimiter(const std::string& d) { delimiter = d; }

  ptr<Node> ValueAt(const size_t idx) const {
    assert(idx < this->Count() &&
           "Out-of-bound error when querying MultiValues\n");
    return values[idx];
  }

  void SetValueAt(const size_t idx, ptr<Node> v) {
    assert(idx < this->Count() &&
           "Out-of-bound error when querying MultiValues\n");
    values[idx] = v;
  }

  ptr<Node> operator[](const size_t idx) const { return ValueAt(idx); }

  const NodeList& AllValues() const { return values; }

  bool IsBlock() const override { return true; }

  ptr<Node> CloneImpl() const override {
    auto mv = Make<MultiValues>(LOC(), delimiter);
    for (auto v : values) mv->Append(CloneP(v));
    mv->opt_vals = opt_vals;
    return mv;
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    if (delimiter != "" && values.size() > 1) {
      auto i = values.begin();
      auto e = values.end();
      (*i)->Print(os, prefix, with_type);
      ++i;
      for (; i != e; ++i) {
        os << delimiter;
        (*i)->Print(os, prefix, with_type);
      }
    } else {
      for (auto& v : values) v->Print(os, prefix, with_type);
    }
  }

  // TODO: workaround for "x, y" like print, we may need typeid to merge this
  // print logic into trivial Print()
  void InlinePrint(std::ostream& os, const std::string& prefix = {},
                   bool = false) const override {
    for (auto& v : values) {
      v->Print(os, prefix);
      if (&v != &values.back()) os << ", ";
    }
  }

  void accept(Visitor& visitor) override;

  __UDT_TYPE_INFO__(Node, MultiValues)
};

inline const NodeList MakeNodeList(const ptr<MultiValues>& mv) {
  if (!mv) return {};

  NodeList nl;
  for (auto n : mv->AllValues()) nl.push_back(n);
  return nl;
}

struct BoolLiteral : public Node, public TypeIDProvider<BoolLiteral> {
  bool value;
  explicit BoolLiteral(const location& l, bool v)
      : Node(l, MakeBooleanType()), value(v) {}
  explicit BoolLiteral(const BoolLiteral& b) : Node(b.LOC()) {
    value = b.value;
  }

  bool Val() const { return value; }

  ptr<Node> CloneImpl() const override {
    return Make<BoolLiteral>(LOC(), value);
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool = false) const override {
    os << prefix << ((value) ? "true" : "false");
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, BoolLiteral)
};

struct NoValue : public Node, public TypeIDProvider<NoValue> {
  explicit NoValue(const location& l) : Node(l, MakeNoValueType()) {}

  ptr<Node> CloneImpl() const override { return Make<NoValue>(LOC()); }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool = false) const override {
    os << prefix << "__noval__";
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, NoValue)
};

struct Nullptr : public Node, public TypeIDProvider<Nullptr> {
  explicit Nullptr(const location& l) : Node(l, MakeAddrType()) {}

  ptr<Node> CloneImpl() const override { return Make<Nullptr>(LOC()); }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool = false) const override {
    os << prefix << "nullptr";
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, Nullptr)
};

struct IntLiteral : public Node, public TypeIDProvider<IntLiteral> {
  std::variant<int, uint32_t, int64_t, uint64_t> value;

  IntLiteral(const location& l)
      : Node(l, MakeIntegerType()), value(GetUnKnownInteger()) {}

  IntLiteral(const location& l, int v)
      : Node(l, MakeScalarIntegerType(BaseType::S32)), value(v) {}
  IntLiteral(const location& l, uint32_t v)
      : Node(l, MakeScalarIntegerType(BaseType::U32)), value(v) {}
  IntLiteral(const location& l, int64_t v)
      : Node(l, MakeScalarIntegerType(BaseType::S64)), value(v) {}
  IntLiteral(const location& l, uint64_t v)
      : Node(l, MakeScalarIntegerType(BaseType::U64)), value(v) {}
#ifdef __EMSCRIPTEN__
  IntLiteral(const location& l, unsigned long v)
      : Node(l,
             MakeScalarIntegerType(sizeof(unsigned long) == 4 ? BaseType::U32
                                                              : BaseType::U64)),
        value(
            sizeof(unsigned long) == 4
                ? std::variant<int, uint32_t, int64_t, uint64_t>(uint32_t(v))
                : std::variant<int, uint32_t, int64_t, uint64_t>(uint64_t(v))) {
  }
  IntLiteral(const location& l, long v)
      : Node(l, MakeScalarIntegerType(sizeof(long) == 4 ? BaseType::S32
                                                        : BaseType::S64)),
        value(
            sizeof(long) == 4
                ? std::variant<int, uint32_t, int64_t, uint64_t>(int(v))
                : std::variant<int, uint32_t, int64_t, uint64_t>(int64_t(v))) {}
#endif
  IntLiteral(const location& l,
             const std::variant<int, uint32_t, int64_t, uint64_t>& v)
      : Node(l, MakeScalarIntegerType(BaseType::UNKNOWN)), value(v) {}
  IntLiteral(const location& l, BaseType bt)
      : Node(l, MakeScalarIntegerType(bt)), value(0) {
    assert(IsIntegerType(bt) &&
           "BaseType must be an integer fundamental type.");
    switch (bt) {
    case BaseType::S32: value = static_cast<int>(0); break;
    case BaseType::U32: value = static_cast<uint32_t>(0); break;
    case BaseType::S64: value = static_cast<int64_t>(0); break;
    case BaseType::U64: value = static_cast<uint64_t>(0); break;
    default: value = GetUnKnownInteger();
    }
  }

  // allow copy construction
  explicit IntLiteral(const IntLiteral& il)
      : Node(il.LOC(), MakeScalarIntegerType(BaseType::UNKNOWN)),
        value(il.value) {}

  int64_t Val() const {
    return std::visit([](auto x) -> int64_t { return static_cast<int64_t>(x); },
                      value);
  }

  int ValS32() const { return std::get<int>(value); }
  uint32_t ValU32() const { return std::get<uint32_t>(value); }
  uint64_t ValU64() const { return std::get<uint64_t>(value); }
  int64_t ValS64() const { return std::get<int64_t>(value); }

  bool IsInt() const { return std::holds_alternative<int>(value); }
  bool IsUint32() const { return std::holds_alternative<uint32_t>(value); }
  bool IsInt64() const { return std::holds_alternative<int64_t>(value); }
  bool IsUint64() const { return std::holds_alternative<uint64_t>(value); }

  std::string ValAsString() const {
    std::ostringstream oss;
    std::visit([&oss](const auto& val) { oss << val; }, value);
    return oss.str();
  }

  ptr<Node> CloneImpl() const override {
    return Make<IntLiteral>(LOC(), value);
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool = false) const override {
    if (IsUnKnownInteger(Val()))
      os << prefix << "?";
    else
      os << prefix << ValAsString();
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, IntLiteral)
};

// Single/Double precision floating-point number
struct FloatLiteral : public Node, public TypeIDProvider<FloatLiteral> {
  std::variant<float, double> value;

  FloatLiteral(const location& l, float v = GetUnKnownFloat())
      : Node(l, MakeF32Type()) {
    value = v;
  }

  FloatLiteral(const location& l, double v) : Node(l, MakeF64Type()) {
    value = v;
  }

  FloatLiteral(const location& l, BaseType bt) : Node(l, MakeF32Type()) {
    assert(IsFloatType(bt) &&
           "BaseType must be a float-point fundamental type.");
    switch (bt) {
    case BaseType::F32: value = static_cast<float>(0.0); break;
    case BaseType::F64: value = static_cast<double>(0.0); break;
    default: value = GetUnKnownFloat();
    }
  }

  // allow copy construction
  explicit FloatLiteral(const FloatLiteral& fl)
      : Node(fl.LOC()), value(fl.value) {}

  float Val_f32() const {
    assert(
        IsFloat32() &&
        "Cannot get f32 value from float-point number whose type is not f32.");
    return std::get<float>(value);
  }
  double Val_f64() const {
    assert(
        IsFloat64() &&
        "Cannot get f64 value from float-point number whose type is not f64.");
    return std::get<double>(value);
  }

  // Keep readable fixed literals when they round-trip exactly. Small values
  // and values needing more precision use scientific notation instead.
  std::string SourceSTR() const {
    return std::visit(
        [](auto v) {
          using T = decltype(v);
          if (std::isinf(v))
            return std::string(v < 0 ? "(-INFINITY)" : "INFINITY");
          if (std::isnan(v)) return std::string("NAN");
          std::ostringstream text;
          text << std::fixed << v;
          auto fixed = text.str();
          T parsed;
          if constexpr (std::is_same_v<T, float>)
            parsed = std::strtof(fixed.c_str(), nullptr);
          else
            parsed = std::strtod(fixed.c_str(), nullptr);
          if (parsed != v) {
            text.str("");
            text.clear();
            text << std::scientific
                 << std::setprecision(std::numeric_limits<T>::max_digits10 - 1)
                 << v;
          }
          if constexpr (std::is_same_v<T, float>) text << 'f';
          return text.str();
        },
        value);
  }

  bool IsFloat32() const { return isa<F32Type>(GetType()); }
  bool IsFloat64() const { return isa<F64Type>(GetType()); }

  ptr<Node> CloneImpl() const override {
    auto n = Make<FloatLiteral>(LOC());
    n->value = value;
    return n;
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool = false) const override {
    std::ostringstream oss;
    if (IsFloat32()) {
      auto f32 = std::get<float>(value);
      if (IsUnKnownFloatPoint(f32))
        oss << prefix << "?";
      else if (std::isinf(f32))
        oss << prefix << (f32 < 0 ? "(-INFINITY)" : "INFINITY");
      else if (std::isnan(f32))
        oss << prefix << "NAN";
      else
        oss << prefix << std::fixed << f32 << "f";
    } else if (IsFloat64()) {
      auto f64 = std::get<double>(value);
      if (IsUnKnownFloatPoint(f64))
        oss << prefix << "?";
      else if (std::isinf(f64))
        oss << prefix << (f64 < 0 ? "(-INFINITY)" : "INFINITY");
      else if (std::isnan(f64))
        oss << prefix << "NAN";
      else
        oss << prefix << std::fixed << f64;
    } else {
      choreo_unreachable("unhandled floating-point type.");
    }
    os << oss.str();
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, FloatLiteral)
};

struct StringLiteral : public Node, public TypeIDProvider<StringLiteral> {
  std::string value;
  StringLiteral(const location& l, std::string v)
      : Node(l, MakeStringType()), value(v) {}

  // allow copy construction
  explicit StringLiteral(const StringLiteral& il)
      : StringLiteral(il.LOC(), il.value) {}

  const std::string Val() const { return value; }

  const std::string EscapedVal() const {
    std::ostringstream oss;
    for (char c : value) {
      switch (c) {
      case '\n': oss << "\\n"; break;
      case '\t': oss << "\\t"; break;
      case '\\': oss << "\\\\"; break;
      case '\"': oss << "\\\""; break;
      default:
        if (isprint(c)) {
          oss << c; // Print printable characters as is
        } else {
          oss << "\\x" << std::hex << std::setw(2) << std::setfill('0')
              << (static_cast<unsigned char>(c));
        }
      }
    }
    return oss.str();
  }

  ptr<Node> CloneImpl() const override {
    return Make<StringLiteral>(LOC(), value);
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool = false) const override {
    os << prefix << "\"" << EscapedVal() << "\"";
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, StringLiteral)
};

struct Call;
struct Expr : public Node, public TypeIDProvider<Expr> {
  // Different expression type
  enum Form { Unary, Binary, Ternary, Reference };

  Opcode op;

private:
  ptr<Expr> value_c = nullptr;
  ptr<Node> value_l = nullptr;
  ptr<Node> value_r = nullptr;
  Form t;

private:
  OptimizedValues opt_vals;
  ptr<SCEV> scev = nullptr;

public:
  const ptr<Node>& GetR() const { return value_r; }
  const ptr<Node>& GetL() const { return value_l; }
  const ptr<Expr>& GetC() const { return value_c; }
  // The operand of a bound-access expression that carries the bound (the
  // bounded-variable reference preserved by foreach canonicalization).
  // Returns nullptr for non-bound-access expressions.
  ptr<Node> GetBoundOperand() const {
    switch (GetBoundOperandSide(op)) {
    case BoundOperandSide::Left: return GetL();
    case BoundOperandSide::Right: return GetR();
    default: return nullptr;
    }
  }
  const Opcode& GetOp() const { return op; }
  Form GetForm() const { return t; }
  void SetForm(const Form& form) {
    // the form must be set after operand
    if (form == Reference) {
      assert(!isa<Expr>(value_r));
      op = Op::Ref;
    } else if (form == Unary)
      assert(value_r);
    else if (form == Binary)
      assert(value_r && value_l);
    else if (form == Ternary)
      assert(value_r && value_l && value_c);
    t = form;
  }
  void SetR(const ptr<Node>& r) {
    assert(r);
    value_r = r;
  }
  void SetL(const ptr<Node>& l) {
    assert(l);
    value_l = l;
  }
  void SetC(const ptr<Expr>& c) {
    assert(c);
    value_c = c;
  }
  void ResetL() { value_l = nullptr; }

  OptimizedValues& Opts() { return opt_vals; }
  const OptimizedValues& Opts() const { return opt_vals; }
  ptr<SCEV> GetSCEV() const { return scev; }
  void SetSCEV(const ptr<SCEV>& s) { scev = s; }

public:
  Shape s; // to pass information between shape inference & type inference

  explicit Expr(const location& l, const ptr<Node>& v)
      : Node(l), op(Op::Ref), value_r(v), t(Reference) {
    assert(value_r && "null node is provided.");
    assert(!isa<Expr>(v) && "can not reference an expression.");
  }
  explicit Expr(const location& l, const Opcode& o, const ptr<Node>& v2)
      : Node(l), op(o), value_r(v2), t(Unary) {
    assert(value_r && "null node is provided.");
  }
  explicit Expr(const location& l, const std::string& o, const ptr<Node>& v2)
      : Expr(l, Opcode(o), v2) {}
  explicit Expr(const location& l, const Opcode& o, const ptr<Node>& v1,
                const ptr<Node>& v2)
      : Node(l), op(o), value_l(v1), value_r(v2), t(Binary) {
    assert(value_l);
    assert(value_r);
  }
  explicit Expr(const location& l, const std::string& o, const ptr<Node>& v1,
                const ptr<Node>& v2)
      : Expr(l, Opcode(o), v1, v2) {}
  explicit Expr(const location& l, const Opcode& o, const ptr<Expr>& c,
                const ptr<Node>& v1, const ptr<Node>& v2)
      : Node(l), op(o), value_c(c), value_l(v1), value_r(v2), t(Ternary) {
    assert(value_c);
    assert(value_l);
    assert(value_r);
  }
  explicit Expr(const location& l, const std::string& o, const ptr<Expr>& c,
                const ptr<Node>& v1, const ptr<Node>& v2)
      : Expr(l, Opcode(o), c, v1, v2) {}
  explicit Expr(const location& l, const Opcode& o, const ptr<Expr>& c,
                const ptr<Node>& v1, const ptr<Node>& v2, Form f,
                const OptimizedValues& ov, const Shape& sp)
      : Node(l), op(o), value_c(c), value_l(v1), value_r(v2), t(f),
        opt_vals(ov), s(sp) {}
  explicit Expr(const location& l, const std::string& o, const ptr<Expr>& c,
                const ptr<Node>& v1, const ptr<Node>& v2, Form f,
                const OptimizedValues& ov, const Shape& sp)
      : Expr(l, Opcode(o), c, v1, v2, f, ov, sp) {}

  explicit Expr(const Expr& e) : Node(e.LOC()) { OverWrite(e); }

  void OverWrite(const Expr& e) {
    if (e.IsReference()) {
      op = Op::Ref;
      SetR(e.GetR());
      SetForm(Reference);
    } else if (e.IsUnary()) {
      op = e.op;
      SetR(e.GetR());
      SetForm(Unary);
    } else if (e.IsBinary()) {
      op = e.op;
      SetL(e.GetL());
      SetR(e.GetR());
      SetForm(Binary);
    } else if (e.IsTernary()) {
      op = e.op;
      SetC(e.GetC());
      SetL(e.GetL());
      SetR(e.GetR());
      SetForm(Ternary);
    }
  }

  ptr<Node> GetReference() {
    if (t == Reference) return value_r;
    return nullptr;
  }

  ptr<Identifier> GetSymbol() {
    if (t != Reference) return nullptr;
    return dyn_cast<Identifier>(value_r);
  }

  ptr<IntLiteral> GetInt() {
    if (t != Reference) return nullptr;
    return dyn_cast<IntLiteral>(value_r);
  }

  ptr<FloatLiteral> GetFloat() {
    if (t != Reference) return nullptr;
    return dyn_cast<FloatLiteral>(value_r);
  }

  ptr<StringLiteral> GetString() {
    if (t != Reference) return nullptr;
    return dyn_cast<StringLiteral>(value_r);
  }

  ptr<BoolLiteral> GetBoolean() {
    if (t != Reference) return nullptr;
    return dyn_cast<BoolLiteral>(value_r);
  }

  bool IsUnary() const { return t == Unary; }
  bool IsBinary() const { return t == Binary; }
  bool IsTernary() const { return t == Ternary; }
  bool IsReference() const { return t == Reference; }

  bool IsArith() const { return IsBinary() && Choreo::IsArith(op); }

  bool IsLogical() const { return Choreo::IsLogical(op); }

  bool IsCompare() const { return Choreo::IsCompare(op); }

  bool isBitwise() const { return Choreo::IsBitwise(op); }

  bool IsUBArith() const { return Choreo::IsUBArith(op); }

public:
  ptr<Node> CloneImpl() const override;

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override;

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, Expr)
};

struct AttributeExpr final : public Node, public TypeIDProvider<AttributeExpr> {
private:
  std::string attr_name;
  ptr<MultiValues> attr_values = nullptr;

public:
  AttributeExpr(const location& l, const std::string& n,
                const ptr<MultiValues>& v)
      : Node(l, MakeUnknownType()), attr_name(n), attr_values(v) {
    assert(attr_values && "null node is provided.");
  }

  std::string AttrName() const { return attr_name; }
  ptr<Node> AttrValueAt(const size_t idx) { return attr_values->ValueAt(idx); }
  size_t AttrValueCount() const { return attr_values->Count(); }

public:
  ptr<Node> CloneImpl() const override {
    return AST::Make<AST::AttributeExpr>(loc, attr_name, CloneP(attr_values));
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    os << prefix << "@" << attr_name << " ";
    if (attr_values) attr_values->Print(os, "", with_type);
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, AttributeExpr)
};

struct CastExpr : public Expr, public TypeIDProvider<CastExpr> {
private:
  BaseType from = BaseType::UNKNOWN;
  BaseType to = BaseType::UNKNOWN;
  size_t element_count = 1;
  bool is_explicit = false;
  std::string foreign_type;

public:
  CastExpr(const location& l, const ptr<Node>& val) : Expr(l, Op::Cast, val) {
    assert(isa<Expr>(val));
  }

  BaseType FromType() const { return from; }
  BaseType ToType() const { return to; }
  bool IsVectorType() const { return element_count > 1; }
  size_t ElementCount() const { return element_count; }
  bool IsExplicit() const { return is_explicit; }
  bool IsForeignCast() const { return !foreign_type.empty(); }
  const std::string& ForeignType() const { return foreign_type; }

  void SetFrom(BaseType bty, size_t ec = 1) {
    from = bty;
    if (ec > 1) element_count = ec;
  }
  void SetTo(BaseType bty, size_t ec = 1) {
    to = bty;
    if (ec > 1) element_count = ec;
  }
  void SetExplicit(bool v = true) { is_explicit = v; }
  void SetForeignType(const std::string& ty) { foreign_type = ty; }

public:
  ptr<Node> CloneImpl() const override {
    auto n = Make<CastExpr>(LOC(), CloneP(GetR()));
    n->from = from;
    n->to = to;
    n->element_count = element_count;
    n->is_explicit = is_explicit;
    n->foreign_type = foreign_type;
    return n;
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    if (IsForeignCast()) {
      os << prefix << "FOREIGN_CAST(" << foreign_type << ": '";
      GetR()->Print(os, {}, with_type);
      os << "') ";
    } else {
      os << prefix << (is_explicit ? "EXPLICIT_CAST(" : "CAST(") << FromType()
         << "=>" << ToType() << ": '";
      GetR()->Print(os, {}, with_type);
      os << "') ";
    }
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Expr, CastExpr);
};

// Represents both dimensions and s like {3, 4, 5} or {1, 2, 1}
struct MultiDimSpans : public Node, public TypeIDProvider<MultiDimSpans> {
  std::string ref_name;           // syntax sugar, could be empty
  ptr<Node> list = nullptr;       // null if the span is dynamically valued
  ptr<Node> strides = nullptr;    // explicit strides for global span params
  size_t rank = GetInvalidRank(); // dynamic value with known dimension count

  // If the mdspan is known
  explicit MultiDimSpans(const location& l, const std::string& n,
                         const ptr<Node>& lst)
      : Node(l, MakeUninitMDSpanType()), ref_name(n), list(lst),
        rank(GetInvalidRank()) {
    assert(list && "Unexpected: span list is not provided");
  }

  // set both the mdspan and dim count
  explicit MultiDimSpans(const location& l, const std::string& n,
                         const ptr<Node>& lst, size_t dc)
      : Node(l, MakeRankedMDSpanType(dc)), ref_name(n), list(lst), rank(dc) {
    assert(list && "Unexpected: span list is not provided");
  }

  // mdspan is unknown - for parameter passing
  explicit MultiDimSpans(const location& l, const std::string& n, size_t c)
      : Node(l, MakeRankedMDSpanType(c)), ref_name(n), list(nullptr), rank(c) {
    assert(IsValidRank(rank) && "Invalid dimensions.");
  }

  explicit MultiDimSpans(const location& l, const std::string& n,
                         const ptr<MDSpanType>& pty)
      : Node(l, pty), ref_name(n), list(nullptr), rank(pty->Dims()) {}

  bool HasValidRank() const { return IsValidRank(rank); }
  size_t Rank() const { return rank; }
  void SetRank(size_t n) { rank = n; }
  void SetStrides(const ptr<Node>& strd) { strides = strd; }
  const ptr<Node> GetStrides() const { return strides; }

  bool IsSymbolReference() {
    if (ref_name != "") return false;
    if (auto e = dyn_cast<Expr>(list)) {
      if (e->GetSymbol()) return true;
    }
    return false;
  }

  void SetTypeDetail(const Shape& s) {
    assert(istypeof<MDSpanType>(this) && "Incorrect type for mdspan.");
    cast<MDSpanType>(GetType())->SetShape(s);
  }

  const Shape GetTypeDetail() {
    assert(istypeof<MDSpanType>(this) && "Incorrect type for mdspan.");
    return cast<MDSpanType>(GetType())->GetShape();
  }

  ptr<Node> CloneImpl() const override {
    ptr<MultiDimSpans> cloned;
    if (list) {
      if (HasValidRank())
        cloned = Make<MultiDimSpans>(LOC(), ref_name, CloneP(list), rank);
      else
        cloned = Make<MultiDimSpans>(LOC(), ref_name, CloneP(list));
    } else if (auto mty = dyn_cast<MDSpanType>(GetType()))
      cloned =
          Make<MultiDimSpans>(LOC(), ref_name, cast<MDSpanType>(mty->Clone()));
    else
      cloned = Make<MultiDimSpans>(LOC(), ref_name, rank);
    if (strides) cloned->SetStrides(CloneP(strides));
    return cloned;
  }

  void Print(std::ostream& os, const std::string& = {},
             bool with_type = false) const override {
    if (!list)
      os << "<" << rank << ">";
    else {
      os << "[";
      list->Print(os, " " + ref_name, with_type);
      if (strides) {
        os << " : ";
        strides->Print(os, " " + ref_name, with_type);
      }
      os << " ]";
    }
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, MultiDimSpans)
};

struct SpanAs : public Node, public TypeIDProvider<SpanAs> {
  ptr<Identifier> id = nullptr;
  ptr<Identifier> nid = nullptr;
  ptr<MultiValues> list = nullptr;
  ptr<MultiValues> subscriptions = nullptr;

  explicit SpanAs(const location& l, const ptr<Identifier>& n,
                  const ptr<Identifier>& nn, const ptr<MultiValues>& lst)
      : Node(l, MakeUninitMDSpanType()), id(n), nid(nn), list(lst) {
    assert(list && "Unexpected: span list is not provided");
  }

  explicit SpanAs(const location& l, const ptr<Identifier>& n,
                  const ptr<MultiValues>& lst)
      : SpanAs(l, n, Make<Identifier>(l), lst) {
    assert(list && "Unexpected: span list is not provided");
  }

  // allow copy construction
  explicit SpanAs(const SpanAs& sa) : SpanAs(sa.LOC(), sa.id, sa.nid, sa.list) {
    assert(list && "Unexpected: span list is not provided");
    subscriptions = sa.subscriptions;
  }

  void SetTypeDetail(const Shape& s) {
    assert(istypeof<SpannedType>(this) && "Incorrect type for mdspan.");
    cast<MDSpanType>(GetType())->SetShape(s);
  }

  const Shape GetTypeDetail() {
    assert(istypeof<SpannedType>(this) && "Incorrect type for mdspan.");
    return cast<MDSpanType>(GetType())->GetShape();
  }

  ptr<Node> CloneImpl() const override {
    auto c = Make<SpanAs>(LOC(), id, nid, cast<MultiValues>(CloneP(list)));
    if (subscriptions)
      c->subscriptions = cast<MultiValues>(CloneP(subscriptions));
    return c;
  }

  void Print(std::ostream& os, const std::string& = {},
             bool with_type = false) const override {
    assert(id && "no original span is specified.");
    assert(nid && "no new span is specified.");
    assert(list && "no span_as is specified.");

    os << PSTR(id);
    if (subscriptions)
      for (auto& v : subscriptions->AllValues()) os << "[" << PSTR(v) << "]";
    os << ".span_as[";
    list->Print(os, " ", with_type);
    os << " ]";

    if (with_type) os << "<{" << PSTR(GetType()) << "}>";
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, SpanAs)
};

struct NamedTypeDecl : public Node, public TypeIDProvider<NamedTypeDecl> {
  const std::string name_str;
  const std::string init_str;
  const ptr<Node> init_expr;      // associated init_expr
  size_t rank = GetInvalidRank(); // rank annotation only

  explicit NamedTypeDecl(const location& l, const std::string& n,
                         const ptr<Node>& v, const std::string& d = "-")
      : Node(l), name_str(n), init_str(d), init_expr(v) {
    assert(name_str.size() > 0 && "Invalid name string.");
    assert(init_expr && "Invalid expression.");
  }

  explicit NamedTypeDecl(const location& l, const std::string& n,
                         const ptr<Node>& v, size_t r,
                         const std::string& d = "-")
      : Node(l), name_str(n), init_str(d), init_expr(v), rank(r) {
    assert(name_str.size() > 0 && "Invalid name string.");
    assert(init_expr && "Invalid value.");
  }

  ptr<Node> CloneImpl() const override {
    return Make<NamedTypeDecl>(LOC(), name_str, CloneP(init_expr), rank,
                               init_str);
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    os << "\n" << prefix << "`- Type Decl: ";
    os << name_str << " " << init_str << " " << STR(*init_expr);
    if (with_type) os << "<{" << PSTR(GetType()) << "}>";
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, NamedTypeDecl)
};

struct Memory : public Node, public TypeIDProvider<Memory> {
  Storage st;
  Memory(const location& l, const Storage s = Storage::DEFAULT)
      : Node(l), st(s) {}

  ptr<Node> CloneImpl() const override { return Make<Memory>(LOC(), st); }

  void Print(std::ostream& os, const std::string& = {},
             bool with_type = false) const override {
    os << STR(st);
    if (with_type) os << "<{" << PSTR(GetType()) << "}>";
  }

  Storage Get() const { return st; }
  void Set(Storage s) { st = s; }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, Memory)
};

// Represents declarations like: ituple t = {3, 4, 5};
struct IntTuple : public Node, public TypeIDProvider<IntTuple> {
  std::string ref_name; // could be anonymous
  ptr<MultiValues> vlist;

  explicit IntTuple(const location& l, const std::string& n,
                    ptr<MultiValues> lst)
      : Node(l, MakeUninitITupleType()), ref_name(n), vlist(lst) {
    vlist->SetDelimiter(", ");
  }

  const ptr<MultiValues>& GetValues() const { return vlist; }

  ptr<Node> CloneImpl() const override {
    return Make<IntTuple>(LOC(), ref_name, CloneP(vlist));
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool = false) const override {
    if (ref_name.size() > 0) os << ref_name << " ";
    os << "{" << STR(*vlist) << "}";
    (void)prefix;
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, IntTuple)
};

struct Identifier : public Node, public TypeIDProvider<Identifier> {
  std::string name;
  Identifier(const location& l,
             const std::string& n = SymbolTable::GetAnonName())
      : Node(l), name(n) {}
  Identifier(const Identifier& id) : Node(id.LOC()), name(id.name) {}

  ptr<Node> CloneImpl() const override { return Make<Identifier>(LOC(), name); }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool = false) const override {
    os << prefix << name;
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, Identifier)
};

struct DataAccess : public Node, public TypeIDProvider<DataAccess> {
  ptr<Identifier> data = nullptr;
  // Optional indices selecting a span-array slot before applying `.at(...)`.
  ptr<MultiValues> array_indices = nullptr;
  ptr<MultiValues> indices = nullptr;
  ptr<SCEV> scev = nullptr;

private:
  bool is_decl = false; // decl or ref

public:
  DataAccess(const location& l, const ptr<Identifier>& i,
             const ptr<MultiValues>& m = nullptr, bool isd = false,
             const ptr<MultiValues>& ai = nullptr)
      : Node(l), data(i), array_indices(ai), indices(m), is_decl(isd) {
    assert(i != nullptr && "no data is specified.");
    if (m) assert((m->Count() > 0) && "requires at least one index.");
  }

  explicit DataAccess(const location& l, const std::string& s)
      : Node(l), data(Make<Identifier>(l, s)), indices(nullptr) {}

  const ptr<Identifier>& GetData() const { return data; };
  const std::string& GetDataName() const { return data->name; };
  ptr<SCEV> GetSCEV() const { return scev; }

  bool AccessElement() const { return indices != nullptr; }
  bool AccessArrayElement() const { return array_indices != nullptr; }
  const NodeList& GetArrayIndices() const {
    if (!array_indices)
      choreo_unreachable("unexpected null span-array indices.");
    return array_indices->AllValues();
  }
  void SetDecl(bool isd = true) { is_decl = isd; }
  bool IsDecl() const { return is_decl; }

  const NodeList& GetIndices() const {
    if (!indices) choreo_unreachable("unexpected null indices.");
    return indices->AllValues();
  }

  ptr<Node> CloneImpl() const override {
    return Make<DataAccess>(LOC(), CloneP(data), CloneP(indices), is_decl,
                            CloneP(array_indices));
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    (void)prefix;
    os << data->name;
    if (array_indices)
      for (auto e : GetArrayIndices()) os << "[" << PSTR(e) << "]";
    if (indices) {
      os << "[";
      int i = 0;
      for (auto e : GetIndices()) {
        if (i++ != 0) os << ", ";
        os << PSTR(e);
      }
      os << "]";
    }
    if (with_type) os << "<{" << PSTR(GetType()) << "}>";
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, DataAccess)
};

// A logical vector constructor. `vec.index<N>` / `vec.iota<N>` produce the
// lane index [0, 1, ..., lane_count - 1]; the parenthesized form
// `vec.iota<N>(start, stride)` produces start + i*stride. A literal zero
// stride is the splat/fill form.
struct VectorIndex : public Node, public TypeIDProvider<VectorIndex> {
private:
  size_t lane_count = 0;
  ptr<Expr> lane_count_expr;
  ptr<Expr> start;
  ptr<Expr> stride;

public:
  VectorIndex(const location& l, size_t n) : Node(l), lane_count(n) {
    assert(n > 0 && "vector lane count must be positive.");
  }

  VectorIndex(const location& l, const ptr<Expr>& width)
      : Node(l), lane_count_expr(width) {}

  VectorIndex(const location& l, const ptr<Expr>& width, const ptr<Expr>& start,
              const ptr<Expr>& stride)
      : Node(l), lane_count_expr(width), start(start), stride(stride) {}

  bool IsSplat() const;
  bool HasAffineArgs() const { return start || stride; }

  size_t LaneCount() const { return lane_count; }
  const ptr<Expr>& LaneCountExpr() const { return lane_count_expr; }
  const ptr<Expr>& Start() const { return start; }
  const ptr<Expr>& Stride() const { return stride; }
  void SetLaneCount(size_t n) { lane_count = n; }

  ptr<Node> CloneImpl() const override {
    auto copy = Make<VectorIndex>(LOC(), CloneP(lane_count_expr), CloneP(start),
                                  CloneP(stride));
    copy->SetLaneCount(lane_count);
    return copy;
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    if (IsSplat())
      os << prefix << "VEC.FILL<";
    else if (HasAffineArgs())
      os << prefix << "VEC.IOTA<";
    else
      os << prefix << "VEC.INDEX<";
    if (lane_count)
      os << lane_count;
    else
      os << PSTR(lane_count_expr);
    os << ">";
    if (IsSplat()) {
      os << "(";
      start->Print(os, "", with_type);
      os << ")";
    } else if (HasAffineArgs()) {
      os << "(";
      start->Print(os, "", with_type);
      os << ", ";
      stride->Print(os, "", with_type);
      os << ")";
    }
    if (with_type) os << "<{" << PSTR(GetType()) << "}>";
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, VectorIndex)
};

// Explicit synchronous vector memory access. The address remains a ranked
// DataAccess so existing shape and symbol machinery can inspect it, while the
// parent node owns the read/write and mask semantics.
struct VectorMemory : public Node, public TypeIDProvider<VectorMemory> {
public:
  enum class Kind { Load, Store };

private:
  Kind kind;
  ptr<DataAccess> address;
  ptr<Node> value = nullptr;
  ptr<Expr> mask = nullptr;
  ptr<Expr> other = nullptr;
  std::optional<VectorAddressKind> access_kind;
  VectorLengthKind length_kind = VectorLengthKind::LegacyInferred;
  ptr<MemRefType> memref_type;

public:
  VectorMemory(const location& l, Kind k, const ptr<DataAccess>& a,
               const ptr<Node>& v = nullptr, const ptr<Expr>& m = nullptr,
               const ptr<Expr>& o = nullptr)
      : Node(l), kind(k), address(a), value(v), mask(m), other(o) {
    assert(address && address->AccessElement() &&
           "vector memory requires an element address.");
    if (kind == Kind::Load) {
      assert(!value && "vector load cannot have a store value.");
      assert((!mask && !other) || (mask && other));
    } else {
      assert(value && "vector store requires a value.");
      assert(!other && "vector store cannot have a load fallback value.");
    }
  }

  bool IsLoad() const { return kind == Kind::Load; }
  bool IsStore() const { return kind == Kind::Store; }
  Kind GetKind() const { return kind; }
  const ptr<DataAccess>& Address() const { return address; }
  const ptr<Node>& Value() const { return value; }
  const ptr<Expr>& Mask() const { return mask; }
  const ptr<Expr>& Other() const { return other; }
  bool HasAccessKind() const { return access_kind.has_value(); }
  VectorAddressKind GetAccessKind() const {
    assert(access_kind && "vector memory access kind is not analyzed.");
    return *access_kind;
  }
  void SetAccessKind(VectorAddressKind k) { access_kind = k; }
  VectorLengthKind GetLengthKind() const { return length_kind; }
  void SetLengthKind(VectorLengthKind kind) { length_kind = kind; }
  const ptr<MemRefType>& GetMemRefType() const { return memref_type; }
  void SetMemRefType(const ptr<MemRefType>& type) { memref_type = type; }
  void SetValue(const ptr<Node>& v) { value = v; }
  void SetOther(const ptr<Expr>& o) { other = o; }
  bool IsMasked() const { return mask != nullptr; }

  ptr<Node> CloneImpl() const override {
    auto copy = Make<VectorMemory>(LOC(), kind, CloneP(address), CloneP(value),
                                   CloneP(mask), CloneP(other));
    if (access_kind) copy->SetAccessKind(*access_kind);
    copy->SetLengthKind(length_kind);
    copy->SetMemRefType(memref_type);
    return copy;
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    if (IsStore())
      os << "\n" << prefix << "`- VEC.STORE ";
    else
      os << prefix << "VEC.LOAD ";
    address->Print(os, "", with_type);
    if (IsStore()) {
      os << ", ";
      value->Print(os, "", with_type);
    }
    if (mask) {
      os << ", ";
      mask->Print(os, "", with_type);
    }
    if (other) {
      os << ", ";
      other->Print(os, "", with_type);
    }
    if (with_type) os << "<{" << PSTR(GetType()) << "}>";
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, VectorMemory)
};

// Explicit vector streaming cursor. The address names the starting vector and
// the stride is in elements; each load/store through the cursor advances by
// one primary stride.
struct VectorCursor : public Node, public TypeIDProvider<VectorCursor> {
private:
  ptr<DataAccess> address;
  ptr<Expr> stride;
  std::vector<ptr<Expr>> extra_strides;
  std::optional<VectorAddressKind> access_kind;
  size_t lane_count = 0;
  size_t vector_coordinate_index = 0;

public:
  VectorCursor(const location& l, const ptr<DataAccess>& a, const ptr<Expr>& s)
      : Node(l), address(a), stride(s) {
    assert(address && address->AccessElement() &&
           "vector cursor requires an element address.");
    assert(stride && "vector cursor requires a stride.");
  }

  const ptr<DataAccess>& Address() const { return address; }
  const ptr<Expr>& Stride() const { return stride; }
  const std::vector<ptr<Expr>>& ExtraStrides() const { return extra_strides; }
  size_t StrideCount() const { return 1 + extra_strides.size(); }
  void AddStride(const ptr<Expr>& stride) {
    assert(stride && "vector cursor requires a stride.");
    extra_strides.push_back(stride);
  }
  bool HasAccessKind() const { return access_kind.has_value(); }
  VectorAddressKind GetAccessKind() const {
    assert(access_kind && "vector cursor address kind is not analyzed.");
    return *access_kind;
  }
  void SetAccessKind(VectorAddressKind k) { access_kind = k; }
  size_t LaneCount() const { return lane_count; }
  void SetLaneCount(size_t n) { lane_count = n; }
  size_t VectorCoordinateIndex() const { return vector_coordinate_index; }
  void SetVectorCoordinateIndex(size_t index) {
    vector_coordinate_index = index;
  }

  ptr<Node> CloneImpl() const override {
    auto copy = Make<VectorCursor>(LOC(), CloneP(address), CloneP(stride));
    for (const auto& s : extra_strides) copy->AddStride(CloneP(s));
    copy->SetLaneCount(lane_count);
    copy->SetVectorCoordinateIndex(vector_coordinate_index);
    if (access_kind) copy->SetAccessKind(*access_kind);
    return copy;
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    os << prefix << "VEC.LEAPTR ";
    address->Print(os, "", with_type);
    os << ", ";
    stride->Print(os, "", with_type);
    for (const auto& s : extra_strides) {
      os << ", ";
      s->Print(os, "", with_type);
    }
    if (with_type) os << "<{" << PSTR(GetType()) << "}>";
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, VectorCursor)
};

// Load/store through an explicit vector cursor. This is deliberately separate
// from VectorMemory so automatic planning never silently rewrites an explicit
// cursor access.
struct VectorCursorMemory : public Node,
                            public TypeIDProvider<VectorCursorMemory> {
public:
  enum class Kind { Load, Store };

private:
  Kind kind;
  ptr<Identifier> cursor;
  ptr<Node> value = nullptr;

public:
  VectorCursorMemory(const location& l, Kind k, const ptr<Identifier>& c,
                     const ptr<Node>& v = nullptr)
      : Node(l), kind(k), cursor(c), value(v) {
    assert(cursor && "vector cursor access requires a cursor name.");
    if (kind == Kind::Load) {
      assert(!value && "vector cursor load cannot have a store value.");
    } else {
      assert(value && "vector cursor store requires a value.");
    }
  }

  bool IsLoad() const { return kind == Kind::Load; }
  bool IsStore() const { return kind == Kind::Store; }
  Kind GetKind() const { return kind; }
  const ptr<Identifier>& Cursor() const { return cursor; }
  const ptr<Node>& Value() const { return value; }
  void SetValue(const ptr<Node>& v) { value = v; }

  ptr<Node> CloneImpl() const override {
    return Make<VectorCursorMemory>(LOC(), kind, CloneP(cursor), CloneP(value));
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    if (IsStore())
      os << "\n" << prefix << "`- VEC.CURSOR.STORE ";
    else
      os << prefix << "VEC.CURSOR.LOAD ";
    cursor->Print(os, "", with_type);
    if (IsStore()) {
      os << ", ";
      value->Print(os, "", with_type);
    }
    if (with_type) os << "<{" << PSTR(GetType()) << "}>";
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, VectorCursorMemory)
};

// Manual advance of an explicit vector cursor by one of its configured
// strides. `slot` selects the TAR stride register (`stride<slot>()`).
struct VectorCursorStride : public Node,
                            public TypeIDProvider<VectorCursorStride> {
private:
  ptr<Identifier> cursor;
  size_t slot = 0;

public:
  VectorCursorStride(const location& l, const ptr<Identifier>& c, size_t s)
      : Node(l), cursor(c), slot(s) {
    assert(cursor && "vector cursor stride requires a cursor name.");
  }

  const ptr<Identifier>& Cursor() const { return cursor; }
  size_t Slot() const { return slot; }

  ptr<Node> CloneImpl() const override {
    return Make<VectorCursorStride>(LOC(), CloneP(cursor), slot);
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    os << prefix << "VEC.STRIDE ";
    cursor->Print(os, "", with_type);
    os << ", " << slot;
    if (with_type) os << "<{" << PSTR(GetType()) << "}>";
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, VectorCursorStride)
};

struct Assignment : public Node, public TypeIDProvider<Assignment> {
  ptr<DataAccess> da = nullptr;
  ptr<Expr> lhs_expr = nullptr;
  ptr<Node> value = nullptr;

public:
  explicit Assignment(const location& l, const std::string& n,
                      const ptr<Node>& v)
      : Node(l), da(Make<DataAccess>(l, n)), value(v) {}

  explicit Assignment(const location& l, const ptr<DataAccess>& n,
                      const ptr<Node>& v)
      : Node(l), da(n), value(v) {}

  explicit Assignment(const location& l, const ptr<Expr>& lhs,
                      const ptr<Node>& v)
      : Node(l), lhs_expr(lhs), value(v) {}

  void SetDecl(bool d = true) { da->SetDecl(d); }
  bool IsDecl() const { return da ? da->IsDecl() : false; }
  bool IsExprLHS() const { return lhs_expr != nullptr; }

  ptr<Node> CloneImpl() const override {
    auto c = lhs_expr ? Make<Assignment>(LOC(), CloneP(lhs_expr), CloneP(value))
                      : Make<Assignment>(LOC(), CloneP(da), CloneP(value));
    return c;
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    os << "\n" << prefix << "`- Assign";
    if (with_type) os << (IsDecl() ? "(decl)" : "");
    // if (HasNote("update")) os << "(u)";
    os << ": ";
    if (lhs_expr)
      lhs_expr->Print(os, "", with_type);
    else
      da->Print(os, "", with_type);
    os << " = ";
    value->Print(os, "", with_type);
  }

  const std::string& GetName() const {
    if (!da) choreo_unreachable("expression assignment has no data name.");
    if (da->AccessElement())
      choreo_unreachable("element access can not be named.");
    return da->GetDataName();
  }

  const std::string& GetDataArrayName() const {
    if (!da) choreo_unreachable("expression assignment has no data name.");
    if (!da->AccessElement()) choreo_unreachable("not a data array access.");
    return da->GetDataName();
  }

  bool AssignToDataElement() { return da && da->AccessElement(); }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, Assignment)
};

struct IntIndex : public Node, public TypeIDProvider<IntIndex> {
  ptr<Node> value;
  explicit IntIndex(const location& l, const ptr<Node>& v)
      : Node(l), value(v) {}

  char lb = '(';
  char rb = ')';

  explicit IntIndex(const IntIndex& ii) : Node(ii.LOC()), value(ii.value) {}

  void UseBracket() {
    lb = '[';
    rb = ']';
  }

  const ptr<Node> Val() const { return value; }

  bool IsNegative() const {
    if (auto il = dyn_cast<IntLiteral>(value)) return il->Val() < 0;
    return false;
  }

  ptr<Node> CloneImpl() const override {
    auto cloned = Make<IntIndex>(LOC(), CloneP(value));
    cloned->lb = lb;
    cloned->rb = rb;
    return cloned;
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    os << prefix << lb;
    value->Print(os, "", with_type);
    os << rb;
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, IntIndex)
};

// A data type could either be
//
// 1. A scalar type, including `int`, `bool`.
// 2. A composited type, including the fundamental type and the mdspan type.
// 3. An 'ituple' type.
//
struct DataType : public Node, public TypeIDProvider<DataType> {
  BaseType base_type;
  size_t rank = GetInvalidRank(); // for annotated ituple only
  ptr<Node> mdspan_type = nullptr;
  ValueList array_dims;
  bool is_mutable = false;
  bool infer_span = false; // the span must be inferenced
  int64_t event_thread_count = -1;

public:
  explicit DataType(const location& l, BaseType t, bool m = false)
      : Node(l), base_type(t), mdspan_type(nullptr), is_mutable(m) {
    InitSemaType();
  }

  explicit DataType(const location& l, BaseType bt, const ptr<Node>& st,
                    bool m = false)
      : Node(l), base_type(bt), mdspan_type(st), is_mutable(m) {
    assert(bt != BaseType::ITUPLE && "unexpected type!");
    assert(bt != BaseType::BOOL && "unexpected type!");
    InitSemaType();
  }

  explicit DataType(const location& l, BaseType bt, int r)
      : Node(l), base_type(bt), rank(r) {
    assert(bt == BaseType::ITUPLE && "unexpected type!");
    InitSemaType();
  }

  explicit DataType(const location& l, BaseType bt, const ptr<MultiValues>& ad)
      : Node(l), base_type(bt), rank(1) {
    // infer the real array dim at shapeinfer.
    if (ad != nullptr) array_dims = GenUninitValueList(ad->Count());
    assert(((bt == BaseType::EVENT) || (bt == BaseType::UNKNOWN)) &&
           "unexpected type!");
    InitSemaType();
  }

  // used for clone
  explicit DataType(const location& l, BaseType bt, size_t r,
                    const ptr<Node> pt, const ValueList& ad, bool im,
                    bool infer)
      : Node(l), base_type(bt), rank(r), mdspan_type(pt), array_dims(ad),
        is_mutable(im), infer_span(infer) {}

  BaseType getBaseType() const { return base_type; }
  ptr<Node> getPartialType() const { return mdspan_type; }

  bool IsVoid() const { return base_type == BaseType::VOID; }
  bool IsUnknown() const { return base_type == BaseType::UNKNOWN; }
  bool IsScalar() const {
    return (base_type != BaseType::ITUPLE) && (base_type != BaseType::EVENT) &&
           (base_type != BaseType::ARRAY) && (base_type != BaseType::ADDR) &&
           (base_type != BaseType::VOID) && (base_type != BaseType::VOID);
  }
  bool IsArrayType() const { return !array_dims.empty(); }
  ValueList ArrayDims() const {
    if (!IsArrayType()) choreo_unreachable("The type is not array.");
    return array_dims;
  }
  bool isITuple() const { return base_type == BaseType::ITUPLE; }
  bool ExplicitSpanned() const { return (bool)mdspan_type; }

  bool IsMutable() const { return is_mutable; }
  void SetMutable(bool m) { is_mutable = m; }

  // force regeneration of sema type
  void ReGenSemaType() { InitSemaType(); }

  ptr<Node> CloneImpl() const override {
    auto cloned = Make<DataType>(LOC(), base_type, rank, CloneP(mdspan_type),
                                 array_dims, is_mutable, infer_span);
    cloned->event_thread_count = event_thread_count;
    return cloned;
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool = false) const override {
    os << prefix;
    if (is_mutable) os << "mutable ";
    os << STR(base_type);
    if (ExplicitSpanned())
      os << " " << STR(mdspan_type);
    else if (infer_span)
      os << " [?]";
  }

  void accept(Visitor&) override;

private:
  ptr<Type> InitSemaType() {
    if (ExplicitSpanned()) {
      if (IsIntegerType(base_type) || IsFloatType(base_type)) {
        assert(mdspan_type != nullptr && "Expecting a valid mdspan.");
        // need type inference
        if (!IsArrayType())
          SetType(MakeUnRankedSpannedType(base_type));
        else
          SetType(MakeStridedSpannedArrayType(base_type, GenUnknownShape(), {},
                                              ArrayDims()));
      } else {
        choreo_unreachable("Unexpected BaseType: " + STR(base_type) + ".");
      }
    } else {
      if (IsScalarType(base_type)) {
        SetType(MakeScalarType(base_type, is_mutable));
      } else if (base_type == BaseType::EVENT) {
        if (!IsArrayType())
          SetType(MakeEventType(Storage::DEFAULT, event_thread_count));
        else
          SetType(MakeEventArrayType(Storage::DEFAULT, ArrayDims(),
                                     event_thread_count));
      } else if (base_type == BaseType::ITUPLE) {
        if (!IsValidRank(rank))
          // type inference to deduce the dim count
          SetType(MakeUninitITupleType());
        else
          SetType(MakeITupleType(rank));
      } else if (base_type == BaseType::STREAM) {
        SetType(MakeStreamType());
      } else if (base_type == BaseType::UNKNOWN) {
        SetType(MakeUnknownType()); // need type inference
      } else if (base_type == BaseType::VOID) {
        SetType(MakeVoidType());
      } else {
        choreo_unreachable("Unexpected BaseType: " + STR(base_type) + ".");
      }
    }
    return nullptr;
  }

public:
  __UDT_TYPE_INFO__(Node, DataType)
};

struct DeviceFunctionDecl;
struct Call : public Node, public TypeIDProvider<Call> {
  enum CallAttr : uint16_t {
    NONE = 0,
    BIF = 0x1,
    COMPTIME = 0x2,
    ARITH = 0x4,
    EXPR = 0x8,
    ANNO = 0x10,
    LIBCALL = 0x20,
    ATOMIC = 0x40,
    INTRINSIC = 0x80,
    FILL = 0x100
  };
  // Overload bitwise OR
  friend constexpr CallAttr operator|(CallAttr lhs, CallAttr rhs) {
    return static_cast<CallAttr>(
        static_cast<std::underlying_type_t<CallAttr>>(lhs) |
        static_cast<std::underlying_type_t<CallAttr>>(rhs));
  }

public:
  ptr<Identifier> function = nullptr;
  ptr<MultiValues> arguments = nullptr;
  ptr<MultiValues> template_args = nullptr;
  std::vector<ptr<DeviceFunctionDecl>> device_functions;

private:
  CallAttr attr;

public:
  Call(const location& l, const ptr<Identifier>& f, const ptr<MultiValues>& a,
       CallAttr ba = NONE)
      : Node(l), function(f), arguments(a), template_args(nullptr), attr(ba) {}

  Call(const location& l, const ptr<Identifier>& f, const ptr<MultiValues>& a,
       const ptr<MultiValues>& b)
      : Node(l), function(f), arguments(a), template_args(b), attr(NONE) {
    if (arguments) arguments->SetDelimiter(", ");
    if (template_args) template_args->SetDelimiter(", ");
  }

  const NodeList& GetArguments() const { return arguments->AllValues(); }

  bool IsBIF() const { return (bool)(attr & BIF); }
  bool CompileTimeEval() const { return (bool)(attr & COMPTIME); }
  bool IsArith() const { return (bool)(attr & ARITH); }
  bool IsExpr() const { return (bool)(attr & EXPR); }
  bool IsAnno() const { return (bool)(attr & ANNO); }
  bool IsAtomic() const { return (bool)(attr & ATOMIC); }
  bool IsLibCall() const { return (bool)(attr & LIBCALL); }
  bool IsIntrinsic() const { return (bool)(attr & INTRINSIC); }
  bool IsFill() const { return (bool)(attr & FILL); }

  void SetBIF() { attr = attr | BIF; }
  void ClearBIF() { attr = static_cast<CallAttr>(attr & ~BIF); }
  void SetCompileTimeEval() { attr = attr | COMPTIME; }
  void SetArith() { attr = attr | ARITH; }
  void SetExpr() { attr = attr | EXPR; }
  void SetIntrinsic() { attr = attr | INTRINSIC; }

  ptr<Node> CloneImpl() const override {
    auto n = Make<Call>(LOC(), CloneP(function), CloneP(arguments),
                        CloneP(template_args));
    n->attr = attr;
    n->device_functions = device_functions;
    return n;
  }

  void InlinePrint(std::ostream& os, const std::string& prefix = {},
                   bool with_type = false) const override {
    os << prefix << "call " << STR(*function);
    if (template_args) {
      os << "<";
      template_args->Print(os, {}, with_type);
      os << ">";
    }
    os << "(";
    if (arguments->Count()) arguments->Print(os, {}, with_type);
    os << ")";
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    os << "\n" << prefix << "`- Call: " << STR(*function);
    if (IsBIF()) {
      if (CompileTimeEval())
        os << " (compile-time built-in)";
      else
        os << " (built-in)";
    }
    if (arguments->Count()) {
      os << "\n" << prefix << "  `- with arguments: ";
      arguments->Print(os, {}, with_type);
    }
    if (template_args) {
      os << "\n" << prefix << "  `- with template parameters: ";
      template_args->Print(os, {}, with_type);
    }
  }
  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, Call)
};

struct NamedVariableDecl : public Node,
                           public TypeIDProvider<NamedVariableDecl> {
  const std::string name_str;
  const std::string init_str;
  ptr<Memory> mem = nullptr;             // storage location (null for stack)
  ptr<DataType> type = nullptr;          // type annotation
  ptr<Node> init_expr = nullptr;         // associated initializer
  const ptr<Node> init_value = nullptr;  // associated initial value
  ptr<MultiValues> array_dims = nullptr; // has element when it is an array
  bool is_mutable = false;

  explicit NamedVariableDecl(const location& l, const std::string& n,
                             const ptr<DataType>& t = nullptr,
                             const ptr<Memory>& s = nullptr,
                             const ptr<Node>& i = nullptr,
                             const ptr<Node>& v = nullptr,
                             const std::string& d = "=")
      : Node(l), name_str(n), init_str(d), mem(s), type(t), init_expr(i),
        init_value(v) {
    if (init_expr)
      assert(!init_value && "initial value can not be set when initialization "
                            "expression is specified.");
    else if (init_value)
      assert(!init_expr && "initialization expression can not be set when init "
                           "value is specified.");

    assert(name_str.size() > 0 && "Invalid name string.");
  }

  const std::string& GetName() const { return name_str; }
  void SetArrayDims(ptr<MultiValues> ad) {
    if (ad == nullptr) return;
    array_dims = ad;
    array_dims->SetDelimiter(", ");
  }
  bool IsArray() const { return array_dims != nullptr; }
  ptr<Node> ArrayDimension(size_t idx) const {
    return array_dims->ValueAt(idx);
  }
  const ptr<MultiValues>& ArrayDimensions() const { return array_dims; }

  bool IsMutable() const { return is_mutable; }
  void SetMutable(bool m) { is_mutable = m; }

  ptr<Memory> GetMemory() const { return mem; }
  void SetMemory(ptr<Memory> m) { mem = m; }

  ptr<Node> CloneImpl() const override {
    auto n = Make<NamedVariableDecl>(LOC(), name_str, CloneP(type), CloneP(mem),
                                     CloneP(init_expr), CloneP(init_value),
                                     init_str);
    n->SetMutable(IsMutable());
    n->SetArrayDims(ArrayDimensions());
    return n;
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    os << "\n" << prefix << "`- Var Decl (";
    if (type) type->Print(os, "", with_type);
    if (mem) os << ", " << PSTR(mem);
    os << "): " << name_str;
    if (IsArray())
      for (const auto& d : array_dims->AllValues()) os << "[" << STR(d) << "]";
    if (with_type) os << "<{" << PSTR(GetType()) << "}>";
    if (init_expr) {
      os << " " << init_str << " ";
      if (auto call = dyn_cast<Call>(init_expr))
        call->InlinePrint(os, "", with_type);
      else
        init_expr->Print(os, " ", with_type);
    } else if (init_value) {
      os << " " << init_str << " {";
      init_value->Print(os, "", with_type);
      os << "}";
    }
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, NamedVariableDecl)
};

struct Parameter : public Node, public TypeIDProvider<Parameter> {
  ptr<DataType> type = nullptr;
  ptr<Identifier> sym = nullptr;
  bool pass_by_ref = false;
  ParamAttr attr = ParamAttr::NONE;
  bool optional = false;

  Parameter(const location& l, const ptr<DataType>& t,
            const ptr<Identifier>& n = nullptr, bool r = false,
            ParamAttr a = ParamAttr::NONE, bool opt = false)
      : Node(l), type(t), sym(n), pass_by_ref(r), attr(a), optional(opt) {
    assert(t && "invalid parameter without a type.");
  }

  bool HasSymbol() const { return (bool)sym; }
  ParamAttr GetAttr() const { return attr; }
  bool IsOptional() const { return optional; }
  void SetOptional(bool o = true) { optional = o; }

  ptr<Node> CloneImpl() const override {
    return Make<Parameter>(LOC(), CloneP(type), CloneP(sym), pass_by_ref, attr,
                           optional);
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    type->Print(os, prefix + " type: ");
    if (sym) sym->Print(os, ", symbol: ");
    if (pass_by_ref) os << "(pass by ref)";
    if (optional) os << ", optional";
    if (attr != ParamAttr::NONE) os << ", attr: " << STR(attr);
    if (with_type) os << "<{" << PSTR(GetType()) << "}>";
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, Parameter)
};

struct ParamList : public Node, public TypeIDProvider<ParamList> {
  std::vector<ptr<Parameter>> values;
  explicit ParamList(const location& l) : Node(l) {}
  ParamList(const location& l, std::vector<ptr<Parameter>>& v)
      : Node(l), values(v) {}

  ptr<Node> CloneImpl() const override {
    auto n = Make<ParamList>(LOC());
    for (auto v : values) n->values.push_back(CloneP(v));
    return n;
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    os << "\n" << prefix << "Parameters";
    if (with_type) os << "<{" << PSTR(GetType()) << "}>";
    os << ":";
    for (auto& item : values) item->Print(os, "\n  " + prefix, with_type);
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, ParamList)
};

struct IfElseBlock : public PredBlock, public TypeIDProvider<IfElseBlock> {
  ptr<MultiNodes> else_stmts; // optional requirements
  // else scope predicate must be calculated
  ValueItem else_scope_predicate = GetInvalidValueItem();

  IfElseBlock(const location& l, const ptr<Expr>& c,
              const ptr<MultiNodes>& if_s,
              const ptr<MultiNodes>& else_s = nullptr)
      : PredBlock(l, if_s, c), else_stmts(else_s) {
    assert(stmts != nullptr && "must contains the if statements.");
  }

  bool Contains(const ptr<Node>& n) const override {
    return Block::Contains(n) || else_stmts->Contains(n);
  }
  bool Contains(Node& n) const override {
    if (Block::Contains(n)) return true;
    if (!HasElse()) return false;
    for (auto& p : else_stmts->AllSubs())
      if (p.get() == &n) return true;
    return false;
  }

  const ptr<Node> GetPred() const { return GetPredicate(); }
  const ptr<MultiNodes> GetThenBody() const { return stmts; }
  const ptr<MultiNodes> GetElseBody() const { return else_stmts; }
  void SetIfScopePredicate(const ValueItem& p) { SetScopePredicate(p); }
  void SetElseScopePredicate(const ValueItem& p) { else_scope_predicate = p; }
  const ValueItem GetIfScopePredicate() const { return GetScopePredicate(); }
  const ValueItem GetElseScopePredicate() const { return else_scope_predicate; }

  ptr<Node> CloneImpl() const override {
    auto copied = Make<IfElseBlock>(LOC(), CloneP(pred), CloneP(stmts),
                                    CloneP(else_stmts));
    ClonePredBlockStateTo(*copied);
    copied->else_scope_predicate = else_scope_predicate;
    return copied;
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    os << "\n" << prefix << "`- Branch On Condition: ";
    pred->Print(os, " ");
    if (!pred->GetDiversityShape().Unknown()) {
      if (pred->GetDiversityShape().Uniform())
        os << " (uniform predicate)";
      else
        os << " (divergent predicate)";
    }
    if (with_type) os << "<{" << PSTR(GetType()) << "}>";
    if (stmts->Count()) {
      os << "\n" << prefix << " `- If-Block:";
      if (IsValidValueItem(GetScopePredicate()))
        os << "\n"
           << prefix
           << " `- If Scope Predicate: " << GetScopePredicate()->ToString();
      stmts->Print(os, prefix + "  ", with_type);
    }
    if (else_stmts && else_stmts->Count()) {
      os << "\n" << prefix << " `- Else-Block:";
      else_stmts->Print(os, prefix + "  ", with_type);
    }
    if (IsValidValueItem(else_scope_predicate))
      os << "\n"
         << prefix
         << " `- Else Scope Predicate: " << else_scope_predicate->ToString();
  }

  bool HasElse() const { return else_stmts && else_stmts->Count(); }

  bool IsNorm() const {
    if (pred->GetDiversityShape().Uniform()) return true; // uniform predicate
    return false;
  }

  bool IsDivergent() const {
    if (pred->GetDiversityShape().Divergent())
      return true; // divergent predicate
    return false;
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(PredBlock, IfElseBlock)
};

struct ParallelBy : public Block, public TypeIDProvider<ParallelBy> {
private:
  ptr<Identifier> bpv = nullptr; // bounded parallel variables
  ptr<Expr> bound_expr = nullptr;

  // components
  ptr<MultiValues> cmpt_bpvs = nullptr;
  ptr<MultiValues> cmpt_bounds = nullptr;

private:
  bool async = false;
  bool bracketed = false; // for late syntax check

  ParallelLevel max_lvl = ParallelLevel::NONE;
  bool is_outer = false; // if it is the outer-most pb
  bool enforced = false;
  // Physical width this level occupies for index decomposition and launch
  // dimensions, distinct from the declared (active) bound. 0 means virtual
  // (the level adds no hardware padding). For GROUP/GROUPx4 this is the
  // target's group width; for THREAD it is the lane width of the enclosing
  // physical group.
  size_t allocated_width = 0;
  ptr<Expr> stream_expr = nullptr;
  bool device_entry = false;
  std::string device_target_name;
  ptr<MultiValues> launch_bounds_args = nullptr;
  ptr<Expr> maxnreg_arg = nullptr;
  std::vector<std::string> target_function_attributes;
  bool cooperative = false;

public:
  ParallelBy(const location& l, const ptr<Identifier>& pv,
             const ptr<Expr>& pb = nullptr, const ptr<MultiValues>& c = nullptr,
             const ptr<MultiValues>& cbs = nullptr,
             const ptr<MultiNodes>& ss = nullptr, bool a = false,
             ParallelLevel s = ParallelLevel::NONE, bool b = false)
      : Block(l, ss), bpv(pv), bound_expr(pb), cmpt_bpvs(c), cmpt_bounds(cbs),
        async(a), bracketed(b) {

    assert(bpv != nullptr && "requires a parallel variable.");
    if (cmpt_bpvs == nullptr) {
      assert(cmpt_bounds == nullptr);
      cmpt_bpvs = Make<MultiValues>(pv->LOC());
      cmpt_bounds = Make<MultiValues>(pv->LOC());
    } else {
      assert(cmpt_bounds != nullptr);
      for (auto sv : cmpt_bpvs->AllValues())
        assert(isa<Identifier>(sv) && "expect components to be identifiers.");
    }

    if (stmts == nullptr) stmts = Make<MultiNodes>(l);

    // note: leave component count check to early sema

    SetLevel(s); // override it for the parallel-level annotation

    // fill the upper-bound for `parallel p={px,py,pz} by [2,3,4] {}`
    if (bpv != nullptr && bound_expr == nullptr && cmpt_bounds->Count() > 0) {
      auto e = cast<Expr>(cmpt_bounds->ValueAt(0)->Clone());
      for (size_t i = 1; i < cmpt_bounds->Count(); ++i)
        e = Make<Expr>(e->LOC(), Op::Mul, e, CloneP(cmpt_bounds->ValueAt(i)));
      bound_expr = e;
    }
  }

  bool HasSubPVs() const { return !cmpt_bpvs->None(); }

  bool IsBracketed() const { return bracketed; }
  void SetBracketed(bool b) { bracketed = b; }

  void SetEnforced(bool e = true) { enforced = e; }
  bool IsEnforced() const { return enforced; }

  void SetAllocatedWidth(size_t w) { allocated_width = w; }
  size_t GetAllocatedWidth() const { return allocated_width; }
  bool HasAllocatedWidth() const { return allocated_width > 0; }

  bool IsAsync() const { return async; }
  void SetAsync(bool a) { async = a; }

  bool HasStream() const { return stream_expr != nullptr; }
  ptr<Expr> StreamExpr() const { return stream_expr; }
  void SetStream(const ptr<Expr>& s) { stream_expr = s; }
  //  size_t SubCount() const { return cmpt_bpvs->Count(); }

  const ptr<Identifier> BPV() const { return bpv; }
  void SetPV(const ptr<Identifier>& pv) { bpv = pv; }

  const ptr<MultiValues> SubPVs() const { return cmpt_bpvs; }
  void SetSubPVs(const ptr<MultiValues>& spv) { cmpt_bpvs = spv; }
  size_t SubPVCount() const { return cmpt_bpvs->Count(); }
  const ptr<MultiValues> BoundExprs() const { return cmpt_bounds; }
  size_t SubBoundCount() const { return cmpt_bounds->Count(); }
  void SetBoundExprs(const ptr<MultiValues>& sbs) { cmpt_bounds = sbs; }
  const NodeList AllSubPVs() const { return cmpt_bpvs->AllValues(); }
  const NodeList AllBoundExprs() const { return cmpt_bounds->AllValues(); }

  ValueItem BoundValue() const {
    if (!bound_expr->Opts().HasVal()) return GetInvalidValueItem();
    return bound_expr->Opts().GetVal();
  }
  ptr<Expr> BoundExpr() const { return bound_expr; }
  void SetBoundExpr(const ptr<Expr>& be) { bound_expr = be; }
  ptr<Expr> BoundExprAt(size_t idx) {
    assert(cmpt_bounds != nullptr);
    return cast<Expr>(cmpt_bounds->ValueAt(idx));
  }

  const ptr<Identifier> GetSubPV(size_t idx) const {
    assert(idx < cmpt_bpvs->Count() && "index out of bound!");
    return cast<Identifier>(cmpt_bpvs->ValueAt(idx));
  }

  // Get the parallel variable and its bound
  std::pair<ptr<Identifier>, ptr<Node>> GetPVB(size_t idx) const {
    assert(idx < cmpt_bpvs->Count() && "index out of bound!");
    return std::make_pair(cast<Identifier>(cmpt_bpvs->ValueAt(idx)),
                          cmpt_bounds->ValueAt(idx));
  }

  // Return a ValueList which contains values of bound items.
  // notice: the values are just number or identifier names.
  const ValueList BoundValues() const {
    ValueList vl;
    for (auto b : cmpt_bounds->AllValues()) {
      auto e = cast<Expr>(b);
      if (!e->Opts().HasVal()) return {};
      vl.push_back(e->Opts().GetVal());
    }
    return vl;
  }

  ParallelLevel GetMaxLevel() const { return max_lvl; }
  void SetMaxLevel(ParallelLevel pl) { max_lvl = pl; }
  bool IsOuter() const { return is_outer; }
  void SetOuter(bool o) { is_outer = o; }

  bool IsDeviceEntry() const { return device_entry; }
  void SetDeviceEntry(bool v = true) { device_entry = v; }

  bool HasDeviceTarget() const { return !device_target_name.empty(); }
  const std::string& DeviceTargetName() const { return device_target_name; }
  void SetDeviceTargetName(const std::string& n) { device_target_name = n; }

  bool HasLaunchBounds() const { return launch_bounds_args != nullptr; }
  const ptr<MultiValues>& GetLaunchBoundsArgs() const {
    return launch_bounds_args;
  }
  void SetLaunchBoundsArgs(const ptr<MultiValues>& args) {
    launch_bounds_args = args;
  }

  bool HasMaxnreg() const { return maxnreg_arg != nullptr; }
  const ptr<Expr>& GetMaxnregArg() const { return maxnreg_arg; }
  void SetMaxnregArg(const ptr<Expr>& arg) { maxnreg_arg = arg; }

  bool HasTargetFunctionAttributes() const {
    return !target_function_attributes.empty();
  }
  const std::vector<std::string>& GetTargetFunctionAttributes() const {
    return target_function_attributes;
  }
  void AddTargetFunctionAttribute(const std::string& attribute) {
    for (const auto& current : target_function_attributes)
      if (current == attribute) return;
    target_function_attributes.push_back(attribute);
  }
  void ClearTargetFunctionAttributes() { target_function_attributes.clear(); }

  bool IsCooperative() const { return cooperative; }
  void SetCooperative(bool c = true) { cooperative = c; }

  ptr<Node> CloneImpl() const override {
    auto pb = Make<ParallelBy>(LOC(), CloneP(bpv), CloneP(bound_expr),
                               CloneP(cmpt_bpvs), CloneP(cmpt_bounds),
                               CloneP(stmts), async);
    CloneBlockStateTo(*pb);
    pb->SetBracketed(IsBracketed());
    pb->SetMaxLevel(GetMaxLevel());
    pb->SetOuter(IsOuter());
    pb->SetEnforced(IsEnforced());
    pb->SetAllocatedWidth(GetAllocatedWidth());
    if (stream_expr) pb->SetStream(CloneP(stream_expr));
    pb->SetDeviceEntry(IsDeviceEntry());
    if (HasDeviceTarget()) pb->SetDeviceTargetName(DeviceTargetName());
    if (HasLaunchBounds()) pb->SetLaunchBoundsArgs(CloneP(launch_bounds_args));
    if (HasMaxnreg()) pb->SetMaxnregArg(CloneP(maxnreg_arg));
    for (const auto& attribute : target_function_attributes)
      pb->AddTargetFunctionAttribute(attribute);
    pb->SetCooperative(IsCooperative());
    return pb;
  }

  void InlinePrint(std::ostream& os, const std::string& prefix = {},
                   bool with_type = false) const override {
    bool has_attr =
        HasLaunchBounds() || HasMaxnreg() || HasTargetFunctionAttributes();
    if (HasLaunchBounds()) {
      os << prefix << "[[launch_bounds(";
      launch_bounds_args->InlinePrint(os, "", with_type);
      os << ")]] ";
    }
    if (HasMaxnreg()) {
      os << (HasLaunchBounds() ? "" : prefix) << "[[maxnreg(";
      maxnreg_arg->InlinePrint(os, "", with_type);
      os << ")]] ";
    }
    bool prefixed_attribute = HasLaunchBounds() || HasMaxnreg();
    for (const auto& attribute : target_function_attributes) {
      os << (prefixed_attribute ? "" : prefix) << "[[" << attribute << "]] ";
      prefixed_attribute = true;
    }
    os << (has_attr ? "" : prefix) << "parallel";
    if (stream_expr) {
      os << "(";
      stream_expr->InlinePrint(os);
      os << ")";
    }
    os << " ";
    if (bpv) bpv->Print(os, "", with_type);
    if (bpv && cmpt_bpvs) os << " = ";
    if (cmpt_bpvs) {
      os << "{";
      cmpt_bpvs->InlinePrint(os, "", with_type);
      os << "}";
    }
    os << " by [";
    PrintBounds(os);
    os << "]";
    if (GetLevel() != ParallelLevel::NONE) {
      os << " : " << STR(GetLevel());
      if (HasDeviceTarget()) os << "(" << DeviceTargetName() << ")";
    }
    if (IsCooperative()) os << ", cooperative";
  }

  void PrintBound(std::ostream& os) const {
    auto ob = BoundValue();
    os << ((IsValidValueItem(ob)) ? ob->ToString() : STR(bound_expr));
  }

  void PrintBounds(std::ostream& os) const {
    auto obvs = BoundValues();
    if (obvs.empty())
      cmpt_bounds->InlinePrint(os);
    else
      os << Choreo::STR(obvs);
  }

  void PrintWithoutStmts(std::ostream& os, const std::string& prefix,
                         bool = false) const {
    os << "\n" << prefix << "`- ";
    if (GetLevel() != ParallelLevel::NONE) {
      os << STR(GetLevel());
      if (HasDeviceTarget()) os << "(" << DeviceTargetName() << ")";
      os << " ";
    }
    os << "Parallelization" << (IsOuter() ? "(o)" : "") << ":";
    if (stream_expr) {
      os << " stream(";
      stream_expr->InlinePrint(os);
      os << ")";
    }
    os << " index symbol: " << bpv->name << ", bound [0, ";
    PrintBound(os);
    os << ")";
    if (HasSubPVs()) {
      os << "\n"
         << prefix << "                   "
         << " index component: {";
      cmpt_bpvs->InlinePrint(os);
      os << "}, corresponding ubound: [";
      PrintBounds(os);
      os << "]";
    }
    if (!Note().empty()) {
      for (const auto& [k, v] : Note())
        os << "\n" << prefix << "   (note: [" << k << ", " << v << "])";
    }
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    PrintWithoutStmts(os, prefix, with_type);
    stmts->Print(os, prefix + " ", with_type);
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Block, ParallelBy)
};

// `require_bind` parsing "idx_1 <-> idx_2"
struct WhereBind : public Node, public TypeIDProvider<WhereBind> {
  ptr<Node> lhs;
  ptr<Node> rhs;

  WhereBind(const location& l, const ptr<Node>& lhs, const ptr<Node>& rhs)
      : Node(l), lhs(lhs), rhs(rhs) {}

  ptr<Node> CloneImpl() const override {
    return Make<WhereBind>(LOC(), CloneP(lhs), CloneP(rhs));
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool = false) const override {
    os << prefix << "`- " << STR(*lhs) << " bind-to " << STR(*rhs) << "\n";
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, WhereBind)
};

struct WithIn : public Node, public TypeIDProvider<WithIn> {
  ptr<Identifier> with;
  ptr<Node> in;
  ptr<MultiValues> with_matchers;

  WithIn(const location& l, const ptr<Identifier>& w, const ptr<Node>& i)
      : Node(l), with(w), in(i), with_matchers(nullptr) {}

  WithIn(const location& l, const ptr<Node>& i, const ptr<MultiValues>& m)
      : Node(l), with(nullptr), in(i), with_matchers(m) {}

  WithIn(const location& l, const ptr<Identifier>& w, const ptr<Node>& i,
         ptr<MultiValues> m)
      : Node(l), with(w), in(i), with_matchers(m) {}

  const NodeList& GetMatchers() const { return with_matchers->AllValues(); }

  ptr<Node> CloneImpl() const override {
    return Make<WithIn>(LOC(), CloneP(with), CloneP(in), CloneP(with_matchers));
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool = false) const override {
    os << prefix << "`- ";
    if (with) os << with->name;
    if (with_matchers) {
      if (with) os << " = ";
      os << "{";
      with_matchers->InlinePrint(os);
      os << "}";
    }
    os << " in " << STR(*in) << "\n";
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, WithIn)
};

struct WithBlock : public Block, public TypeIDProvider<WithBlock> {
  ptr<MultiNodes> withins;
  ptr<MultiNodes> reqs; // optional requirements

  explicit WithBlock(const location& l, const ptr<MultiNodes>& w = nullptr,
                     const ptr<MultiNodes>& r = nullptr,
                     const ptr<MultiNodes>& ss = nullptr)
      : Block(l, ss), withins(w), reqs(r) {}

  ptr<Node> CloneImpl() const override {
    auto copied = Make<WithBlock>(LOC(), CloneP(withins), CloneP(reqs), stmts);
    CloneBlockStateTo(*copied);
    return copied;
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    os << "\n" << prefix << "`- With Block:\n";
    os << prefix << "  (within constraints)\n";
    withins->Print(os, prefix + "  ", with_type);
    if (reqs) {
      os << prefix << "  (where clause)\n";
      reqs->Print(os, prefix + "  ", with_type);
    }
    if (stmts) {
      if (stmts->values.size() == 0) {
        os << prefix << "  (with empty statements)\n";
        return;
      }
      os << prefix << "  (with statements)";
      stmts->Print(os, prefix + "  ", with_type);
    }
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Block, WithBlock)
};

// Information about operation on data, including tile/tiling, subscription, or
// reshape, and etc..
struct SpannedOperation {
protected:
  const location loc;

  Shape block_shape;       // block shape after applying the operation
  ValueList block_strides; // block strides after applying the operation

public:
  SpannedOperation(const location& l) : loc(l) {}
  virtual ~SpannedOperation();

public:
  virtual const location& LOC() const { return loc; }
  virtual void SetBlockShape(const Shape shape) {
    if (!shape.IsValidOrDummy())
      choreo_unreachable("invalid shape is specified.");
    block_shape = shape;
  }

  virtual const Shape& GetBlockShape() const {
    if (!block_shape.IsValidOrDummy())
      choreo_unreachable("retrieving an invalid shape.");
    return block_shape;
  }

  virtual size_t GetRank() const {
    if (!block_shape.IsValidOrDummy())
      choreo_unreachable("retrieving an invalid shape.");
    return block_shape.Rank();
  }
  virtual const ValueList GetBlockStrides() const { return block_strides; }
  virtual void SetBlockStrides(const ValueList& s) { block_strides = s; }

  virtual const NodeList TilingFactorNodes() const { return {}; }
  virtual const NodeList SubSpanNodes() const { return {}; }
  virtual const NodeList StrideNodes() const { return {}; }
  virtual const NodeList StepNodes() const { return {}; }
  virtual const NodeList IndexNodes() const { return {}; }
  virtual const NodeList OffsetNodes() const { return {}; }
  virtual const NodeList ReferredNodes() const = 0;
  virtual const ptr<MultiValues> GetTilingFactors() const { return nullptr; }
  virtual const ptr<MultiValues> GetSubSpan() const { return nullptr; }
  virtual const ptr<MultiValues> GetStrides() const { return nullptr; }
  virtual const ptr<MultiValues> GetSteps() const { return nullptr; }
  virtual const ptr<MultiValues> GetIndices() const { return nullptr; }
  virtual const ptr<MultiValues> GetOffsets() const { return nullptr; }
  virtual bool IsModSpan() const { return false; }

  virtual const ptr<SpannedOperation> CloneImpl() const = 0;
  virtual const ptr<SpannedOperation> Clone() const {
    auto sop = CloneImpl();
    sop->block_shape = block_shape;
    sop->block_strides = block_strides;
    return sop;
  }

  virtual void accept(Visitor& v) = 0;
  virtual void Print(std::ostream& os) const = 0;

  virtual void Dump(std::ostream& os) const {
    Print(os);
    os << "(shape: " << STR(GetBlockShape()) << ", strides: ";
    PrintValueList(GetBlockStrides(), os);
    os << ")";
  }

  __UDT_TYPE_INFO_BASE__(spanned - operation)
};

inline std::string STR(const SpannedOperation& so) {
  std::ostringstream oss;
  so.Print(oss);
  return oss.str();
}

inline Identifier* GetIdentifier(const Node&);
inline const ptr<Expr> MakeIntExpr(const location&, int);

namespace SOP {
struct Tiling : public SpannedOperation, public TypeIDProvider<Tiling> {
  ptr<MultiValues> tfactor = nullptr; // tiling-factor
  Tiling(const location& l, const ptr<MultiValues>& tf)
      : SpannedOperation(l), tfactor(tf) {
    if (tf == nullptr) choreo_unreachable("must provide the tiling factor.");
  }
  const NodeList TilingFactorNodes() const override {
    return MakeNodeList(GetTilingFactors());
  }
  const NodeList IndexNodes() const override { return MakeNodeList(tfactor); }
  const NodeList ReferredNodes() const override { return TilingFactorNodes(); }
  const ptr<MultiValues> GetTilingFactors() const override {
    auto res = AST::Make<AST::MultiValues>(tfactor->LOC());

    for (auto v : tfactor->AllValues()) {
      if (auto id = GetIdentifier(*v); id && (id->name == "_"))
        res->Append(AST::MakeIntExpr(id->LOC(), 1));
      else
        res->Append(AST::Make<AST::Expr>(v->LOC(), Op::GetUBound, v->Clone()));
    }
    res->SetDelimiter(", ");
    return res;
  }

  const ptr<MultiValues> GetIndices() const override { return tfactor; }
  const ptr<SpannedOperation> CloneImpl() const override {
    return Make<Tiling>(LOC(), CloneP(tfactor));
  }

  void accept(Visitor& v) override;

  void Print(std::ostream& os) const override {
    os << ".ChunkAt(" << STR(tfactor) << ")";
  }

  __UDT_TYPE_INFO__(SpannedOperation, Tiling)
};

struct TileAt : public SpannedOperation, public TypeIDProvider<TileAt> {
  ptr<MultiValues> tfactor = nullptr; // tiling-factor
  ptr<MultiValues> indices = nullptr; // subscripting indices
  TileAt(const location& l, const ptr<MultiValues>& tf,
         const ptr<MultiValues>& i)
      : SpannedOperation(l), tfactor(tf), indices(i) {}

  const ptr<MultiValues> GetTilingFactors() const override { return tfactor; }
  const ptr<MultiValues> GetIndices() const override { return indices; }
  const NodeList TilingFactorNodes() const override {
    return MakeNodeList(tfactor);
  }
  const NodeList IndexNodes() const override { return MakeNodeList(indices); }
  const NodeList ReferredNodes() const override {
    auto res = TilingFactorNodes();
    auto& idn = IndexNodes();
    res.insert(res.end(), idn.begin(), idn.end());
    return res;
  }
  const ptr<SpannedOperation> CloneImpl() const override {
    return Make<TileAt>(LOC(), CloneP(tfactor), CloneP(indices));
  }

  void accept(Visitor& v) override;

  void Print(std::ostream& os) const override {
    os << ".Chunk(" << STR(tfactor) << ").At(" << STR(indices) << ")";
  }

  __UDT_TYPE_INFO__(SpannedOperation, TileAt)
};

struct SubSpan : public SpannedOperation, public TypeIDProvider<SubSpan> {
  ptr<MultiValues> subspan = nullptr; // subspan shape
  ptr<MultiValues> indices = nullptr; // subscripting indices
  ptr<MultiValues> steps = nullptr;   // optional steps
  ptr<MultiValues> strides = nullptr; // optional strides
  bool modspan = false;
  SubSpan(const location& l, const ptr<MultiValues>& s,
          const ptr<MultiValues>& i, const ptr<MultiValues>& stp = nullptr,
          const ptr<MultiValues>& strd = nullptr, bool m = false)
      : SpannedOperation(l), subspan(s), indices(i), steps(stp), strides(strd),
        modspan(m) {
    if (s == nullptr) choreo_unreachable("must provide the sub-span.");
  }

  const ptr<MultiValues> GetSubSpan() const override { return subspan; }
  const ptr<MultiValues> GetSteps() const override { return steps; }
  const ptr<MultiValues> GetStrides() const override { return strides; }
  const ptr<MultiValues> GetIndices() const override { return indices; }
  const NodeList SubSpanNodes() const override { return MakeNodeList(subspan); }
  const NodeList StepNodes() const override { return MakeNodeList(steps); }
  const NodeList StrideNodes() const override { return MakeNodeList(strides); }
  const NodeList IndexNodes() const override { return MakeNodeList(indices); }
  bool IsModSpan() const override { return modspan; }
  const NodeList ReferredNodes() const override {
    auto res = SubSpanNodes();
    auto& idn = IndexNodes();
    res.insert(res.end(), idn.begin(), idn.end());
    auto& stn = StepNodes();
    res.insert(res.end(), stn.begin(), stn.end());
    auto& sdn = StrideNodes();
    res.insert(res.end(), sdn.begin(), sdn.end());
    return res;
  }
  void SetIndexNodes(const ptr<AST::MultiValues>& mv) { indices = mv; }
  const ptr<SpannedOperation> CloneImpl() const override {
    return Make<SubSpan>(LOC(), CloneP(subspan), CloneP(indices), CloneP(steps),
                         CloneP(strides), modspan);
  }

  void accept(Visitor& v) override;
  void Print(std::ostream& os) const override {
    os << (modspan ? ".ModSpan(" : ".SubSpan(") << STR(subspan) << ")";
    if (steps) os << ".Step(" << STR(steps) << ")";
    if (strides) os << ".Stride(" << STR(steps) << ")";
    if (indices) os << ".At(" << STR(indices) << ")";
  }

  __UDT_TYPE_INFO__(SpannedOperation, SubSpan)
};

struct View : public SpannedOperation, public TypeIDProvider<View> {
  ptr<MultiValues> subspan = nullptr; // subspan shape
  ptr<MultiValues> offsets = nullptr; // optional offsets
  ptr<MultiValues> strides = nullptr; // optional strides
  View(const location& l, const ptr<MultiValues>& s,
       const ptr<MultiValues>& off, const ptr<MultiValues>& strd = nullptr)
      : SpannedOperation(l), subspan(s), offsets(off), strides(strd) {
    if (s == nullptr) choreo_unreachable("must provide the sub-span.");
  }
  const ptr<MultiValues> GetSubSpan() const override { return subspan; }
  const ptr<MultiValues> GetStrides() const override { return strides; }
  const ptr<MultiValues> GetOffsets() const override { return offsets; }
  const NodeList SubSpanNodes() const override { return MakeNodeList(subspan); }
  const NodeList StrideNodes() const override { return MakeNodeList(strides); }
  const NodeList OffsetNodes() const override { return MakeNodeList(offsets); }
  const NodeList ReferredNodes() const override {
    auto res = SubSpanNodes();
    auto& ofn = OffsetNodes();
    res.insert(res.end(), ofn.begin(), ofn.end());
    auto& stn = StrideNodes();
    res.insert(res.end(), stn.begin(), stn.end());
    return res;
  }
  const ptr<SpannedOperation> CloneImpl() const override {
    return Make<View>(LOC(), CloneP(subspan), CloneP(offsets), CloneP(strides));
  }

  void accept(Visitor& v) override;
  void Print(std::ostream& os) const override {
    os << ".VIEW(" << STR(subspan) << ")";
    if (strides) os << ".Stride(" << STR(strides) << ")";
    if (offsets) os << ".From(" << STR(offsets) << ")";
  }

  __UDT_TYPE_INFO__(SpannedOperation, View)
};

struct Reshape : public SpannedOperation, public TypeIDProvider<Reshape> {
  ptr<MultiValues> newspan = nullptr; // new shape
  bool from_squeeze = false;
  // The pre-squeeze shape a squeeze removed. The squeezed axes are gone from
  // every shape the rest of the compiler sees, but a DMA destination still
  // needs them to keep the parent buffer's extents, so the DTE clips against
  // the real geometry instead of the declared tile.
  Shape parent_shape;
  Reshape(const location& l, const ptr<MultiValues>& s, bool sqz = false)
      : SpannedOperation(l), newspan(s), from_squeeze(sqz) {
    if (s == nullptr) choreo_unreachable("must provide the sub-span.");
  }
  const ptr<MultiValues> GetNewSpan() const { return newspan; }
  bool IsSqueeze() const { return from_squeeze; }
  const NodeList ReferredNodes() const override {
    return MakeNodeList(newspan);
  }
  const ptr<SpannedOperation> CloneImpl() const override {
    auto r = Make<Reshape>(LOC(), CloneP(newspan), from_squeeze);
    r->parent_shape = parent_shape;
    return r;
  }

  void accept(Visitor& v) override;
  void Print(std::ostream& os) const override {
    os << ".SpanAs(" << STR(newspan) << ")";
  }
  __UDT_TYPE_INFO__(SpannedOperation, Reshape)
};

struct Squeeze : public SpannedOperation, public TypeIDProvider<Squeeze> {
  Squeeze(const location& l) : SpannedOperation(l) {}
  const NodeList ReferredNodes() const override { return {}; }
  const ptr<SpannedOperation> CloneImpl() const override {
    return Make<Squeeze>(LOC());
  }
  void accept(Visitor& v) override;
  void Print(std::ostream& os) const override { os << ".Sqz()"; }
  __UDT_TYPE_INFO__(SpannedOperation, Squeeze)
};

} // end namespace SOP

// If the block after applying the operation is contiguous in the original
// block. Return true/false: true positive or true negative Return ValueItem if
// the result cannot be determined definitively. Contiguous if
//  the ValueItem is evaluted to true at runtime.
inline std::variant<bool, ValueItem> IsContiguousSOp(const SpannedOperation& k,
                                                     Shape original_shape) {
  if (isa<SOP::Reshape>(&k) || isa<SOP::Squeeze>(&k)) return true;

  Shape new_shape = k.GetBlockShape();
  assert(original_shape.SameRankAs(new_shape));

  size_t rank = original_shape.Rank();

  // TODO: if nil*nil*64, then the stride is ?
  // workaround: modify nil to a dummy value.
  auto ModifyNil = [](Shape& s) {
    auto vl = s.Value();
    for (auto& vi : vl)
      if (VIIsNil(vi)) vi = sbe::nu(2);
    return s = Shape(s.Rank(), vl);
  };
  ModifyNil(original_shape);
  ModifyNil(new_shape);

  auto ComputeStrides = [rank](const Shape s) -> ValueList {
    ValueList strides(rank, sbe::nu(1));
    for (int i = rank - 2; i >= 0; --i)
      strides[i] = strides[i + 1] * s.ValueAt(i + 1);
    return strides;
  };
  auto strides = ComputeStrides(original_shape);

  ValueList last_idx(rank);
  for (size_t k = 0; k < rank; ++k)
    last_idx[k] = new_shape.ValueAt(k) - sbe::nu(1);
  auto first = sbe::nu(0);
  auto last = std::inner_product(last_idx.begin(), last_idx.end(),
                                 strides.begin(), sbe::nu(0));
  auto N = new_shape.ElementCountValue();

  auto res = oc_eq(last - first + sbe::nu(1), N);
  if (sbe::is_true(res)) return true;
  if (sbe::is_false(res)) return false;
  return res->Normalize();
}

struct ChunkAt : public Node, public TypeIDProvider<ChunkAt> {
  ptr<Identifier> data;               // spanned data name
  ptr<MultiValues> indices = nullptr; // indexing of data arrays
  ptr<SpanAs> sa = nullptr;           // for span_as expression. TODO: deprecate

private:
  std::vector<ptr<SpannedOperation>> operations;

private:
  Shape bs; // internally used to pass real shape of the tiled block

public:
  ChunkAt(const location& l, const ptr<Identifier>& d,
          const ptr<MultiValues>& idxes = nullptr,
          const std::vector<ptr<SpannedOperation>>& ops = {})
      : Node(l), data(d), indices(idxes), operations(ops) {}

  ChunkAt(const location& l, const ptr<SpanAs>& s,
          const ptr<MultiValues>& idxes = nullptr,
          const std::vector<ptr<SpannedOperation>>& ops = {})
      : Node(l), data(s->nid), indices(idxes), sa(s), operations(ops) {}

  const std::string RefSymbol() const {
    assert(data && "ref data is not set.");
    return RemoveSuffix(data->name, ".data");
  }

  bool NoOperation() const { return operations.empty(); }
  bool HasOperation() const { return !operations.empty(); }
  const std::vector<ptr<SpannedOperation>>& AllOperations() const {
    return operations;
  }
  const ptr<SpannedOperation>& OpAt(size_t index) const {
    assert(index < operations.size());
    return operations[index];
  }
  const ptr<SpannedOperation>& FirstOp() const {
    assert(!operations.empty());
    return operations.front();
  }
  const ptr<SpannedOperation>& LastOp() const {
    assert(!operations.empty());
    return operations.back();
  }
  size_t OpCount() const { return operations.size(); }
  bool NoTilingOperation() const { return !HasTilingOperation(); }
  bool HasTilingOperation() const { return TilingOperationCount() > 0; }
  size_t TilingOperationCount() const {
    size_t count = 0;
    for (auto& so : AllOperations())
      if (!isa<SOP::Reshape>(so)) count++;
    return count;
  }
  bool HasReshape() const {
    for (auto& so : AllOperations())
      if (isa<SOP::Reshape>(so)) return true;
    return false;
  }
  bool ReshapeOnly() const {
    bool reshape_only = false;
    for (auto& so : AllOperations()) {
      if (!isa<SOP::Reshape>(so)) return false;
      reshape_only = true;
    }
    return reshape_only;
  }

  std::optional<size_t> IndexOfLastSpanAs() const {
    int li = -1;
    int i = 0;
    for (auto sop : AllOperations()) {
      if (isa<SOP::Reshape>(sop)) li = i;
      ++i;
    }
    if (li == -1) return std::nullopt;
    return li;
  }

  const Shape& GetBlockShape() const { return bs; }
  void SetBlockShape(const Shape& shape) { bs = shape; }

  void RemoveOperation(size_t index) {
    operations.erase(operations.begin() + index);
  }

  void ReplaceOperation(size_t index, const ptr<SpannedOperation>& op) {
    assert(index < operations.size());
    operations[index] = op;
  }

  ptr<Node> CloneImpl() const override {
    std::vector<ptr<SpannedOperation>> ntsis;
    for (auto tsi : operations) ntsis.push_back(tsi->Clone());
    auto n = Make<ChunkAt>(LOC(), CloneP(data), CloneP(indices), ntsis);
    n->sa = (!sa) ? nullptr : CloneP(sa);
    n->bs = bs;
    return n;
  }

  void Print(std::ostream& os, const std::string& = {},
             bool with_type = false) const override {
    if (sa)
      os << PSTR(sa);
    else
      os << PSTR(data);

    if (indices)
      for (auto index : indices->AllValues()) os << "[" << PSTR(index) << "]";

    for (auto tsi : operations) tsi->Print(os);

    if (with_type) os << "<{" << PSTR(GetType()) << "}>";
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, ChunkAt)
};

struct Select : public Node, public TypeIDProvider<Select> {
  std::string rname;
  ptr<Expr> select_factor = nullptr;
  ptr<MultiValues> expr_list = nullptr;
  bool inDMA = false;

  Select(const location& l, const ptr<Expr>& sf, const ptr<MultiValues>& list)
      : Node(l), select_factor(sf), expr_list(list) {
    assert(sf);
    assert(list);
  }

  ptr<Node> CloneImpl() const override {
    auto n = Make<Select>(LOC(), CloneP(select_factor), CloneP(expr_list));
    n->rname = rname;
    n->inDMA = inDMA;
    return n;
  }

  void Print(std::ostream& os, const std::string& = {},
             bool with_type = false) const override {
    os << "select(";
    select_factor->Print(os, "", with_type);
    os << ", ";
    expr_list->Print(os, "", with_type);
    os << ")";
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, Select)
};

struct DMAAttribute {
  SwizMode sw_mode = SwizMode::NONE;
  bool explicit_swizzle = false;
  bool zfill = false;
  bool is_sparse = false;
  bool multicast = false;
  int sparse_n = 0;
  int sparse_m = 0;
  // L2 TMA promotion: 0 = none; else 64/128/256 (CUDA CUtensorMapL2promotion).
  int l2_promote_bytes = 0;
  TMAL2CacheHint l2_cache_hint = TMAL2CacheHint::NONE;
  DMAAttribute(SwizMode swiz = SwizMode::NONE, bool explicit_swiz = false,
               bool zf = false, bool sp = false, int sp_n = 0, int sp_m = 0,
               bool mc = false, int l2_promote_bytes = 0,
               TMAL2CacheHint l2_cache_hint = TMAL2CacheHint::NONE)
      : sw_mode(swiz), explicit_swizzle(explicit_swiz), zfill(zf),
        is_sparse(sp), multicast(mc), sparse_n(sp_n), sparse_m(sp_m),
        l2_promote_bytes(l2_promote_bytes), l2_cache_hint(l2_cache_hint) {}
};

struct DMAAsync {
  bool async;
  ptr<AST::Expr> event;

  DMAAsync(bool a = true, ptr<AST::Expr> e = nullptr) : async(a), event(e) {}
  bool Async() const { return async; }
  bool HasEvent() const { return event != nullptr; }
  const ptr<AST::Expr>& Event() const { return event; }
  void BindEvent(const ptr<AST::Expr>& e) {
    async = true;
    event = e;
  }
};

struct DMA : public Node, public TypeIDProvider<DMA> {
  std::string operation;
  std::string future;

private:
  DMAAsync dma_async;
  bool enforce_tma;
  TMAAccess tma_access;

public:
  // if this DMA is chained with other DMA in pipeline mode
  bool chained;
  // SYMBOL string of its chained DMA B, direction is B->A
  std::string chain_from;
  // SYMBOL string of its chained DMA B, direction is A->B
  std::string chain_to;
  ptr<Node> from = nullptr;
  ptr<Node> to = nullptr;
  DMAAttribute attr;
  ptr<DMAConfig> config = nullptr;

public:
  explicit DMA(const location& l, const std::string& o, const std::string& r,
               const ptr<Node>& f, const ptr<Node>& t, const DMAAsync& da,
               const DMAAttribute& at = {}, bool is_tma = false,
               const ptr<DMAConfig>& c = nullptr)
      : Node(l, MakeDummyFutureType(da.async)), operation(o), future(r),
        dma_async(da), enforce_tma(is_tma),
        tma_access(o == ".load" ? TMAAccess::LOAD : TMAAccess::INFER),
        chained(false), chain_from(""), chain_to(""), from(f), to(t), attr(at),
        config(c) {
    if (is_tma && tma_access != TMAAccess::INFER) operation = ".copy";
    if (auto tptr = dyn_cast<AST::Select>(t)) tptr->inDMA = true;
  }

  explicit DMA(const location& l, const std::string& o, const std::string& r,
               const std::string& chained_from, const ptr<Node>& f,
               const ptr<Node>& t, const DMAAsync& da,
               const DMAAttribute& at = {}, bool is_tma = false,
               const ptr<DMAConfig>& c = nullptr)
      : Node(l, MakeDummyFutureType(da.async)), operation(o), future(r),
        dma_async(da), enforce_tma(is_tma),
        tma_access(o == ".load" ? TMAAccess::LOAD : TMAAccess::INFER),
        chained(true), chain_from(chained_from), chain_to(""), from(f), to(t),
        attr(at), config(c) {
    if (is_tma && tma_access != TMAAccess::INFER) operation = ".copy";
    if (auto tptr = dyn_cast<AST::Select>(t)) tptr->inDMA = true;
  }

  // The dummy dma
  explicit DMA(const location& l, const std::string& f, bool is_tma = false)
      : Node(l, MakePlaceHolderFutureType()), operation(".any"), future(f),
        enforce_tma(is_tma), tma_access(TMAAccess::INFER) {}

  bool IsDummy() const { return operation == ".any"; }
  const ptr<Node> GetFrom() const { return from; }
  const ptr<Node> GetTo() const { return to; }
  const ptr<ChunkAt> GetSrc() const { return cast<ChunkAt>(from); }
  const ptr<ChunkAt> GetDst() const { return cast<ChunkAt>(to); }
  bool IsDstInferred() const { return isa<Memory>(to); }

  std::string FromSymbol() const { return cast<ChunkAt>(from)->RefSymbol(); }

  std::string ToSymbol() const {
    if (auto tochunk = dyn_cast<ChunkAt>(to)) return tochunk->data->name;
    return "";
  }

  void SetConfig(const ptr<DMAConfig>& cfg) { config = cfg; }
  bool IsSparse() const { return attr.is_sparse; }
  bool IsOOBZeroFill() const { return attr.zfill; }
  SwizMode GetSwizzleMode() const { return attr.sw_mode; }
  bool HasExplicitSwizzle() const { return attr.explicit_swizzle; }
  void SetSwizzleMode(SwizMode sm) { attr.sw_mode = sm; }
  int GetL2PromoteBytes() const { return attr.l2_promote_bytes; }
  TMAL2CacheHint GetL2CacheHint() const { return attr.l2_cache_hint; }
  bool HasL2CacheHint() const {
    return attr.l2_cache_hint != TMAL2CacheHint::NONE;
  }
  TMAAccess GetTMAAccess() const { return tma_access; }
  bool HasExplicitTMAAccess() const { return tma_access != TMAAccess::INFER; }
  bool IsTMALoad() const {
    return enforce_tma && tma_access == TMAAccess::LOAD;
  }
  std::string SourceOperation() const {
    if (IsTMALoad()) return ".load";
    return operation;
  }
  const std::pair<int, int> GetSparsePattern() const {
    return {attr.sparse_n, attr.sparse_m};
  }

  const ptr<DMAConfig>& GetConfig() const { return config; }

  ptr<Node> CloneImpl() const override {
    auto n = Make<DMA>(LOC(), SourceOperation(), future, CloneP(from),
                       CloneP(to), dma_async, attr, enforce_tma, config);
    n->chained = chained;
    n->chain_from = chain_from;
    n->chain_to = chain_to;
    return n;
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    if (operation == ".any") {
      os << "\n" << prefix << "`- DMA" << operation;
      if (with_type) os << "<{" << PSTR(GetType()) << "}>";
      if (!future.empty()) os << "\n" << prefix << "  `- future: " << future;
      return;
    }

    os << "\n"
       << prefix << "`- " << (IsTMA() ? "TMA" : "DMA") << SourceOperation();
    if (IsAsync()) os << ".async";
    if (HasEvent()) os << "<" << PSTR(dma_async.Event()) << ">";
    if (with_type) os << "<{" << PSTR(GetType()) << "}>";
    if (config) os << "\n" << prefix << "  `- config: " << STR(*config);
    if (!future.empty()) os << "\n" << prefix << "  `- future: " << future;
    if (attr.is_sparse) {
      os << "\n"
         << prefix << "  `- sparse: " << attr.sparse_n << ":" << attr.sparse_m;
    }
    os << "\n" << prefix << "  `- from: ";
    from->Print(os, "", with_type);
    os << "\n" << prefix << "  `- to: ";
    to->Print(os, "", with_type);

    if (chained) {
      if (chain_to != "")
        os << "\n" << prefix << "  `- chained to: " << chain_to;
      if (chain_from != "")
        os << "\n" << prefix << "  `- chained from: " << chain_from;
    }
  }

  std::string SourceString() {
    return future + " = " + (IsTMA() ? "tma" : "dma") + SourceOperation() +
           " " + STR(*from) + " => " + STR(*to);
  }

  bool IsAsync() const { return dma_async.Async(); }
  bool HasEvent() const { return dma_async.HasEvent(); }
  ptr<AST::Node> Event() const { return dma_async.Event(); }
  bool IsTMA() const { return enforce_tma; }
  bool IsMulticast() const { return attr.multicast; }

  // Codegen preparation can fold `trigger event after future` into a TMA's
  // native transaction barrier.  Once folded, no runtime future object is
  // needed; the original name is retained as metadata for diagnostics.
  void BindNativeCompletionEvent(const ptr<AST::Expr>& event) {
    assert(IsTMA() && IsAsync() && !future.empty());
    AddNote("native_completion_future", future);
    dma_async.BindEvent(event);
    future.clear();
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, DMA)
};

enum class BufferMapKind { MAP, REMAP };

struct BufferMap : public Node, public TypeIDProvider<BufferMap> {
  BufferMapKind op;
  Storage storage = Storage::LOCAL; // destination storage (e.g., LOCAL)
  std::string result;               // result ssa name (empty for unmap)
  ptr<Node> source = nullptr;       // source buffer
  ptr<Expr> offset = nullptr;       // offset into the source buffer
  ptr<Expr> size = nullptr;         // number of elements to map

  explicit BufferMap(const location& l, BufferMapKind k, Storage sto,
                     const std::string& r, const ptr<Node>& src,
                     const ptr<Expr>& off, const ptr<Expr>& sz)
      : Node(l, MakePlaceHolderFutureType()), op(k), storage(sto), result(r),
        source(src), offset(off), size(sz) {}

  bool IsMap() const { return op == BufferMapKind::MAP; }
  bool IsRemap() const { return op == BufferMapKind::REMAP; }

  ptr<Node> CloneImpl() const override {
    return Make<BufferMap>(LOC(), op, storage, result, CloneP(source),
                           CloneP(offset), CloneP(size));
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    switch (op) {
    case BufferMapKind::MAP:
      os << "\n" << prefix << "`- buffer.map<" << STR(storage) << ">";
      break;
    case BufferMapKind::REMAP:
      os << "\n" << prefix << "`- buffer.remap<" << STR(storage) << ">";
      break;
    }
    if (with_type) os << "<{" << PSTR(GetType()) << "}>";
    if (!result.empty()) os << "\n" << prefix << "  `- result: " << result;
    if (source) {
      os << "\n" << prefix << "  `- source: ";
      source->Print(os, prefix + "     ", with_type);
    }
    if (offset) {
      os << "\n" << prefix << "  `- offset: ";
      offset->Print(os, prefix + "     ", with_type);
    }
    if (size) {
      os << "\n" << prefix << "  `- size: ";
      size->Print(os, prefix + "     ", with_type);
    }
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, BufferMap)
};

struct MMAOperation {
public:
  enum Kind { Fill, Load, LoadR, Exec, Store, Commit, Scale };
  enum ExecMethod { ROW_ROW, ROW_COL, COL_ROW, COL_COL };

  // NOTE: acc, lhs, rhs are not accepted in ast.cpp.

  struct FillInfo {
    // TODO: for now, fill can only be operated on fragment C.
    // If multibuffer is to be enabled, fill should be able to all fragments.
    // And, mma.load should pass frag as parameter rather than return value.
    ptr<Expr> buffer;
    ptr<Expr> fill_expr;
    bool is_decl; // If `mma.fill mc, 0.0f`, false
    BaseType fill_elem_type;
    ptr<MultiValues> array_dims; // nullptr by default.
  };
  struct LoadInfo {
    // for now, load is always decl+load.
    ptr<ChunkAt> ld_expr;
    ptr<Expr> future;
    bool async;
    SwizMode swiz_mode; // NONE, 32, 64, or 128; default NONE
    bool explicit_swizzle;
  };
  struct ExecInfo {
    ExecMethod method;
    ptr<Expr> acc;
    ptr<Expr> lhs;
    ptr<Expr> rhs;
    ptr<Expr> mdata;
    bool is_sparse;
    bool scale;
    ptr<ChunkAt> scale_a;
    ptr<Expr> scale_b;
    std::vector<int> issue_order;
    ptr<Expr> future;
    bool buffer_form = false;
  };
  struct StoreInfo {
    ptr<Expr> buffer;
    ptr<ChunkAt> st_expr;
    bool transpose;
    bool async;
    ptr<Expr> row_mask;
    ptr<Expr> col_mask;
  };
  struct ScaleInfo {
    ptr<Expr> acc;
    ptr<ChunkAt> scaleA;
    ptr<Expr> scaleB;
  };
  using InfoType =
      std::variant<FillInfo, LoadInfo, ExecInfo, StoreInfo, ScaleInfo>;

private:
  Kind tag;
  InfoType info;

public:
  MMAOperation(const ptr<Expr>& n, const ptr<Expr>& e, bool is_decl,
               BaseType t = BaseType::UNKSCALAR)
      : tag(Fill), info(FillInfo{n, e, is_decl, t, nullptr}) {}

  MMAOperation(const ptr<ChunkAt>& e, const ptr<Expr>& fu, bool a = false,
               SwizMode swizzle = SwizMode::NONE, bool explicit_swizzle = false)
      : tag(Load), info(LoadInfo{e, fu, a, swizzle, explicit_swizzle}) {}

  struct LoadRTag {};
  explicit MMAOperation(LoadRTag, const ptr<ChunkAt>& e, const ptr<Expr>& fu,
                        bool a = false, SwizMode swizzle = SwizMode::NONE,
                        bool explicit_swizzle = false)
      : tag(LoadR), info(LoadInfo{e, fu, a, swizzle, explicit_swizzle}) {}

  MMAOperation(ExecMethod m, const ptr<Expr>& o, const ptr<Expr>& l,
               const ptr<Expr>& r, bool sp = false)
      : tag(Exec),
        info(ExecInfo{
            m, o, l, r, nullptr, sp, false, nullptr, nullptr, {}, nullptr}) {}
  MMAOperation(ExecMethod m, const ptr<Expr>& o, const ptr<Expr>& l,
               const ptr<Expr>& r, const ptr<Expr>& e, bool sp)
      : tag(Exec),
        info(
            ExecInfo{m, o, l, r, e, sp, false, nullptr, nullptr, {}, nullptr}) {
  }
  MMAOperation(ExecMethod m, const ptr<Expr>& o, const ptr<Expr>& l,
               const ptr<Expr>& r, const ptr<ChunkAt>& scale_a,
               const ptr<Expr>& scale_b)
      : tag(Exec),
        info(ExecInfo{
            m, o, l, r, nullptr, false, true, scale_a, scale_b, {}, nullptr}) {}

  MMAOperation(const ptr<Expr>& n, const ptr<ChunkAt>& c, bool trans = false)
      : tag(Store), info(StoreInfo{n, c, trans, false, nullptr, nullptr}) {}

  MMAOperation(const ptr<Expr>& n, const ptr<ChunkAt>& c, bool trans,
               const ptr<Expr>& row_mask, const ptr<Expr>& col_mask)
      : tag(Store), info(StoreInfo{n, c, trans, false, row_mask, col_mask}) {}

  MMAOperation() : tag(Commit), info() {}

  MMAOperation(const ptr<Expr>& acc, const ptr<ChunkAt>& scaleA,
               const ptr<Expr>& scaleB)
      : tag(Scale), info(ScaleInfo{acc, scaleA, scaleB}) {}

public:
  bool IsKind(Kind k) const { return k == tag; }
  bool IsLoad() const { return tag == Load || tag == LoadR; }
  bool IsLoadR() const { return tag == LoadR; }

  const ptr<Expr> FillingTo() const {
    if (tag != Fill) choreo_unreachable("not a mma fill operation.");
    return std::get<0>(info).buffer;
  }
  ptr<Expr> FillingValue() {
    if (tag != Fill) choreo_unreachable("not a mma fill operation.");
    return std::get<0>(info).fill_expr;
  }
  const ptr<Expr> FillingValue() const {
    if (tag != Fill) choreo_unreachable("not a mma fill operation.");
    return std::get<0>(info).fill_expr;
  }
  BaseType FillingType() const {
    if (tag != Fill) choreo_unreachable("not a mma fill operation.");
    return std::get<0>(info).fill_elem_type;
  }
  bool FillingIsDecl() const {
    if (tag != Fill) choreo_unreachable("not a mma fill operation.");
    return std::get<0>(info).is_decl;
  }
  void SetFillingIsDecl(bool v) {
    if (tag != Fill) choreo_unreachable("not a mma fill operation.");
    std::get<0>(info).is_decl = v;
  }
  void SetFillingArrayDims(ptr<MultiValues> d) {
    if (tag != Fill) choreo_unreachable("not a mma fill operation.");
    std::get<0>(info).array_dims = d;
  }
  const ptr<MultiValues> FillingArrayDims() const {
    if (tag != Fill) choreo_unreachable("not a mma fill operation.");
    return std::get<0>(info).array_dims;
  }

  ptr<ChunkAt> LoadFrom() {
    if (!IsLoad()) choreo_unreachable("not a mma load operation.");
    auto l_info = std::get<1>(info);
    return l_info.ld_expr;
  }
  const ptr<ChunkAt> LoadFrom() const {
    if (!IsLoad()) choreo_unreachable("not a mma load operation.");
    auto l_info = std::get<1>(info);
    return l_info.ld_expr;
  }
  const ptr<Expr> LoadTo() const {
    if (!IsLoad()) choreo_unreachable("not a mma load operation.");
    auto l_info = std::get<1>(info);
    return l_info.future;
  }

  ptr<ChunkAt> StoreTo() {
    if (tag != Store) choreo_unreachable("not a mma store operation.");
    return std::get<3>(info).st_expr;
  }
  const ptr<ChunkAt> StoreTo() const {
    if (tag != Store) choreo_unreachable("not a mma store operation.");
    return std::get<3>(info).st_expr;
  }
  const ptr<Expr> StoreFrom() const {
    if (tag != Store) choreo_unreachable("not a mma store operation.");
    return std::get<3>(info).buffer;
  }
  bool StoreIsTranspose() const {
    if (tag != Store) choreo_unreachable("not a mma store operation.");
    return std::get<3>(info).transpose;
  }
  bool StoreIsAsync() const {
    if (tag != Store) choreo_unreachable("not a mma store operation.");
    return std::get<3>(info).async;
  }
  void SetStoreAsync(bool async = true) {
    if (tag != Store) choreo_unreachable("not a mma store operation.");
    std::get<3>(info).async = async;
  }
  bool StoreHasExplicitMask() const {
    if (tag != Store) return false;
    return std::get<3>(info).row_mask != nullptr;
  }
  const ptr<Expr> StoreRowMask() const {
    if (tag != Store) choreo_unreachable("not a mma store operation.");
    return std::get<3>(info).row_mask;
  }
  const ptr<Expr> StoreColMask() const {
    if (tag != Store) choreo_unreachable("not a mma store operation.");
    return std::get<3>(info).col_mask;
  }

  void SetAsync(bool async = true) {
    if (!IsLoad()) choreo_unreachable("not a mma load operation.");
    auto l_info = std::get<1>(info);
    l_info.async = async;
  }

  bool IsAsync() const {
    if (!IsLoad()) choreo_unreachable("not a mma load operation.");
    auto l_info = std::get<1>(info);
    return l_info.async;
  }

  const ptr<Expr> ExecOperand(size_t index) const {
    if (tag != Exec) choreo_unreachable("not a mma exec operation.");
    auto e_info = std::get<2>(info);
    if (index == 0)
      return e_info.acc;
    else if (index == 1)
      return e_info.lhs;
    else if (index == 2)
      return e_info.rhs;
    else if (index == 3)
      return e_info.mdata;
    else
      choreo_unreachable("oob for mma exec operands.");
  }

  ExecMethod GetMethod() const {
    if (tag != Exec) choreo_unreachable("not a mma exec operation.");
    auto e_info = std::get<2>(info);
    return e_info.method;
  }

  bool IsSparse() const {
    if (tag != Exec) return false;
    auto e_info = std::get<2>(info);
    return e_info.is_sparse;
  }

  bool HasScale() const {
    if (tag != Exec) return false;
    auto e_info = std::get<2>(info);
    return e_info.scale;
  }

  bool HasIssueOrder() const {
    return tag == Exec && !std::get<2>(info).issue_order.empty();
  }

  const std::vector<int>& IssueOrder() const {
    if (tag != Exec) choreo_unreachable("not a mma exec operation.");
    return std::get<2>(info).issue_order;
  }

  void SetIssueOrder(std::vector<int> order) {
    if (tag != Exec) choreo_unreachable("not a mma exec operation.");
    std::get<2>(info).issue_order = std::move(order);
  }

  bool HasExecFuture() const {
    return tag == Exec && std::get<2>(info).future != nullptr;
  }

  const ptr<Expr>& ExecFuture() const {
    if (!HasExecFuture())
      choreo_unreachable("mma exec has no operation future.");
    return std::get<2>(info).future;
  }

  void SetExecFuture(const ptr<Expr>& future) {
    if (tag != Exec) choreo_unreachable("not a mma exec operation.");
    std::get<2>(info).future = future;
  }

  bool IsBufferForm() const {
    return tag == Exec && std::get<2>(info).buffer_form;
  }

  void SetBufferForm(bool value = true) {
    if (tag != Exec) choreo_unreachable("not a mma exec operation.");
    std::get<2>(info).buffer_form = value;
  }

  ptr<ChunkAt> ScaleA() const {
    if (tag == Exec) {
      auto e_info = std::get<2>(info);
      return e_info.scale_a;
    }
    if (tag == Scale) {
      auto s_info = std::get<4>(info);
      return s_info.scaleA;
    }
    choreo_unreachable("not a mma scale-bearing operation.");
  }

  ptr<Expr> ScaleB() const {
    if (tag == Exec) {
      auto e_info = std::get<2>(info);
      return e_info.scale_b;
    }
    if (tag == Scale) {
      auto s_info = std::get<4>(info);
      return s_info.scaleB;
    }
    choreo_unreachable("not a mma scale-bearing operation.");
  }

  void SetFuture(const ptr<AST::Expr>& fut) {
    if (!IsLoad()) choreo_unreachable("not a mma load operation.");
    auto l_info = std::get<1>(info);
    l_info.future = fut;
  }

  const ptr<Expr> ScaleAccumulator() const {
    if (tag != Scale) choreo_unreachable("not a mma scale operation.");
    return std::get<4>(info).acc;
  }

  const ptr<Expr> GetFuture() const { return LoadTo(); }

  const ptr<Expr> GetFrag() const {
    if (tag == Fill) return FillingTo();
    if (IsLoad()) return LoadTo();
    if (tag == Exec) return ExecOperand(0);
    if (tag == Store) return StoreFrom();
    if (tag == Commit) return nullptr;
    if (tag == Scale) return ScaleAccumulator();
    choreo_unreachable("unexpected mma operation!");
    return nullptr;
  }

  SwizMode GetSwizzleMode() const {
    if (!IsLoad()) choreo_unreachable("not a mma load operation.");
    auto l_info = std::get<1>(info);
    return l_info.swiz_mode;
  }

  bool HasExplicitSwizzle() const {
    if (!IsLoad()) choreo_unreachable("not a mma load operation.");
    auto l_info = std::get<1>(info);
    return l_info.explicit_swizzle;
  }

  void SetSwizzleMode(SwizMode sm) {
    if (!IsLoad()) choreo_unreachable("not a mma load operation.");
    std::get<1>(info).swiz_mode = sm;
  }

  Kind Tag() const { return tag; }

public:
  const ptr<MMAOperation> Clone() const {
    switch (tag) {
    case Fill:
      return Make<MMAOperation>(CloneP(FillingTo()), CloneP(FillingValue()),
                                FillingIsDecl(), FillingType());
    case Load: {
      auto l_info = std::get<1>(info);
      return Make<MMAOperation>(CloneP(l_info.ld_expr), CloneP(l_info.future),
                                l_info.async, l_info.swiz_mode,
                                l_info.explicit_swizzle);
    }
    case LoadR: {
      auto l_info = std::get<1>(info);
      return Make<MMAOperation>(LoadRTag{}, CloneP(l_info.ld_expr),
                                CloneP(l_info.future), l_info.async,
                                l_info.swiz_mode, l_info.explicit_swizzle);
    }
    case Exec: {
      auto e_info = std::get<2>(info);
      ptr<MMAOperation> copied;
      if (e_info.scale) {
        copied = Make<MMAOperation>(
            e_info.method, CloneP(e_info.acc), CloneP(e_info.lhs),
            CloneP(e_info.rhs), CloneP(e_info.scale_a), CloneP(e_info.scale_b));
      } else {
        copied = Make<MMAOperation>(e_info.method, CloneP(e_info.acc),
                                    CloneP(e_info.lhs), CloneP(e_info.rhs),
                                    CloneP(e_info.mdata), e_info.is_sparse);
      }
      copied->SetIssueOrder(e_info.issue_order);
      if (e_info.future) copied->SetExecFuture(CloneP(e_info.future));
      copied->SetBufferForm(e_info.buffer_form);
      return copied;
    }
    case Store: {
      auto copied = Make<MMAOperation>(
          CloneP(StoreFrom()), CloneP(StoreTo()), StoreIsTranspose(),
          CloneP(StoreRowMask()), CloneP(StoreColMask()));
      copied->SetStoreAsync(StoreIsAsync());
      return copied;
    }
    case Commit: return Make<MMAOperation>();
    case Scale:
      return Make<MMAOperation>(CloneP(ScaleAccumulator()), CloneP(ScaleA()),
                                CloneP(ScaleB()));
    default: choreo_unreachable("unsupported MMA operation kind.");
    }
    return nullptr;
  }

  void Print(std::ostream& os) const {
    switch (tag) {
    case Fill: {
      if (FillingIsDecl())
        os << PSTR(FillingTo()) << " = MMA.FILL " << PSTR(FillingValue());
      else
        os << "MMA.FILL " << PSTR(FillingTo()) << ", " << PSTR(FillingValue());
    } break;
    case Load: {
      auto l_info = std::get<1>(info);
      if (l_info.future) os << PSTR(l_info.future) << " = ";
      os << "MMA.LOAD" << ((l_info.async) ? ".ASYNC" : "") << " "
         << PSTR(l_info.ld_expr);
    } break;
    case Exec: {
      auto e_info = std::get<2>(info);
      if (!e_info.issue_order.empty()) {
        os << "[[schedule(k_tiles(";
        for (size_t i = 0; i < e_info.issue_order.size(); ++i) {
          if (i) os << ", ";
          os << e_info.issue_order[i];
        }
        os << "))]] ";
      }
      os << "MMA.EXEC";
      switch (e_info.method) {
      case ROW_ROW: os << ".ROW.ROW"; break;
      case ROW_COL: os << ".ROW.COL"; break;
      case COL_COL: os << ".COL.COL"; break;
      case COL_ROW: os << ".COL.ROW"; break;
      default: choreo_unreachable("unsupported dma execution mode."); break;
      }
      if (e_info.is_sparse) os << ".SP";
      if (e_info.scale) os << ".SCALE";
      // TODO: missing scale
      os << " " << PSTR(e_info.acc) << ", " << PSTR(e_info.lhs) << ", "
         << PSTR(e_info.rhs);
    } break;
    case Store: {
      os << "MMA.STORE" << (StoreIsAsync() ? ".ASYNC" : "")
         << (StoreIsTranspose() ? ".TRANSP" : "")
         << (StoreHasExplicitMask() ? ".MASK" : "") << " " << PSTR(StoreFrom())
         << ", " << PSTR(StoreTo());
      if (StoreRowMask()) os << ", " << PSTR(StoreRowMask());
      if (StoreColMask()) os << ", " << PSTR(StoreColMask());
    } break;
    case Commit: os << "MMA.COMMIT"; break;
    case Scale:
      os << "MMA.SCALE " << PSTR(ScaleAccumulator()) << ", " << PSTR(ScaleA())
         << ", " << PSTR(ScaleB());
      break;
    default: choreo_unreachable("unsupported MMA operation kind.");
    }
  }

private:
  void Verify() {} // TODO
};

struct MMA : public Node, public TypeIDProvider<MMA> {
  ptr<MMAOperation> operation;

public:
  MMA(const location& l, const ptr<MMAOperation>& op)
      : Node(l), operation(op) {}
  ptr<Node> CloneImpl() const override {
    return Make<MMA>(LOC(), operation->Clone());
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    os << "\n" << prefix << "`- ";
    operation->Print(os);
    if (with_type) os << "<{" << PSTR(GetType()) << "}>";
  }

  const ptr<MMAOperation> GetOperation() const { return operation; }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, MMA)
};

// apply {i, j} in frag.span { stmts }
// Collective element-wise operation over a fragment's logical span.
// Multi-statement body with row-hoisting semantics:
//   - Statements referencing only outer iterators execute once per row.
//   - Statements referencing inner iterators execute per element.
// ApplyBlock is
// imperative with multiple assignment statements in the body.
struct ApplyBlock : public Node, public TypeIDProvider<ApplyBlock> {
  ptr<Expr> span_expr;
  std::vector<std::string> iterators;
  ptr<MultiNodes> body;

  ApplyBlock(const location& l, const ptr<Expr>& span,
             std::vector<std::string> iters, const ptr<MultiNodes>& b)
      : Node(l), span_expr(span), iterators(std::move(iters)), body(b) {}

  ptr<Node> CloneImpl() const override {
    return Make<ApplyBlock>(LOC(), CloneP(span_expr), iterators, CloneP(body));
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    os << prefix << "apply {";
    for (size_t i = 0; i < iterators.size(); ++i) {
      if (i > 0) os << ", ";
      os << iterators[i];
    }
    os << "} in ";
    span_expr->Print(os, "", with_type);
    os << " { ... }";
  }

  const std::string& SpanFragmentName() const {
    auto id = GetIdentifier(*span_expr);
    assert(id && "apply span must reference a fragment");
    return id->name;
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, ApplyBlock)
};

enum class FragTransferKind { STORE, LOAD, COPY };

// frag.store dst, src [, [](i, j) { return expr; }];
// frag.load  dst, src [, [](i, j) { return expr; }];
// frag.copy  dst, src [, [](i, j) { return expr; }];
struct FragTransfer : public Node, public TypeIDProvider<FragTransfer> {
  FragTransferKind op;
  ptr<Expr> dst;
  ptr<Expr> src;
  std::vector<std::string> params;
  ptr<Node> body;

  FragTransfer(const location& l, FragTransferKind k, const ptr<Expr>& d,
               const ptr<Expr>& s, std::vector<std::string> p = {},
               const ptr<Node>& b = nullptr)
      : Node(l), op(k), dst(d), src(s), params(std::move(p)), body(b) {}

  bool HasLambda() const { return body != nullptr; }

  const char* OpName() const {
    switch (op) {
    case FragTransferKind::STORE: return "frag.store";
    case FragTransferKind::LOAD: return "frag.load";
    case FragTransferKind::COPY: return "frag.copy";
    }
    return "frag.?";
  }

  ptr<Node> CloneImpl() const override {
    return Make<FragTransfer>(LOC(), op, CloneP(dst), CloneP(src), params,
                              body ? CloneP(body) : nullptr);
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    os << prefix << OpName() << " ";
    dst->Print(os, "", with_type);
    os << ", ";
    src->Print(os, "", with_type);
    if (HasLambda()) {
      os << ", [](";
      for (size_t i = 0; i < params.size(); ++i) {
        if (i > 0) os << ", ";
        os << params[i];
      }
      os << ") { return ...; }";
    }
  }

  const std::string& DstName() const {
    auto id = GetIdentifier(*dst);
    assert(id && "frag.* dst must be an identifier");
    return id->name;
  }

  const std::string& SrcName() const {
    auto id = GetIdentifier(*src);
    assert(id && "frag.* src must be an identifier");
    return id->name;
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, FragTransfer)
};

// reduce_max src, dst, dim;
// reduce_sum src, dst, dim;
// Row-wise (dim=1) reduction of a 2D source into a 1D destination.
// all_reduce_sum value;
// Cross-owner reduction and broadcast of a replicated 1D fragment.
//
// The same node carries both layers: the fragment targets reduce `frag`
// values, while a buffer target accepts a plain span (and an MMA accumulator)
// and turns the statement into the buffer-reduction lowering, so
// `reduce_*(...)` is the source-level spelling of
// `__lib_reduce_*(dst, src, count, width, width)`.
enum class FragReduceOp { MAX, SUM, MIN, PROD, ALL_REDUCE_SUM };

struct FragReduce : public Node, public TypeIDProvider<FragReduce> {
  FragReduceOp op;
  ptr<Expr> src;
  ptr<Expr> dst;
  int dim;

  FragReduce(const location& l, FragReduceOp o, const ptr<Expr>& s,
             const ptr<Expr>& d, int dm)
      : Node(l), op(o), src(s), dst(d), dim(dm) {}

  // The fragment form of the name, used where the operation acts on a `frag`
  // value. A buffer target is not a fragment at all, so its diagnostics use
  // StmtName() below instead.
  const char* OpName() const {
    switch (op) {
    case FragReduceOp::MAX: return "frag.reduce_max";
    case FragReduceOp::SUM: return "frag.reduce_sum";
    case FragReduceOp::MIN: return "frag.reduce_min";
    case FragReduceOp::PROD: return "frag.reduce_prod";
    case FragReduceOp::ALL_REDUCE_SUM: return "frag.all_reduce_sum";
    }
    return "frag.reduce_?";
  }

  // The statement as the source spells it.
  const char* StmtName() const {
    switch (op) {
    case FragReduceOp::MAX: return "reduce_max";
    case FragReduceOp::SUM: return "reduce_sum";
    case FragReduceOp::MIN: return "reduce_min";
    case FragReduceOp::PROD: return "reduce_prod";
    case FragReduceOp::ALL_REDUCE_SUM: return "all_reduce_sum";
    }
    return "reduce_?";
  }

  // The source-level spelling of the operation, which is also the suffix the
  // buffer lowering uses for both the library entry point and its fallback.
  const char* OpSuffix() const {
    switch (op) {
    case FragReduceOp::MAX: return "max";
    case FragReduceOp::SUM: return "sum";
    case FragReduceOp::MIN: return "min";
    case FragReduceOp::PROD: return "prod";
    case FragReduceOp::ALL_REDUCE_SUM: return "sum";
    }
    return "";
  }

  ptr<Node> CloneImpl() const override {
    return Make<FragReduce>(LOC(), op, CloneP(src), CloneP(dst), dim);
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    os << prefix << OpName() << " ";
    src->Print(os, "", with_type);
    if (op == FragReduceOp::ALL_REDUCE_SUM) return;
    os << ", ";
    dst->Print(os, "", with_type);
    os << ", " << dim;
  }

  const std::string& SrcName() const {
    auto id = GetIdentifier(*src);
    assert(id && "frag.reduce src must be an identifier");
    return id->name;
  }

  // The destination may be a plain buffer or a window of one
  // (`acc.subspan(R)`), so the name is the storage the store lands in. Callers
  // use it to track the buffer, not to reproduce the exact spelling.
  std::string DstName() const {
    if (auto id = GetIdentifier(*dst)) return id->name;
    if (auto expr = dyn_cast<AST::Expr>(dst))
      if (auto ca = dyn_cast<AST::ChunkAt>(expr->GetReference()))
        return ca->RefSymbol();
    choreo_unreachable("frag.reduce dst must name a buffer");
  }

  bool IsAllReduce() const { return op == FragReduceOp::ALL_REDUCE_SUM; }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, FragReduce)
};

struct Wait : public Node, public TypeIDProvider<Wait> {
  ptr<MultiValues> targets;

  Wait(const location& l, const ptr<MultiValues>& t) : Node(l), targets(t) {}

  ptr<Node> CloneImpl() const override {
    return Make<Wait>(LOC(), CloneP(targets));
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    os << "\n" << prefix << "`- WAIT";
    os << ": ";
    targets->Print(os, "", with_type);
  }

  const NodeList& GetTargets() const { return targets->AllValues(); }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, Wait)
};

struct Trigger : public Node, public TypeIDProvider<Trigger> {
  ptr<MultiValues> targets;
  ptr<MultiValues> dependencies;
  bool cluster_scope = false;

  Trigger(const location& l, const ptr<MultiValues>& t,
          const ptr<MultiValues>& deps = nullptr, bool cs = false)
      : Node(l), targets(t), dependencies(deps), cluster_scope(cs) {}

  bool IsClusterScope() const { return cluster_scope; }
  bool HasDependencies() const {
    return dependencies && dependencies->Count() > 0;
  }

  ptr<Node> CloneImpl() const override {
    return Make<Trigger>(LOC(), CloneP(targets), CloneP(dependencies),
                         cluster_scope);
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    os << "\n" << prefix << "`- TRIGGER";
    if (cluster_scope) os << ".CLUSTER";
    os << ": ";
    targets->Print(os, "", with_type);
    if (HasDependencies()) {
      os << " AFTER ";
      dependencies->Print(os, "", with_type);
    }
  }

  const NodeList& GetEvents() const { return targets->AllValues(); }
  const NodeList& GetDependencies() const {
    assert(HasDependencies());
    return dependencies->AllValues();
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, Trigger)
};

struct Break : public Node, public TypeIDProvider<Break> {
  Break(const location& l) : Node(l) {}

  ptr<Node> CloneImpl() const override { return Make<Break>(LOC()); }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool = false) const override {
    os << "\n" << prefix << "`- Break";
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, Break)
};

struct Continue : public Node, public TypeIDProvider<Continue> {
  Continue(const location& l) : Node(l) {}

  ptr<Node> CloneImpl() const override { return Make<Continue>(LOC()); }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool = false) const override {
    os << "\n" << prefix << "`- Continue";
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, Continue)
};

struct Yield : public Node, public TypeIDProvider<Yield> {
  Yield(const location& l) : Node(l) {}

  ptr<Node> CloneImpl() const override { return Make<Yield>(LOC()); }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool = false) const override {
    os << "\n" << prefix << "`- Yield";
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, Yield)
};

struct Return : public Node, public TypeIDProvider<Return> {
  ptr<Node> value = nullptr;

  Return(const location& l) : Node(l) {}
  Return(const location& l, const ptr<Node>& t) : Node(l), value(t) {}

  ptr<Node> CloneImpl() const override {
    return Make<Return>(LOC(), CloneP(value));
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    os << "\n" << prefix << "`- Return";
    if (with_type) os << "<{" << PSTR(GetType()) << "}>";
    os << ": ";
    if (!value)
      os << "void";
    else
      value->Print(os, {}, with_type);
    if (!Note().empty())
      for (const auto& [k, v] : Note()) os << " [" << k << ", " << v << "]";
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, Return)
};

struct Rotate : public Node, public TypeIDProvider<Rotate> {
  ptr<MultiValues> ids;

  Rotate(const location& loc, const ptr<MultiValues>& v) : Node(loc), ids(v) {
    ids->SetDelimiter(", ");
  }

  ptr<Node> ValueAt(int index) { return ids->ValueAt(index); }
  ptr<Identifier> IdAt(int index) {
    return cast<Identifier>(ids->ValueAt(index));
  }
  const NodeList& GetIds() const { return ids->AllValues(); }

  ptr<Node> CloneImpl() const override {
    return Make<Rotate>(LOC(), CloneP(ids));
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    os << "\n"
       << prefix << "`- " << ((ids->Count() == 2) ? "Swap: " : "Rotate: ");
    ids->Print(os, "", with_type);
  }
  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, Rotate)
};

// DEPRECATED: Use Barrier (sync.barrier) or Fence (sync.fence) instead.
// Synchronize only scopes to a storage level without naming the entities
// that synchronize, which is ambiguous.  Kept for backward compatibility
// but triggers a warning.
struct Synchronize : public Node, public TypeIDProvider<Synchronize> {
  Storage buf_ty;

  Synchronize(const location& loc, Storage s) : Node(loc), buf_ty(s) {}

  ptr<Node> CloneImpl() const override {
    return Make<Synchronize>(LOC(), buf_ty);
  }

  Storage Resource() const { return buf_ty; }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool = false) const override {
    os << "\n"
       << prefix << "`- "
       << "Synchronize: " << STR(buf_ty);
  }
  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, Synchronize)
};

struct Barrier : public Node, public TypeIDProvider<Barrier> {
  ParallelLevel level;

  Barrier(const location& loc, ParallelLevel l) : Node(loc), level(l) {}

  ptr<Node> CloneImpl() const override { return Make<Barrier>(LOC(), level); }

  ParallelLevel GetLevel() const { return level; }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool = false) const override {
    os << "\n"
       << prefix << "`- "
       << "Barrier: " << STR(level);
  }
  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, Barrier)
};

struct Fence : public Node, public TypeIDProvider<Fence> {
  ParallelLevel visibility;
  Storage memory;
  FenceOrder order;

  Fence(const location& loc, ParallelLevel v, Storage m = Storage::NONE,
        FenceOrder o = FenceOrder::ACQ_REL)
      : Node(loc), visibility(v), memory(m), order(o) {}

  ptr<Node> CloneImpl() const override {
    return Make<Fence>(LOC(), visibility, memory, order);
  }

  ParallelLevel GetVisibility() const { return visibility; }
  Storage GetMemory() const { return memory; }
  FenceOrder GetOrder() const { return order; }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool = false) const override {
    os << "\n"
       << prefix << "`- "
       << "Fence: " << STR(visibility);
    if (memory != Storage::NONE) os << "<" << STR(memory) << ">";
    os << " " << STR(order);
  }
  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, Fence)
};

struct RangeExpr : public Node, public TypeIDProvider<RangeExpr> {
  // rv: the range-source variable (a within-declared bounded variable whose
  // bounds define this range). Not directly visible inside the foreach body.
  ptr<Identifier> rv;
  // iv: the iteration variable visible inside the foreach body.
  // Only set when the parser saw an explicit local name: foreach local=source.
  ptr<Identifier> iv;
  // lb_mutator/ub_mutator: the bound mutators written in the source slice
  // syntax `a(lb:ub:step)`, not the resolved range bounds. The actual bounds
  // are derived during type/shape inference by applying these mutators to the
  // range source variable's own bounds.
  // both will be normalized to Expr which ref to anon_x
  ptr<Node> lb_mutator = nullptr;
  ptr<Node> ub_mutator = nullptr;
  int step = GetInvalidStep();
  ValueItem scope_predicate = GetInvalidValueItem();

  RangeExpr(const location& l, const ptr<Identifier>& i)
      : Node(l), rv(i), iv(nullptr) {} // the cmpt_bounds are yet to be inferred
  RangeExpr(const location& l, const ptr<Identifier>& i, const ptr<Node>& lb,
            const ptr<Node>& ub, int s = 1)
      : Node(l), rv(i), iv(nullptr), lb_mutator(lb), ub_mutator(ub), step(s) {}
  // Constructor for explicit local name: foreach local=source(lb:ub[:step])
  RangeExpr(const location& l, const ptr<Identifier>& local,
            const ptr<Identifier>& source, const ptr<Node>& lb,
            const ptr<Node>& ub, int s = 1)
      : Node(l), rv(source), iv(local), lb_mutator(lb), ub_mutator(ub),
        step(s) {}

  // Range source variable (the within-declared bounded variable).
  const std::string GetRVName() const { return rv->name; }
  const ptr<Identifier> GetRV() const { return rv; }

  // Iteration variable visible inside the foreach body.
  const std::string GetIVName() const { return GetIV()->name; }
  const ptr<Identifier> GetIV() const { return iv ? iv : rv; }

  // True when an explicit local name was written: foreach local=source(...)
  bool HasExplicitIV() const { return iv && iv.get() != rv.get(); }

  bool BoundIsMutated() const {
    return (lb_mutator != nullptr) || (ub_mutator != nullptr);
  }

  ptr<Node> CloneImpl() const override {
    auto cloned_rv = (!rv) ? nullptr : CloneP(rv);
    auto cloned_iv = (!iv) ? nullptr : CloneP(iv);
    auto copied = Make<RangeExpr>(LOC(), cloned_rv, CloneP(lb_mutator),
                                  CloneP(ub_mutator), step);
    copied->iv = cloned_iv;
    copied->scope_predicate = scope_predicate;
    return copied;
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool = false) const override {
    // iv is the iteration variable the body sees.
    // rv is the range source (within-declared) that provides bounds.
    os << "\n" << prefix << "`- Iteration variables: " << GetIVName();
    if (HasExplicitIV()) os << " (source: " << GetRVName() << ")";

    if (!lb_mutator && !ub_mutator && !IsValidStep(step)) return;

    os << "\n" << prefix << "`- Loop Control: (";
    os << (lb_mutator ? PSTR(lb_mutator) : std::string("?")) << ":";
    os << (ub_mutator ? PSTR(ub_mutator) : std::string("?")) << ":";
    os << (IsValidStep(step) ? std::to_string(step) : std::string("?")) << ")";
    if (IsValidValueItem(scope_predicate))
      os << "\n"
         << prefix << "`- Scope Predicate: " << scope_predicate->ToString();
  }

  void SetScopePredicate(const ValueItem& p) { scope_predicate = p; }
  const ValueItem GetScopePredicate() const { return scope_predicate; }
  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, RangeExpr)
};

ptr<Call> GetCall(const ptr<Node>& n);
struct ForeachBlock : public Block, public TypeIDProvider<ForeachBlock> {
  ptr<MultiValues> ranges;
  ptr<MultiValues> suffixs;
  ptr<Loop> loop;

  explicit ForeachBlock(const location& l, const ptr<MultiValues>& i,
                        const ptr<MultiNodes>& s)
      : Block(l, s), ranges(i), loop(nullptr) {
    assert(i != nullptr && "missing iteration variables for the statement.");
  }

  explicit ForeachBlock(const location& l, const ptr<MultiValues>& i,
                        const ptr<MultiValues>& se, const ptr<MultiNodes>& s)
      : Block(l, s), ranges(i), suffixs(se), loop(nullptr) {
    assert(i != nullptr && "missing iteration variables for the statement.");
  }

  // scope pred is delegating to its subs
  const ValueItem GetScopePredicate() const override {
    auto pred = sbe::bl(true);
    for (auto rng : ranges->AllValues())
      pred = sbe::bl_and(cast<RangeExpr>(rng)->GetScopePredicate(), pred);
    return pred;
  }

  // Do not use. Set the loop range instead
  void SetScopePredicate(const ValueItem&) override {
    choreo_unreachable("unable to set scope predicate for foreach.");
  }

  ptr<Node> CloneImpl() const override {
    auto copied =
        Make<ForeachBlock>(LOC(), CloneP(ranges), CloneP(suffixs), stmts);
    copied->loop = loop;
    CloneBlockStateTo(*copied);
    return copied;
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    os << "\n" << prefix << "`- Foreach Block:";
    ranges->Print(os, prefix + " ", with_type);
    if (suffixs) {
      os << "\n" << prefix << " `- Suffixes: ";
      suffixs->Print(os, prefix + " ", with_type);
    }
    if (HasScopePredicate())
      os << "\n"
         << prefix
         << " `- Scope Predicate: " << GetScopePredicate()->ToString();
    if (stmts) { stmts->Print(os, prefix + " ", with_type); }
  }

  ptr<MultiValues> GetRangeNodes() const { return ranges; }
  const NodeList& GetRanges() const { return ranges->AllValues(); }

  void accept(Visitor&) override;

  bool IsNorm() const { return loop != nullptr; }

  ptr<Identifier> GetRV() const {
    if (ranges->Count() == 1) {
      auto range = dyn_cast<AST::RangeExpr>(ranges->ValueAt(0));
      return range->GetRV();
    }
    return nullptr;
  }

  ptr<Identifier> GetIV() const {
    if (ranges->Count() == 1) {
      auto range = dyn_cast<AST::RangeExpr>(ranges->ValueAt(0));
      return range->GetIV();
    }
    return nullptr;
  }

  __UDT_TYPE_INFO__(Block, ForeachBlock)
};

// GCC extended asm operand: [symbolicName] constraint (expression)
// Plain data container (not an AST Node), like SpannedOperation.
struct AsmOperand {
  location loc;
  std::string symbolicName; // optional "[name]" reference (empty = unnamed)
  std::string constraint;   // e.g., "=r", "r", "memory"
  ptr<Expr> expression;     // Choreo expression (variable, data access, etc.)

  explicit AsmOperand(const location& l) : loc(l) {}

  AsmOperand(const location& l, const std::string& c, const ptr<Expr>& e)
      : loc(l), constraint(c), expression(e) {}

  AsmOperand(const location& l, const std::string& name, const std::string& c,
             const ptr<Expr>& e)
      : loc(l), symbolicName(name), constraint(c), expression(e) {}

  const location& LOC() const { return loc; }

  ptr<AsmOperand> Clone() const {
    return std::make_shared<AsmOperand>(loc, symbolicName, constraint,
                                        expression);
  }
};

// GCC extended asm statement: __asm__ [volatile] (template : outputs : inputs :
// clobbers)
struct AsmStmt : public Node, public TypeIDProvider<AsmStmt> {
  bool isVolatile = false;
  std::string templateStr;                     // asm template string
  std::vector<ptr<AsmOperand>> outputOperands; // colon 1
  std::vector<ptr<AsmOperand>> inputOperands;  // colon 2
  std::vector<std::string> clobbers;           // colon 3

  explicit AsmStmt(const location& l) : Node(l) {}

  ptr<Node> CloneImpl() const override {
    auto n = Make<AsmStmt>(LOC());
    n->isVolatile = isVolatile;
    n->templateStr = templateStr;
    for (auto& op : outputOperands) n->outputOperands.push_back(op->Clone());
    for (auto& op : inputOperands) n->inputOperands.push_back(op->Clone());
    n->clobbers = clobbers;
    return n;
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    os << "\n" << prefix << "`- AsmStmt";
    if (isVolatile) os << " volatile";
    os << ": \"" << templateStr << "\"";
    if (with_type) os << "<{" << PSTR(GetType()) << "}>";
    if (!outputOperands.empty()) {
      os << "\n" << prefix << "   `- outputs:";
      for (auto& op : outputOperands) {
        os << "\n" << prefix << "      ";
        if (!op->symbolicName.empty()) os << "[" << op->symbolicName << "] ";
        os << "[" << op->expression << "] \"" << op->constraint << "\"";
      }
    }
    if (!inputOperands.empty()) {
      os << "\n" << prefix << "   `- inputs:";
      for (auto& op : inputOperands) {
        os << "\n" << prefix << "      ";
        if (!op->symbolicName.empty()) os << "[" << op->symbolicName << "] ";
        os << "[" << op->expression << "] \"" << op->constraint << "\"";
      }
    }
    if (!clobbers.empty()) {
      os << "\n" << prefix << "   `- clobbers: ";
      for (size_t i = 0; i < clobbers.size(); ++i) {
        if (i > 0) os << ", ";
        os << "\"" << clobbers[i] << "\"";
      }
    }
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, AsmStmt)
};

struct InThreadsBlock : public PredBlock,
                        public TypeIDProvider<InThreadsBlock> {
  bool async = false;
  bool outer = true;

  // Active thread count, computed by ActiveThreadsAnalysis from thread mask.
  ValueItem active_threads = GetInvalidValueItem();

  // The parallel level at which inthreads partitions threads (GROUP, GROUPx4).
  ParallelLevel inthreads_level = ParallelLevel::NONE;

  // For simple predicates like `pv == C`, the selected unit index.
  // -1 means not a simple single-unit selection.
  int64_t selected_unit_index = -1;

  const ptr<Expr> GetPred() const { return cast<Expr>(GetPredicate()); }

  bool HasActiveThreads() const { return IsValidValueItem(active_threads); }

  // Returns true when exactly one warpgroup (or warp) is selected,
  // meaning all 128 (or 32) consecutive threads in one unit are active.
  bool IsSingleUnit() const {
    if (!HasScopeThreadMask()) return false;
    auto dim = ScopeThreadDim();
    auto count = ScopeActiveThreadCount();
    if (inthreads_level == ParallelLevel::GROUPx4)
      return count == 128 && dim >= 128;
    if (inthreads_level == ParallelLevel::GROUP)
      return count == 32 && dim >= 32;
    return false;
  }

  // Returns the single warpgroup index that ALL active threads belong to,
  // or -1 if active threads span multiple warpgroups.
  int64_t ActiveWarpGroup() const {
    if (!HasScopeThreadMask()) return -1;
    int64_t wg_size = 128;
    int64_t num_wg = (ScopeThreadDim() + wg_size - 1) / wg_size;
    int64_t active_wg = -1;
    for (int64_t wg = 0; wg < num_wg; ++wg) {
      int64_t start = wg * wg_size;
      int64_t end = std::min(start + wg_size, ScopeThreadDim());
      for (int64_t i = start; i < end; ++i) {
        if (scope_thread_mask[i]) {
          if (active_wg < 0)
            active_wg = wg;
          else if (active_wg != wg)
            return -1;
          break;
        }
      }
    }
    return active_wg;
  }

  explicit InThreadsBlock(const location& l, const ptr<Expr> p,
                          const ptr<MultiNodes>& s, bool a = false,
                          bool o = true)
      : PredBlock(l, s, p), async(a), outer(o) {
    assert(p != nullptr && "missing predication.");
  }

  ptr<Node> CloneImpl() const override {
    auto copied =
        Make<InThreadsBlock>(LOC(), cast<Expr>(pred), stmts, async, outer);
    ClonePredBlockStateTo(*copied);
    copied->active_threads = active_threads;
    copied->inthreads_level = inthreads_level;
    copied->selected_unit_index = selected_unit_index;
    return copied;
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    os << "\n" << prefix << "`- InThreads Block:";
    if (async) os << " Async";
    os << "\n" << prefix << " `- Predication: " << PSTR(pred);
    if (HasScopePredicate())
      os << "\n"
         << prefix
         << " `- Scope Predicate: " << GetScopePredicate()->ToString();
    if (HasScopeThreadMask()) {
      os << "\n"
         << prefix << " `- Active Threads: " << ScopeActiveThreadCount()
         << " / " << ScopeThreadDim();
      os << " [";
      bool first = true;
      for (int64_t i = 0; i < ScopeThreadDim(); ++i) {
        if (scope_thread_mask[i]) {
          if (!first) os << ",";
          first = false;
          os << i;
        }
      }
      os << "]";
    }
    if (stmts) { stmts->Print(os, prefix + " ", with_type); }
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(PredBlock, InThreadsBlock)
};

struct WhileBlock : public PredBlock, public TypeIDProvider<WhileBlock> {
  explicit WhileBlock(const location& l, const ptr<Expr> p,
                      const ptr<MultiNodes>& s)
      : PredBlock(l, s, p) {
    assert(p != nullptr && "predication is requried.");
  }

  const ptr<Expr> GetPred() const { return cast<Expr>(GetPredicate()); }

  ptr<Node> CloneImpl() const override {
    auto copied = Make<WhileBlock>(LOC(), cast<Expr>(pred), stmts);
    ClonePredBlockStateTo(*copied);
    return copied;
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    os << "\n" << prefix << "`- While Block:";
    os << "\n" << prefix << " `- Predication: " << PSTR(pred);
    if (HasScopePredicate())
      os << "\n"
         << prefix
         << " `- Scope Predicate: " << GetScopePredicate()->ToString();
    if (stmts) { stmts->Print(os, prefix + " ", with_type); }
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(PredBlock, WhileBlock)
};

struct FunctionDecl : public Node, public TypeIDProvider<FunctionDecl> {
  std::string name;
  ptr<DataType> ret_type;
  ptr<ParamList> params;

  FunctionDecl(const location& l, const ptr<DataType>& rt = nullptr,
               const ptr<ParamList>& pl = nullptr)
      : Node(l), ret_type(rt), params(pl) {}

  ptr<Node> CloneImpl() const override {
    auto n = Make<FunctionDecl>(LOC(), CloneP(ret_type), CloneP(params));
    n->name = name;
    return n;
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    os << "\n" << prefix << "Name: " << name;
    os << "\n" << prefix << "Return type: ";
    ret_type->Print(os, "", with_type);
    params->Print(os, prefix, with_type);
  }
  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, FunctionDecl)
};

struct ChoreoFunction : public Block, public TypeIDProvider<ChoreoFunction> {
  std::string name;
  FunctionDecl f_decl;

  ChoreoFunction(const location& l) : Block(l), f_decl(l) {}

  ptr<Node> CloneImpl() const override {
    auto n = Make<ChoreoFunction>(LOC());
    CloneBlockStateTo(*n);
    n->name = name;
    n->f_decl = f_decl;
    return n;
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    os << "\n" << prefix << "ChoreoFunction";
    if (with_type) os << "<{" << PSTR(GetType()) << "}>";
    f_decl.Print(os, prefix + " `- ", with_type);
    if (stmts) stmts->Print(os, prefix + " ", with_type);
  }
  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Block, ChoreoFunction)
};

struct CppSourceCode : public Node, public TypeIDProvider<CppSourceCode> {
  enum Kind { None, Host, Device, Inline };
  std::string code;
  Kind kind;

  CppSourceCode(const location& l, const std::string& c, Kind k = None)
      : Node(l), code(c), kind(k) {}

  bool IsBlock() const override { return true; }

  ptr<Node> CloneImpl() const override {
    return Make<CppSourceCode>(LOC(), code, kind);
  }

  void Print(std::ostream& os, const std::string& prefix = {},
             bool = false) const override {
    if (kind == Inline)
      os << "\n" << prefix << "`- [cpp] " << code;
    else
      os << code;
  }

  std::string GetCode() { return code; }
  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, CppSourceCode)
};

struct DeviceFunctionDecl final : public Node,
                                  public TypeIDProvider<DeviceFunctionDecl> {
  std::string name;
  ptr<DeviceDataType> ret_type;
  std::vector<ptr<DeviceDataType>> param_types;
  std::vector<std::string> attributes;
  std::string templates;

  struct DeviceTemplateParam {
    enum Kind { TYPE, VALUE, UNKNOWN } kind;
    std::string param_name;
    std::string type_name;
    std::string default_value; // for value type, the default value
    DeviceTemplateParam(const std::string& name = "", Kind k = UNKNOWN,
                        const std::string& type = "",
                        const std::string& def = "")
        : kind(k), param_name(name), type_name(type), default_value(def) {};
  };
  std::vector<DeviceTemplateParam> template_params;
  bool IsTemplated() const { return !template_params.empty(); }

  DeviceFunctionDecl(const location& l) : Node(l) {}

  ptr<Node> CloneImpl() const override {
    auto copy = Make<DeviceFunctionDecl>(LOC());
    copy->name = name;
    copy->ret_type = CloneP(ret_type);
    for (const auto& pt : param_types) {
      copy->param_types.push_back(CloneP(pt));
    }
    copy->attributes = attributes;
    for (const auto& tp : template_params) {
      copy->template_params.push_back(tp);
    }
    copy->templates = templates;
    return copy;
  }

  void Print(std::ostream& os, const std::string& = {},
             bool = false) const override {
    os << "DeviceFunction: ";
    os << name;
    os << " -> ";
    if (templates.size() > 0) os << templates << " ";
    os << PSTR(ret_type);
    os << " (";
    for (size_t i = 0; i < param_types.size(); ++i) {
      if (i > 0) os << ", ";
      os << PSTR(param_types[i]);
    }
    os << ")\n";
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Node, DeviceFunctionDecl)
};

// Top-level program structure
struct Program : public Block, public TypeIDProvider<Program> {
  Program(const location& l, const ptr<MultiNodes> ss = nullptr)
      : Block(l, ss) {
    if (!stmts) stmts = Make<MultiNodes>(l);
  }

  ptr<Node> CloneImpl() const override {
    auto copied = Make<Program>(LOC(), stmts);
    CloneBlockStateTo(*copied);
    return copied;
  }
  void Print(std::ostream& os, const std::string& prefix = {},
             bool with_type = false) const override {
    stmts->Print(os, "", with_type);
    (void)prefix;
  }

  void accept(Visitor&) override;

  __UDT_TYPE_INFO__(Block, Program)
};

inline ptr<Node> Expr::CloneImpl() const {
  if (op == Op::Cast) {
    auto ce = cast<CastExpr>(this);
    return ce->CloneImpl();
  }

  return Make<Expr>(LOC(), op, CloneP(value_c), CloneP(value_l),
                    CloneP(value_r), t, opt_vals, s);
}
inline void Expr::Print(std::ostream& os, const std::string& prefix,
                        bool with_type) const {
  if (with_type) { os << "<{" << PSTR(GetType()) << "}>"; }
  if (t == Reference) {
    if (isa<Call>(value_r))
      value_r->InlinePrint(os, prefix, with_type);
    else
      value_r->Print(os, prefix, with_type);
    return;
  }

  assert(op.GetKind() != Op::None && "must have an operand.");

  if (op == Op::DimOf || op == Op::GetIth) {
    value_l->Print(os, prefix, with_type);
    value_r->Print(os, "", with_type);
    return;
  }

  if (op == Op::Cast) {
    auto ce = cast<CastExpr>(this);
    os << "(" << ce->ToType() << ")(";
    value_r->Print(os, "", with_type);
    os << ")";
    return;
  }

  if (op == Op::ElemOf && HasNote(event_generation_at_note)) {
    value_l->Print(os, prefix, with_type);
    os << ".at(";
    value_r->Print(os, "", with_type);
    os << ")";
    return;
  }

  if (op == Op::PostInc || op == Op::PostDec) {
    os << " (";
    value_r->Print(os, "", with_type);
    os << (op == Op::PostInc ? "++" : "--") << ") ";
    return;
  }

  os << " (";
  switch (t) {
  case Unary:
    os << op << " ";
    value_r->Print(os, "", with_type);
    break;
  case Binary:
    value_l->Print(os, "", with_type);
    os << " " << op << " ";
    value_r->Print(os, "", with_type);
    break;
  case Ternary:
    value_c->Print(os, "", with_type);
    os << " ? ";
    value_l->Print(os, "", with_type);
    os << " : ";
    value_r->Print(os, "", with_type);
    break;
  default: choreo_unreachable("unhandled expression type."); break;
  }
  os << ") ";
}
//---------------------------------------------------------------------------//
// Utility Functions
//---------------------------------------------------------------------------//
inline std::optional<std::string> GetName(const Node& n) {
  if (auto id = dyn_cast<Identifier>(&n))
    return id->name;
  else if (auto exp = dyn_cast<Expr>(&n)) {
    if (auto id = exp->GetSymbol()) return id->name;
  }
  return std::nullopt;
}

inline Identifier* GetIdentifier(const Node& n) {
  if (auto id = dyn_cast<Identifier>(&n))
    return id;
  else if (auto expr = dyn_cast<Expr>(&n))
    return expr->GetSymbol().get();
  else
    return nullptr;
}

inline ptr<Identifier> GetIdentifier(const ptr<Node>& n) {
  if (auto id = dyn_cast<Identifier>(n))
    return id;
  else if (auto expr = dyn_cast<Expr>(n))
    return expr->GetSymbol();
  else
    return nullptr;
}

inline ptr<Call> GetCall(const ptr<Node>& n) {
  if (auto call = dyn_cast<Call>(n))
    return call;
  else if (auto expr = dyn_cast<Expr>(n))
    return GetCall(expr->GetReference());
  else
    return nullptr;
}

inline IntLiteral* GetIntLiteral(const Node& n) {
  if (auto il = dyn_cast<IntLiteral>(&n))
    return il;
  else if (auto expr = dyn_cast<Expr>(&n))
    return expr->GetInt().get();
  else
    return nullptr;
}

inline ptr<IntLiteral> GetIntLiteral(const ptr<Node>& n) {
  if (auto il = dyn_cast<IntLiteral>(n))
    return il;
  else if (auto expr = dyn_cast<Expr>(n))
    return expr->GetInt();
  else
    return nullptr;
}

inline bool AllConstant(const ptr<MultiValues>& mv) {
  for (auto il : mv->AllValues())
    if (!GetIntLiteral(il)) return false;

  return true;
}

inline bool HasUnrollHint(const ForeachBlock& n, int& factor) {
  factor = 0;
  if (!n.suffixs) return false;
  for (auto& v : n.suffixs->AllValues()) {
    auto attr = dyn_cast<AttributeExpr>(v);
    if (!attr || attr->AttrName() != "unroll") continue;
    if (attr->AttrValueCount() == 1) {
      auto il = GetIntLiteral(attr->AttrValueAt(0));
      if (il) factor = static_cast<int>(il->Val());
    }
    return true;
  }
  return false;
}

inline bool ContainsMMAOperationFuture(const Node& n) {
  if (auto* mma = dyn_cast<MMA>(&n)) {
    auto operation = mma->GetOperation();
    if (operation->Tag() == MMAOperation::Exec && operation->HasExecFuture())
      return true;
  }
  if (n.HasBody()) {
    if (auto body = n.GetBody()) {
      for (auto& child : body->values)
        if (ContainsMMAOperationFuture(*child)) return true;
    }
  } else if (auto* mn = dyn_cast<MultiNodes>(&n)) {
    for (auto& child : mn->values)
      if (ContainsMMAOperationFuture(*child)) return true;
  }
  return false;
}

inline bool IsSymbolOrArrayRef(const Node& n) {
  auto id = GetName(n);
  if (id.has_value()) return true;
  if (auto e = dyn_cast<Expr>(&n))
    if (e->op == Op::ElemOf) return true;
  return false;
}

inline bool IsEventGenerationAt(const Expr& n) {
  return n.op == Op::ElemOf && n.HasNote(event_generation_at_note);
}

inline bool HasVectorizationHint(const ForeachBlock& n,
                                 ptr<AST::AttributeExpr>& c) {
  if (!n.suffixs) return false;

  for (auto suffix : n.suffixs->values) {
    if (auto attr = dyn_cast<AST::AttributeExpr>(suffix)) {
      if (attr->AttrName() == "vectorize") {
        c = attr;
        return true;
      }
    }
  }
  c = nullptr;
  return false;
}

inline bool HasVectorizationHint(const ForeachBlock& n) {
  ptr<AST::AttributeExpr> c;
  return HasVectorizationHint(n, c);
}

inline bool HasAutomapHint(const ForeachBlock& n,
                           ptr<AST::AttributeExpr>& attr) {
  attr = nullptr;
  if (!n.suffixs) return false;
  for (auto suffix : n.suffixs->values) {
    if (auto a = dyn_cast<AttributeExpr>(suffix)) {
      if (a->AttrName() == "automap") {
        attr = a;
        return true;
      }
    }
  }
  return false;
}

inline bool HasAutomapHint(const ForeachBlock& n) {
  ptr<AST::AttributeExpr> attr;
  return HasAutomapHint(n, attr);
}

inline ptr<Identifier> GetAutomapParallelVar(const ForeachBlock& n) {
  ptr<AttributeExpr> attr;
  if (!HasAutomapHint(n, attr)) return nullptr;
  if (attr->AttrValueCount() == 0) return nullptr;
  return GetIdentifier(attr->AttrValueAt(0));
}

inline const ptr<Identifier> GetArrayBaseSymbol(const Expr& n) {
  assert(n.op == Op::ElemOf);
  if (auto id = dyn_cast<Identifier>(n.GetL())) return id;
  auto expr = cast<Expr>(n.GetL());
  return GetArrayBaseSymbol(*expr);
}

inline size_t GetSubScriptLevel(const Expr& n) {
  assert(n.op == Op::ElemOf);
  if (auto id = dyn_cast<Identifier>(n.GetL())) return 1;
  return 1 + GetSubScriptLevel(*cast<Expr>(n.GetL()));
}

inline ptr<Node> Ref(const ptr<Node>& n) {
  if (auto expr = dyn_cast<Expr>(n))
    if (auto r = expr->GetReference()) return r;
  return n;
}

inline std::string NodeName(const Node& n) { return n.TypeNameString(); }

// symbol reference specific expr
inline ptr<Expr> MakeIdExpr(const location& l, const std::string& n) {
  return Make<Expr>(l, Make<Identifier>(l, n));
}

// symbol reference specific expr
inline const ptr<Expr> MakeIntExpr(const location& l, int val) {
  auto e = Make<Expr>(l, Make<IntLiteral>(l, val));
  e->SetType(MakeIntegerType());
  return e;
}

inline const ptr<Expr> MakeExpr(const ptr<Node>& n) {
  if (auto e = dyn_cast<Expr>(n))
    return e;
  else {
    auto expr = Make<Expr>(n->LOC(), n);
    expr->SetType(n->GetType());
    return expr;
  }
}

inline bool IsLiteral(const Node& n) {
  return isa<IntLiteral>(&n) || isa<FloatLiteral>(&n) || isa<BoolLiteral>(&n) ||
         isa<StringLiteral>(&n) || isa<Nullptr>(&n);
}

inline ptr<ParallelBy>
MakeSimpleParallelBy(const location& l, const ptr<MultiNodes> stmts = nullptr,
                     int bv = 1) {
  auto anon_sym = SymbolTable::GetAnonPBName();
  auto pv = AST::Make<AST::Identifier>(l, anon_sym);
  pv->SetType(MakeBoundedITupleType(Shape(1, bv)));
  // elements
  auto spv = AST::Make<AST::MultiValues>(l, ", ");
  auto epv = AST::Make<AST::Identifier>(l, anon_sym + "__elem__x");
  epv->SetType(MakeBoundedIntegerType(sbe::nu(bv)));
  spv->Append(epv);

  // bound
  auto p_bound = AST::MakeIntExpr(l, bv);
  p_bound->SetType(MakeIntegerType());
  auto spv_bounds = AST::Make<AST::MultiValues>(l, ", ");
  spv_bounds->Append(p_bound->Clone());
  spv_bounds->SetType(MakeITupleType(1));

  auto pb = AST::Make<AST::ParallelBy>(l, pv, p_bound, spv, spv_bounds, stmts);
  pb->SetType(MakeBoundedIntegerType(sbe::nu(bv)));
  return pb;
}

inline const ptr<MultiValues> MakeMultiValues(const location& loc, size_t count,
                                              const ptr<Node>& v) {
  auto mv = AST::Make<AST::MultiValues>(loc);
  for (size_t i = 0; i < count; ++i) mv->Append(v->Clone());
  return mv;
}

inline const ValueList MakeValueList(const ptr<MultiValues>& mv) {
  if (!mv) choreo_unreachable("invalid multi-values.");
  ValueList vl;
  for (auto b : mv->AllValues()) {
    auto e = cast<Expr>(b);
    if (!e->Opts().HasVal()) return {};
    vl.push_back(e->Opts().GetVal());
  }
  return vl;
}

inline bool FragIsArrayElem(const ptr<AST::Expr>& e) {
  if (e->op == Op::ElemOf) return true;
  return false;
}

inline const std::string FragName(const ptr<AST::Expr>& e) {
  // `mma.store __to<T>(frag), dst` wraps the fragment operand in an explicit
  // cast. The fragment identity is the value the cast reads.
  if (isa<AST::CastExpr>(e)) return FragName(cast<AST::Expr>(e->GetR()));
  if (auto id = e->GetSymbol()) return id->name;
  if (auto ref = e->GetReference())
    if (auto ca = dyn_cast<AST::ChunkAt>(ref)) return ca->RefSymbol();
  return GetArrayBaseSymbol(*e)->name;
}

} // end of namespace AST

} // end of namespace Choreo

#endif // __CHOREO_AST_HPP__
