#ifndef __CHOREO_SYMBOLIC_EXPRESSION_HPP__
#define __CHOREO_SYMBOLIC_EXPRESSION_HPP__

#include "aux.hpp"
#include "infra_utils.hpp"
#include "opcode.hpp"
#include "options.hpp"
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>

#ifndef CHOREO_ENABLE_SBE_STATS
  #define CHOREO_ENABLE_SBE_STATS 0
#endif

// This is a light-weight integer library that support both constant and
// symbolic values. It applies:
//
//  - folding,
//  - reordering (commutative),
//  - reassociation (associative).
//
// For example,
//
//    (1 + (3 * a) * (c * 2)) + 4;
// -> ((a * 3) * (c * 2) + 1) + 4;     (reorder)
// -> (a * ((3 * c) * 2)) + (1 + 4);   (reassociate)
// -> (a * ((c * 3) * 2)) + 5;         (reorder & fold)
// -> (a * (c * (3 * 2))) + 5;         (reassociate)
// -> (a * (c * 6)) + 5;               (reorder & fold)
//
// the last expression is named as the "normalized" symbolic expression, which
// can be used for expression comparison.
//
// Limitation: risk of overflow values
//
// Note: special thanks to deepseek for initiating the code

namespace Choreo {

// requires C++17
inline Option<bool> apprx_div(OptionKind::User, "--apprx-div", "", true,
                              "Allows legacy inaccurate division patten.");

// Supported operation types
enum class OpCode {
  NONE,
  /* arithmetic */
  ADD,
  SUBTRACT,
  MULTIPLY,
  DIVIDE,
  IRES,
  POWER,
  /* logical */
  NOT,
  AND,
  OR,
  /* comparison */
  GT,
  LT,
  EQ,
  GE,
  LE,
  NE,
  /* bitwise */
  LSHIFT,
  RSHIFT,
  BIT_OR,
  BIT_AND,
  BIT_XOR,
  BIT_INV,
  /* ternary */
  SELECT,

  /* dummy */
  NUM_CODES
};

inline static bool IsArith(OpCode op) {
  switch (op) {
  case OpCode::ADD:
  case OpCode::SUBTRACT:
  case OpCode::MULTIPLY:
  case OpCode::DIVIDE:
  case OpCode::IRES:
  case OpCode::POWER: return true;
  default: break;
  }
  return false;
}

inline static bool IsLogical(OpCode op) {
  switch (op) {
  case OpCode::NOT:
  case OpCode::AND:
  case OpCode::OR: return true;
  default: break;
  }
  return false;
}

inline static bool IsCompare(OpCode op) {
  switch (op) {
  case OpCode::GT:
  case OpCode::LT:
  case OpCode::EQ:
  case OpCode::GE:
  case OpCode::LE:
  case OpCode::NE: return true;
  default: break;
  }
  return false;
}

inline static bool IsBitwise(OpCode op) {
  switch (op) {
  case OpCode::LSHIFT:
  case OpCode::RSHIFT:
  case OpCode::BIT_OR:
  case OpCode::BIT_AND:
  case OpCode::BIT_XOR:
  case OpCode::BIT_INV: return true;
  default: break;
  }
  return false;
}

inline static std::string STR(OpCode tc) {
  switch (tc) {
  case OpCode::ADD: return "+";
  case OpCode::SUBTRACT: return "-";
  case OpCode::MULTIPLY: return "*";
  case OpCode::DIVIDE: return "/";
  case OpCode::IRES: return "%";
  case OpCode::POWER: return "^";
  case OpCode::NOT: return "!";
  case OpCode::AND: return "&&";
  case OpCode::OR: return "||";
  case OpCode::GT: return ">";
  case OpCode::LT: return "<";
  case OpCode::EQ: return "==";
  case OpCode::GE: return ">=";
  case OpCode::LE: return "<=";
  case OpCode::NE: return "!=";
  case OpCode::SELECT: return "?";
  case OpCode::LSHIFT: return "<<";
  case OpCode::RSHIFT: return ">>";
  case OpCode::BIT_OR: return "|";
  case OpCode::BIT_AND: return "&";
  case OpCode::BIT_XOR: return "^";
  case OpCode::BIT_INV: return "~";
  default: choreo_unreachable("unsupported opcode");
  }
  return "";
}

inline static OpCode ToOpCode(const std::string& op) {
  if (op == "+")
    return OpCode::ADD;
  else if (op == "-")
    return OpCode::SUBTRACT;
  else if (op == "*")
    return OpCode::MULTIPLY;
  else if (op == "/")
    return OpCode::DIVIDE;
  else if (op == "%")
    return OpCode::IRES;
  else if (op == "!")
    return OpCode::NOT;
  else if (op == "&&")
    return OpCode::AND;
  else if (op == "||")
    return OpCode::OR;
  else if (op == ">")
    return OpCode::GT;
  else if (op == "<")
    return OpCode::LT;
  else if (op == ">=")
    return OpCode::GE;
  else if (op == "<=")
    return OpCode::LE;
  else if (op == "==")
    return OpCode::EQ;
  else if (op == "!=")
    return OpCode::NE;
  else if (op == "<<")
    return OpCode::LSHIFT;
  else if (op == ">>")
    return OpCode::RSHIFT;
  else if (op == "|")
    return OpCode::BIT_OR;
  else if (op == "&")
    return OpCode::BIT_AND;
  else if (op == "^")
    return OpCode::BIT_XOR;
  else if (op == "~")
    return OpCode::BIT_INV;
  else
    choreo_unreachable("operation '" + op + "' is not supported.");
  return OpCode::NONE;
}

inline static OpCode ToOpCode(const Opcode& op) { return ToOpCode(STR(op)); }

namespace sbe {

#if CHOREO_ENABLE_SBE_STATS
struct SBEStats {
  uint64_t expression_created = 0;
  uint64_t symbolic_value_created = 0;
  uint64_t unary_operation_created = 0;
  uint64_t binary_operation_created = 0;
  uint64_t ternary_operation_created = 0;
  uint64_t normalize_calls = 0;
  uint64_t normalize_iterations = 0;
  uint64_t hash_calls = 0;
};

class SBEProfiler {
public:
  static SBEProfiler& Get() {
    static SBEProfiler profiler;
    return profiler;
  }

  void Reset() { stats = {}; }
  SBEStats Snapshot() const { return stats; }

public:
  SBEStats stats;
};

  #define CHOREO_SBE_STATS_INC(field)                                          \
    ++::Choreo::sbe::SBEProfiler::Get().stats.field
#else
struct SBEStats {};
class SBEProfiler {
public:
  static SBEProfiler& Get() {
    static SBEProfiler profiler;
    return profiler;
  }
  void Reset() {}
  SBEStats Snapshot() const { return {}; }
};
  #define CHOREO_SBE_STATS_INC(field) ((void)0)
#endif

inline size_t HashCombine(size_t seed, size_t value) {
  seed ^= value + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
  return seed;
}

inline static int64_t gcd(int64_t a, int64_t b) {
  while (b != 0) {
    int64_t temp = b;
    b = a % b;
    a = temp;
  }
  return a;
}

inline static bool multipleof(int64_t a, int64_t b) { return gcd(a, b) == b; }
inline bool product_overflow(int64_t a, int64_t b) {
  if (a == 0 || b == 0) return false;

  const int64_t max = std::numeric_limits<int64_t>::max();
  const int64_t min = std::numeric_limits<int64_t>::min();

  // Check for overflow in a * b
  if (a > 0) {
    if (b > 0)
      return a > max / b; // Positive * Positive
    else
      return b < min / a; // Positive * Negative
  } else {
    if (b > 0)
      return a < min / b; // Negative * Positive
    else
      return b < max / a; // Negative * Negative
  }
}

// Note: Same symbol names implies same value. Therefore scoped symbols are
// required.

// Forward declarations
class SymbolicExpression;
class NumericValue;
class SymbolicValue;
class UnaryOperation;
class BinaryOperation;
class TernaryOperation;

// Operand type can be either a numeric value, symbolic value, or another
// SymbolicExpression
using Operand = ptr<SymbolicExpression>;

// forward decls
inline Operand operator+(const Operand&, const Operand&);
inline Operand operator-(const Operand&, const Operand&);
inline Operand operator*(const Operand&, const Operand&);
inline Operand operator/(const Operand&, const Operand&);
inline Operand operator%(const Operand&, const Operand&);
// Operands comparison
// Note: Operand are partially ordered. Use it carefully.
//       - oc_lt(a, b) == false, it does not always mean 'a >= b',
//       - oc_lt(a, b) == true, 'a' must be strictly less than 'b'.
inline Operand oc_lt(const Operand&, const Operand&);
inline Operand oc_gt(const Operand&, const Operand&);
inline Operand oc_le(const Operand&, const Operand&);
inline Operand oc_ge(const Operand&, const Operand&);
inline Operand oc_eq(const Operand&, const Operand&);
inline Operand oc_ne(const Operand&, const Operand&);
inline int Compare(const SymbolicExpression&, const SymbolicExpression&);
inline bool operator<(const SymbolicExpression&, const SymbolicExpression&);
inline Operand nil();
inline Operand nu(int64_t);
inline Operand bl(bool);
inline Operand sym(const std::string& name);
inline Operand uop(OpCode, const Operand&);
inline Operand bop(OpCode, const Operand&, const Operand&);
inline Operand sel(const Operand&, const Operand&, const Operand&);

inline static int64_t IsCommutative(OpCode op) {
  if (IsArith(op)) {
    switch (op) {
    case OpCode::ADD:
    case OpCode::MULTIPLY: return true;
    case OpCode::SUBTRACT:
    case OpCode::DIVIDE:
    case OpCode::IRES:
    case OpCode::POWER: return false;
    default: choreo_unreachable("unsupported opcode");
    }
  }
  return false;
}

inline static int64_t IsAssociative(OpCode op) {
  if (IsArith(op)) {
    switch (op) {
    case OpCode::ADD:
    case OpCode::MULTIPLY: return true;
    case OpCode::SUBTRACT:
    case OpCode::DIVIDE:
    case OpCode::IRES:
    case OpCode::POWER: return false;
    default: choreo_unreachable("unsupported opcode");
    }
  }
  return false;
}

class SymbolicExpression
    : public std::enable_shared_from_this<SymbolicExpression> {
public:
  virtual ~SymbolicExpression() = default;
  virtual const std::string ToString(const std::string& = "") const = 0;
  virtual bool IsNumeric() const = 0;
  virtual bool IsBoolean() const = 0;
  virtual bool IsSymbolic() const = 0;
  virtual size_t Hash() const = 0;
  virtual bool operator==(const SymbolicExpression&) const = 0;
  // Highest-ranked symbol name inside this subtree. It is only used to
  // canonicalize the operands of commutative operators. Nodes prime it from
  // their children when constructed, so comparisons never walk a subtree.
  virtual std::string HighRank() const { return {}; }
  virtual bool IsLeaf() const = 0;
  virtual bool Computable() const = 0;
  virtual void
  Apply(const std::function<void(const SymbolicExpression*)>& func) {
    func(this);
  }

  // Shared owner of this node, or null for a stack-allocated temporary (the
  // compiler builds every expression with make_shared). Fold() uses it to
  // return the node itself when folding changes nothing, which keeps the
  // rewriter from allocating a structurally identical copy per query.
  Operand sharedSelf() const {
    return const_cast<SymbolicExpression*>(this)->weak_from_this().lock();
  }

public:
  virtual Operand Clone() const = 0;
  virtual Operand Fold() const = 0;
  virtual Operand Reorder() const = 0;
  virtual Operand Normalize() const = 0;
  virtual Operand Reassociate() const = 0;

protected:
  static uint64_t getMutationEpoch() { return mutation_epoch; }
  static void recordMutation() { ++mutation_epoch; }

private:
  // Numeric leaves can be shared by unrelated expression trees. A global
  // epoch invalidates their caches in O(1) without walking the subtree or
  // maintaining parent links. Normal compiler queries do not mutate leaves.
  inline static uint64_t mutation_epoch = 0;

public:
  // for runtime type disambiguation
  __UDT_TYPE_INFO_BASE__(notype)
};

class HashedExpression : public SymbolicExpression {
public:
  void refreshCaches() const {
    auto epoch = getMutationEpoch();
    if (cache_epoch == epoch) return;
    hash_cached = false;
    invalidateDerivedCaches();
    cache_epoch = epoch;
  }

protected:
  virtual void invalidateDerivedCaches() const {}

  template <typename Fn>
  size_t GetOrComputeHash(Fn&& fn) const {
    refreshCaches();
    if (hash_cached) return hash_value;
    hash_value = fn();
    hash_cached = true;
    return hash_value;
  }

private:
  mutable uint64_t cache_epoch = getMutationEpoch();
  mutable bool hash_cached = false;
  mutable size_t hash_value = 0;
};

inline static std::string STR(const SymbolicExpression& se) {
  return se.ToString();
}

inline static std::string PSTR(SymbolicExpression* pse) {
  return pse->ToString();
}

inline static std::string PSTR(const ptr<SymbolicExpression>& pse) {
  return pse->ToString();
}

class InvalidValue : public SymbolicExpression,
                     public TypeIDProvider<InvalidValue> {
public:
  InvalidValue() { CHOREO_SBE_STATS_INC(expression_created); }
  const std::string ToString(const std::string& = "") const override {
    return "nil";
  }
  size_t Hash() const override { return std::hash<int64_t>{}(-1LL); }

  bool IsNumeric() const override { return false; }
  bool IsBoolean() const override { return false; }
  bool IsSymbolic() const override { return false; }
  bool Computable() const override { return false; }

  bool operator==(const SymbolicExpression& op) const override {
    return isa<InvalidValue>(&op);
  }

public:
  bool IsLeaf() const override { return true; }
  Operand Clone() const override { return nil(); };
  Operand Fold() const override {
    if (auto self = sharedSelf()) return self;
    return Clone();
  }
  Operand Reorder() const override { return Clone(); };
  Operand Normalize() const override { return Clone(); };
  Operand Reassociate() const override { return Clone(); };

public:
  __UDT_TYPE_INFO__(SymbolicExpression, InvalidValue)
};

class NumericValue : public SymbolicExpression,
                     public TypeIDProvider<NumericValue> {
public:
  NumericValue(int64_t value) : value(value) {
    CHOREO_SBE_STATS_INC(expression_created);
  }

  const std::string ToString(const std::string& suffix = "") const override {
    return std::to_string(value) + suffix;
  }
  int64_t Value() const { return value; }
  void SetValue(int64_t v) {
    if (value == v) return;
    value = v;
    recordMutation();
  }
  size_t Hash() const override { return std::hash<int64_t>{}(Value()); }

  bool IsNumeric() const override { return true; }
  bool IsBoolean() const override { return false; }
  bool IsSymbolic() const override { return false; }
  bool Computable() const override { return true; }

  bool operator==(const SymbolicExpression& op) const override {
    if (auto nv = dyn_cast<NumericValue>(&op)) return nv->value == value;
    return false;
  }

public:
  bool IsLeaf() const override { return true; }
  Operand Clone() const override { return nu(value); };
  Operand Fold() const override { return Clone(); }
  Operand Reorder() const override { return Clone(); };
  Operand Normalize() const override { return Clone(); };
  Operand Reassociate() const override { return Clone(); };

private:
  int64_t value;

public:
  __UDT_TYPE_INFO__(SymbolicExpression, NumericValue)
};

class BooleanValue : public SymbolicExpression,
                     public TypeIDProvider<BooleanValue> {
public:
  BooleanValue(bool value) : value(value) {
    CHOREO_SBE_STATS_INC(expression_created);
  }

  const std::string ToString(const std::string& = "") const override {
    return (value) ? "true" : "false";
  }
  bool Value() const { return value; }
  size_t Hash() const override { return std::hash<bool>{}(Value()); }

  bool IsTrue() const { return value == true; }
  bool IsFalse() const { return value == false; }

  bool IsNumeric() const override { return false; }
  bool IsBoolean() const override { return true; }
  bool IsSymbolic() const override { return false; }
  bool Computable() const override { return true; }

  bool operator==(const SymbolicExpression& op) const override {
    if (auto nv = dyn_cast<BooleanValue>(&op)) return nv->value == value;
    return false;
  }

public:
  bool IsLeaf() const override { return true; }
  Operand Clone() const override { return bl(value); };
  Operand Fold() const override { return Clone(); }
  Operand Reorder() const override { return Clone(); };
  Operand Normalize() const override { return Clone(); };
  Operand Reassociate() const override { return Clone(); };

private:
  bool value;

public:
  __UDT_TYPE_INFO__(SymbolicExpression, BooleanValue)
};

class SymbolicValue : public SymbolicExpression,
                      public TypeIDProvider<SymbolicValue> {
public:
  SymbolicValue(const std::string& name) : symbol(name) {
    CHOREO_SBE_STATS_INC(expression_created);
    CHOREO_SBE_STATS_INC(symbolic_value_created);
  }

  const std::string ToString(const std::string& = "") const override {
    return symbol;
  }

  bool IsNumeric() const override { return false; }
  bool IsBoolean() const override { return false; }
  bool IsSymbolic() const override { return true; }
  bool Computable() const override { return true; }

  bool operator==(const SymbolicExpression& op) const override {
    if (auto sv = dyn_cast<SymbolicValue>(&op)) return sv->symbol == symbol;
    return false;
  }

  const std::string Value() const { return symbol; }
  std::string HighRank() const override { return symbol; }
  size_t Hash() const override { return std::hash<std::string>{}(Value()); }

public:
  bool IsLeaf() const override { return true; }
  Operand Clone() const override { return sym(symbol); }
  Operand Fold() const override {
    if (auto self = sharedSelf()) return self;
    return Clone();
  }
  Operand Reorder() const override { return Clone(); };
  Operand Normalize() const override { return Clone(); };
  Operand Reassociate() const override { return Clone(); };

private:
  std::string symbol;

public:
  __UDT_TYPE_INFO__(SymbolicExpression, SymbolicValue)
};

// True when a rewrite left an operand unchanged: either the very same node,
// or an equal leaf. Mutable leaves (numbers, booleans) are cloned by Fold() so
// a folded result keeps its snapshot value after SetValue(), hence the leaf
// comparison. Compound nodes are only ever reused by identity.
inline bool SameNode(const Operand& folded, const Operand& original) {
  if (folded.get() == original.get()) return true;
  if (!folded || !original) return false;
  if (!folded->IsLeaf() || !original->IsLeaf()) return false;
  return *folded == *original;
}

class UnaryOperation : public HashedExpression,
                       public TypeIDProvider<UnaryOperation> {
private:
  OpCode op;
  Operand oprd;
  // Reorder()/Reassociate() are Clone(); cache the pure results so repeated
  // queries on a shared node do not re-expand its subtree.
  mutable Operand reorder_cache = nullptr;
  mutable Operand reassoc_cache = nullptr;

  void invalidateDerivedCaches() const override {
    reorder_cache.reset();
    reassoc_cache.reset();
  }

public:
  UnaryOperation(OpCode op, const Operand& o) : op(op), oprd(o) {
    CHOREO_SBE_STATS_INC(expression_created);
    CHOREO_SBE_STATS_INC(unary_operation_created);
  }

  const std::string ToString(const std::string& suffix = "") const override {
    return STR(op) + oprd->ToString(suffix);
  }

  bool IsNumeric() const override { return oprd->IsNumeric(); }
  bool IsBoolean() const override { return false; }
  bool IsSymbolic() const override { return oprd->IsSymbolic(); }
  bool Computable() const override { return oprd->Computable(); }

  bool operator==(const SymbolicExpression& expr) const override {
    if (auto se = dyn_cast<UnaryOperation>(&expr))
      if (se->op == op && (*se->oprd == *oprd)) return true;
    return false;
  }

  size_t Hash() const override {
    CHOREO_SBE_STATS_INC(hash_calls);
    return GetOrComputeHash([&]() {
      size_t seed = std::hash<int>{}(static_cast<int>(op));
      seed = HashCombine(seed, oprd->Hash());
      return seed;
    });
  }

public:
  bool IsLeaf() const override { return false; }
  const Operand GetOperand() const { return oprd; }
  OpCode GetOpCode() const { return op; }

  Operand Clone() const override {
    return std::make_shared<UnaryOperation>(op, oprd->Clone());
  }

  Operand Fold() const override {
    auto simplified = oprd->Fold();
    // If both operands are numeric, compute the result
    if (auto nv = dyn_cast<NumericValue>(simplified)) {
      if (op == OpCode::BIT_INV) return nu(~nv->Value());
    } else if (auto bv = dyn_cast<BooleanValue>(simplified)) {
      if (op == OpCode::NOT) return bl(!bv->Value());
    } else if (auto bo = dyn_cast<BinaryOperation>(simplified)) {
    }
    if (simplified.get() == oprd.get())
      if (auto self = sharedSelf()) return self;
    return std::make_shared<UnaryOperation>(op, simplified);
  }

  Operand Normalize() const override {
    auto simplified = oprd->Normalize();
    // If both operands are numeric, compute the result
    if (auto nv = dyn_cast<NumericValue>(simplified)) {
      if (op == OpCode::BIT_INV) return nu(~(nv->Value()));
    } else if (auto bv = dyn_cast<BooleanValue>(simplified)) {
      if (op == OpCode::NOT) return bl(!bv->Value());
    }
    return std::make_shared<UnaryOperation>(op, simplified);
  }

  Operand Reassociate() const override {
    refreshCaches();
    if (!reassoc_cache) reassoc_cache = Clone();
    return reassoc_cache;
  }
  Operand Reorder() const override {
    refreshCaches();
    if (!reorder_cache) reorder_cache = Clone();
    return reorder_cache;
  }

public:
  __UDT_TYPE_INFO__(SymbolicExpression, UnaryOperation)
};

class BinaryOperation : public HashedExpression,
                        public TypeIDProvider<BinaryOperation> {
private:
  OpCode op;
  Operand left;
  Operand right;
  mutable Operand normalized_cache = nullptr;
  // Memoize Fold() between numeric mutations to avoid repeatedly rebuilding
  // the same folded tree from Compare()/GetHighRankString().
  mutable Operand fold_cache = nullptr;
  // Reorder()/Reassociate() rebuild the whole subtree. Both are pure, so their
  // results can be reused for every query on the same node; without this the
  // consumers rebuild (and on shared subexpressions re-expand) the tree once
  // per node, which is what made Normalize() quadratic/exponential.
  mutable Operand reorder_cache = nullptr;
  mutable Operand reassoc_cache = nullptr;
  // Fold()/Reorder() found nothing to change and returned the node itself.
  // The node is deliberately not stored in the cache: that would keep a
  // shared_ptr to itself alive.
  mutable bool fold_self = false;
  mutable bool reorder_self = false;
  mutable bool reassoc_self = false;

  void invalidateDerivedCaches() const override {
    normalized_cache.reset();
    fold_cache.reset();
    reorder_cache.reset();
    reassoc_cache.reset();
    fold_self = false;
    reorder_self = false;
    reassoc_self = false;
    high_rank_cache_valid = false;
  }

public:
  BinaryOperation(OpCode o, const Operand& l, const Operand& r)
      : op(o), left(l), right(r) {
    CHOREO_SBE_STATS_INC(expression_created);
    CHOREO_SBE_STATS_INC(binary_operation_created);
    // always turn subtract to add to enable association
    if (op == OpCode::SUBTRACT && right->IsNumeric()) {
      // simplify single value
      if (auto rn = dyn_cast<NumericValue>(r)) {
        op = OpCode::ADD;
        right = nu(-rn->Value());
      }
    }
    // Prime the ordering key from the children: the nodes Fold() builds are
    // constructed from already folded operands, so this is the same rank the
    // historical (fold-based) GetHighRankString() produced, without folding.
    const auto lr = left->HighRank();
    const auto rr = right->HighRank();
    high_rank_cache = (lr > rr) ? lr : rr;
    high_rank_cache_valid = true;
  }

  const std::string ToString(const std::string& suffix = "") const override {
    if (op == OpCode::ADD && IsSimpleNumeric(right)) {
      int64_t v = cast<NumericValue>(right)->Value();
      if (v < 0)
        return "(" + left->ToString(suffix) + " - " + std::to_string(-v) + ")";
    }

    return "(" + left->ToString(suffix) + " " + STR(op) + " " +
           right->ToString(suffix) + ")";
  }

  bool IsNumeric() const override {
    return left->IsNumeric() && right->IsNumeric();
  }
  bool IsSimpleNumeric(const Operand& oprd) const {
    return isa<NumericValue>(oprd);
  }
  bool IsBoolean() const override { return false; }
  bool IsSymbolic() const override {
    return left->IsSymbolic() || right->IsSymbolic();
  }
  bool Computable() const override {
    return left->Computable() && right->Computable();
  }

  bool operator==(const SymbolicExpression& expr) const override {
    if (this == &expr) return true;
    if (Hash() != expr.Hash()) return false;
    if (auto se = dyn_cast<BinaryOperation>(&expr))
      if (se->op == op && (*se->left == *left) && (*se->right == *right))
        return true;
    return false;
  }

  size_t Hash() const override {
    CHOREO_SBE_STATS_INC(hash_calls);
    return GetOrComputeHash([&]() {
      size_t seed = std::hash<int>{}(static_cast<int>(op));
      seed = HashCombine(seed, left->Hash());
      seed = HashCombine(seed, right->Hash());
      return seed;
    });
  }

public:
  bool IsLeaf() const override { return false; }
  const Operand GetLeft() const { return left; }
  const Operand GetRight() const { return right; }
  OpCode GetOpCode() const { return op; }

  // Memoized GetHighRankString() result, invalidated on numeric mutations.
  mutable std::string high_rank_cache;
  mutable bool high_rank_cache_valid = false;

  // Highest-ranked symbol name in the folded subtree; kept identical to the
  // historical GetHighRankString() so the canonical order (and the fixpoint
  // Normalize() converges to) does not change. The result is cached per node,
  // and Reorder()/Reassociate() results are cached too, so repeated
  // comparisons are O(1).
  std::string HighRank() const override {
    refreshCaches();
    if (high_rank_cache_valid) return high_rank_cache;
    std::string hrs;
    // Symbolic leaves report their name, compound nodes their own rank, and
    // every other kind contributes nothing -- the same set the historical
    // GetHighRankString() walked.
    auto consider = [&hrs](const Operand& o) {
      const auto v = o->HighRank();
      hrs = (hrs > v) ? hrs : v;
    };
    consider(left->Fold());
    consider(right->Fold());
    high_rank_cache = hrs;
    high_rank_cache_valid = true;
    return high_rank_cache;
  }

  Operand Clone() const override {
    return std::make_shared<BinaryOperation>(op, left->Clone(), right->Clone());
  }

  Operand Fold() const override {
    refreshCaches();
    if (fold_cache) return fold_cache;
    if (fold_self) return sharedSelf();
    auto folded = FoldImpl();
    if (folded.get() == static_cast<const SymbolicExpression*>(this))
      fold_self = true;
    else
      fold_cache = folded;
    return folded;
  }

private:
  Operand FoldImpl() const {
    // handle comparison
    if (IsCompare(op)) {
      // Boolean equality is logical; booleans have no arithmetic.
      auto lf = left->Fold();
      auto rf = right->Fold();
      if (auto lb = dyn_cast<BooleanValue>(lf))
        if (auto rb = dyn_cast<BooleanValue>(rf)) {
          switch (op) {
          case OpCode::EQ: return bl(lb->Value() == rb->Value());
          case OpCode::NE: return bl(lb->Value() != rb->Value());
          default: break;
          }
        }
      if (auto nu = dyn_cast<NumericValue>((left - right)->Normalize())) {
        switch (op) {
        case OpCode::GT:
          if (nu->Value() > 0)
            return bl(true);
          else
            return bl(false);
        case OpCode::LT:
          if (nu->Value() < 0)
            return bl(true);
          else
            return bl(false);
        case OpCode::EQ:
          if (nu->Value() == 0)
            return bl(true);
          else
            return bl(false);
        case OpCode::GE:
          if (nu->Value() >= 0)
            return bl(true);
          else
            return bl(false);
        case OpCode::LE:
          if (nu->Value() <= 0)
            return bl(true);
          else
            return bl(false);
        case OpCode::NE:
          if (nu->Value() == 0)
            return bl(false);
          else
            return bl(true);
        default: choreo_unreachable("unsupported comparison.");
        }
      }
      // else no simpilification
    }

    auto simplifiedLeft = left->Fold();
    auto simplifiedRight = right->Fold();

    // If both operands are numeric, compute the result
    if (isa<NumericValue>(simplifiedLeft) &&
        isa<NumericValue>(simplifiedRight)) {
      auto lnv = cast<NumericValue>(simplifiedLeft);
      auto rnv = cast<NumericValue>(simplifiedRight);
      int64_t leftVal = lnv->Value();
      int64_t rightVal = rnv->Value();

      switch (op) {
      case OpCode::ADD: return nu(leftVal + rightVal);
      case OpCode::SUBTRACT: return nu(leftVal - rightVal);
      case OpCode::MULTIPLY: return nu(leftVal * rightVal);
      case OpCode::DIVIDE: {
        if (rightVal == 0) choreo_unreachable("Division by zero");
        return nu(leftVal / rightVal);
      }
      case OpCode::IRES:
        if (rightVal == 0) choreo_unreachable("Division by zero");
        return nu(leftVal % rightVal);
      case OpCode::POWER: return nu(std::pow(leftVal, rightVal));
      case OpCode::LSHIFT: return nu(leftVal << rightVal);
      case OpCode::RSHIFT: return nu(leftVal >> rightVal);
      case OpCode::BIT_AND: return nu(leftVal & rightVal);
      case OpCode::BIT_OR: return nu(leftVal | rightVal);
      case OpCode::BIT_XOR: return nu(leftVal ^ rightVal);
      default: choreo_unreachable("Unknown operation");
      }
    } else if (isa<BooleanValue>(simplifiedLeft) &&
               isa<BooleanValue>(simplifiedRight)) {
      auto lnv = cast<BooleanValue>(simplifiedLeft);
      auto rnv = cast<BooleanValue>(simplifiedRight);
      bool leftVal = lnv->Value();
      bool rightVal = rnv->Value();
      switch (op) {
      case OpCode::AND: return bl(leftVal && rightVal);
      case OpCode::OR: return bl(leftVal || rightVal);
      default: choreo_unreachable("Unknown operation");
      }
    }

    auto lnv = dyn_cast<NumericValue>(simplifiedLeft);
    auto rnv = dyn_cast<NumericValue>(simplifiedRight);
    auto lbv = dyn_cast<BooleanValue>(simplifiedLeft);
    auto rbv = dyn_cast<BooleanValue>(simplifiedRight);
    // Handle special simplification cases
    // x + 0 = x, 0 + x = x
    if (op == OpCode::ADD) {
      if (rnv && (rnv->Value() == 0)) return simplifiedLeft;
      if (lnv && (lnv->Value() == 0)) return simplifiedRight;
    }
    // x - 0 = x
    else if (op == OpCode::SUBTRACT) {
      if (rnv && (rnv->Value() == 0)) return simplifiedLeft;
    }
    // x * 0 = 0, 0 * x = 0
    else if (op == OpCode::MULTIPLY) {
      if ((lnv && (lnv->Value() == 0)) || (rnv && (rnv->Value() == 0)))
        return nu(0);
      // x * 1 = x, 1 * x = x
      if (rnv && (rnv->Value() == 1)) return simplifiedLeft;
      if (lnv && (lnv->Value() == 1)) return simplifiedRight;
    }
    // x / x = 1, x / 1 = x, 0 / x = 0
    else if (op == OpCode::DIVIDE) {
      if (*simplifiedLeft == *simplifiedRight) return nu(1);
      if (rnv && (rnv->Value() == 1)) return simplifiedLeft;
      if (lnv && (lnv->Value() == 0)) return nu(0);
    }
    // x % x = 0 , x % 1 = 0, 0 % x = 0
    else if (op == OpCode::IRES) {
      if (*simplifiedLeft == *simplifiedRight) return nu(0);
      if (rnv && (rnv->Value() == 1)) return nu(0);
      if (lnv && (lnv->Value() == 0)) return nu(0);
    }
    // x^1 = x, 1^x = 1
    else if (op == OpCode::POWER) {
      if (rnv && (rnv->Value() == 1)) return simplifiedLeft;
      if (lnv && (lnv->Value() == 1)) return nu(1);
    }
    // x&&false = false, false&&x = false, x&&true = x, true&&x = x
    else if (op == OpCode::AND) {
      if ((rbv && !rbv->Value()) || (lbv && !lbv->Value())) return bl(false);
      if (rbv && rbv->Value()) return simplifiedLeft;
      if (lbv && lbv->Value()) return simplifiedRight;
    }
    // x||true = true, true||x = true, x||false = x, false||x = x
    else if (op == OpCode::OR) {
      if ((rbv && rbv->Value()) || (lbv && lbv->Value())) return bl(true);
      if (rbv && !rbv->Value()) return simplifiedLeft;
      if (lbv && !lbv->Value()) return simplifiedRight;
    }

    // x - x = 0
    if (op == OpCode::SUBTRACT && *simplifiedLeft == *simplifiedRight)
      return sbe::nu(0);

    // Nothing changed: reuse this node instead of allocating a copy.
    if (SameNode(simplifiedLeft, left) && SameNode(simplifiedRight, right))
      if (auto self = sharedSelf()) return self;

    // If no simplification possible, return a new binary operation
    return std::make_shared<BinaryOperation>(op, simplifiedLeft,
                                             simplifiedRight);
  }

public:
  Operand Normalize() const override {
    CHOREO_SBE_STATS_INC(normalize_calls);
    refreshCaches();
    if (normalized_cache) return normalized_cache;

    Operand expr = std::make_shared<BinaryOperation>(op, left, right);
    while (true) {
      CHOREO_SBE_STATS_INC(normalize_iterations);
      auto new_expr = expr->Reorder()->Fold()->Reassociate()->Fold();
      if (*new_expr == *expr) {
        normalized_cache = new_expr;
        return normalized_cache;
      }
      expr = new_expr;
    }
    choreo_unreachable("unexpected flow.");
    return nullptr;
  }

  Operand Reassociate() const override {
    refreshCaches();
    if (reassoc_cache) return reassoc_cache;
    if (reassoc_self) return sharedSelf();
    auto reassociated = ReassociateImpl();
    if (reassociated.get() == static_cast<const SymbolicExpression*>(this))
      reassoc_self = true;
    else
      reassoc_cache = reassociated;
    return reassociated;
  }

  // Rebuilds the node with `l`/`r`, unless they are the current operands: the
  // rewriter then hands back the node itself so Normalize()'s fixpoint check
  // succeeds on pointer identity instead of walking both trees.
  Operand ReuseIfUnchanged(const Operand& l, const Operand& r) const {
    if (SameNode(l, left) && SameNode(r, right))
      if (auto self = sharedSelf()) return self;
    return std::make_shared<BinaryOperation>(op, l, r);
  }

private:
  // Rebuild `node`'s spine with its left-most operand removed. Returns the
  // rebuilt subtree (nullptr when the shape does not match) and reports the
  // removed operand through `removed`. Unlike the old in-place rotation this
  // never mutates a node, so the result can be cached and shared.
  static Operand RemoveLeftMost(const Operand& node, OpCode opc,
                                Operand& removed) {
    auto b = dyn_cast<BinaryOperation>(node);
    if (!b || b->op != opc) return nullptr;
    if (b->left->IsLeaf()) {
      removed = b->left;
      return b->right;
    }
    Operand sub;
    auto nl = RemoveLeftMost(b->left, opc, sub);
    if (!nl) return nullptr;
    removed = sub;
    return std::make_shared<BinaryOperation>(opc, nl, b->right);
  }

  // Mirror of RemoveLeftMost for the right-most operand.
  static Operand RemoveRightMost(const Operand& node, OpCode opc,
                                 Operand& removed) {
    auto b = dyn_cast<BinaryOperation>(node);
    if (!b || b->op != opc) return nullptr;
    if (b->right->IsLeaf()) {
      removed = b->right;
      return b->left;
    }
    Operand sub;
    auto nr = RemoveRightMost(b->right, opc, sub);
    if (!nr) return nullptr;
    removed = sub;
    return std::make_shared<BinaryOperation>(opc, b->left, nr);
  }

  // Rebuild `node`'s spine with its left-most operand replaced by `repl`,
  // reporting the replaced operand through `old`.
  static Operand
  ReplaceLeftMost(const Operand& node, OpCode opc,
                  const std::function<Operand(const Operand&)>& repl,
                  Operand& old) {
    auto b = dyn_cast<BinaryOperation>(node);
    if (!b || b->op != opc) return nullptr;
    if (b->left->IsLeaf()) {
      old = b->left;
      return std::make_shared<BinaryOperation>(opc, repl(old), b->right);
    }
    Operand sub;
    auto nl = ReplaceLeftMost(b->left, opc, repl, sub);
    if (!nl) return nullptr;
    old = sub;
    return std::make_shared<BinaryOperation>(opc, nl, b->right);
  }

  Operand ReassociateImpl() const {
    if (left->IsLeaf() && right->IsLeaf()) return ReuseIfUnchanged(left, right);

    auto new_left = left->Reassociate();
    auto new_right = right->Reassociate();
    if (!IsAssociative(op)) return ReuseIfUnchanged(new_left, new_right);
    if (isa<TernaryOperation>(new_left) || isa<TernaryOperation>(new_right))
      return ReuseIfUnchanged(new_left, new_right);

    if (new_left->IsLeaf()) {
      // pull the left-most operand of the right branch into the left one
      Operand l;
      auto rest = RemoveLeftMost(new_right, op, l);
      if (rest && ((isa<NumericValue>(new_left) && isa<NumericValue>(l)) ||
                   (*new_left < *l))) {
        auto newl = std::make_shared<BinaryOperation>(op, new_left, l)->Fold();
        return std::make_shared<BinaryOperation>(op, newl, rest);
      }
    } else if (new_right->IsLeaf()) {
      // pull the right-most operand of the left branch into the right one
      Operand r;
      auto rest = RemoveRightMost(new_left, op, r);
      if (rest && ((isa<NumericValue>(r) && isa<NumericValue>(new_right)) ||
                   (*r < *new_right))) {
        auto newr = std::make_shared<BinaryOperation>(op, r, new_right)->Fold();
        return std::make_shared<BinaryOperation>(op, rest, newr);
      }
    } else {
      // exchange the right-most of the left branch with the left-most of the
      // right branch
      Operand r, l;
      auto rest_left = RemoveRightMost(new_left, op, r);
      if (rest_left) {
        auto new_right2 = ReplaceLeftMost(
            new_right, op,
            [&](const Operand& lm) {
              return std::make_shared<BinaryOperation>(op, r, lm)->Fold();
            },
            l);
        if (new_right2 &&
            ((isa<NumericValue>(r) && isa<NumericValue>(l)) || (*r < *l)))
          return std::make_shared<BinaryOperation>(op, rest_left, new_right2);
      }
    }

    return ReuseIfUnchanged(new_left, new_right);
  }

public:
  Operand Reorder() const override {
    refreshCaches();
    if (reorder_cache) return reorder_cache;
    if (reorder_self) return sharedSelf();
    auto reordered = ReorderImpl();
    if (reordered.get() == static_cast<const SymbolicExpression*>(this))
      reorder_self = true;
    else
      reorder_cache = reordered;
    return reordered;
  }

private:
  Operand ReorderImpl() const {
    auto l = left->Reorder();
    auto r = right->Reorder();

    if (auto lbop = dyn_cast<BinaryOperation>(l)) {
      auto a = lbop->GetLeft();
      auto b = lbop->GetRight();
      auto c = r;
      if (lbop->op == OpCode::MULTIPLY && op == OpCode::DIVIDE &&
          !IsSimpleNumeric(a) && IsSimpleNumeric(b) && IsSimpleNumeric(c)) {
        // simplify (a * b) / c
        auto bv = cast<NumericValue>(b)->Value();
        auto cv = cast<NumericValue>(c)->Value();
        auto gcd_val = gcd(bv, cv);
        if (gcd_val != 1)
          return (a * (b / nu(gcd_val))->Fold()) / (c / nu(gcd_val)->Fold());
      } else if (lbop->op == OpCode::DIVIDE && op == OpCode::DIVIDE &&
                 !IsSimpleNumeric(a) && IsSimpleNumeric(b) &&
                 IsSimpleNumeric(c)) {
        // simplify a / b / c. It is proved equals a / (b * c) when b * c does
        // not overflow
        auto bv = cast<NumericValue>(b)->Value();
        auto cv = cast<NumericValue>(c)->Value();
        if (!product_overflow(bv, cv)) return (a / nu(bv * cv))->Fold();
      }
    }

    if (auto rbop = dyn_cast<BinaryOperation>(r)) {
      auto a = l;
      auto b = rbop->GetLeft();
      auto c = rbop->right;
      if (rbop->op == OpCode::DIVIDE && op == OpCode::DIVIDE &&
          !a->IsNumeric()) {
        if (*a == *b) {
          // a / (b / c) -> c,  when a == b
          return c;
        }
      } else if (apprx_div && op == OpCode::DIVIDE &&
                 rbop->op == OpCode::MULTIPLY && isa<BinaryOperation>(b) &&
                 !a->IsNumeric()) {
        auto bbop = cast<BinaryOperation>(b);
        if (bbop->op == OpCode::DIVIDE) {
          // use option apprx_div to enable this
          // a / ((a / c) * c) -> 1,  when a == b and a > c
          if (*a == *bbop->GetLeft() && *c == *bbop->GetRight()) return nu(1);
        }
      }
    }

    if (IsCommutative(op) && (*l < *r)) std::swap(l, r);

    // Nothing moved: reuse this node instead of allocating a copy.
    if (l.get() == left.get() && r.get() == right.get())
      if (auto self = sharedSelf()) return self;

    return std::make_shared<BinaryOperation>(op, l, r);
  }

public:
  __UDT_TYPE_INFO__(SymbolicExpression, BinaryOperation)
};

class TernaryOperation : public HashedExpression,
                         public TypeIDProvider<TernaryOperation> {
private:
  OpCode op;
  Operand pred;
  Operand left;
  Operand right;
  // Memoize Fold() between numeric mutations to avoid repeatedly rebuilding
  // the same folded tree from Compare()/GetHighRankString().
  mutable Operand fold_cache = nullptr;
  // Reorder()/Reassociate() rebuild the whole subtree; cache their pure
  // results so consumers never re-expand a shared subexpression.
  mutable Operand reorder_cache = nullptr;
  mutable Operand reassoc_cache = nullptr;
  // See BinaryOperation::fold_self.
  mutable bool fold_self = false;

  void invalidateDerivedCaches() const override {
    fold_cache.reset();
    reorder_cache.reset();
    reassoc_cache.reset();
    fold_self = false;
    high_rank_cache_valid = false;
  }

public:
  TernaryOperation(OpCode op, const Operand& p, const Operand& l,
                   const Operand& r)
      : op(op), pred(p), left(l), right(r) {
    CHOREO_SBE_STATS_INC(expression_created);
    CHOREO_SBE_STATS_INC(ternary_operation_created);
    // currently only support select
    assert(op == OpCode::SELECT);
    // Prime the ordering key; the predicate has never participated in it.
    const auto lr = left->HighRank();
    const auto rr = right->HighRank();
    high_rank_cache = (lr > rr) ? lr : rr;
    high_rank_cache_valid = true;
  }

  const std::string ToString(const std::string& suffix = "") const override {
    return "(" + pred->ToString(suffix) + " " + STR(op) + " " +
           left->ToString(suffix) + " : " + right->ToString(suffix) + ")";
  }

  bool IsNumeric() const override {
    // can be optimized
    return left->IsNumeric() && right->IsNumeric();
  }
  bool IsBoolean() const override { return false; }
  bool IsSymbolic() const override {
    return pred->IsSymbolic() || left->IsSymbolic() || right->IsSymbolic();
  }
  bool Computable() const override {
    return pred->Computable() && left->Computable() && right->Computable();
  }

  bool operator==(const SymbolicExpression& expr) const override {
    if (this == &expr) return true;
    if (Hash() != expr.Hash()) return false;
    if (auto se = dyn_cast<TernaryOperation>(&expr))
      if (se->op == op && (*se->pred == *pred) && (*se->left == *left) &&
          (*se->right == *right))
        return true;
    return false;
  }

  size_t Hash() const override {
    CHOREO_SBE_STATS_INC(hash_calls);
    return GetOrComputeHash([&]() {
      size_t seed = std::hash<int>{}(static_cast<int>(op));
      seed = HashCombine(seed, pred->Hash());
      seed = HashCombine(seed, left->Hash());
      seed = HashCombine(seed, right->Hash());
      return seed;
    });
  }

public:
  bool IsLeaf() const override { return false; }
  const Operand GetPred() const { return pred; }
  const Operand GetLeft() const { return left; }
  const Operand GetRight() const { return right; }
  OpCode GetOpCode() const { return op; }

  // Memoized GetHighRankString() result, invalidated on numeric mutations.
  mutable std::string high_rank_cache;
  mutable bool high_rank_cache_valid = false;

  std::string HighRank() const override {
    refreshCaches();
    if (high_rank_cache_valid) return high_rank_cache;
    std::string hrs;
    // Symbolic leaves report their name, compound nodes their own rank, and
    // every other kind contributes nothing -- the same set the historical
    // GetHighRankString() walked.
    auto consider = [&hrs](const Operand& o) {
      const auto v = o->HighRank();
      hrs = (hrs > v) ? hrs : v;
    };
    consider(left->Fold());
    consider(right->Fold());
    high_rank_cache = hrs;
    high_rank_cache_valid = true;
    return high_rank_cache;
  }

  Operand Clone() const override {
    return std::make_shared<TernaryOperation>(op, pred->Clone(), left->Clone(),
                                              right->Clone());
  }

  Operand Fold() const override {
    refreshCaches();
    if (fold_cache) return fold_cache;
    if (fold_self) return sharedSelf();
    auto folded = FoldImpl();
    if (folded.get() == static_cast<const SymbolicExpression*>(this))
      fold_self = true;
    else
      fold_cache = folded;
    return folded;
  }

private:
  Operand FoldImpl() const {
    auto npred = pred->Fold();
    auto nl = left->Fold();
    auto nr = right->Fold();
    if (auto p = dyn_cast<BooleanValue>(npred)) {
      if (p->Value() == true)
        return left->Fold();
      else
        return right->Fold();
    }

    if (nl && nr && (*nl == *nr)) return nl;

    if (auto lbool = dyn_cast<BooleanValue>(nl)) {
      if (auto rbool = dyn_cast<BooleanValue>(nr)) {
        if (lbool->IsTrue() && rbool->IsFalse()) return npred;
        if (lbool->IsFalse() && rbool->IsTrue())
          return uop(OpCode::NOT, npred)->Normalize();
      }
    }

    if (npred && nl && (*npred == *nl)) {
      if (auto rbool = dyn_cast<BooleanValue>(nr)) {
        if (rbool->IsTrue()) return bl(true);
        if (rbool->IsFalse()) return npred;
      }
    }

    if (npred && nr && (*npred == *nr)) {
      if (auto lbool = dyn_cast<BooleanValue>(nl)) {
        if (lbool->IsTrue()) return bl(true);
        if (lbool->IsFalse()) return uop(OpCode::NOT, npred)->Normalize();
      }
    }

    if (SameNode(npred, pred) && SameNode(nl, left) && SameNode(nr, right))
      if (auto self = sharedSelf()) return self;

    return sel(npred, nl, nr);
  }

public:
  Operand Normalize() const override {
    auto npred = pred->Normalize();
    auto nleft = left->Normalize();
    auto nright = right->Normalize();
    if (auto p = dyn_cast<BooleanValue>(npred)) {
      if (p->Value() == true)
        return nleft;
      else if (p->Value() == false)
        return nright;
    }

    if (nleft && nright && (*nleft == *nright)) return nleft;

    if (auto lbool = dyn_cast<BooleanValue>(nleft)) {
      if (auto rbool = dyn_cast<BooleanValue>(nright)) {
        if (lbool->IsTrue() && rbool->IsFalse()) return npred;
        if (lbool->IsFalse() && rbool->IsTrue())
          return uop(OpCode::NOT, npred)->Normalize();
      }
    }

    if (npred && nleft && (*npred == *nleft)) {
      if (auto rbool = dyn_cast<BooleanValue>(nright)) {
        if (rbool->IsTrue()) return bl(true);
        if (rbool->IsFalse()) return npred;
      }
    }

    if (npred && nright && (*npred == *nright)) {
      if (auto lbool = dyn_cast<BooleanValue>(nleft)) {
        if (lbool->IsTrue()) return bl(true);
        if (lbool->IsFalse()) return uop(OpCode::NOT, npred)->Normalize();
      }
    }

    return sel(npred, nleft, nright);
  }

  Operand Reassociate() const override {
    refreshCaches();
    if (!reassoc_cache) reassoc_cache = Clone();
    return reassoc_cache;
  }
  Operand Reorder() const override {
    refreshCaches();
    if (!reorder_cache) reorder_cache = Clone();
    return reorder_cache;
  }

public:
  __UDT_TYPE_INFO__(SymbolicExpression, TernaryOperation)
};

namespace {

// Kept for users/tests that query the rank string directly. Nodes compute it
// lazily and cache it (see HighRank()), so this is O(1) after the first call.
inline std::string GetHighRankString(const BinaryOperation& b) {
  return b.HighRank();
}
inline std::string GetHighRankString(const TernaryOperation& t) {
  return t.HighRank();
}

} // end anonymous namespace

// 0 - equal, positive - gt, negative - lt
// Note: string follows an alphabet ordering, where 'a' > 'b'.
inline int Compare(const SymbolicExpression& lhs,
                   const SymbolicExpression& rhs) {
  // Unary values are transparent for ordering, as before.
  if (auto lu = dyn_cast<UnaryOperation>(&lhs))
    return Compare(*lu->GetOperand(), rhs);
  if (auto ru = dyn_cast<UnaryOperation>(&rhs))
    return Compare(lhs, *ru->GetOperand());

  // InvalidValue compares equal to everything, as before.
  if (isa<InvalidValue>(&lhs) || isa<InvalidValue>(&rhs)) return 0;

  // Numbers sort before everything else, and have no order among themselves.
  const bool lnum = isa<NumericValue>(&lhs);
  const bool rnum = isa<NumericValue>(&rhs);
  if (lnum || rnum) {
    if (lnum && rnum) return 0;
    return lnum ? -1 : 1;
  }
  if (isa<BooleanValue>(&lhs) && isa<BooleanValue>(&rhs)) return 0;

  // Symbols and compound expressions are ordered by the same key: a symbol by
  // its name, a compound expression by the highest-ranked symbol name in its
  // subtree. Using one shared key keeps the order consistent with the one the
  // historical Fold()-based comparison produced, which Normalize()'s fixpoint
  // loop depends on: mixing "all symbols sort first" with "compare by rank"
  // makes Reorder()/Reassociate() flip two equivalent forms forever.
  // HighRank() is primed bottom-up by the constructors, so this stays O(1)
  // even for the fresh trees Reorder()/Reassociate() build.
  auto ls = dyn_cast<SymbolicValue>(&lhs);
  auto rs = dyn_cast<SymbolicValue>(&rhs);
  const auto lkey = ls ? ls->Value() : lhs.HighRank();
  const auto rkey = rs ? rs->Value() : rhs.HighRank();
  return -lkey.compare(rkey);
}

inline bool operator<(const SymbolicExpression& lhs,
                      const SymbolicExpression& rhs) {
  return Compare(lhs, rhs) < 0;
}
inline bool operator!=(const SymbolicExpression& lhs,
                       const SymbolicExpression& rhs) {
  return !(lhs == rhs);
}
inline bool operator==(const SymbolicExpression& lhs, int rhs) {
  return lhs == NumericValue(rhs);
}
inline bool operator!=(const SymbolicExpression& lhs, int rhs) {
  return !(lhs == rhs);
}
inline bool operator==(const SymbolicExpression& lhs, const std::string& rhs) {
  return lhs == SymbolicValue(rhs);
}
inline bool operator!=(const SymbolicExpression& lhs, const std::string& rhs) {
  return !(lhs == rhs);
}

inline Operand SimplifyExpression(const Operand& expr) {
  return expr->Normalize();
}

// Additive accumulator that defers normalization to a single final pass.
// Use in loops that build up a sum across iterations -- avoids O(N^2)
// repeated normalization from operator+=.
//
//   ExprSum offset;
//   for (...) offset += vals[d] * blk[d] * strd[d];
//   auto result = offset.Get();   // normalized once
//
class ExprSum {
  Operand acc_ = nu(0);

public:
  void operator+=(const Operand& term) { acc_ = bop(OpCode::ADD, acc_, term); }
  Operand Get() const { return acc_->Normalize(); }
};

// Function to simplify an expression and return the result as a string
inline std::string
SimplifyAndPrint(const std::shared_ptr<SymbolicExpression>& expr) {
  auto simplified = expr->Normalize();
  return PSTR(simplified);
}

// Helper functions to create SymbolicExpressions
inline std::shared_ptr<SymbolicExpression> make_numeric(int64_t value) {
  return std::make_shared<NumericValue>(value);
}

inline std::shared_ptr<SymbolicExpression> make_boolean(bool value) {
  return std::make_shared<BooleanValue>(value);
}

inline Operand make_none() { return std::make_shared<InvalidValue>(); }

inline Operand make_symbolic(const std::string& name) {
  return std::make_shared<SymbolicValue>(name);
}

inline Operand make_operation(OpCode op, const Operand& oprd) {
  return std::make_shared<UnaryOperation>(op, oprd);
}

inline Operand make_operation(OpCode op, const Operand& left,
                              const Operand& right) {
  return std::make_shared<BinaryOperation>(op, left, right);
}

inline Operand make_select(const Operand& pred, const Operand& left,
                           const Operand& right) {
  return std::make_shared<TernaryOperation>(OpCode::SELECT, pred, left, right);
}

// short-cuts
inline Operand nil() { return make_none(); }

inline Operand nu(int64_t value) { return make_numeric(value); }

inline Operand bl(bool value) { return make_boolean(value); }

inline Operand sym(const std::string& name) { return make_symbolic(name); }

inline Operand uop(OpCode op, const Operand& oprd) {
  return make_operation(op, oprd);
}

inline Operand bop(OpCode op, const Operand& left, const Operand& right) {
  return make_operation(op, left, right);
}

inline Operand sel(const Operand& pred, const Operand& left,
                   const Operand& right) {
  return make_select(pred, left, right);
}

inline Operand operator+(const Operand& vi1, const Operand& vi2) {
  return bop(OpCode::ADD, vi1, vi2)->Normalize();
}

inline Operand operator-(const Operand& vi1, const Operand& vi2) {
  return bop(OpCode::SUBTRACT, vi1, vi2)->Normalize();
}

inline Operand operator*(const Operand& vi1, const Operand& vi2) {
  return bop(OpCode::MULTIPLY, vi1, vi2)->Normalize();
}

inline Operand operator/(const Operand& vi1, const Operand& vi2) {
  return bop(OpCode::DIVIDE, vi1, vi2)->Normalize();
}

inline Operand operator%(const Operand& vi1, const Operand& vi2) {
  return bop(OpCode::IRES, vi1, vi2)->Normalize();
}

inline Operand bl_or(const Operand& vi1, const Operand& vi2) {
  return bop(OpCode::OR, vi1, vi2)->Normalize();
}

inline Operand bl_and(const Operand& vi1, const Operand& vi2) {
  return bop(OpCode::AND, vi1, vi2)->Normalize();
}

inline void operator+=(Operand& vi1, const Operand& vi2) { vi1 = vi1 + vi2; }
inline void operator-=(Operand& vi1, const Operand& vi2) { vi1 = vi1 - vi2; }
inline void operator*=(Operand& vi1, const Operand& vi2) { vi1 = vi1 * vi2; }
inline void operator/=(Operand& vi1, const Operand& vi2) { vi1 = vi1 / vi2; }
inline void operator%=(Operand& vi1, const Operand& vi2) { vi1 = vi1 % vi2; }

inline Operand oc_lt(const Operand& vi1, const Operand& vi2) {
  return bop(OpCode::LT, vi1, vi2)->Normalize();
}

inline Operand oc_gt(const Operand& vi1, const Operand& vi2) {
  return bop(OpCode::GT, vi1, vi2)->Normalize();
}

inline Operand oc_ge(const Operand& vi1, const Operand& vi2) {
  return bop(OpCode::GE, vi1, vi2)->Normalize();
}

inline Operand oc_le(const Operand& vi1, const Operand& vi2) {
  return bop(OpCode::LE, vi1, vi2)->Normalize();
}

inline Operand oc_eq(const Operand& vi1, const Operand& vi2) {
  return bop(OpCode::EQ, vi1, vi2)->Normalize();
}

inline Operand oc_ne(const Operand& vi1, const Operand& vi2) {
  return bop(OpCode::NE, vi1, vi2)->Normalize();
}

inline Operand cmp(const std::string op, const Operand& vi1,
                   const Operand& vi2) {
  if (op == "==")
    return oc_eq(vi1, vi2);
  else if (op == "!=")
    return oc_ne(vi1, vi2);
  else if (op == ">=")
    return oc_ge(vi1, vi2);
  else if (op == "<=")
    return oc_le(vi1, vi2);
  else if (op == ">")
    return oc_gt(vi1, vi2);
  else if (op == "<")
    return oc_lt(vi1, vi2);
  else
    choreo_unreachable("operation '" + op + "' is not supported.");
  return nullptr;
}

inline bool clt(const Operand& vi1, const Operand& vi2) {
  if (auto v = dyn_cast<BooleanValue>(oc_lt(vi1, vi2))) return v->Value();
  return false;
}
inline bool cgt(const Operand& vi1, const Operand& vi2) {
  if (auto v = dyn_cast<BooleanValue>(oc_gt(vi1, vi2))) return v->Value();
  return false;
}
inline bool cle(const Operand& vi1, const Operand& vi2) {
  if (auto v = dyn_cast<BooleanValue>(oc_le(vi1, vi2))) return v->Value();
  return false;
}
inline bool cge(const Operand& vi1, const Operand& vi2) {
  if (auto v = dyn_cast<BooleanValue>(oc_ge(vi1, vi2))) return v->Value();
  return false;
}

inline bool ceq(const Operand& vi1, const Operand& vi2) {
  if (auto v = dyn_cast<BooleanValue>(oc_eq(vi1, vi2))) return v->Value();
  return false;
}
// may not equal
inline bool cne(const Operand& vi1, const Operand& vi2) {
  if (auto v = dyn_cast<BooleanValue>(oc_ne(vi1, vi2))) return v->Value();
  return false;
}

// must equal
inline bool must_eq(const Operand& vi1, const Operand& vi2) {
  return ceq(vi1, vi2);
}
// Boolean operands have no arithmetic, so these probes compare them logically
// when both sides fold to a boolean; numeric operands keep the (a - b) == 0
// probe.
// may be equal
inline bool may_eq(const Operand& vi1, const Operand& vi2) {
  auto lb = vi1->Normalize();
  auto rb = vi2->Normalize();
  if (lb->IsBoolean() && rb->IsBoolean()) return *lb == *rb;
  auto res = (vi1 - vi2)->Normalize();
  if (auto n = dyn_cast<NumericValue>(res)) return n->Value() == 0;
  return res->IsSymbolic();
}
// must not equal
inline bool must_ne(const Operand& vi1, const Operand& vi2) {
  auto lb = vi1->Normalize();
  auto rb = vi2->Normalize();
  if (lb->IsBoolean() && rb->IsBoolean()) return !(*lb == *rb);
  auto res = (vi1 - vi2)->Normalize();
  if (auto n = dyn_cast<NumericValue>(res)) return n->Value() != 0;
  return false;
}
// may not equal
inline bool may_ne(const Operand& vi1, const Operand& vi2) {
  auto lb = vi1->Normalize();
  auto rb = vi2->Normalize();
  if (lb->IsBoolean() && rb->IsBoolean()) return !(*lb == *rb);
  auto res = (vi1 - vi2)->Normalize();
  if (auto n = dyn_cast<NumericValue>(res)) return n->Value() != 0;
  return true;
}

inline bool is_true(const Operand& oprd) {
  if (auto b = dyn_cast<BooleanValue>(oprd))
    if (b->IsTrue()) return true;
  return false;
}
inline bool is_false(const Operand& oprd) {
  if (auto b = dyn_cast<BooleanValue>(oprd))
    if (b->IsFalse()) return true;
  return false;
}

inline bool is_pow2(const Operand& vi) {
  if (auto nv = dyn_cast<NumericValue>(vi)) {
    auto val = nv->Value();
    return val > 0 && ((val & (val - 1)) == 0);
  }
  return false;
}

template <typename T>
inline std::basic_ostream<T>& operator<<(std::basic_ostream<T>& os,
                                         const Operand& oprd) {
  if (!oprd)
    os << "nil";
  else
    os << oprd->ToString();
  return os;
}

class OperandHasher {
private:
  std::unordered_set<size_t> used_hashes;
  std::unordered_map<Operand, size_t> item2hash;
  std::unordered_map<size_t, Operand> hash2item;

public:
  size_t operator()(const Operand& oprd) {
    if (oprd == nullptr) choreo_unreachable("operand is null.");
    if (item2hash.count(oprd)) return item2hash[oprd];

    size_t content_hash = oprd->Hash();
    size_t sbe_hash =
        content_hash ^ (0x9e3779b9 + (content_hash << 6) + (content_hash >> 2));
    while (used_hashes.count(sbe_hash)) {
      if (*hash2item.at(sbe_hash) == *oprd) // existing symbolic expression
        return sbe_hash;
      ++sbe_hash; // avoid collision
    }
    used_hashes.insert(sbe_hash);
    item2hash.emplace(oprd, sbe_hash);
    hash2item.emplace(sbe_hash, oprd);
    return sbe_hash;
  }
};

} // end namespace sbe

} // end namespace Choreo

#endif //__CHOREO_SYMBOLIC_EXPRESSION_HPP__
