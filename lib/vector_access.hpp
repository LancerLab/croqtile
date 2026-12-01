#ifndef __CHOREO_VECTOR_ACCESS_HPP__
#define __CHOREO_VECTOR_ACCESS_HPP__

#include <cstddef>
#include <string>

namespace Choreo {

// How an explicit-vector memory operation obtains its lane count.
enum class VectorLengthKind {
  Explicit,
  Inferred,
  LegacyInferred,
};

// Address pattern of an explicit-vector memory access.
enum class VectorAddressKind {
  Contiguous,
  Indirect,
};

// Lowering style selected for a vector-indexed legacy data access.
enum class VectorAccessStyle {
  None,
  Contiguous,
  GatherScatter,
};

struct ExplicitVectorOperandFacts {
  bool present = false;
  bool legal = false;
  bool materializable_as_one_vector = false;
  bool type_checked = false;
  size_t lanes = 0;
  size_t logical_bytes = 0;
  size_t physical_elements = 0;
  size_t vector_register_count = 0;
  size_t offset_chunks = 0;
  std::string role;
  std::string kind;
  std::string element_type;
  std::string width_class;
  std::string reason;
};

inline const char* VectorAddressKindName(VectorAddressKind kind) {
  switch (kind) {
  case VectorAddressKind::Contiguous: return "contiguous";
  case VectorAddressKind::Indirect: return "indirect";
  }
  return "unknown";
}

} // namespace Choreo

#endif // __CHOREO_VECTOR_ACCESS_HPP__
