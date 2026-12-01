#ifndef __CHOREO_VECTOR_PATTERN_HPP__
#define __CHOREO_VECTOR_PATTERN_HPP__

#include "ast.hpp"

namespace Choreo {

// Broadcast width is attached to the scalar expression itself. AST
// transformations may clone or replace nodes, so a node-keyed side table is not
// stable; notes travel with the node and its clones.
inline void SetBroadcastLanes(AST::Node& node, size_t lanes) {
  if (lanes > 1) node.AddNote("broadcast", std::to_string(lanes));
}

inline size_t GetBroadcastLanes(const AST::Node* node) {
  if (!node || !node->HasNote("broadcast")) return 0;
  return std::stoull(node->GetNote("broadcast"));
}

inline void MoveBroadcastLanes(AST::Node& from, AST::Node& to) {
  if (!from.HasNote("broadcast")) return;
  to.AddNote("broadcast", from.GetNote("broadcast"));
  from.DelNote("broadcast");
}

// Classify a vector address coordinate as a logical lane sequence or an
// arbitrary address offset. The fact is attached to the coordinate node so it
// survives cloning and rewrites between semantic analysis and code generation.
enum class VectorIndexRole {
  Logical,
  AddressOffset,
};

inline void SetVectorIndexRole(AST::Node& node, VectorIndexRole role) {
  node.AddNote("vector_index_role",
               role == VectorIndexRole::Logical ? "logical" : "address_offset");
}

inline bool IsLogicalVectorIndex(const AST::Node* node) {
  return node && node->HasNote("vector_index_role") &&
         node->GetNote("vector_index_role") == "logical";
}

} // namespace Choreo

#endif // __CHOREO_VECTOR_PATTERN_HPP__
