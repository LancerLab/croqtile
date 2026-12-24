#ifndef __CHOREO_SPANNED_OFFSET_HPP__
#define __CHOREO_SPANNED_OFFSET_HPP__

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <limits>

#include "ast.hpp"
#include "types.hpp"

namespace Choreo {

// Computes the linear element offset of a ChunkAt subview relative to its
// root spanned object. Targets share the same span-operation semantics but may
// override the per-operation hooks when a target needs different lowering.
class SpannedOffsetService {
public:
  virtual ~SpannedOffsetService() = default;

  ValueItem Compute(const AST::ChunkAt& chunk, const ValueList& base_strides,
                    size_t end_idx = std::numeric_limits<size_t>::max()) const {
    end_idx = std::min(end_idx, chunk.OpCount());

    sbe::ExprSum offset;
    ValueList cur_strd = base_strides;

    for (size_t i = 0; i < end_idx; ++i) {
      const auto& sop = chunk.OpAt(i);
      if (isa<AST::SOP::Reshape>(sop)) {
        // Reshape changes the current layout before the next operation.
        cur_strd = sop->GetBlockStrides();
        continue;
      }

      auto strd = sop->GetBlockStrides();
      if (auto indices = sop->GetIndices()) {
        const auto& vals = indices->Opts().GetVals();
        auto blk = sop->GetBlockShape();
        AppendIndexOffset(*sop, vals, strd, blk, offset);
      } else if (isa<AST::SOP::View>(sop)) {
        if (auto off_mv = sop->GetOffsets()) {
          const auto& vals = off_mv->Opts().GetVals();
          AppendViewOffset(*cast<AST::SOP::View>(sop), vals, cur_strd,
                           offset);
        }
      } else {
        choreo_unreachable("unsupported spanned operation.");
      }
      // Advance even for an offset-less View so later views use its layout.
      cur_strd = strd;
    }

    return offset.Get();
  }

protected:
  // Step values are already folded into SubSpan block strides by shape
  // inference, so the compact form avoids multiplying by the block shape again.
  virtual bool UseCompactStepOffset(const AST::SOP::SubSpan& span) const {
    return span.GetSteps() != nullptr;
  }

  virtual void AppendIndexOffset(const AST::SpannedOperation& op,
                                 const ValueList& indices,
                                 const ValueList& block_strides,
                                 const Shape& block_shape,
                                 sbe::ExprSum& offset) const {
    assert(indices.size() == block_strides.size());
    assert(block_shape.Rank() == block_strides.size());
    bool compact_step = false;
    if (auto span = dyn_cast<AST::SOP::SubSpan>(&op))
      compact_step = UseCompactStepOffset(*span);

    for (size_t dim = 0; dim < indices.size(); ++dim) {
      if (compact_step)
        offset += indices[dim] * block_strides[dim];
      else
        offset += indices[dim] * block_strides[dim] * block_shape.ValueAt(dim);
    }
  }

  // View offsets are coordinates in the source view, so they are resolved with
  // the strides before the view rather than the derived view's strides.
  virtual void AppendViewOffset(const AST::SOP::View& /*view*/,
                                const ValueList& offsets,
                                const ValueList& source_strides,
                                sbe::ExprSum& offset) const {
    assert(offsets.size() == source_strides.size());
    for (size_t dim = 0; dim < offsets.size(); ++dim)
      offset += offsets[dim] * source_strides[dim];
  }
};

inline const SpannedOffsetService& DefaultSpannedOffsetService() {
  static const SpannedOffsetService service;
  return service;
}

} // namespace Choreo

#endif // __CHOREO_SPANNED_OFFSET_HPP__
