#ifndef __CHOREO_SYNC_PLAN_HPP__
#define __CHOREO_SYNC_PLAN_HPP__

#include "codegen_utils.hpp"
#include "parallel_level.hpp"
#include "target_utils.hpp"

namespace Choreo {

// The barrier scope at a single-instance sync site. The barrier is emitted
// after the guard closes, at the guard's scope. NONE means no barrier is
// needed (THREAD) or the target has no primitive for that scope.
inline ParallelLevel SyncBarrierScope(ParallelLevel scope) {
  if (scope == ParallelLevel::NONE || scope == ParallelLevel::THREAD)
    return ParallelLevel::NONE;
  if (!TargetHasLevel(scope) || TargetSyncPrimitive(scope) == nullptr)
    return ParallelLevel::NONE;
  return scope;
}

// Initialization: sync the threads that share the storage.
inline ParallelLevel InitSyncScope(Storage storage) {
  return SyncBarrierScope(StorageConflictScope(storage));
}

} // namespace Choreo

#endif // __CHOREO_SYNC_PLAN_HPP__
