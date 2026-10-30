# Pass Functionality Reference

A quick reference for compiler developers. For each pass this lists **what
the pass completes**, **what invariants hold afterward**, and the **key
details** you must remember -- not a step-by-step of the implementation.
See [Compilation Passes](compilation-passes.md) for the pipeline and the
`-pa` / `-sa` debugging flags.

Each pass is its own section. Currently only parallel-by filling is
described; more sections will be added as needed.

## Parallel-by Filling (`ParaByFiller`)

- **Pass name:** `pbfill`
- **Runs as part of:** `NORM` (`lib/normalize.hpp`). The `Normalizer` group
  runs `CompoundNorm`, `ParaByFiller`, `LoopNorm`, and `PredNorm` together.

### What it completes

- Assigns a concrete level to every un-annotated `parallel ... by ...`:
  the inner-most (leaf) defaults to `thread`; outer levels are inferred from
  the child's level and the nesting depth.
- Fills gaps between explicit levels so every loop sits on a complete level
  ladder for the active target.
- Fills inward to `thread` and outward to `block` (or higher), so leaves and
  roots are complete.
- Converts `parallel p by N` into the component form
  `parallel p = { p__elem__x } by [N]`.
- Marks `block` / `cluster` nodes that launch a kernel as device entries.
- Reports errors for: explicit levels the target does not support, nesting
  deeper than the target's max depth, and levels that cannot be inferred.

### Invariants after this pass

After `ParaByFiller` (i.e. after `NORM`), later passes can assume:

- Every `ParallelBy` has a concrete `ParallelLevel` (never `NONE` /
  `UNKNOWN`).
- The level tree is complete for the target: adjacent levels differ by
  exactly one depth, the root reaches the outer-most supported level
  (`block` / `cluster`), and the leaf reaches `thread`.
- Every `ParallelBy` has component sub-variables and component bounds; the
  simple `parallel p by N` form no longer exists.
- The `enforced` flag reliably distinguishes user-written levels (`true`)
  from compiler-inserted levels (`false`).
- **count vs width:** the value after `by` is the *count* (how many units at
  that level). The *width* (hardware lanes per unit) is a target property: on
  CUDA a `group` is a 32-lane warp and a `groupx4` is a 128-lane warpgroup.
  A physical `group` / `groupx4` records its fixed lane width in
  `allocated_width`; inserted levels and adaptive-width levels have
  `allocated_width == 0`. For a `thread` level inside a fixed-width group,
  `allocated_width` is that group's lane width.
- Every level present is supported by the active target (unsupported
  explicit levels already errored out).

### Key details

- The level ladder (larger depth = more inner) for the CUDA target:

  ```text
  SEQ -> CLUSTER -> BLOCK -> GROUPx4 -> GROUP -> THREAD
  ```

  `GROUPx4` exists only with the WGMMA feature; `CLUSTER` may be absent.
- When the filler materializes a missing `thread` level, its *count* is the
  enclosing group's lane width: 32 under `group`, 128 under `groupx4`.
- The physical width is tracked separately from the declared bound:
  `allocated_width` is the hardware lane width, while the bound is the active
  extent. A `thread` bound smaller than the enclosing group width is a partial
  group: the launch keeps the allocated width and masks the extra lanes with
  `if (lane < active)`. Targets whose group width is adaptive (e.g. subthreads
  per group) leave `allocated_width` at 0; the launch uses the declared bound.
- A partial group (thread count below the group's lane width) is only
  allowed for one-dimensional thread levels; multi-dimensional thread levels
  must fill the group. A `group-4` must always be a full 128-thread warpgroup.
  The HIP backend does not mask partial lanes yet, so it requires the thread
  level to equal the wavefront size.
- `DEVICE`-level parallelism requires every level to be annotated
  explicitly -- no inference is performed.
- Every inserted level is marked non-enforced (`SetEnforced(false)`); this
  is what lets codegen tell a real warp (`: group`, -> `threadIdx.x % 32`)
  from a filled placeholder (allocated width 0). See
  [Parallel Index Codegen](parallel-index-codegen.md).

### Example

```co
parallel by 64 { ... }
```

becomes, on a WGMMA-enabled CUDA target:

```text
block (count 1) -> groupx4 (count 1) -> group (count 1) -> thread (count 64)
```

And:

```co
parallel by 3 : block {
    parallel by 5 : group {
        parallel by 1 : thread { ... }
    }
}
```

becomes:

```text
block   (enforced,     count 3)   # three blocks
 groupx4 (non-enforced, count 1)   # virtual placeholder
  group  (enforced,     count 5)   # five groups, each a 32-lane warp
   thread (enforced,    count 1)   # one active lane per group
```

`by 5` is the number of groups (count), not the warp width; the width comes
from the target and is 32 lanes. `by 1` is one active thread per group: the
launch still allocates 32 lanes per group and masks lanes at or above the
active count. The `groupx4` is the only level the compiler invented.

### Debugging

```bash
./choreo -pa=NORM program.co
```

`VST_DEBUG` logging inside the pass prints each `[PB-Fill]` /
`[PB-Infer]` decision.

### Related documents

- [Compilation Passes](compilation-passes.md) -- pipeline overview and pass
  flags.
- [Parallel Index Codegen](parallel-index-codegen.md) -- how the enforced
  flag and level ladder map to `__choreo_v*` indices.
