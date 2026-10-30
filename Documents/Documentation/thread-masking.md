# Thread Masking

## SPMD and Divergence

Croqtile's `parallel-by` block creates SPMD code where all threads execute the same program. However, real kernels often require **divergent** execution -- different threads taking different code paths. Croqtile supports this through explicit and implicit masking mechanisms.

From the programming model's perspective, code is either:

- **Uniform**: All threads execute the same path.
- **Divergent**: Only a subset of threads execute a path.

## `inthreads`: Explicit Masking

The `inthreads` keyword creates a divergent code block guarded by a thread-identity predicate:

```choreo
__co__ void foo() {
  parallel p by 6 {
    // uniform code (all 6 threads)
    inthreads (p <= 2) {
      // divergent: threads 0, 1, 2 only
    }
    // uniform code (all threads synchronized here)
  }
}
```

### Semantics

- The predicate must be a comparison involving parallel variables.
- After the `inthreads` block, **all threads synchronize** before continuing.
- Only the outermost `parallel-by` variables can appear in the predicate.

### Asynchronous `inthreads`

The `.async` suffix removes the implicit synchronization, enabling MPMD (Multiple Program, Multiple Data) execution:

```choreo
parallel p by 6 {
  inthreads.async (p <= 2) {
    // path A: threads 0, 1, 2
  }
  inthreads.async (p > 2) {
    // path B: threads 3, 4, 5
  }
  sync.shared;   // explicit sync point -- both paths must complete
}
```

Without `sync.shared`, the two paths would race. Only the **outermost** `inthreads` can be declared async; inner `inthreads.async` triggers a compile error.

## Multi-Level Masking

Thread masks can involve multiple parallel levels:

```choreo
parallel p by 3, q by 4 {
  inthreads (p < 2 && q == 0) {
    // threads (0,0) and (1,0) only
  }
  inthreads (q == 1) {
    // threads (0,1), (1,1), (2,1)
  }
}
```

The predicate can combine conditions on any parallel variable using `&&` and `||`.

## Implicit Masking

Code between nested `parallel-by` levels is implicitly masked. Only one thread from the inner level executes the outer-level code:

```choreo
parallel p by 6 {
  // effectively: inthreads (q == 0)
  parallel q by 2 {
    // all p*q threads execute here
  }
  // effectively: inthreads (q == 0)
}
```

In the code outside `parallel q by 2`, only the thread with `q == 0` executes. This is because the target hardware (e.g., CUDA) physically launches `p * q` threads, but the outer-only code should run once per outer group.

*(Reference: `tests/check/illegal_inthreads.co`, `tests/gpu/check/active_threads_basic.co`)*

## Partial Groups

A one-dimensional `thread` level with a count below its group's lane width is a
partial group. The launch still allocates the full width (32 lanes for a
`group`), and only the lanes below the declared count are active:

```choreo
parallel g by 2 : group {
  parallel t by 16 : thread {
    // 16 active lanes per group; lanes 16..31 are masked
  }
}
```

Two restrictions apply:

- Multi-dimensional thread counts must fill the group; a partial multi-dimensional
  level is rejected.
- A `group-4` must always be the full 128-thread warpgroup. A partial warpgroup
  is rejected because warpgroup operations (WGMMA) require all 128 threads.

Partial groups are for scalar, elementwise, and per-lane work. Warp-collective
operations (MMA, shuffles, barriers that require a full warp) need a full warp;
warp-role specialization inside a full warpgroup is expressed with `inthreads`
(including `.async`), not by shrinking the thread count.

## Operation Levels

Implicit masking also determines the level of an effectful operation. A DMA
that touches `shared` runs at the level of the scope it is written in: the
block scope fulfils it once per block, the thread scope fulfils it as one part
per lane. A trailing `: block` / `: group` / `: thread` annotation overrides
the scope default:

```choreo
parallel p by 8, q by 128 {
  smem = dma.copy.async i0.chunkat(p, _) => shared : block;
  wait smem;
}
```

When each lane stages its own part of a shared buffer, that layout is stated in
the source (a lane dimension plus a lane-indexed destination), never inferred.
See [DMA Basics](dma-basics.md#execution-level) for details.
