# DMA Basics

## Built-in Data Movement for Heterogeneous Workloads

Heterogeneous hardware (CPU + GPU, multi-level memory) is performance-sensitive to data movement. Croqtile provides **built-in DMA (Direct Memory Access) operations** that describe shaped data transfers between memory hierarchy levels, supporting both synchronous (blocking) and asynchronous (non-blocking) execution.

## Statement Syntax

```
future = dma-op src-expr => dst-expr;
```

| Component | Description |
|-----------|-------------|
| `future` | Data-future handle and reference to the destination buffer |
| `dma-op` | Operation type with optional `.async` suffix |
| `src-expr` | Source data expression |
| `=>` | Data flow direction |
| `dst-expr` | Destination data expression or storage keyword |

## Execution Level

A DMA that moves data to or from `shared` runs at the level of the parallel
scope it is written in:

- inside a block scope (above any thread-level `parallel`) it is a **block**
  copy, fulfilled once by the block;
- inside a thread-level `parallel` it is a **thread** copy, fulfilled as one
  part per lane.

The level only states who fulfils the copy; how the target implements that
(all lanes cooperating, a single lane, or a subset) is the target's concern.
Override the default with a trailing level annotation:

```choreo
parallel p by 8, q by 128 {
  smem = dma.copy.async i0.chunkat(p, _) => shared : block;  // block-uniform chunk
  wait smem;
  // ...
}
```

`: block` / `: group` / `: thread` name the level. A block-level copy may not
index a thread-level parallel variable (its address is per-lane data).

When each lane stages its own part of a shared buffer, the layout is **stated in
the source** -- the buffer's leading extent carries the lane count and the
destination is lane-indexed. The compiler never invents that layout:

```choreo
parallel p by 8, q by 128 {
  shared f32 [#q * M, N] tile;
  dma.copy input.chunkat(p#q, _) => tile.chunkat(q, _) : thread;
  // each lane owns rows [q*M, (q+1)*M) of `tile`
}
```

A thread-level copy with a thread-indexed source must therefore index the lane
on the destination; writing an unindexed `shared` buffer would make every lane
write the same location.

## Synchronous vs Asynchronous

The `.async` suffix makes a DMA operation non-blocking:

```choreo
f0 = dma.copy.async data0 => shared;  // non-blocking
f1 = dma.copy data1 => shared;        // blocking
// ... code runs while f0 is in flight ...
wait f0;                                // wait for f0 to complete
```

- **Async DMA** (`dma.copy.async`): Execution continues immediately. The
  future must be waited on locally or, when the operation supports native event
  completion, bound to an event before the result is consumed.
- **Sync DMA** (`dma.copy`): Execution blocks until the transfer completes. No `wait` is needed (or allowed).

An async DMA future without a corresponding `wait` or valid native
`trigger event after future` binding is a programming error.

## Operation Types

Croqtile provides several DMA operation types. The `dma.copy` implementation may use software-orchestrated multi-thread cooperative copies or hardware-accelerated async DMA (e.g., CUDA's `cp.async`) depending on the target and context:

| Operation | Description | Configuration |
|-----------|-------------|---------------|
| `dma.copy` | Flat memory copy of the source-shaped prefix; high side untouched when `S < D` | (none) |
| `dma.copy.zfill` | Copy the source-shaped prefix and zero-fill the destination high side | (none) |
| `dma.pad` | Pad shaped data during transfer | `<low, high, mid, pad_value>` |
| `dma.transp` | Transpose dimensions during transfer | `<perm>` |

### Configuration Syntax

Parameters are enclosed in `<>`:

```choreo
global f32 [32, 16, 9] input;
dma.transp<0, 2, 1> input => shared;
// Result shape: [32, 9, 16] (dims 1 and 2 swapped)

dma.pad<{1, 0, 3}, {0, 1, 2}, {0, 0, 0}, 0.1f> input => shared;
// Result shape: [33, 17, 14] (padded per dimension)
```

Support for operations beyond `dma.copy` varies by target platform.

For `dma.pad`, each dimension is configured by `pad_low`, `pad_high`,
`pad_mid`, and one scalar `pad_value`:

- `pad_low`: elements added at the lowest edge of the dimension;
- `pad_high`: elements added at the highest edge of the dimension;
- `pad_mid`: elements added between each two adjacent source elements of the
  dimension (so a source length of 1 adds no mid elements);
- destination dimension for a source extent `S`:
  `S + pad_low + pad_high + (S - 1) * pad_mid`.

For example, a source of shape `[5, 4]` with `pad_low = {1, 0}`,
`pad_high = {0, 2}`, and `pad_mid = {1, 0}` produces
`[5 + 1 + 0 + (5 - 1) * 1, 4 + 0 + 2 + (4 - 1) * 0]` = `[10, 6]`.

## Destination Expressions

The destination can be either an explicit buffer or a **storage keyword**:

```choreo
global f32 [32, 16] input;
shared f32 [32, 16] output;
dma.copy input => output;    // to explicit buffer
dma.copy input => shared;    // compiler allocates shared buffer
```

Using a storage keyword as the destination lets the compiler allocate and manage the buffer. The compiler deduces the destination shape from the source expression and DMA configuration.

## Futures

Every DMA statement (sync or async) can produce a **data future**:

```choreo
f = dma.copy.async input => shared;
```

Data futures provide access to the destination:

| Member | Returns |
|--------|---------|
| `.data` | Reference to the destination buffer (spanned data) |
| `.span` | The mdspan of the destination buffer |

```choreo
f = dma.copy input => shared;
shared f32 [f.span] buffer;         // use shape
call kernel(f.data, |f.span|);     // use data and element count
```

### `wait` Statement

`wait` synchronizes one or more async futures:

```choreo
f0 = dma.copy.async a => shared;
f1 = dma.copy.async b => shared;
f2 = dma.copy c => shared;
wait f0, f1;    // wait for multiple async futures
wait f2;        // error: cannot wait on sync DMA future
```

### `dma.any` -- Dummy Future

`dma.any` creates a **placeholder future** with no associated DMA operation. It is used in multi-buffering patterns where a future variable must exist before the actual DMA is issued:

```choreo
lfB = dma.any;    // placeholder
// ... later ...
lfB = dma.copy.async data.chunkat(p, y) => shared;
```

See [Multi-Buffering Patterns](dma-advanced.md) for the full pattern.

## Source and Destination Shape Rule

For every dimension, let `S` be the selected source extent and `D` the
destination logical extent (the declared symbol shape or the destination
tile/window shape). Both source and destination windows must fit their immediate
parent buffers; window bounds are checked statically when possible and through
runtime checks otherwise. The compiler does not silently clip or pad a window.

`dma.copy` always copies only the selected source shape:

- `0 <= S <= D` is required in every dimension. `S > D` is an error: a
  compile-time error when statically provable, otherwise a runtime check.
- `S == D` copies the full destination window.
- `S < D` writes only the first `S` logical positions in each dimension; the
  destination high side `[S, D)` is left untouched. It is a prefix write, not a
  zero fill.
- A destination inferred from a storage keyword (for example `=> shared`) takes
  its shape from the source expression, so `D == S` and there is no unmatched
  region.
- `dma.copy.zfill` is the explicit zero-fill form. It accepts the same
  `S <= D` rule, copies the source-shaped prefix, and fills the destination
  high side `[S, D)` with zero. `S > D` is an error.

`dma.pad` has its own explicit shape contract:

```text
D_i = S_i + pad_low_i + pad_high_i + (S_i - 1) * pad_mid_i
```

The compiler uses the user-declared `pad_low`, `pad_high`, and `pad_mid`
values unchanged. These extents must be nonnegative, and the shape equation is
checked statically when possible or through runtime checks when dynamic pad
extents or destination shapes are used. The compiler does not recompute the
destination extent, source extent, or padding from the destination parent
buffer. A destination window that does not fit its parent is diagnosed rather
than clipped.

On targets whose padded DTE operation has no destination-offset argument
(`pad`/`slice_pad`), a padded destination tile must be contiguous:

- a provably contiguous destination lowers to `pad`/`slice_pad`;
- a provably non-contiguous destination is a compile-time error; pad into a
  separate contiguous buffer and then `dma.copy` to the destination window;
- a destination whose contiguity depends on runtime shape/strides emits a
  runtime contiguity check when the selected `-rtc` level covers device-side
  checks. Otherwise the compiler reports the unchecked precondition; pass
  `--require-runtime-checks` to reject such builds, and use `-rtc=all` for
  verification.
