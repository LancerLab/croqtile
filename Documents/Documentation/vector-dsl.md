# Explicit Vectors

## Overview

Croqtile provides an explicit vector DSL for targets that expose vector
registers and vector memory operations. The DSL is built from logical vector
values, ordinary Croqtile expressions, and explicit vector memory accesses.
Target layout and legal widths are checked by the backend.

## Constructors

```choreo
lane = vec.iota<64>;                   // [0, 1, ..., 63]
stepped = vec.iota<64>(start);         // start, start + 1, ...
shifted = vec.iota<64>(start, stride); // start + i * stride
filled = vec.fill<64>(0.0f);           // every lane is 0.0f
```

- `vec.iota<N>` creates the logical lane sequence `[0, N-1]`.
- `vec.index<N>` is an alias for the zero-argument `vec.iota<N>` form.
- `vec.iota<N>(start)` defaults the stride to 1.
- A zero stride creates a splat; `vec.fill<N>(value)` is shorthand for
  `vec.iota<N>(value, 0)`.
- `N` is a positive compile-time integer. `start`, `stride`, and the fill value
  may be mutable scalar values and are evaluated when the vector value is
  created.
- `start` and `stride` must be `s32` scalar values for an affine iota.

## Values and mutability

Vector values are inferred; no public vector type annotation is required.

```choreo
lane = vec.iota<64>;
values = vec.load<64>(buffer.at(0));
values = values + 1.0f;
mask = values > 0.0f;
selected = mask ? values : 0.0f;
converted = __to<f32>(selected);
```

- Arithmetic and comparisons lift lane-wise.
- A scalar operand broadcasts to all lanes.
- A comparison returns `vector<bool, N>`.
- `&`, `|`, and `!` compose mask values. `&&` and `||` remain scalar
  short-circuit operators.
- `__to<T>(vector_value)` preserves the lane count and changes the element
  type.
- A mutable vector variable can be reassigned, but its lane count and element
  type cannot change.

## Vector memory access

The canonical form refers to a scalar data element. The vector length may be
stated explicitly as `N`, or omitted and inferred by the compiler:

```choreo
values = vec.load<64>(buffer.at(base));
masked = vec.load(buffer.at(base), mask, other);
vec.store<64>(buffer.at(base), values);
vec.store(buffer.at(base), values, mask);
vec.store(buffer.at(base), values);
```

When `<N>` is omitted, the compiler infers the lane count from vector-sized
operands: a mask, a masked-load fallback, or a store value. All such operands
must agree. If no operand provides a lane count, or the operands disagree, the
compiler reports that the vector length cannot be inferred and asks for `<N>`.

- `.at(...)` remains single-element retrieval; its coordinates are scalar.
- The trailing address coordinate is vectorized internally for `N` lanes.
- `N` is a compile-time vector length and must be legal for the target and
  element type.
- The load result element type is the buffer element type. Use an explicit
  `__to<T>` when a different type is required.
- The store value element type must match the buffer element type, unless an
  explicitly permitted conversion applies.
- A masked load requires `other`, the value returned for inactive lanes.
- Inactive lanes do not access memory. Coordinates for inactive lanes may be
  outside the buffer bounds.
- A mask is scalar `bool` or `vector<bool, N>`. Vector masks are not scalar
  control-flow conditions; use vector ternary or masked memory instead.
- The canonical memory form covers contiguous access. Indirect/gather forms
  remain on the legacy path until an offset operand is introduced.

## Target limits

- Only targets that advertise explicit vector support accept this DSL.
- `N` must have a legal representation for the selected target and element type.
  Targets may accept partial-register values and one, two, or four register
  groups.
- Unsupported widths and element types produce a source diagnostic rather than
  reaching code generation.
- Alignment, masking, and contiguous versus indirect access may affect which
  target operation is selected, but do not change the source semantics.
- Vector parameters, vector returns, lane extraction/insertion, and a public
  vector type annotation are not part of this surface.

## Syntax modes and legacy compatibility

The canonical syntax has two equivalent spellings: explicit length and inferred
length. Inferred length is a canonical simplification, not a compatibility
fallback. It is available in both syntax modes.

The legacy vector-indexed address forms are a separate compatibility path:

```choreo
values = vec.load(buffer.at(lane));  // legacy
values = vec.load buffer.at(lane);   // legacy
vec.store(buffer.at(lane), values);  // legacy
```

The syntax mode is selected with:

```text
-fvec-syntax=legacy   # current default; accepts legacy and canonical forms
-fvec-syntax=call     # canonical forms only; <N> may be explicit or inferred
```

In `-fvec-syntax=call` mode, legacy vector-indexed addresses and no-parenthesis
forms are diagnostics. A parenthesized form without `<N>` is accepted and either
infers the length or reports that the length cannot be inferred. The default
will move to the canonical form in a future release, after which legacy mode
will be available only through the compatibility flag. The legacy spelling will
be removed in a later release.

Migration tooling:

```bash
python3 scripts/migrate_vec_syntax.py path/to/kernels
python3 scripts/migrate_vec_syntax.py --write path/to/kernels
```

The tool currently rewrites only the legacy no-parenthesis spelling into the
parenthesized legacy form. It does not add `<N>` or convert vector-indexed
addresses into canonical scalar-address form, so migration remains a source
review step.
