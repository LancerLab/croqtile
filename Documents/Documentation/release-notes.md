# Release Notes

## Explicit vector DSL syntax update

The explicit vector DSL has a canonical, pointer-free memory syntax with
explicit or inferred vector length:

```choreo
values = vec.load<64>(buffer.at(base));
values = vec.load(buffer.at(base), mask, other);
vec.store<64>(buffer.at(base), values);
vec.store(buffer.at(base), values);
```

The canonical form is required in non-legacy mode. `.at(...)` remains
single-element retrieval in the source language; the trailing coordinate is
vectorized internally. When `<N>` is omitted, the compiler infers the length
from vector-sized mask, masked-load fallback, or store-value operands. If
inference fails, the diagnostic says the vector length cannot be inferred and
asks for `<N>`.

The following additions are part of the same update:

- `vec.iota<N>` as the canonical lane-sequence constructor;
- `vec.index<N>` as a zero-argument alias;
- `vec.iota<N>(start)` with a default stride of 1;
- `vec.iota<N>(start, stride)` for affine lane sequences;
- `vec.fill<N>(value)` as shorthand for a zero-stride splat.

### Compatibility window

- The compiler currently defaults to `-fvec-syntax=legacy`.
- The legacy no-parenthesis form is accepted only as a complete assignment or
  statement form.
- `-fvec-syntax=call` accepts canonical forms with explicit or inferred
  lane counts.
- The default will change to the canonical form in a future release.
- Legacy syntax will be removed in a later release after deprecation.
- `scripts/migrate_vec_syntax.py` migrates the legacy no-parenthesis spelling
  to the parenthesized legacy form; it does not add `<N>` or convert
  vector-indexed addresses into canonical scalar-address form.

See [Explicit Vectors](vector-dsl.md) for the complete syntax and semantics.
