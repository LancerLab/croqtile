# Numeric Operations

## Overview

Croqtile supports a set of numeric built-in operations for device-side computation. These are available within `__co_device__` functions and through `call` to device kernels.

## Scalar Arithmetic

Standard C++ arithmetic operators work on Croqtile scalar types (`int`, `bool`):

- Arithmetic: `+`, `-`, `*`, `/`, `%`
- Comparison: `==`, `!=`, `<`, `>`, `<=`, `>=`
- Logical: `&&`, `||`, `!`
- Bitwise: `&`, `|`, `^`, `~`, `<<`, `>>`

Unary `-` accepts numeric expressions, including `-__exp(x)` and
`-(x + 1.0f)`. On targets with explicit vectors, it applies to each lane.

Floating-point literals accept scientific notation: `1e-6f`, `1.0E+3F`, and
`1e-100`. An `f` or `F` suffix selects `f32`; no suffix selects `f64`.
Representable subnormal literals are supported. Out-of-range literals are
rejected, and generated literals preserve the parsed precision.

A one-dimensional `foreach` index can be assigned directly to a mutable
integer scalar, for example `s32 last = 0; foreach t in [4] { last = t - 1; }`.
Multi-dimensional indices require selecting a component first.

## Explicit Vector Widths

On targets supporting explicit vectors, `vec.iota<N>` and `vec.index<N>` accept
positive compile-time integer constants and immutable aliases:

```choreo
width = 128;
lane = vec.iota<width / 2>;
```

Width expressions support `+`, `-`, `*`, `/`, `%`, parentheses, and native type
sizes such as `|f32|`. Mutable scalars and runtime parameters are rejected.

See [Explicit Vector Extension](vector-ext.md) for constructors, memory access, masks,
mutability, target limits, and compatibility.

## Explicit Vector Numeric Builtins

On targets with explicit-vector support, numeric builtins operate lane-wise and
use the same spelling as scalar calls. Supported element types and operations
are target-dependent and are validated by the target capability queries before
code generation. On the CUDA and HIP explicit-vector backends:

| Builtin | Explicit vector payloads |
|---------|--------------------------|
| `__min`, `__max` | `f32`, `f16`, `bf16`, `s32`, `u32` |
| `__fmaf` | `f32`, `f16`, `bf16` |
| `__fabs` | `f32`, `f16`, `bf16` |
| `__exp2f` | `f32`, `f16`, `bf16` |
| `__sqrt` | `f32`, `f16`, `bf16` |
| `__rsqrt` | `f32`, `f16`, `bf16` |

- Scalar arguments broadcast to all lanes.
- Vector arguments are converted to the promoted result element type before the
  operation is applied.
- `f16` and `bf16` values use packed pair operations when the lane count is
  even, and lane-wise fallback otherwise. NVIDIA targets require `sm_80` or
  newer for explicit `bf16` vectors.
- Unsupported builtins, element types, or architecture combinations produce a
  source diagnostic rather than reaching code generation.

## Built-in Numeric Functions

Croqtile provides built-in numeric functions accessible in device code. These map to the target platform's optimized math library (e.g., CUDA fast math intrinsics).

### Exponential and Logarithmic

| Function | Description |
|----------|-------------|
| `__exp(x)` | Exponential (e^x) |
| `__expm1(x)` | exp(x) - 1 |
| `__log(x)` | Natural logarithm |
| `__log1p(x)` | log(1 + x) |
| `__pow(x, y)` | Power (x^y) |

### Trigonometric

| Function | Description |
|----------|-------------|
| `__sin(x)` | Sine |
| `__cos(x)` | Cosine |
| `__tan(x)` | Tangent |
| `__asin(x)` | Inverse sine |
| `__acos(x)` | Inverse cosine |
| `__atan(x)` | Inverse tangent |
| `__atan2(y, x)` | Two-argument inverse tangent |
| `__sinh(x)` | Hyperbolic sine |
| `__cosh(x)` | Hyperbolic cosine |
| `__tanh(x)` | Hyperbolic tangent |

### Algebraic and Rounding

| Function | Description |
|----------|-------------|
| `__sqrt(x)` | Square root |
| `__rsqrt(x)` | Reciprocal square root (1/sqrt(x)) |
| `__sign(x)` | Sign function (-1, 0, or 1) |
| `__ceil(x)` | Ceiling |
| `__floor(x)` | Floor |
| `__round(x)` | Round to nearest |
| `__isfinite(x)` | Finiteness test |
| `__alignup(x, a)` | Round up to alignment boundary |
| `__aligndown(x, a)` | Round down to alignment boundary |

### ML Activations

| Function | Description |
|----------|-------------|
| `__gelu(x)` | Gaussian Error Linear Unit |
| `__sigmoid(x)` | Sigmoid activation |
| `__softplus(x)` | Softplus activation |

*(Reference: `tests/gpu/end2end/numerics_core6.co`)*

## Type Promotion

When mixing fundamental types in expressions, Croqtile follows promotion rules similar to C++:

- Narrower types promote to wider types.
- Integer types promote to floating-point types when mixed.
- `f16`/`bf16` operations may accumulate in `f32` depending on the target.

## ElementCount Operator

The `|mdspan|` operator returns the total element count as an integer:

```choreo
int count = |sp|;           // product of all dimensions
call kernel(f.data, |f.span|);
```

This is frequently used to pass buffer sizes to device kernels.

## Float Type Variants

Croqtile supports multiple floating-point formats for AI workloads:

| Type | Bits | Exponent | Mantissa | Use Case |
|------|------|----------|----------|----------|
| `f16` | 16 | 5 | 10 | Standard half-precision |
| `bf16` | 16 | 8 | 7 | ML training/inference |
| `f32` | 32 | 8 | 23 | General purpose |
| `f64` | 64 | 11 | 52 | High-precision |
| `f8_e4m3` | 8 | 4 | 3 | Inference (Hopper+) |
| `f8_e5m2` | 8 | 5 | 2 | Training (Hopper+) |

*(Reference: `tests/gpu/end2end/float_types.co`, `tests/gpu/end2end/add_fp8_e4m3_to_f16.co`)*

## Explicit Type Conversion

Use `__to<T>(expr)` to explicitly convert between fundamental types. This suppresses precision-loss warnings that implicit conversions would trigger. See [Type System -- Explicit Type Conversion](type-system.md#explicit-type-conversion-with-__to) for details and examples.
