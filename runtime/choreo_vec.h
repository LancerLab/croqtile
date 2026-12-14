#ifndef __CHOREO_VEC_RUNTIME_H__
#define __CHOREO_VEC_RUNTIME_H__

// Fixed-length logical vector values used by the explicit vec DSL.
//
// This header provides value semantics plus an aligned native load/store fast
// path. Gather/scatter, masked-memory lowering, and target builtins remain the
// responsibility of target codegen. Every lane operation below is expanded at
// compile time and must not introduce a runtime loop.

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

#ifndef __co_any__
  #define __co_any__
#endif

namespace choreo {
namespace vec {

template <std::size_t N>
struct mask {
  static_assert(N > 0, "a vector mask needs at least one lane.");

  bool lanes[N];

  __co_any__ bool operator[](std::size_t i) const { return lanes[i]; }
  __co_any__ bool& operator[](std::size_t i) { return lanes[i]; }
};

template <typename T, std::size_t N>
struct simd {
  static_assert(N > 0, "a vector needs at least one lane.");

  T lanes[N];

  __co_any__ const T& operator[](std::size_t i) const { return lanes[i]; }
  __co_any__ T& operator[](std::size_t i) { return lanes[i]; }
};

#if defined(__CUDACC__) || defined(__HIPCC__)
namespace detail {

template <typename T, std::size_t N>
struct NativeVectorOps {
  static constexpr bool supported = false;
};

template <>
struct NativeVectorOps<float, 2> {
  using Native = float2;
  static constexpr bool supported = true;
  static constexpr std::size_t alignment = alignof(Native);
  __device__ static simd<float, 2> load(const float* ptr) {
    Native value = *reinterpret_cast<const Native*>(ptr);
    return simd<float, 2>{{value.x, value.y}};
  }
  __device__ static void store(float* ptr, const simd<float, 2>& value) {
    *reinterpret_cast<Native*>(ptr) = make_float2(value[0], value[1]);
  }
};

template <>
struct NativeVectorOps<float, 4> {
  using Native = float4;
  static constexpr bool supported = true;
  static constexpr std::size_t alignment = alignof(Native);
  __device__ static simd<float, 4> load(const float* ptr) {
    Native value = *reinterpret_cast<const Native*>(ptr);
    return simd<float, 4>{{value.x, value.y, value.z, value.w}};
  }
  __device__ static void store(float* ptr, const simd<float, 4>& value) {
    *reinterpret_cast<Native*>(ptr) =
        make_float4(value[0], value[1], value[2], value[3]);
  }
};

template <>
struct NativeVectorOps<int, 2> {
  using Native = int2;
  static constexpr bool supported = true;
  static constexpr std::size_t alignment = alignof(Native);
  __device__ static simd<int, 2> load(const int* ptr) {
    Native value = *reinterpret_cast<const Native*>(ptr);
    return simd<int, 2>{{value.x, value.y}};
  }
  __device__ static void store(int* ptr, const simd<int, 2>& value) {
    *reinterpret_cast<Native*>(ptr) = make_int2(value[0], value[1]);
  }
};

template <>
struct NativeVectorOps<int, 4> {
  using Native = int4;
  static constexpr bool supported = true;
  static constexpr std::size_t alignment = alignof(Native);
  __device__ static simd<int, 4> load(const int* ptr) {
    Native value = *reinterpret_cast<const Native*>(ptr);
    return simd<int, 4>{{value.x, value.y, value.z, value.w}};
  }
  __device__ static void store(int* ptr, const simd<int, 4>& value) {
    *reinterpret_cast<Native*>(ptr) =
        make_int4(value[0], value[1], value[2], value[3]);
  }
};

template <>
struct NativeVectorOps<unsigned int, 2> {
  using Native = uint2;
  static constexpr bool supported = true;
  static constexpr std::size_t alignment = alignof(Native);
  __device__ static simd<unsigned int, 2> load(const unsigned int* ptr) {
    Native value = *reinterpret_cast<const Native*>(ptr);
    return simd<unsigned int, 2>{{value.x, value.y}};
  }
  __device__ static void store(unsigned int* ptr, const simd<unsigned int, 2>& value) {
    *reinterpret_cast<Native*>(ptr) = make_uint2(value[0], value[1]);
  }
};

template <>
struct NativeVectorOps<unsigned int, 4> {
  using Native = uint4;
  static constexpr bool supported = true;
  static constexpr std::size_t alignment = alignof(Native);
  __device__ static simd<unsigned int, 4> load(const unsigned int* ptr) {
    Native value = *reinterpret_cast<const Native*>(ptr);
    return simd<unsigned int, 4>{{value.x, value.y, value.z, value.w}};
  }
  __device__ static void store(unsigned int* ptr, const simd<unsigned int, 4>& value) {
    *reinterpret_cast<Native*>(ptr) =
        make_uint4(value[0], value[1], value[2], value[3]);
  }
};

} // namespace detail

// Use a native vector load/store when the access is naturally aligned. Other
// widths and unaligned accesses fall back to scalar lane access.
template <typename T, std::size_t N>
__device__ simd<T, N> native_load(const T* ptr) {
  using Ops = detail::NativeVectorOps<T, N>;
  if constexpr (Ops::supported) {
    if (reinterpret_cast<std::uintptr_t>(ptr) % Ops::alignment == 0)
      return Ops::load(ptr);
  }
  simd<T, N> result{};
  for (std::size_t i = 0; i < N; ++i) result.lanes[i] = ptr[i];
  return result;
}

template <typename T, std::size_t N>
__device__ void native_store(T* ptr, const simd<T, N>& value) {
  using Ops = detail::NativeVectorOps<T, N>;
  if constexpr (Ops::supported) {
    if (reinterpret_cast<std::uintptr_t>(ptr) % Ops::alignment == 0) {
      Ops::store(ptr, value);
      return;
    }
  }
  for (std::size_t i = 0; i < N; ++i) ptr[i] = value.lanes[i];
}
#else
template <typename T, std::size_t N>
simd<T, N> native_load(const T* ptr) {
  simd<T, N> result{};
  for (std::size_t i = 0; i < N; ++i) result.lanes[i] = ptr[i];
  return result;
}

template <typename T, std::size_t N>
void native_store(T* ptr, const simd<T, N>& value) {
  for (std::size_t i = 0; i < N; ++i) ptr[i] = value.lanes[i];
}
#endif

namespace detail {

template <typename T, std::size_t N, std::size_t... I>
__co_any__ simd<T, N> splat_impl(T value, std::index_sequence<I...>) {
  return simd<T, N>{{(static_cast<void>(I), value)...}};
}

template <typename T, std::size_t N, std::size_t... I>
__co_any__ simd<T, N> iota_impl(int start, int stride,
                                std::index_sequence<I...>) {
  return simd<T, N>{{static_cast<T>(start + static_cast<int>(I) * stride)...}};
}

#define CHOREO_VEC_BINARY_IMPL(NAME, OP)                                       \
  template <typename T, std::size_t N, std::size_t... I>                       \
  __co_any__ simd<T, N> NAME(const simd<T, N>& lhs, const simd<T, N>& rhs,     \
                             std::index_sequence<I...>) {                      \
    return simd<T, N>{{(lhs[I] OP rhs[I])...}};                                \
  }

CHOREO_VEC_BINARY_IMPL(add, +)
CHOREO_VEC_BINARY_IMPL(sub, -)
CHOREO_VEC_BINARY_IMPL(mul, *)
CHOREO_VEC_BINARY_IMPL(div, /)
CHOREO_VEC_BINARY_IMPL(mod, %)
CHOREO_VEC_BINARY_IMPL(bit_and, &)
CHOREO_VEC_BINARY_IMPL(bit_or, |)
CHOREO_VEC_BINARY_IMPL(bit_xor, ^)
CHOREO_VEC_BINARY_IMPL(shl, <<)
CHOREO_VEC_BINARY_IMPL(shr, >>)

#undef CHOREO_VEC_BINARY_IMPL

template <typename T, std::size_t N, std::size_t... I>
__co_any__ simd<T, N> neg_impl(const simd<T, N>& value,
                               std::index_sequence<I...>) {
  return simd<T, N>{{(-value[I])...}};
}

template <typename T, std::size_t N, std::size_t... I>
__co_any__ simd<T, N> bitnot_impl(const simd<T, N>& value,
                                  std::index_sequence<I...>) {
  return simd<T, N>{{(~value[I])...}};
}

#define CHOREO_VEC_COMPARE_IMPL(NAME, OP)                                      \
  template <typename T, std::size_t N, std::size_t... I>                       \
  __co_any__ mask<N> NAME(const simd<T, N>& lhs, const simd<T, N>& rhs,        \
                          std::index_sequence<I...>) {                         \
    return mask<N>{{(lhs[I] OP rhs[I])...}};                                   \
  }

CHOREO_VEC_COMPARE_IMPL(eq, ==)
CHOREO_VEC_COMPARE_IMPL(ne, !=)
CHOREO_VEC_COMPARE_IMPL(lt, <)
CHOREO_VEC_COMPARE_IMPL(le, <=)
CHOREO_VEC_COMPARE_IMPL(gt, >)
CHOREO_VEC_COMPARE_IMPL(ge, >=)

#undef CHOREO_VEC_COMPARE_IMPL

template <std::size_t N, std::size_t... I>
__co_any__ mask<N> mask_not_impl(const mask<N>& value,
                                 std::index_sequence<I...>) {
  return mask<N>{{(!value[I])...}};
}

template <std::size_t N, std::size_t... I>
__co_any__ mask<N> mask_and_impl(const mask<N>& lhs, const mask<N>& rhs,
                                 std::index_sequence<I...>) {
  return mask<N>{{(lhs[I] && rhs[I])...}};
}

template <std::size_t N, std::size_t... I>
__co_any__ mask<N> mask_or_impl(const mask<N>& lhs, const mask<N>& rhs,
                                std::index_sequence<I...>) {
  return mask<N>{{(lhs[I] || rhs[I])...}};
}

template <std::size_t N, std::size_t... I>
__co_any__ mask<N> mask_xor_impl(const mask<N>& lhs, const mask<N>& rhs,
                                 std::index_sequence<I...>) {
  return mask<N>{{(lhs[I] != rhs[I])...}};
}

template <std::size_t N, std::size_t... I>
__co_any__ mask<N> splat_mask_impl(bool value, std::index_sequence<I...>) {
  return mask<N>{{(static_cast<void>(I), value)...}};
}

template <typename T, std::size_t N, std::size_t... I>
__co_any__ simd<T, N> select_impl(const mask<N>& predicate,
                                  const simd<T, N>& lhs, const simd<T, N>& rhs,
                                  std::index_sequence<I...>) {
  return simd<T, N>{{(predicate[I] ? lhs[I] : rhs[I])...}};
}

template <typename U, typename T, std::size_t N, std::size_t... I>
__co_any__ simd<U, N> cast_impl(const simd<T, N>& value,
                                std::index_sequence<I...>) {
  return simd<U, N>{{static_cast<U>(value[I])...}};
}

} // namespace detail

template <typename T, std::size_t N>
__co_any__ simd<T, N> splat(T value) {
  return detail::splat_impl<T, N>(value, std::make_index_sequence<N>{});
}

template <typename T, std::size_t N>
__co_any__ simd<T, N> iota(int start, int stride) {
  return detail::iota_impl<T, N>(start, stride, std::make_index_sequence<N>{});
}

#define CHOREO_VEC_BINARY(OP, NAME)                                            \
  template <typename T, std::size_t N>                                         \
  __co_any__ simd<T, N> operator OP(const simd<T, N>& lhs,                     \
                                    const simd<T, N>& rhs) {                   \
    return detail::NAME(lhs, rhs, std::make_index_sequence<N>{});              \
  }                                                                            \
  template <typename T, std::size_t N>                                         \
  __co_any__ simd<T, N> operator OP(const simd<T, N>& lhs, T rhs) {            \
    return lhs OP splat<T, N>(rhs);                                            \
  }                                                                            \
  template <typename T, std::size_t N>                                         \
  __co_any__ simd<T, N> operator OP(T lhs, const simd<T, N>& rhs) {            \
    return splat<T, N>(lhs) OP rhs;                                            \
  }

CHOREO_VEC_BINARY(+, add)
CHOREO_VEC_BINARY(-, sub)
CHOREO_VEC_BINARY(*, mul)
CHOREO_VEC_BINARY(/, div)
CHOREO_VEC_BINARY(%, mod)
CHOREO_VEC_BINARY(&, bit_and)
CHOREO_VEC_BINARY(|, bit_or)
CHOREO_VEC_BINARY(^, bit_xor)
CHOREO_VEC_BINARY(<<, shl)
CHOREO_VEC_BINARY(>>, shr)

#undef CHOREO_VEC_BINARY

template <typename T, std::size_t N>
__co_any__ simd<T, N> operator-(const simd<T, N>& value) {
  return detail::neg_impl(value, std::make_index_sequence<N>{});
}

template <typename T, std::size_t N>
__co_any__ simd<T, N> operator~(const simd<T, N>& value) {
  return detail::bitnot_impl(value, std::make_index_sequence<N>{});
}

#define CHOREO_VEC_COMPARE(OP, NAME)                                           \
  template <typename T, std::size_t N>                                         \
  __co_any__ mask<N> operator OP(const simd<T, N>& lhs,                        \
                                 const simd<T, N>& rhs) {                      \
    return detail::NAME(lhs, rhs, std::make_index_sequence<N>{});              \
  }                                                                            \
  template <typename T, std::size_t N>                                         \
  __co_any__ mask<N> operator OP(const simd<T, N>& lhs, T rhs) {               \
    return lhs OP splat<T, N>(rhs);                                            \
  }                                                                            \
  template <typename T, std::size_t N>                                         \
  __co_any__ mask<N> operator OP(T lhs, const simd<T, N>& rhs) {               \
    return splat<T, N>(lhs) OP rhs;                                            \
  }

CHOREO_VEC_COMPARE(==, eq)
CHOREO_VEC_COMPARE(!=, ne)
CHOREO_VEC_COMPARE(<, lt)
CHOREO_VEC_COMPARE(<=, le)
CHOREO_VEC_COMPARE(>, gt)
CHOREO_VEC_COMPARE(>=, ge)

#undef CHOREO_VEC_COMPARE

template <std::size_t N>
__co_any__ mask<N> operator!(const mask<N>& value) {
  return detail::mask_not_impl(value, std::make_index_sequence<N>{});
}

template <std::size_t N>
__co_any__ mask<N> operator&(const mask<N>& lhs, const mask<N>& rhs) {
  return detail::mask_and_impl(lhs, rhs, std::make_index_sequence<N>{});
}

template <std::size_t N>
__co_any__ mask<N> operator|(const mask<N>& lhs, const mask<N>& rhs) {
  return detail::mask_or_impl(lhs, rhs, std::make_index_sequence<N>{});
}

template <std::size_t N>
__co_any__ mask<N> operator^(const mask<N>& lhs, const mask<N>& rhs) {
  return detail::mask_xor_impl(lhs, rhs, std::make_index_sequence<N>{});
}

template <std::size_t N>
__co_any__ mask<N> splat_mask(bool value) {
  return detail::splat_mask_impl<N>(value, std::make_index_sequence<N>{});
}

template <typename T, std::size_t N>
__co_any__ simd<T, N> select(const mask<N>& predicate, const simd<T, N>& lhs,
                             const simd<T, N>& rhs) {
  return detail::select_impl(predicate, lhs, rhs,
                             std::make_index_sequence<N>{});
}

template <typename U, typename T, std::size_t N>
__co_any__ simd<U, N> cast(const simd<T, N>& value) {
  return detail::cast_impl<U>(value, std::make_index_sequence<N>{});
}

} // namespace vec
} // namespace choreo

#endif // __CHOREO_VEC_RUNTIME_H__
