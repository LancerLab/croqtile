#ifndef __CHOREO_VEC_RUNTIME_H__
#define __CHOREO_VEC_RUNTIME_H__

// Fixed-length logical vector values used by the explicit vector extension.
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

template <typename T>
struct IsPackedHalf : std::false_type {};
template <>
struct IsPackedHalf<::choreo::f16> : std::true_type {};
template <>
struct IsPackedHalf<::choreo::bf16> : std::true_type {};

template <typename T>
struct PackedPairOps {
  static constexpr bool supported = false;
};

  #if defined(__HIPCC__)
template <>
struct PackedPairOps<::choreo::f16> {
  using Pair = __half2;
  using Elem = __half;
  static constexpr bool supported = true;
  static __device__ Pair pack(::choreo::f16 lo, ::choreo::f16 hi) {
    return __halves2half2(::choreo::detail::bitCopy<Elem>(lo),
                          ::choreo::detail::bitCopy<Elem>(hi));
  }
  static __device__ ::choreo::f16 low(Pair p) {
    return ::choreo::detail::bitCopy<::choreo::f16>(__low2half(p));
  }
  static __device__ ::choreo::f16 high(Pair p) {
    return ::choreo::detail::bitCopy<::choreo::f16>(__high2half(p));
  }
  static __device__ Pair add(Pair a, Pair b) { return __hadd2(a, b); }
  static __device__ Pair sub(Pair a, Pair b) { return __hsub2(a, b); }
  static __device__ Pair mul(Pair a, Pair b) { return __hmul2(a, b); }
  static __device__ Pair div(Pair a, Pair b) { return __h2div(a, b); }
  static __device__ Pair fma(Pair a, Pair b, Pair c) {
    return __hfma2(a, b, c);
  }
  static __device__ Pair neg(Pair a) { return __hneg2(a); }
  static __device__ Pair abs(Pair a) { return __habs2(a); }
  static __device__ Pair min(Pair a, Pair b) {
    return __halves2half2(__hmin(__low2half(a), __low2half(b)),
                          __hmin(__high2half(a), __high2half(b)));
  }
  static __device__ Pair max(Pair a, Pair b) {
    return __halves2half2(__hmax(__low2half(a), __low2half(b)),
                          __hmax(__high2half(a), __high2half(b)));
  }
  static __device__ Pair exp2(Pair a) { return h2exp2(a); }
  static __device__ Pair sqrt(Pair a) { return h2sqrt(a); }
  static __device__ Pair rsqrt(Pair a) { return h2rsqrt(a); }
  static __device__ Pair eq(Pair a, Pair b) { return __heq2(a, b); }
  static __device__ Pair ne(Pair a, Pair b) { return __hne2(a, b); }
  static __device__ Pair lt(Pair a, Pair b) { return __hlt2(a, b); }
  static __device__ Pair le(Pair a, Pair b) { return __hle2(a, b); }
  static __device__ Pair gt(Pair a, Pair b) { return __hgt2(a, b); }
  static __device__ Pair ge(Pair a, Pair b) { return __hge2(a, b); }
  static __device__ bool low_true(Pair p) {
    return ::choreo::to_f32(low(p)) != 0.0f;
  }
  static __device__ bool high_true(Pair p) {
    return ::choreo::to_f32(high(p)) != 0.0f;
  }
};

template <>
struct PackedPairOps<::choreo::bf16> {
  using Pair = __hip_bfloat162;
  using Elem = __hip_bfloat16;
  static constexpr bool supported = true;
  static __device__ Pair pack(::choreo::bf16 lo, ::choreo::bf16 hi) {
    return Pair{::choreo::detail::bitCopy<Elem>(lo),
                ::choreo::detail::bitCopy<Elem>(hi)};
  }
  static __device__ ::choreo::bf16 low(Pair p) {
    return ::choreo::detail::bitCopy<::choreo::bf16>(p.x);
  }
  static __device__ ::choreo::bf16 high(Pair p) {
    return ::choreo::detail::bitCopy<::choreo::bf16>(p.y);
  }
  static __device__ Pair add(Pair a, Pair b) { return __hadd2(a, b); }
  static __device__ Pair sub(Pair a, Pair b) { return __hsub2(a, b); }
  static __device__ Pair mul(Pair a, Pair b) { return __hmul2(a, b); }
  static __device__ Pair div(Pair a, Pair b) { return __h2div(a, b); }
  static __device__ Pair fma(Pair a, Pair b, Pair c) {
    return __hfma2(a, b, c);
  }
  static __device__ Pair neg(Pair a) { return __hneg2(a); }
  static __device__ Pair abs(Pair a) { return __habs2(a); }
  static __device__ Pair min(Pair a, Pair b) { return __hmin2(a, b); }
  static __device__ Pair max(Pair a, Pair b) { return __hmax2(a, b); }
  static __device__ Pair exp2(Pair a) { return h2exp2(a); }
  static __device__ Pair sqrt(Pair a) { return h2sqrt(a); }
  static __device__ Pair rsqrt(Pair a) { return h2rsqrt(a); }
  static __device__ Pair eq(Pair a, Pair b) { return __heq2(a, b); }
  static __device__ Pair ne(Pair a, Pair b) { return __hne2(a, b); }
  static __device__ Pair lt(Pair a, Pair b) { return __hlt2(a, b); }
  static __device__ Pair le(Pair a, Pair b) { return __hle2(a, b); }
  static __device__ Pair gt(Pair a, Pair b) { return __hgt2(a, b); }
  static __device__ Pair ge(Pair a, Pair b) { return __hge2(a, b); }
  static __device__ bool low_true(Pair p) {
    return ::choreo::to_f32(low(p)) != 0.0f;
  }
  static __device__ bool high_true(Pair p) {
    return ::choreo::to_f32(high(p)) != 0.0f;
  }
};
  #elif defined(__CUDACC__)
template <>
struct PackedPairOps<::choreo::f16> {
  using Pair = __half2;
  using Elem = __half;
  static constexpr bool supported = true;
  static __device__ Pair pack(::choreo::f16 lo, ::choreo::f16 hi) {
    return __halves2half2(::choreo::detail::bitCopy<Elem>(lo),
                          ::choreo::detail::bitCopy<Elem>(hi));
  }
  static __device__ ::choreo::f16 low(Pair p) {
    return ::choreo::detail::bitCopy<::choreo::f16>(__low2half(p));
  }
  static __device__ ::choreo::f16 high(Pair p) {
    return ::choreo::detail::bitCopy<::choreo::f16>(__high2half(p));
  }
  static __device__ Pair add(Pair a, Pair b) { return __hadd2(a, b); }
  static __device__ Pair sub(Pair a, Pair b) { return __hsub2(a, b); }
  static __device__ Pair mul(Pair a, Pair b) { return __hmul2(a, b); }
  static __device__ Pair div(Pair a, Pair b) { return __h2div(a, b); }
  static __device__ Pair fma(Pair a, Pair b, Pair c) {
    return __hfma2(a, b, c);
  }
  static __device__ Pair neg(Pair a) { return __hneg2(a); }
  static __device__ Pair abs(Pair a) { return __habs2(a); }
  static __device__ Pair min(Pair a, Pair b) { return __hmin2(a, b); }
  static __device__ Pair max(Pair a, Pair b) { return __hmax2(a, b); }
  static __device__ Pair exp2(Pair a) { return h2exp2(a); }
  static __device__ Pair sqrt(Pair a) { return h2sqrt(a); }
  static __device__ Pair rsqrt(Pair a) { return h2rsqrt(a); }
  static __device__ Pair eq(Pair a, Pair b) { return __heq2(a, b); }
  static __device__ Pair ne(Pair a, Pair b) { return __hne2(a, b); }
  static __device__ Pair lt(Pair a, Pair b) { return __hlt2(a, b); }
  static __device__ Pair le(Pair a, Pair b) { return __hle2(a, b); }
  static __device__ Pair gt(Pair a, Pair b) { return __hgt2(a, b); }
  static __device__ Pair ge(Pair a, Pair b) { return __hge2(a, b); }
  static __device__ bool low_true(Pair p) {
    return ::choreo::to_f32(low(p)) != 0.0f;
  }
  static __device__ bool high_true(Pair p) {
    return ::choreo::to_f32(high(p)) != 0.0f;
  }
};

template <>
struct PackedPairOps<::choreo::bf16> {
  using Pair = __nv_bfloat162;
  using Elem = __nv_bfloat16;
  static constexpr bool supported = true;
  static __device__ Pair pack(::choreo::bf16 lo, ::choreo::bf16 hi) {
    return __halves2bfloat162(::choreo::detail::bitCopy<Elem>(lo),
                              ::choreo::detail::bitCopy<Elem>(hi));
  }
  static __device__ ::choreo::bf16 low(Pair p) {
    return ::choreo::detail::bitCopy<::choreo::bf16>(__low2bfloat16(p));
  }
  static __device__ ::choreo::bf16 high(Pair p) {
    return ::choreo::detail::bitCopy<::choreo::bf16>(__high2bfloat16(p));
  }
  static __device__ Pair add(Pair a, Pair b) { return __hadd2(a, b); }
  static __device__ Pair sub(Pair a, Pair b) { return __hsub2(a, b); }
  static __device__ Pair mul(Pair a, Pair b) { return __hmul2(a, b); }
  static __device__ Pair div(Pair a, Pair b) { return __h2div(a, b); }
  static __device__ Pair fma(Pair a, Pair b, Pair c) {
    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    Elem lo = __float2bfloat16(fmaf(__bfloat162float(__low2bfloat16(a)),
                                    __bfloat162float(__low2bfloat16(b)),
                                    __bfloat162float(__low2bfloat16(c))));
    Elem hi = __float2bfloat16(fmaf(__bfloat162float(__high2bfloat16(a)),
                                    __bfloat162float(__high2bfloat16(b)),
                                    __bfloat162float(__high2bfloat16(c))));
    return __halves2bfloat162(lo, hi);
    #else
    return __hfma2(a, b, c);
    #endif
  }
  static __device__ Pair neg(Pair a) { return __hneg2(a); }
  static __device__ Pair abs(Pair a) { return __habs2(a); }
  static __device__ Pair min(Pair a, Pair b) { return __hmin2(a, b); }
  static __device__ Pair max(Pair a, Pair b) { return __hmax2(a, b); }
  static __device__ Pair exp2(Pair a) { return h2exp2(a); }
  static __device__ Pair sqrt(Pair a) { return h2sqrt(a); }
  static __device__ Pair rsqrt(Pair a) { return h2rsqrt(a); }
  static __device__ Pair eq(Pair a, Pair b) { return __heq2(a, b); }
  static __device__ Pair ne(Pair a, Pair b) { return __hne2(a, b); }
  static __device__ Pair lt(Pair a, Pair b) { return __hlt2(a, b); }
  static __device__ Pair le(Pair a, Pair b) { return __hle2(a, b); }
  static __device__ Pair gt(Pair a, Pair b) { return __hgt2(a, b); }
  static __device__ Pair ge(Pair a, Pair b) { return __hge2(a, b); }
  static __device__ bool low_true(Pair p) {
    return ::choreo::to_f32(low(p)) != 0.0f;
  }
  static __device__ bool high_true(Pair p) {
    return ::choreo::to_f32(high(p)) != 0.0f;
  }
};
  #endif

template <typename T>
__device__ uint16_t PackedBits(const T& value) {
  return ::choreo::detail::bitCopy<uint16_t>(value);
}

template <typename T>
__device__ T FromPackedBits(uint16_t bits) {
  return ::choreo::detail::bitCopy<T>(bits);
}

template <typename T, std::size_t N>
struct NativeVectorOps {
  static constexpr bool supported =
      IsPackedHalf<T>::value && (N == 2 || N == 4 || N == 8);
  using Raw = std::conditional_t<N == 2, unsigned int,
                                 std::conditional_t<N == 4, uint2, uint4>>;
  static constexpr std::size_t alignment = alignof(Raw);

  template <std::size_t... I>
  static __device__ simd<T, N> load_words(const uint32_t* words,
                                          std::index_sequence<I...>) {
    simd<T, N> result{};
    ((result[2 * I] =
          FromPackedBits<T>(static_cast<uint16_t>(words[I] & 0xffffu)),
      result[2 * I + 1] =
          FromPackedBits<T>(static_cast<uint16_t>(words[I] >> 16))),
     ...);
    return result;
  }

  template <std::size_t... I>
  static __device__ void store_words(const simd<T, N>& value, uint32_t* words,
                                     std::index_sequence<I...>) {
    ((words[I] = static_cast<uint32_t>(PackedBits(value[2 * I])) |
                 (static_cast<uint32_t>(PackedBits(value[2 * I + 1])) << 16)),
     ...);
  }

  static __device__ simd<T, N> load(const T* ptr) {
    uint32_t words[N / 2] = {};
    if constexpr (N == 2) {
      words[0] = *reinterpret_cast<const unsigned int*>(ptr);
    } else if constexpr (N == 4) {
      uint2 raw = *reinterpret_cast<const uint2*>(ptr);
      words[0] = raw.x;
      words[1] = raw.y;
    } else {
      uint4 raw = *reinterpret_cast<const uint4*>(ptr);
      words[0] = raw.x;
      words[1] = raw.y;
      words[2] = raw.z;
      words[3] = raw.w;
    }
    return load_words(words, std::make_index_sequence<N / 2>{});
  }

  static __device__ void store(T* ptr, const simd<T, N>& value) {
    uint32_t words[N / 2] = {};
    store_words(value, words, std::make_index_sequence<N / 2>{});
    if constexpr (N == 2) {
      *reinterpret_cast<unsigned int*>(ptr) = words[0];
    } else if constexpr (N == 4) {
      *reinterpret_cast<uint2*>(ptr) = make_uint2(words[0], words[1]);
    } else {
      *reinterpret_cast<uint4*>(ptr) =
          make_uint4(words[0], words[1], words[2], words[3]);
    }
  }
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
  __device__ static void store(unsigned int* ptr,
                               const simd<unsigned int, 2>& value) {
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
  __device__ static void store(unsigned int* ptr,
                               const simd<unsigned int, 4>& value) {
    *reinterpret_cast<Native*>(ptr) =
        make_uint4(value[0], value[1], value[2], value[3]);
  }
};

  #define CHOREO_VEC_PACKED_BINARY_IMPL(NAME)                                  \
    template <typename T, std::size_t N, std::size_t... I>                     \
    __device__ simd<T, N> packed_##NAME##_impl(const simd<T, N>& lhs,          \
                                               const simd<T, N>& rhs,          \
                                               std::index_sequence<I...>) {    \
      using Ops = PackedPairOps<T>;                                            \
      using Pair = typename Ops::Pair;                                         \
      Pair pairs[] = {Ops::NAME(Ops::pack(lhs[2 * I], lhs[2 * I + 1]),         \
                                Ops::pack(rhs[2 * I], rhs[2 * I + 1]))...};    \
      simd<T, N> result{};                                                     \
      ((result[2 * I] = Ops::low(pairs[I]),                                    \
        result[2 * I + 1] = Ops::high(pairs[I])),                              \
       ...);                                                                   \
      return result;                                                           \
    }

CHOREO_VEC_PACKED_BINARY_IMPL(add)
CHOREO_VEC_PACKED_BINARY_IMPL(sub)
CHOREO_VEC_PACKED_BINARY_IMPL(mul)
CHOREO_VEC_PACKED_BINARY_IMPL(div)
CHOREO_VEC_PACKED_BINARY_IMPL(min)
CHOREO_VEC_PACKED_BINARY_IMPL(max)

  #undef CHOREO_VEC_PACKED_BINARY_IMPL

template <typename T, std::size_t N, std::size_t... I>
__device__ simd<T, N> packed_fma_impl(const simd<T, N>& a, const simd<T, N>& b,
                                      const simd<T, N>& c,
                                      std::index_sequence<I...>) {
  using Ops = PackedPairOps<T>;
  using Pair = typename Ops::Pair;
  Pair pairs[] = {Ops::fma(Ops::pack(a[2 * I], a[2 * I + 1]),
                           Ops::pack(b[2 * I], b[2 * I + 1]),
                           Ops::pack(c[2 * I], c[2 * I + 1]))...};
  simd<T, N> result{};
  ((result[2 * I] = Ops::low(pairs[I]),
    result[2 * I + 1] = Ops::high(pairs[I])),
   ...);
  return result;
}

  #define CHOREO_VEC_PACKED_UNARY_IMPL(NAME)                                   \
    template <typename T, std::size_t N, std::size_t... I>                     \
    __device__ simd<T, N> packed_##NAME##_impl(const simd<T, N>& value,        \
                                               std::index_sequence<I...>) {    \
      using Ops = PackedPairOps<T>;                                            \
      using Pair = typename Ops::Pair;                                         \
      Pair pairs[] = {                                                         \
          Ops::NAME(Ops::pack(value[2 * I], value[2 * I + 1]))...};            \
      simd<T, N> result{};                                                     \
      ((result[2 * I] = Ops::low(pairs[I]),                                    \
        result[2 * I + 1] = Ops::high(pairs[I])),                              \
       ...);                                                                   \
      return result;                                                           \
    }

CHOREO_VEC_PACKED_UNARY_IMPL(neg)
CHOREO_VEC_PACKED_UNARY_IMPL(abs)
CHOREO_VEC_PACKED_UNARY_IMPL(exp2)
CHOREO_VEC_PACKED_UNARY_IMPL(sqrt)
CHOREO_VEC_PACKED_UNARY_IMPL(rsqrt)

  #undef CHOREO_VEC_PACKED_UNARY_IMPL

  #define CHOREO_VEC_PACKED_COMPARE_IMPL(NAME)                                 \
    template <typename T, std::size_t N, std::size_t... I>                     \
    __device__ mask<N> packed_##NAME##_impl(const simd<T, N>& lhs,             \
                                            const simd<T, N>& rhs,             \
                                            std::index_sequence<I...>) {       \
      using Ops = PackedPairOps<T>;                                            \
      using Pair = typename Ops::Pair;                                         \
      Pair pairs[] = {Ops::NAME(Ops::pack(lhs[2 * I], lhs[2 * I + 1]),         \
                                Ops::pack(rhs[2 * I], rhs[2 * I + 1]))...};    \
      mask<N> result{};                                                        \
      ((result[2 * I] = Ops::low_true(pairs[I]),                               \
        result[2 * I + 1] = Ops::high_true(pairs[I])),                         \
       ...);                                                                   \
      return result;                                                           \
    }

CHOREO_VEC_PACKED_COMPARE_IMPL(eq)
CHOREO_VEC_PACKED_COMPARE_IMPL(ne)
CHOREO_VEC_PACKED_COMPARE_IMPL(lt)
CHOREO_VEC_PACKED_COMPARE_IMPL(le)
CHOREO_VEC_PACKED_COMPARE_IMPL(gt)
CHOREO_VEC_PACKED_COMPARE_IMPL(ge)

  #undef CHOREO_VEC_PACKED_COMPARE_IMPL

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

#define CHOREO_VEC_LANE_BINARY_IMPL(NAME, OP)                                  \
  template <typename T, std::size_t N, std::size_t... I>                       \
  __co_any__ simd<T, N> NAME(const simd<T, N>& lhs, const simd<T, N>& rhs,     \
                             std::index_sequence<I...>) {                      \
    return simd<T, N>{{(lhs[I] OP rhs[I])...}};                                \
  }

CHOREO_VEC_LANE_BINARY_IMPL(mod, %)
CHOREO_VEC_LANE_BINARY_IMPL(bit_and, &)
CHOREO_VEC_LANE_BINARY_IMPL(bit_or, |)
CHOREO_VEC_LANE_BINARY_IMPL(bit_xor, ^)
CHOREO_VEC_LANE_BINARY_IMPL(shl, <<)
CHOREO_VEC_LANE_BINARY_IMPL(shr, >>)

#undef CHOREO_VEC_LANE_BINARY_IMPL

#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  #define CHOREO_VEC_BINARY_IMPL(NAME, OP)                                     \
    template <typename T, std::size_t N, std::size_t... I>                     \
    __co_any__ simd<T, N> NAME(const simd<T, N>& lhs, const simd<T, N>& rhs,   \
                               std::index_sequence<I...>) {                    \
      if constexpr (PackedPairOps<T>::supported && (N % 2 == 0))               \
        return packed_##NAME##_impl<T, N>(lhs, rhs,                            \
                                          std::make_index_sequence<N / 2>{});  \
      return simd<T, N>{{(lhs[I] OP rhs[I])...}};                              \
    }
#else
  #define CHOREO_VEC_BINARY_IMPL(NAME, OP)                                     \
    template <typename T, std::size_t N, std::size_t... I>                     \
    __co_any__ simd<T, N> NAME(const simd<T, N>& lhs, const simd<T, N>& rhs,   \
                               std::index_sequence<I...>) {                    \
      return simd<T, N>{{(lhs[I] OP rhs[I])...}};                              \
    }
#endif

CHOREO_VEC_BINARY_IMPL(add, +)
CHOREO_VEC_BINARY_IMPL(sub, -)
CHOREO_VEC_BINARY_IMPL(mul, *)
CHOREO_VEC_BINARY_IMPL(div, /)

#undef CHOREO_VEC_BINARY_IMPL

#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
template <typename T, std::size_t N, std::size_t... I>
__co_any__ simd<T, N> neg_impl(const simd<T, N>& value,
                               std::index_sequence<I...>) {
  if constexpr (PackedPairOps<T>::supported && (N % 2 == 0))
    return packed_neg_impl<T, N>(value, std::make_index_sequence<N / 2>{});
  return simd<T, N>{{(-value[I])...}};
}
#else
template <typename T, std::size_t N, std::size_t... I>
__co_any__ simd<T, N> neg_impl(const simd<T, N>& value,
                               std::index_sequence<I...>) {
  return simd<T, N>{{(-value[I])...}};
}
#endif

template <typename T, std::size_t N, std::size_t... I>
__co_any__ simd<T, N> bitnot_impl(const simd<T, N>& value,
                                  std::index_sequence<I...>) {
  return simd<T, N>{{(~value[I])...}};
}

#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  #define CHOREO_VEC_COMPARE_IMPL(NAME, OP)                                    \
    template <typename T, std::size_t N, std::size_t... I>                     \
    __co_any__ mask<N> NAME(const simd<T, N>& lhs, const simd<T, N>& rhs,      \
                            std::index_sequence<I...>) {                       \
      if constexpr (PackedPairOps<T>::supported && (N % 2 == 0))               \
        return packed_##NAME##_impl<T, N>(lhs, rhs,                            \
                                          std::make_index_sequence<N / 2>{});  \
      return mask<N>{{(lhs[I] OP rhs[I])...}};                                 \
    }
#else
  #define CHOREO_VEC_COMPARE_IMPL(NAME, OP)                                    \
    template <typename T, std::size_t N, std::size_t... I>                     \
    __co_any__ mask<N> NAME(const simd<T, N>& lhs, const simd<T, N>& rhs,      \
                            std::index_sequence<I...>) {                       \
      return mask<N>{{(lhs[I] OP rhs[I])...}};                                 \
    }
#endif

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

template <typename To, typename From>
__co_any__ To cast_element(const From& value) {
#if defined(__CUDACC__) || defined(__HIPCC__)
  if constexpr (std::is_same_v<To, ::choreo::f16> ||
                std::is_same_v<To, ::choreo::bf16> ||
                std::is_same_v<From, ::choreo::f16> ||
                std::is_same_v<From, ::choreo::bf16>) {
    if constexpr (std::is_same_v<To, From>) return value;
    return ::choreo::utils::from_f32<To>(::choreo::to_f32(value));
  } else
#endif
    return static_cast<To>(value);
}

template <typename U, typename T, std::size_t N, std::size_t... I>
__co_any__ simd<U, N> cast_impl(const simd<T, N>& value,
                                std::index_sequence<I...>) {
  return simd<U, N>{{cast_element<U>(value[I])...}};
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

#if defined(__CUDACC__) || defined(__HIPCC__)
namespace detail {

template <typename T, std::size_t N, std::size_t... I>
__co_any__ simd<T, N> min_lane_impl(const simd<T, N>& lhs,
                                    const simd<T, N>& rhs,
                                    std::index_sequence<I...>) {
  if constexpr (IsPackedHalf<T>::value) {
    return simd<T, N>{{::choreo::utils::from_f32<T>(
        fminf(::choreo::to_f32(lhs[I]), ::choreo::to_f32(rhs[I])))...}};
  } else {
    return simd<T, N>{{(lhs[I] < rhs[I] ? lhs[I] : rhs[I])...}};
  }
}

template <typename T, std::size_t N, std::size_t... I>
__co_any__ simd<T, N> max_lane_impl(const simd<T, N>& lhs,
                                    const simd<T, N>& rhs,
                                    std::index_sequence<I...>) {
  if constexpr (IsPackedHalf<T>::value) {
    return simd<T, N>{{::choreo::utils::from_f32<T>(
        fmaxf(::choreo::to_f32(lhs[I]), ::choreo::to_f32(rhs[I])))...}};
  } else {
    return simd<T, N>{{(lhs[I] > rhs[I] ? lhs[I] : rhs[I])...}};
  }
}

template <typename T, std::size_t N, std::size_t... I>
__co_any__ simd<T, N> fma_lane_impl(const simd<T, N>& a, const simd<T, N>& b,
                                    const simd<T, N>& c,
                                    std::index_sequence<I...>) {
  if constexpr (IsPackedHalf<T>::value) {
    return simd<T, N>{{::choreo::utils::from_f32<T>(
        fmaf(::choreo::to_f32(a[I]), ::choreo::to_f32(b[I]),
             ::choreo::to_f32(c[I])))...}};
  } else {
    return simd<T, N>{
        {static_cast<T>(fmaf(static_cast<float>(a[I]), static_cast<float>(b[I]),
                             static_cast<float>(c[I])))...}};
  }
}

template <typename T, std::size_t N, std::size_t... I>
__co_any__ simd<T, N> abs_lane_impl(const simd<T, N>& value,
                                    std::index_sequence<I...>) {
  if constexpr (IsPackedHalf<T>::value) {
    return simd<T, N>{
        {::choreo::utils::from_f32<T>(fabsf(::choreo::to_f32(value[I])))...}};
  } else {
    return simd<T, N>{{static_cast<T>(fabsf(static_cast<float>(value[I])))...}};
  }
}

template <typename T, std::size_t N, std::size_t... I>
__co_any__ simd<T, N> exp2_lane_impl(const simd<T, N>& value,
                                     std::index_sequence<I...>) {
  if constexpr (IsPackedHalf<T>::value) {
    return simd<T, N>{
        {::choreo::utils::from_f32<T>(exp2f(::choreo::to_f32(value[I])))...}};
  } else {
    return simd<T, N>{{static_cast<T>(exp2f(static_cast<float>(value[I])))...}};
  }
}

template <typename T, std::size_t N, std::size_t... I>
__co_any__ simd<T, N> sqrt_lane_impl(const simd<T, N>& value,
                                     std::index_sequence<I...>) {
  if constexpr (IsPackedHalf<T>::value) {
    return simd<T, N>{
        {::choreo::utils::from_f32<T>(sqrtf(::choreo::to_f32(value[I])))...}};
  } else {
    return simd<T, N>{{static_cast<T>(sqrtf(static_cast<float>(value[I])))...}};
  }
}

template <typename T, std::size_t N, std::size_t... I>
__co_any__ simd<T, N> rsqrt_lane_impl(const simd<T, N>& value,
                                      std::index_sequence<I...>) {
  if constexpr (IsPackedHalf<T>::value) {
    return simd<T, N>{{::choreo::utils::from_f32<T>(
        1.0f / sqrtf(::choreo::to_f32(value[I])))...}};
  } else {
    return simd<T, N>{
        {static_cast<T>(1.0f / sqrtf(static_cast<float>(value[I])))...}};
  }
}

} // namespace detail

template <typename T, std::size_t N>
__co_any__ simd<T, N> min(const simd<T, N>& lhs, const simd<T, N>& rhs) {
  #if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  if constexpr (detail::PackedPairOps<T>::supported && (N % 2 == 0))
    return detail::packed_min_impl<T, N>(lhs, rhs,
                                         std::make_index_sequence<N / 2>{});
  #endif
  return detail::min_lane_impl(lhs, rhs, std::make_index_sequence<N>{});
}

template <typename T, std::size_t N>
__co_any__ simd<T, N> max(const simd<T, N>& lhs, const simd<T, N>& rhs) {
  #if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  if constexpr (detail::PackedPairOps<T>::supported && (N % 2 == 0))
    return detail::packed_max_impl<T, N>(lhs, rhs,
                                         std::make_index_sequence<N / 2>{});
  #endif
  return detail::max_lane_impl(lhs, rhs, std::make_index_sequence<N>{});
}

template <typename T, std::size_t N>
__co_any__ simd<T, N> fma(const simd<T, N>& a, const simd<T, N>& b,
                          const simd<T, N>& c) {
  #if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  if constexpr (detail::PackedPairOps<T>::supported && (N % 2 == 0))
    return detail::packed_fma_impl<T, N>(a, b, c,
                                         std::make_index_sequence<N / 2>{});
  #endif
  return detail::fma_lane_impl(a, b, c, std::make_index_sequence<N>{});
}

template <typename T, std::size_t N>
__co_any__ simd<T, N> abs(const simd<T, N>& value) {
  #if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  if constexpr (detail::PackedPairOps<T>::supported && (N % 2 == 0))
    return detail::packed_abs_impl<T, N>(value,
                                         std::make_index_sequence<N / 2>{});
  #endif
  return detail::abs_lane_impl(value, std::make_index_sequence<N>{});
}

template <typename T, std::size_t N>
__co_any__ simd<T, N> exp2(const simd<T, N>& value) {
  #if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  if constexpr (detail::PackedPairOps<T>::supported && (N % 2 == 0))
    return detail::packed_exp2_impl<T, N>(value,
                                          std::make_index_sequence<N / 2>{});
  #endif
  return detail::exp2_lane_impl(value, std::make_index_sequence<N>{});
}

template <typename T, std::size_t N>
__co_any__ simd<T, N> sqrt(const simd<T, N>& value) {
  #if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  if constexpr (detail::PackedPairOps<T>::supported && (N % 2 == 0))
    return detail::packed_sqrt_impl<T, N>(value,
                                          std::make_index_sequence<N / 2>{});
  #endif
  return detail::sqrt_lane_impl(value, std::make_index_sequence<N>{});
}

template <typename T, std::size_t N>
__co_any__ simd<T, N> rsqrt(const simd<T, N>& value) {
  #if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  if constexpr (detail::PackedPairOps<T>::supported && (N % 2 == 0))
    return detail::packed_rsqrt_impl<T, N>(value,
                                           std::make_index_sequence<N / 2>{});
  #endif
  return detail::rsqrt_lane_impl(value, std::make_index_sequence<N>{});
}
#endif

} // namespace vec
} // namespace choreo

#endif // __CHOREO_VEC_RUNTIME_H__
