// Copyright (c) Meta Platforms, Inc. and affiliates.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.

// Fused CPU kernels for the transformers, for x86 processors with AMX and AVX-512 (Sapphire Rapids and later).
//
// Every layer, including the 2D convolutions, is a matrix product on AMX tiles whose bias, activation, rotary
// embedding or residual is applied to each 32x32 block of the result while it is in the L1 cache. Threads work
// on one sequence at a time so that all intermediate values of a layer stay in the L2 cache.
//
// Compiled on first use by kernels.py, which also packs the weights and documents their layout.

#include <immintrin.h>
#include <omp.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace {

using bf16 = uint16_t;
using std::min;

constexpr int64_t BLOCK = 32;             // rows and columns of a block of the result
constexpr int64_t PANEL = BLOCK * BLOCK;  // weights between 32 inputs and 32 outputs
constexpr int64_t HEAD = 64;              // width of the separator's attention heads

inline int64_t blocks(int64_t size) { return (size + BLOCK - 1) / BLOCK; }
inline int64_t padded(int64_t size) { return blocks(size) * BLOCK; }

template <typename T>
class Buffer {
 public:
  // Returns uninitialized memory for ``size`` elements that is reused by the next call.
  T* get(int64_t size) {
    if (size > size_) {
      const size_t bytes = (size * sizeof(T) + 4095) / 4096 * 4096;
      data_.reset(static_cast<T*>(std::aligned_alloc(4096, bytes)));
      size_ = size;
    }
    return data_.get();
  }

  const T* data() const { return data_.get(); }

 private:
  struct Free {
    void operator()(T* data) const { std::free(data); }
  };
  std::unique_ptr<T, Free> data_;
  int64_t size_ = 0;
};

// ---------------------------------------------------------------------------------------------------------------------
// Vector functions

inline __m512 load(const bf16* x) { return _mm512_cvtpbh_ps((__m256bh)_mm256_loadu_si256((const __m256i*)x)); }

inline void store(bf16* out, __m512 low, __m512 high) {
  _mm512_storeu_si512(out, (__m512i)_mm512_cvtne2ps_pbh(high, low));
}

// exp(x) for x <= 88, with a relative error below 1e-4.
inline __m512 exp_ps(__m512 x) {
  const __m512 t = _mm512_mul_ps(x, _mm512_set1_ps(1.44269504f));
  const __m512 n = _mm512_roundscale_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m512 f = _mm512_sub_ps(t, n);
  __m512 p = _mm512_set1_ps(0.0096181291f);
  p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.0555041087f));
  p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.2402265070f));
  p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.6931471806f));
  p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.0f));
  return _mm512_scalef_ps(p, n);
}

inline __m512 sigmoid(__m512 x) {
  const __m512 one = _mm512_set1_ps(1.0f);
  return _mm512_div_ps(one, _mm512_add_ps(one, exp_ps(_mm512_sub_ps(_mm512_setzero_ps(), x))));
}

// x * cdf(x) for a cdf that is symmetric around 0, such as SiLU. As x / 2 + |x| * (cdf(|x|) - 1 / 2), only
// the second term has to be approximated, which is done by a parabola on each of 32 segments of [0, limit).
class Activation {
 public:
  template <typename Cdf>
  Activation(double limit, Cdf cdf) : limit_(limit), segments_(32 / limit) {
    auto even = [&](double x) { return x * (cdf(x) - 0.5); };
    for (int i = 0; i < 32; ++i) {
      const double width = limit / 32, center = (i + 0.5) * width, offset = width / 2 * std::sqrt(0.75);
      const double low = even(center - offset), middle = even(center), high = even(center + offset);
      const double a = (low + high - 2 * middle) / (2 * offset * offset), b = (high - low) / (2 * offset);
      square_[i] = a;
      linear_[i] = b - 2 * a * center;
      constant_[i] = middle - b * center + a * center * center;
    }
  }

  __m512 operator()(__m512 x) const {
    const __m512 magnitude = _mm512_abs_ps(x), half = _mm512_set1_ps(0.5f);
    const __m512i index = _mm512_cvttps_epi32(_mm512_mul_ps(magnitude, _mm512_set1_ps(segments_)));
    __m512 even = _mm512_fmadd_ps(lookup(square_, index), magnitude, lookup(linear_, index));
    even = _mm512_fmadd_ps(even, magnitude, lookup(constant_, index));
    const __mmask16 saturated = _mm512_cmp_ps_mask(magnitude, _mm512_set1_ps(limit_), _CMP_GE_OQ);
    even = _mm512_mask_mul_ps(even, saturated, magnitude, half);
    return _mm512_fmadd_ps(x, half, even);
  }

 private:
  static __m512 lookup(const float* table, __m512i index) {
    return _mm512_permutex2var_ps(_mm512_load_ps(table), index, _mm512_load_ps(table + 16));
  }

  alignas(64) float square_[32], linear_[32], constant_[32];
  float limit_, segments_;
};

const Activation silu(10.0, [](double x) { return 1 / (1 + std::exp(-x)); });

// GELU of 16-bit fixed-point numbers in units of 1 / 1024, computed like ``Activation`` with segments of 1 / 8.
constexpr float FIXED_POINT = 1024;

struct alignas(64) FixedPointGelu {
  FixedPointGelu() {
    auto even = [](double x) { return x * (0.5 * std::erfc(-x / std::sqrt(2.0)) - 0.5) * FIXED_POINT; };
    for (int i = 0; i < 32; ++i) {
      const double start = even(i / 8.0), middle = even((i + 0.5) / 8), end = even((i + 1) / 8.0);
      constant[i] = std::lround(start);
      linear[i] = std::lround(4 * middle - 3 * start - end);
      square[i] = std::lround(2 * start + 2 * end - 4 * middle);
    }
  }

  __m512i operator()(__m512i x) const {
    const __m512i magnitude = _mm512_abs_epi16(x), segment = _mm512_srli_epi16(magnitude, 7);
    const __m512i position = _mm512_and_si512(_mm512_slli_epi16(magnitude, 8), _mm512_set1_epi16(0x7f00));
    __m512i result = _mm512_mulhrs_epi16(position, _mm512_permutexvar_epi16(segment, _mm512_load_si512(square)));
    result = _mm512_add_epi16(result, _mm512_permutexvar_epi16(segment, _mm512_load_si512(linear)));
    result = _mm512_mulhrs_epi16(position, result);
    result = _mm512_add_epi16(result, _mm512_permutexvar_epi16(segment, _mm512_load_si512(constant)));
    const __mmask32 saturated = _mm512_cmpge_epu16_mask(magnitude, _mm512_set1_epi16(4096));
    result = _mm512_mask_srli_epi16(result, saturated, magnitude, 1);
    return _mm512_add_epi16(result, _mm512_srai_epi16(x, 1));
  }

  alignas(64) int16_t constant[32], linear[32], square[32];
};

const FixedPointGelu fixed_point_gelu;

// ---------------------------------------------------------------------------------------------------------------------
// Matrix products

struct alignas(64) TileConfig {
  uint8_t palette = 1, start_row = 0, reserved[14] = {};
  uint16_t colsb[16] = {};
  uint8_t rows[16] = {};
};

// Prepares the tiles for a block of ``rows`` rows. Tiles 0-3 hold the result, 4-5 the left and 6-7 the right factor.
inline void configure(int64_t rows) {
  thread_local int64_t configured = 0;
  if (rows == configured) return;
  const int top = min<int64_t>(rows, 16), bottom = rows - top;
  TileConfig config;
  for (int tile : {0, 1, 4}) config.rows[tile] = top;
  for (int tile : {2, 3, 5}) config.rows[tile] = bottom;
  for (int tile : {6, 7}) config.rows[tile] = 16;
  for (int tile = 0; tile < 8; ++tile) config.colsb[tile] = config.rows[tile] ? 64 : 0;
  _tile_loadconfig(&config);
  configured = rows;
}

// Tiles have to be released at the end of a parallel region, as other libraries configure them, too.
struct TileScope {
  TileScope() {
    configure(BLOCK);
  }
  ~TileScope() {
    configure(1);
    _tile_release();
    _mm_setcsr(csr);
  }
  const unsigned csr = [] {
    const unsigned value = _mm_getcsr();
    _mm_setcsr(value | 0x8040);  // flush denormals
    return value;
  }();
};

// Writes the product of ``rows`` <= 32 rows of 32 * ``steps`` inputs and a packed weight panel to ``out`` [rows, 32].
// The inputs of step ``s`` start at ``inputs[s] + offset`` and at every ``stride`` elements after that. They are loaded
// with a hint that they are not reused soon, which keeps the weights in the L1 cache.
inline void multiply(const bf16* const* inputs, int64_t offset, int64_t stride, int64_t steps, int64_t rows,
                     const bf16* weights, float* out, int64_t out_stride) {
  configure(rows);
  const int64_t bytes = stride * sizeof(bf16), out_bytes = out_stride * sizeof(float);
  _tile_zero(0);
  _tile_zero(1);
  if (rows > 16) {
    _tile_zero(2);
    _tile_zero(3);
    for (int64_t step = 0; step < steps; ++step, weights += PANEL) {
      const bf16* x = inputs[step] + offset;
      _tile_stream_loadd(4, x, bytes);
      _tile_loadd(6, weights, 64);
      _tile_dpbf16ps(0, 4, 6);
      _tile_loadd(7, weights + PANEL / 2, 64);
      _tile_dpbf16ps(1, 4, 7);
      _tile_stream_loadd(5, x + 16 * stride, bytes);
      _tile_dpbf16ps(2, 5, 6);
      _tile_dpbf16ps(3, 5, 7);
    }
    _tile_stored(2, out + 16 * out_stride, out_bytes);
    _tile_stored(3, out + 16 * out_stride + 16, out_bytes);
  } else {
    for (int64_t step = 0; step < steps; ++step, weights += PANEL) {
      _tile_stream_loadd(4, inputs[step] + offset, bytes);
      _tile_loadd(6, weights, 64);
      _tile_dpbf16ps(0, 4, 6);
      _tile_loadd(7, weights + PANEL / 2, 64);
      _tile_dpbf16ps(1, 4, 7);
    }
  }
  _tile_stored(0, out, out_bytes);
  _tile_stored(1, out + 16, out_bytes);
}

constexpr int64_t MAX_STEPS = 512;

// Input pointers of a layer that reads ``channels`` contiguous channels.
struct Inputs {
  Inputs() = default;
  Inputs(const bf16* x, int64_t channels) { add(x, channels); }
  void add(const bf16* x, int64_t channels) {
    for (int64_t c = 0; c < channels; c += BLOCK) pointers[steps++] = x + c;
  }
  const bf16* pointers[MAX_STEPS];
  int64_t steps = 0;
};

// Multiplies ``rows`` rows of ``inputs`` with ``weights`` and calls ``finish(row, column, count, block)`` for every
// block [count, 32] of the result.
template <typename Finish>
inline void linear(const Inputs& inputs, int64_t stride, int64_t rows, const bf16* weights, int64_t outputs,
                   Finish finish) {
  alignas(64) float block[PANEL];
  for (int64_t column = 0; column < outputs; column += BLOCK, weights += inputs.steps * PANEL) {
    for (int64_t row = 0; row < rows; row += BLOCK) {
      const int64_t count = min(BLOCK, rows - row);
      multiply(inputs.pointers, row * stride, stride, inputs.steps, count, weights, block, BLOCK);
      finish(row, column, count, block);
    }
  }
}

// The weights of a layer in 8-bit integers, whose columns are multiplied by ``scales``.
struct Quantized {
  // Returns the part of the layer for ``inputs`` inputs that computes the outputs from ``first`` on.
  Quantized columns(int64_t first, int64_t inputs) const { return {weights + first * inputs, scales + first}; }

  const int8_t* weights;
  const float* scales;
};

// Rows of 8-bit integers that are multiplied by ``scales``. The values are an array [dim / 64, rows, 64], as the rows
// of a block would compete for the same lines of the L1 cache if the distance between them was a large power of two.
struct QuantizedRows {
  Buffer<int8_t> values;
  Buffer<float> scales;
};

constexpr int64_t QUANTIZED_STEP = 64;                       // inputs per tile
constexpr int64_t QUANTIZED_PANEL = BLOCK * QUANTIZED_STEP;  // weights between 64 inputs and 32 outputs
constexpr int64_t QUANTIZED_STEPS = 8;                       // steps whose factors fit in the L1 cache together

// Calls ``interleave(step)`` during every step, which costs little as the tiles are multiplied by a separate unit.
template <typename Interleave>
inline void multiply_quantized(const int8_t* x, int64_t step_stride, int64_t steps, int64_t rows,
                               const int8_t* weights, int32_t* out, bool resume, Interleave interleave) {
  configure(rows);
  constexpr int64_t BYTES = BLOCK * sizeof(int32_t);
  int32_t* const bottom = out + 16 * BLOCK;
  if (resume) {
    _tile_loadd(0, out, BYTES);
    _tile_loadd(1, out + 16, BYTES);
  } else {
    _tile_zero(0);
    _tile_zero(1);
  }
  if (rows > 16) {
    if (resume) {
      _tile_loadd(2, bottom, BYTES);
      _tile_loadd(3, bottom + 16, BYTES);
    } else {
      _tile_zero(2);
      _tile_zero(3);
    }
    for (int64_t step = 0; step < steps; ++step, x += step_stride, weights += QUANTIZED_PANEL) {
      _tile_loadd(4, x, 64);
      _tile_loadd(6, weights, 64);
      _tile_dpbssd(0, 4, 6);
      _tile_loadd(7, weights + QUANTIZED_PANEL / 2, 64);
      _tile_dpbssd(1, 4, 7);
      _tile_loadd(5, x + 16 * 64, 64);
      _tile_dpbssd(2, 5, 6);
      _tile_dpbssd(3, 5, 7);
      interleave(step);
    }
    _tile_stored(2, bottom, BYTES);
    _tile_stored(3, bottom + 16, BYTES);
  } else {
    for (int64_t step = 0; step < steps; ++step, x += step_stride, weights += QUANTIZED_PANEL) {
      _tile_loadd(4, x, 64);
      _tile_loadd(6, weights, 64);
      _tile_dpbssd(0, 4, 6);
      _tile_loadd(7, weights + QUANTIZED_PANEL / 2, 64);
      _tile_dpbssd(1, 4, 7);
      interleave(step);
    }
  }
  _tile_stored(0, out, BYTES);
  _tile_stored(1, out + 16, BYTES);
}

// Multiplies ``x`` [rows, dim] with ``layer`` and calls ``finish(row, column, count, sums)`` for parts [count, 32] of
// the result, which still have to be multiplied by the scales of their rows and columns. A block of the result is
// finished while the next one is computed.
template <typename Finish>
inline void linear_sums(const QuantizedRows& x, int64_t dim, int64_t rows, Quantized layer, int64_t outputs,
                        Finish finish) {
  thread_local Buffer<int32_t> sum_buffer;
  int32_t* sums = sum_buffer.get(padded(rows) * BLOCK);
  const int64_t steps = dim / QUANTIZED_STEP;
  const int8_t* weights = layer.weights;
  int64_t pending_row = 0, pending_end = 0, pending_column = 0;  // rows that are computed but not finished
  const auto finish_rows = [&](int64_t count) {
    count = min(count, pending_end - pending_row);
    if (count <= 0) return;
    finish(pending_row, pending_column, count, sums + pending_row * BLOCK);
    pending_row += count;
  };
  for (int64_t column = 0; column < outputs; column += BLOCK) {
    for (int64_t step = 0; step < steps; step += QUANTIZED_STEPS) {
      const int64_t count = min(QUANTIZED_STEPS, steps - step), share = (BLOCK + count - 1) / count;
      const int8_t* next = weights + count * QUANTIZED_PANEL;
      for (int64_t row = 0; row < rows; row += BLOCK) {
        const int64_t size = min(BLOCK, rows - row);
        multiply_quantized(x.values.data() + (step * rows + row) * QUANTIZED_STEP, rows * QUANTIZED_STEP, count, size,
                           weights, sums + row * BLOCK, step > 0, [&](int64_t) { finish_rows(share); });
        if (step + count == steps) {
          pending_row = row;
          pending_end = row + size;
          pending_column = column;
        }
      }
      weights = next;
    }
  }
  finish_rows(BLOCK);
}

// Like ``linear`` for ``x`` [rows, dim] in 8-bit integers.
template <typename Finish>
inline void linear(const QuantizedRows& x, int64_t dim, int64_t rows, Quantized layer, int64_t outputs,
                   Finish finish) {
  linear_sums(x, dim, rows, layer, outputs, [&](int64_t row, int64_t column, int64_t count, const int32_t* sums) {
    alignas(64) float block[PANEL];
    const __m512 low = _mm512_loadu_ps(layer.scales + column), high = _mm512_loadu_ps(layer.scales + column + 16);
    for (int64_t i = 0; i < count; ++i, sums += BLOCK) {
      const __m512 scale = _mm512_set1_ps(x.scales.data()[row + i]);
      _mm512_store_ps(block + i * BLOCK,
                      _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_load_si512(sums)), _mm512_mul_ps(scale, low)));
      _mm512_store_ps(block + i * BLOCK + 16,
                      _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_load_si512(sums + 16)), _mm512_mul_ps(scale, high)));
    }
    finish(row, column, count, block);
  });
}

// Writes x + bias, after an optional activation, to ``out`` [rows, stride].
template <typename Function>
inline auto write(bf16* out, int64_t stride, const float* bias, Function function) {
  return [=](int64_t row, int64_t column, int64_t count, const float* block) {
    const __m512 b0 = bias ? _mm512_loadu_ps(bias + column) : _mm512_setzero_ps();
    const __m512 b1 = bias ? _mm512_loadu_ps(bias + column + 16) : _mm512_setzero_ps();
    for (int64_t i = 0; i < count; ++i, block += BLOCK) {
      store(out + (row + i) * stride + column, function(_mm512_add_ps(_mm512_load_ps(block), b0)),
            function(_mm512_add_ps(_mm512_load_ps(block + 16), b1)));
    }
  };
}

inline auto write(bf16* out, int64_t stride, const float* bias = nullptr) {
  return write(out, stride, bias, [](__m512 x) { return x; });
}

// Adds x + bias to ``out`` [rows, stride].
inline auto accumulate(bf16* out, int64_t stride, const float* bias = nullptr) {
  return [=](int64_t row, int64_t column, int64_t count, const float* block) {
    const __m512 b0 = bias ? _mm512_loadu_ps(bias + column) : _mm512_setzero_ps();
    const __m512 b1 = bias ? _mm512_loadu_ps(bias + column + 16) : _mm512_setzero_ps();
    for (int64_t i = 0; i < count; ++i, block += BLOCK) {
      bf16* target = out + (row + i) * stride + column;
      store(target, _mm512_add_ps(load(target), _mm512_add_ps(_mm512_load_ps(block), b0)),
            _mm512_add_ps(load(target + 16), _mm512_add_ps(_mm512_load_ps(block + 16), b1)));
    }
  };
}

// ---------------------------------------------------------------------------------------------------------------------
// Normalization

inline float square_sum(const bf16* x, int64_t dim) {
  __m512 sum = _mm512_setzero_ps();
  for (int64_t i = 0; i < dim; i += 32) {
    const __m512bh v = (__m512bh)_mm512_loadu_si512(x + i);
    sum = _mm512_dpbf16_ps(sum, v, v);
  }
  return _mm512_reduce_add_ps(sum);
}

inline float inverse_rms(const bf16* x, int64_t dim, float eps) {
  return 1 / std::sqrt(square_sum(x, dim) / dim + eps);
}

// Rounds ``x`` [rows, dim] to 8-bit integers with a scale per row, after an optional RMS normalization.
inline void quantize(const bf16* x, int64_t rows, int64_t dim, bool normalize, float eps, QuantizedRows& out) {
  int8_t* values = out.values.get(rows * dim);
  float* scales = out.scales.get(rows);
  for (int64_t row = 0; row < rows; ++row, x += dim) {
    __m512i magnitude = _mm512_setzero_si512();
    for (int64_t i = 0; i < dim; i += 32) {
      const __m512i v = _mm512_and_si512(_mm512_loadu_si512(x + i), _mm512_set1_epi16(0x7fff));
      magnitude = _mm512_max_epu16(magnitude, v);
    }
    const __m512i largest = _mm512_max_epi32(_mm512_slli_epi32(magnitude, 16),
                                             _mm512_and_si512(magnitude, _mm512_set1_epi32(0x7fff0000)));
    const float limit = std::max(_mm512_reduce_max_ps(_mm512_castsi512_ps(largest)), 1e-30f);
    const __m512 inverse = _mm512_set1_ps(127 / limit);
    for (int64_t i = 0; i < dim; i += 16) {
      int8_t* target = values + (i / QUANTIZED_STEP * rows + row) * QUANTIZED_STEP + i % QUANTIZED_STEP;
      _mm_store_si128((__m128i*)target,
                      _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(load(x + i), inverse))));
    }
    scales[row] = limit / 127 * (normalize ? inverse_rms(x, dim, eps) : 1);
  }
}

// Rounds activations ``x`` [dim / 32, rows, 32] >= -0.17 in units of 1 / 1024 to 8-bit integers with a scale per row.
// ``largest`` holds the maxima of the 32 columns of each row.
inline void quantize(const int16_t* x, __m512i* largest, int64_t rows, int64_t dim, QuantizedRows& out) {
  int8_t* values = out.values.get(rows * dim);
  float* scales = out.scales.get(rows);
  for (int64_t row = 0; row < rows; ++row) {
    const __m512i odd = _mm512_srai_epi32(largest[row], 16);
    const __m512i even = _mm512_srai_epi32(_mm512_slli_epi32(largest[row], 16), 16);
    const int32_t limit = std::max(_mm512_reduce_max_epi32(_mm512_max_epi32(odd, even)), 256);
    const int32_t factor = 127 * 32768 / limit;
    scales[row] = 32768 / (factor * FIXED_POINT);
    largest[row] = _mm512_set1_epi16(factor);
  }
  for (int64_t column = 0; column < dim; column += BLOCK, x += rows * BLOCK) {
    int8_t* target = values + column / QUANTIZED_STEP * rows * QUANTIZED_STEP + column % QUANTIZED_STEP;
    for (int64_t row = 0; row < rows; ++row) {
      const __m512i value = _mm512_mulhrs_epi16(_mm512_load_si512(x + row * BLOCK), largest[row]);
      _mm256_store_si256((__m256i*)(target + row * QUANTIZED_STEP), _mm512_cvtepi16_epi8(value));
    }
  }
}

// RMS normalization of each row. The weights of the norm are optional as they can be part of the next layer.
inline void rms_norm(const bf16* x, int64_t stride, int64_t rows, int64_t dim, float eps, const float* weight,
                     const float* residual, bf16* out, int64_t out_stride) {
  for (int64_t row = 0; row < rows; ++row, x += stride, out += out_stride) {
    const __m512 scale = _mm512_set1_ps(inverse_rms(x, dim, eps));
    for (int64_t i = 0; i < dim; i += 32) {
      __m512 low = _mm512_mul_ps(load(x + i), scale), high = _mm512_mul_ps(load(x + i + 16), scale);
      if (weight) {
        low = _mm512_mul_ps(low, _mm512_loadu_ps(weight + i));
        high = _mm512_mul_ps(high, _mm512_loadu_ps(weight + i + 16));
      }
      if (residual) {
        low = _mm512_add_ps(low, _mm512_loadu_ps(residual + i));
        high = _mm512_add_ps(high, _mm512_loadu_ps(residual + i + 16));
      }
      store(out + i, low, high);
    }
  }
}

// Layer normalization of each row without its weights and bias, which are part of the next layer.
inline void layer_norm(const bf16* x, int64_t rows, int64_t dim, float eps, bf16* out) {
  for (int64_t row = 0; row < rows; ++row, x += dim, out += dim) {
    __m512 sum = _mm512_setzero_ps(), squares = _mm512_setzero_ps();
    for (int64_t i = 0; i < dim; i += 16) {
      const __m512 v = load(x + i);
      sum = _mm512_add_ps(sum, v);
      squares = _mm512_fmadd_ps(v, v, squares);
    }
    const float mean = _mm512_reduce_add_ps(sum) / dim;
    const float variance = _mm512_reduce_add_ps(squares) / dim - mean * mean;
    const __m512 scale = _mm512_set1_ps(1 / std::sqrt(variance + eps)), shift = _mm512_set1_ps(mean);
    for (int64_t i = 0; i < dim; i += 32) {
      store(out + i, _mm512_mul_ps(_mm512_sub_ps(load(x + i), shift), scale),
            _mm512_mul_ps(_mm512_sub_ps(load(x + i + 16), shift), scale));
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// Attention

inline void transpose16(const __m512i* in, __m512i* out) {
  __m512i a[16], b[16];
  for (int i = 0; i < 16; i += 2) {
    a[i] = _mm512_unpacklo_epi32(in[i], in[i + 1]);
    a[i + 1] = _mm512_unpackhi_epi32(in[i], in[i + 1]);
  }
  for (int i = 0; i < 16; i += 4) {
    b[i] = _mm512_unpacklo_epi64(a[i], a[i + 2]);
    b[i + 1] = _mm512_unpackhi_epi64(a[i], a[i + 2]);
    b[i + 2] = _mm512_unpacklo_epi64(a[i + 1], a[i + 3]);
    b[i + 3] = _mm512_unpackhi_epi64(a[i + 1], a[i + 3]);
  }
  for (int i = 0; i < 4; ++i) {
    a[i] = _mm512_shuffle_i32x4(b[i], b[i + 4], 0x88);
    a[i + 4] = _mm512_shuffle_i32x4(b[i], b[i + 4], 0xdd);
    a[i + 8] = _mm512_shuffle_i32x4(b[i + 8], b[i + 12], 0x88);
    a[i + 12] = _mm512_shuffle_i32x4(b[i + 8], b[i + 12], 0xdd);
  }
  for (int i = 0; i < 4; ++i) {
    out[i] = _mm512_shuffle_i32x4(a[i], a[i + 8], 0x88);
    out[i + 8] = _mm512_shuffle_i32x4(a[i], a[i + 8], 0xdd);
    out[i + 4] = _mm512_shuffle_i32x4(a[i + 4], a[i + 12], 0x88);
    out[i + 12] = _mm512_shuffle_i32x4(a[i + 4], a[i + 12], 0xdd);
  }
}

// Column of a block of 32 scores that belongs to key ``i``. The order makes up for the one of _mm512_packs_epi32.
inline int64_t score_column(int64_t i) { return i / 8 * 4 + i % 4 + (i & 4) * 4; }

// Packs keys [rows, dim] into the weights that map a query to its scores. Returns the largest norm of a key.
inline float pack_keys(const bf16* keys, int64_t stride, int64_t rows, int64_t dim, bf16* out) {
  __m512i in[BLOCK];
  for (int64_t row = 0; row < padded(rows); row += BLOCK) {
    for (int64_t i = 0; i < dim; i += BLOCK, out += PANEL) {
      for (int64_t j = 0; j < BLOCK; ++j) {
        in[score_column(j)] =
            row + j < rows ? _mm512_loadu_si512(keys + (row + j) * stride + i) : _mm512_setzero_si512();
      }
      transpose16(in, (__m512i*)out);
      transpose16(in + 16, (__m512i*)(out + PANEL / 2));
    }
  }
  float largest = 0;
  for (int64_t row = 0; row < rows; ++row) largest = std::max(largest, square_sum(keys + row * stride, dim));
  return std::sqrt(largest);
}

// Packs values [rows, dim] into the weights that map attention probabilities to outputs.
inline void pack_values(const bf16* values, int64_t stride, int64_t rows, int64_t dim, bf16* out) {
  const __m512i low = _mm512_set_epi16(47, 15, 46, 14, 45, 13, 44, 12, 43, 11, 42, 10, 41, 9, 40, 8, 39, 7, 38, 6, 37,
                                       5, 36, 4, 35, 3, 34, 2, 33, 1, 32, 0);
  const __m512i high = _mm512_add_epi16(low, _mm512_set1_epi16(16));
  for (int64_t column = 0; column < dim; column += BLOCK) {
    for (int64_t row = 0; row < padded(rows); row += 2) {
      const bf16* x = values + row * stride + column;
      const __m512i a = row < rows ? _mm512_loadu_si512(x) : _mm512_setzero_si512();
      const __m512i b = row + 1 < rows ? _mm512_loadu_si512(x + stride) : _mm512_setzero_si512();
      bf16* target = out + column * padded(rows) + row / BLOCK * PANEL + row % BLOCK * 16;
      _mm512_store_si512(target, _mm512_permutex2var_epi16(a, low, b));
      _mm512_store_si512(target + PANEL / 2, _mm512_permutex2var_epi16(a, high, b));
    }
  }
}

// Scores are logarithms to the base 2 in units of 1 / 128, as set by the scale of the keys. An integer score is then
// already close to the bits of the probability in bfloat16: Its upper bits are the exponent, except for a bias, and
// its lower 7 bits only have to be mapped to those of the mantissa.
constexpr int64_t EXPONENT_BIAS = 127 * 128;
constexpr float LARGEST_SCORE = 100 * 128;  // leaves room for sums of probabilities

struct alignas(64) MantissaTable {
  MantissaTable() {
    for (int i = 0; i < 128; ++i) offsets[i] = i - std::lround(128 * (std::exp2(i / 128.0) - 1));
  }
  int8_t offsets[128];
};

const MantissaTable mantissa;

// Turns ``scores`` [rows, 32] into probabilities that are not normalized and adds them to the ``sums`` of their rows.
inline void exponentiate(const float* scores, int64_t stride, const float* bias, int64_t bias_stride,
                         const float* shifts, int64_t rows, __mmask32 mask, bf16* out, int64_t out_stride,
                         __m512* sums) {
  const __m512i low_table = _mm512_load_si512(mantissa.offsets), high_table = _mm512_load_si512(mantissa.offsets + 64);
  const __m512i exponent_bias = _mm512_set1_epi16(EXPONENT_BIAS);
  const __m512bh ones = (__m512bh)_mm512_set1_epi16(0x3f80);
  for (int64_t row = 0; row < rows; ++row, scores += stride, out += out_stride) {
    __m512 a = _mm512_loadu_ps(scores), b = _mm512_loadu_ps(scores + 16);
    if (bias) {
      a = _mm512_add_ps(a, _mm512_loadu_ps(bias + row * bias_stride));
      b = _mm512_add_ps(b, _mm512_loadu_ps(bias + row * bias_stride + 16));
    }
    if (shifts) {
      a = _mm512_sub_ps(a, _mm512_set1_ps(shifts[row]));
      b = _mm512_sub_ps(b, _mm512_set1_ps(shifts[row]));
    }
    const __m512i score = _mm512_packs_epi32(_mm512_cvtps_epi32(a), _mm512_cvtps_epi32(b));
    const __m512i offset = _mm512_maskz_permutex2var_epi8(0x5555555555555555, low_table, score, high_table);
    __m512i bits = _mm512_sub_epi16(_mm512_adds_epi16(score, exponent_bias), offset);
    bits = _mm512_maskz_max_epi16(mask, bits, _mm512_setzero_si512());
    _mm512_storeu_si512(out, bits);
    sums[row] = _mm512_dpbf16_ps(sums[row], (__m512bh)bits, ones);
  }
}

// Attends from ``queries`` [rows, query_dim] to packed keys and values. ``key_norm`` is the largest norm of a key and
// ``bias`` [rows, padded length] is added to the scores, whose columns have the order given by ``score_column``.
// Calls ``finish(row, column, count, block, inverse_sums)`` for every block [count, 32] of the result, whose rows are
// not multiplied by the inverse sums of the probabilities yet.
template <typename Finish>
inline void attend(const bf16* queries, int64_t stride, int64_t rows, int64_t query_dim, const bf16* keys,
                   float key_norm, const bf16* values, int64_t length, int64_t value_dim, const float* bias,
                   float largest_bias, Finish finish) {
  thread_local Buffer<float> score_buffer;
  thread_local Buffer<bf16> probability_buffer;
  const int64_t width = padded(length);
  float* scores = score_buffer.get(BLOCK * width);
  bf16* probabilities = probability_buffer.get(BLOCK * width);
  const Inputs query(queries, query_dim), probability(probabilities, width);
  alignas(64) float block[PANEL], inverse_sums[BLOCK], shifts[BLOCK];
  const auto mask = [&](int64_t column) {
    return column + BLOCK <= length ? 0xffffffff : (uint32_t{1} << (length - column)) - 1;
  };
  for (int64_t row = 0; row < rows; row += BLOCK) {
    const int64_t count = min(BLOCK, rows - row);
    const float* row_bias = bias ? bias + row * width : nullptr;
    float largest = 0;
    for (int64_t i = 0; i < count; ++i) {
      largest = std::max(largest, square_sum(queries + (row + i) * stride, query_dim));
    }
    // Scores only have to be shifted by their maximum if they may be too large.
    const bool shifted = !(std::sqrt(largest) * key_norm + largest_bias <= LARGEST_SCORE);
    __m512 sums[BLOCK];
    for (int64_t i = 0; i < count; ++i) sums[i] = _mm512_setzero_ps();
    for (int64_t column = 0; column < width; column += BLOCK) {
      float* target = shifted ? scores + column : block;
      multiply(query.pointers, row * stride, stride, query.steps, count, keys + column * query.steps * BLOCK, target,
               shifted ? width : BLOCK);
      if (!shifted) {
        exponentiate(block, BLOCK, row_bias ? row_bias + column : nullptr, width, nullptr, count, mask(column),
                     probabilities + column, width, sums);
      }
    }
    if (shifted) {
      for (int64_t i = 0; i < count; ++i) {
        shifts[i] = -INFINITY;
        for (int64_t j = 0; j < length; ++j) {
          const int64_t column = j / BLOCK * BLOCK + score_column(j % BLOCK);
          shifts[i] = std::max(shifts[i], scores[i * width + column] + (bias ? row_bias[i * width + column] : 0));
        }
      }
      for (int64_t column = 0; column < width; column += BLOCK) {
        exponentiate(scores + column, width, row_bias ? row_bias + column : nullptr, width, shifts, count,
                     mask(column), probabilities + column, width, sums);
      }
    }
    for (int64_t i = 0; i < count; ++i) inverse_sums[i] = 1 / _mm512_reduce_add_ps(sums[i]);
    for (int64_t column = 0; column < value_dim; column += BLOCK) {
      multiply(probability.pointers, 0, width, probability.steps, count, values + column * width, block, BLOCK);
      finish(row, column, count, block, inverse_sums);
    }
  }
}

// Writes to ``out`` [rows, stride] after rotating each pair of adjacent channels by the angles of its row.
inline auto rotate(bf16* out, int64_t stride, int64_t head_dim, const float* cosine, const float* sine) {
  return [=](int64_t row, int64_t column, int64_t count, const float* block) {
    for (int64_t i = 0; i < count; ++i, block += BLOCK) {
      const int64_t angle = (row + i) * head_dim + column % head_dim;
      __m512 half[2];
      for (int64_t j = 0; j < 2; ++j) {
        const __m512 x = _mm512_load_ps(block + 16 * j), swapped = _mm512_permute_ps(x, 0xb1);
        half[j] = _mm512_fmaddsub_ps(x, _mm512_loadu_ps(cosine + angle + 16 * j),
                                     _mm512_mul_ps(swapped, _mm512_loadu_ps(sine + angle + 16 * j)));
      }
      store(out + (row + i) * stride + column, half[0], half[1]);
    }
  };
}

// ---------------------------------------------------------------------------------------------------------------------
// Transformer blocks of the separator

struct Block {
  int64_t dim, heads, kernel_size;
  Quantized qkv, gate, out, expand, contract;
  const float *gate_bias, *expand_bias, *contract_bias, *norm;
  const float *value_gain, *bias;
  const bf16 *conv_in, *conv_out;
  const float *conv_in_bias, *conv_weight, *conv_bias, *conv_norm, *conv_out_bias;
  double largest_bias;
};

constexpr float EPS = 1e-24f;
constexpr int64_t FEED_FORWARD_ROWS = 256;
constexpr int64_t HIDDEN_PART = 512;  // hidden units that are computed at once

struct Scratch {
  Buffer<bf16> sequence, normalized, queries, keys, values, attended, hidden, packed_keys, packed_values;
  Buffer<float> gates, convolved;
  Buffer<int16_t> activations;
  QuantizedRows quantized, quantized_hidden;
};

inline Scratch& scratch() {
  thread_local Scratch instance;
  return instance;
}

void attention(const Block& block, bf16* x, int64_t length, const float* cosine, const float* sine) {
  Scratch& s = scratch();
  const int64_t dim = block.dim, width = block.heads * HEAD, size = padded(length);
  bf16 *queries = s.queries.get(length * HEAD), *keys = s.keys.get(length * HEAD);
  bf16 *values = s.values.get(length * HEAD), *attended = s.attended.get(length * width);
  bf16 *packed_keys = s.packed_keys.get(size * HEAD), *packed_values = s.packed_values.get(size * HEAD);
  float* gates = s.gates.get(length * BLOCK);

  quantize(x, length, dim, true, EPS, s.quantized);
  linear(s.quantized, dim, length, block.gate, BLOCK, [&](int64_t row, int64_t, int64_t count, const float* gate) {
    for (int64_t i = 0; i < count; ++i) {
      _mm512_storeu_ps(gates + (row + i) * BLOCK,
                       sigmoid(_mm512_add_ps(_mm512_load_ps(gate + i * BLOCK), _mm512_loadu_ps(block.gate_bias))));
    }
  });
  for (int64_t head = 0; head < block.heads; ++head) {
    const auto project = [&](int64_t part, auto finish) {
      linear(s.quantized, dim, length, block.qkv.columns(part * width + head * HEAD, dim), HEAD, finish);
    };
    project(0, rotate(queries, HEAD, HEAD, cosine, sine));
    project(1, rotate(keys, HEAD, HEAD, cosine, sine));
    project(2, write(values, HEAD));
    const float key_norm = pack_keys(keys, HEAD, length, HEAD, packed_keys);
    pack_values(values, HEAD, length, HEAD, packed_values);
    const __m512 gain = _mm512_set1_ps(block.value_gain ? block.value_gain[head] : 0);
    attend(queries, HEAD, length, HEAD, packed_keys, key_norm, packed_values, length, HEAD,
           block.bias ? block.bias + head * length * size : nullptr, block.largest_bias,
           [&](int64_t row, int64_t column, int64_t count, const float* result, const float* inverse_sums) {
             for (int64_t i = 0; i < count; ++i, result += BLOCK) {
               const __m512 gate = _mm512_set1_ps(gates[(row + i) * BLOCK + head]);
               const __m512 scale = _mm512_mul_ps(gate, _mm512_set1_ps(inverse_sums[i]));
               __m512 low = _mm512_mul_ps(_mm512_load_ps(result), scale);
               __m512 high = _mm512_mul_ps(_mm512_load_ps(result + 16), scale);
               if (block.value_gain) {
                 const __m512 share = _mm512_mul_ps(gate, gain);
                 const bf16* value = values + (row + i) * HEAD + column;
                 low = _mm512_fmadd_ps(load(value), share, low);
                 high = _mm512_fmadd_ps(load(value + 16), share, high);
               }
               store(attended + (row + i) * width + head * HEAD + column, low, high);
             }
           });
  }
  quantize(attended, length, width, false, 0, s.quantized);
  linear(s.quantized, width, length, block.out, dim, accumulate(x, dim));
}

// Computes the hidden units in parts so that everything but the weights stays in the L2 cache. The units of a part are
// in the order in which _mm512_packs_epi32 returns them.
void feed_forward(const Block& block, bf16* x, int64_t length) {
  Scratch& s = scratch();
  const int64_t dim = block.dim;
  int16_t* hidden = s.activations.get(FEED_FORWARD_ROWS * HIDDEN_PART);
  __m512i largest[FEED_FORWARD_ROWS];
  const __m512 unit = _mm512_set1_ps(FIXED_POINT);
  for (int64_t start = 0; start < length; start += FEED_FORWARD_ROWS, x += FEED_FORWARD_ROWS * dim) {
    const int64_t rows = min(FEED_FORWARD_ROWS, length - start);
    quantize(x, rows, dim, true, EPS, s.quantized);
    for (int64_t part = 0; part < 4 * dim; part += HIDDEN_PART) {
      const Quantized expand = block.expand.columns(part, dim);
      const Quantized contract = {block.contract.weights + part * dim,
                                  block.contract.scales + part / HIDDEN_PART * dim};
      const float* bias = block.expand_bias + part;
      std::fill(largest, largest + rows, _mm512_setzero_si512());
      linear_sums(s.quantized, dim, rows, expand, HIDDEN_PART,
                  [&](int64_t row, int64_t column, int64_t count, const int32_t* sums) {
                    const __m512 low = _mm512_mul_ps(_mm512_loadu_ps(expand.scales + column), unit);
                    const __m512 high = _mm512_mul_ps(_mm512_loadu_ps(expand.scales + column + 16), unit);
                    const __m512 low_bias = _mm512_mul_ps(_mm512_loadu_ps(bias + column), unit);
                    const __m512 high_bias = _mm512_mul_ps(_mm512_loadu_ps(bias + column + 16), unit);
                    for (int64_t i = row; i < row + count; ++i, sums += BLOCK) {
                      const __m512 scale = _mm512_set1_ps(s.quantized.scales.data()[i]);
                      __m512 a = _mm512_cvtepi32_ps(_mm512_load_si512(sums));
                      __m512 b = _mm512_cvtepi32_ps(_mm512_load_si512(sums + 16));
                      a = _mm512_fmadd_ps(a, _mm512_mul_ps(scale, low), low_bias);
                      b = _mm512_fmadd_ps(b, _mm512_mul_ps(scale, high), high_bias);
                      const __m512i value =
                          fixed_point_gelu(_mm512_packs_epi32(_mm512_cvtps_epi32(a), _mm512_cvtps_epi32(b)));
                      largest[i] = _mm512_max_epi16(largest[i], value);
                      _mm512_store_si512(hidden + column * rows + i * BLOCK, value);
                    }
                  });
      quantize(hidden, largest, rows, HIDDEN_PART, s.quantized_hidden);
      const bool last = part + HIDDEN_PART == 4 * dim;
      linear(s.quantized_hidden, HIDDEN_PART, rows, contract, dim,
             accumulate(x, dim, last ? block.contract_bias : nullptr));
    }
  }
}

// GLU of rows whose first and second halves are the values and the gates.
inline void glu(const bf16* x, int64_t rows, int64_t dim, const Activation* activation, bf16* out) {
  for (int64_t row = 0; row < rows; ++row, x += 2 * dim, out += dim) {
    for (int64_t i = 0; i < dim; i += 32) {
      __m512 low = load(x + dim + i), high = load(x + dim + i + 16);
      low = activation ? (*activation)(low) : sigmoid(low);
      high = activation ? (*activation)(high) : sigmoid(high);
      store(out + i, _mm512_mul_ps(load(x + i), low), _mm512_mul_ps(load(x + i + 16), high));
    }
  }
}

void convolution(const Block& block, bf16* x, int64_t length) {
  Scratch& s = scratch();
  const int64_t dim = block.dim, half = block.kernel_size / 2;
  bf16* normalized = s.normalized.get(length * dim);
  bf16 *hidden = s.hidden.get(length * 2 * dim), *gated = s.attended.get(length * dim);
  rms_norm(x, dim, length, dim, EPS, nullptr, nullptr, normalized, dim);
  linear(Inputs(normalized, dim), dim, length, block.conv_in, 2 * dim, write(hidden, 2 * dim, block.conv_in_bias));
  glu(hidden, length, dim, nullptr, gated);

  float* convolved = s.convolved.get(dim);
  for (int64_t row = 0; row < length; ++row) {
    const int64_t first = std::max<int64_t>(0, row - half), last = min(length - 1, row + half);
    __m512 squares = _mm512_setzero_ps();
    for (int64_t i = 0; i < dim; i += 16) {
      __m512 sum = _mm512_loadu_ps(block.conv_bias + i);
      for (int64_t j = first; j <= last; ++j) {
        const __m512 weight = _mm512_loadu_ps(block.conv_weight + (j - row + half) * dim + i);
        sum = _mm512_fmadd_ps(load(gated + j * dim + i), weight, sum);
      }
      squares = _mm512_fmadd_ps(sum, sum, squares);
      _mm512_storeu_ps(convolved + i, sum);
    }
    const __m512 scale = _mm512_set1_ps(1 / std::sqrt(_mm512_reduce_add_ps(squares) / dim + EPS));
    for (int64_t i = 0; i < dim; i += 32) {
      const __m512 low = _mm512_mul_ps(_mm512_loadu_ps(convolved + i), _mm512_loadu_ps(block.conv_norm + i));
      const __m512 high = _mm512_mul_ps(_mm512_loadu_ps(convolved + i + 16), _mm512_loadu_ps(block.conv_norm + i + 16));
      store(normalized + row * dim + i, silu(_mm512_mul_ps(low, scale)), silu(_mm512_mul_ps(high, scale)));
    }
  }
  linear(Inputs(normalized, dim), dim, length, block.conv_out, dim, accumulate(x, dim, block.conv_out_bias));
}

void transform(const Block& block, bf16* x, int64_t length, const float* cosine, const float* sine) {
  attention(block, x, length, cosine, sine);
  if (block.kernel_size) convolution(block, x, length);
  feed_forward(block, x, length);
}

// ---------------------------------------------------------------------------------------------------------------------
// Attention between frequency bins and bands

struct Spectral {
  int64_t dim, heads, queries, keys, conv_inputs, conv_outputs, outputs;
  const bf16 *query, *key_value, *out, *expand, *contract, *conv_in, *conv_out;
  const float *bias, *expand_bias, *contract_bias, *conv_in_bias, *conv_out_bias, *norm_in, *norm_out;
  double largest_bias;
};

constexpr float SPECTRAL_EPS = 1e-6f;

// Maps ``x`` [keys, dim] to ``out`` [queries, dim]. The channels of each head are padded to 32.
void spectral_attention(const Spectral& layer, const bf16* x, bf16* out) {
  Scratch& s = scratch();
  const int64_t dim = layer.dim, width = layer.heads * BLOCK, size = padded(layer.keys);
  bf16 *normalized = s.normalized.get(std::max(layer.keys, layer.queries) * dim);
  bf16 *key_value = s.keys.get(layer.keys * 2 * width), *attended = s.attended.get(layer.queries * width);
  bf16 *packed_keys = s.packed_keys.get(size * BLOCK), *packed_values = s.packed_values.get(size * BLOCK);
  rms_norm(x, dim, layer.keys, dim, SPECTRAL_EPS, nullptr, nullptr, normalized, dim);
  linear(Inputs(normalized, dim), dim, layer.keys, layer.key_value, 2 * width, write(key_value, 2 * width));
  for (int64_t head = 0; head < layer.heads; ++head) {
    const float key_norm = pack_keys(key_value + 2 * head * BLOCK, 2 * width, layer.keys, BLOCK, packed_keys);
    pack_values(key_value + (2 * head + 1) * BLOCK, 2 * width, layer.keys, BLOCK, packed_values);
    attend(layer.query + head * layer.queries * BLOCK, BLOCK, layer.queries, BLOCK, packed_keys, key_norm,
           packed_values, layer.keys, BLOCK, layer.bias + head * layer.queries * size, layer.largest_bias,
           [&](int64_t row, int64_t, int64_t count, const float* result, const float* inverse_sums) {
             for (int64_t i = 0; i < count; ++i, result += BLOCK) {
               const __m512 scale = _mm512_set1_ps(inverse_sums[i]);
               store(attended + (row + i) * width + head * BLOCK, _mm512_mul_ps(_mm512_load_ps(result), scale),
                     _mm512_mul_ps(_mm512_load_ps(result + 16), scale));
             }
           });
  }
  linear(Inputs(attended, width), width, layer.queries, layer.out, dim, write(out, dim));

  bf16 *hidden = s.hidden.get(FEED_FORWARD_ROWS * 4 * dim), *gated = s.values.get(FEED_FORWARD_ROWS * 2 * dim);
  for (int64_t row = 0; row < layer.queries; row += FEED_FORWARD_ROWS, out += FEED_FORWARD_ROWS * dim) {
    const int64_t rows = min(FEED_FORWARD_ROWS, layer.queries - row);
    rms_norm(out, dim, rows, dim, SPECTRAL_EPS, nullptr, nullptr, normalized, dim);
    linear(Inputs(normalized, dim), dim, rows, layer.expand, 4 * dim, write(hidden, 4 * dim, layer.expand_bias));
    glu(hidden, rows, 2 * dim, &silu, gated);
    linear(Inputs(gated, 2 * dim), 2 * dim, rows, layer.contract, dim, accumulate(out, dim, layer.contract_bias));
  }
}

// Input pointers of a 3x3 convolution around ``x``, an element of an array [frames, rows, channels].
Inputs neighborhood(const bf16* x, int64_t frame_stride, int64_t row_stride, int64_t channels) {
  Inputs inputs;
  for (int64_t frame = -1; frame <= 1; ++frame) {
    for (int64_t row = -1; row <= 1; ++row) inputs.add(x + frame * frame_stride + row * row_stride, channels);
  }
  return inputs;
}

// ---------------------------------------------------------------------------------------------------------------------
// Audio encoder

struct EncoderLayer {
  int64_t dim, heads, head_dim;  // head_dim includes padding to a multiple of 32
  const bf16 *qkv, *out;
  Quantized expand, contract;
  const float *qkv_bias, *out_bias, *expand_bias, *contract_bias;
};

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------
// Interface. Band tokens are arrays [frames + 2, bands + 2, dim] with a border of zeros for the convolutions.

extern "C" {

// Asks Linux for permission to use the AMX tiles and returns whether it was granted.
int enable_amx() { return syscall(SYS_arch_prctl, 0x1023, 18) == 0; }

void set_threads(int threads) { omp_set_num_threads(threads); }

// Runs a transformer block along time.
void transform_time(const Block* block, bf16* tokens, int64_t frames, int64_t bands, const float* cosine,
                    const float* sine) {
  const int64_t dim = block->dim, stride = (bands + 2) * dim;
#pragma omp parallel
  {
    TileScope tiles;
#pragma omp for schedule(dynamic)
    for (int64_t band = 0; band < bands; ++band) {
      bf16* sequence = scratch().sequence.get(frames * dim);
      bf16* x = tokens + stride + (band + 1) * dim;
      for (int64_t i = 0; i < frames; ++i) std::memcpy(sequence + i * dim, x + i * stride, dim * sizeof(bf16));
      transform(*block, sequence, frames, cosine, sine);
      rms_norm(sequence, dim, frames, dim, EPS, block->norm, nullptr, x, stride);
    }
  }
}

// Runs a transformer block along the bands and adds ``residual`` [frames, dim] to every band.
void transform_bands(const Block* block, bf16* tokens, int64_t frames, int64_t bands, const float* cosine,
                     const float* sine, const float* residual) {
  const int64_t dim = block->dim, stride = (bands + 2) * dim;
#pragma omp parallel
  {
    TileScope tiles;
#pragma omp for schedule(dynamic, 4)
    for (int64_t frame = 0; frame < frames; ++frame) {
      bf16* x = tokens + (frame + 1) * stride + dim;
      transform(*block, x, bands, cosine, sine);
      rms_norm(x, dim, bands, dim, EPS, block->norm, residual + frame * dim, x, dim);
    }
  }
}

// Compresses ``spectrum`` [frames + 2, keys + 2, 32], padded like the tokens, into band tokens.
void encode_spectrum(const Spectral* layer, const bf16* spectrum, int64_t frames, const float* residual, bf16* bands,
                     bf16* tokens) {
  const int64_t dim = layer->dim, keys = layer->keys, queries = layer->queries, outputs = layer->conv_outputs;
#pragma omp parallel
  {
    TileScope tiles;
#pragma omp for schedule(dynamic, 4)
    for (int64_t frame = 0; frame < frames; ++frame) {
      bf16* x = scratch().sequence.get(keys * dim);
      const bf16* center = spectrum + ((frame + 1) * (keys + 2) + 1) * BLOCK;
      linear(neighborhood(center, (keys + 2) * BLOCK, BLOCK, BLOCK), BLOCK, keys, layer->conv_in, dim,
             write(x, dim, layer->conv_in_bias));
      rms_norm(x, dim, keys, dim, SPECTRAL_EPS, layer->norm_in, nullptr, x, dim);
      spectral_attention(*layer, x, bands + ((frame + 1) * (queries + 2) + 1) * dim);
    }
#pragma omp for schedule(dynamic, 4)
    for (int64_t frame = 0; frame < frames; ++frame) {
      const int64_t position = (frame + 1) * (queries + 2) + 1;
      bf16* out = tokens + position * outputs;
      linear(neighborhood(bands + position * dim, (queries + 2) * dim, dim, dim), dim, queries, layer->conv_out,
             outputs, write(out, outputs, layer->conv_out_bias));
      rms_norm(out, outputs, queries, outputs, SPECTRAL_EPS, layer->norm_out, residual + frame * outputs, out, outputs);
    }
  }
}

// Expands band tokens into ``masks`` [frames, queries, outputs].
void decode_spectrum(const Spectral* layer, const bf16* tokens, int64_t frames, float* masks) {
  const int64_t dim = layer->dim, keys = layer->keys, queries = layer->queries, inputs = layer->conv_inputs;
  const int64_t outputs = layer->outputs, stride = (queries + 2) * dim;
#pragma omp parallel
  {
    TileScope tiles;
    thread_local Buffer<bf16> window_buffer;
    bf16* window = window_buffer.get(3 * stride);  // the last three frames of the input of the last convolution
    std::memset(window, 0, 3 * stride * sizeof(bf16));
    int64_t next = -2;  // the first frame that is not in the window
#pragma omp for schedule(static)
    for (int64_t frame = 0; frame < frames; ++frame) {
      if (next != frame + 1) next = frame - 1;  // another range of frames
      for (; next <= frame + 1; ++next) {
        bf16* x = window + (next + 3) % 3 * stride;
        if (next < 0 || next >= frames) {
          std::memset(x, 0, stride * sizeof(bf16));
          continue;
        }
        bf16* bands = scratch().sequence.get(keys * dim);
        const bf16* center = tokens + ((next + 1) * (keys + 2) + 1) * inputs;
        linear(neighborhood(center, (keys + 2) * inputs, inputs, inputs), inputs, keys, layer->conv_in, dim,
               write(bands, dim, layer->conv_in_bias));
        spectral_attention(*layer, bands, x + dim);
      }
      Inputs neighbors;
      for (int64_t i = frame - 1; i <= frame + 1; ++i) {
        for (int64_t j = 0; j < 3; ++j) neighbors.add(window + (i + 3) % 3 * stride + j * dim, dim);
      }
      float* out = masks + frame * queries * outputs;
      linear(neighbors, dim, queries, layer->conv_out, outputs,
             [&](int64_t row, int64_t column, int64_t count, const float* block) {
               for (int64_t i = 0; i < count; ++i) {
                 for (int64_t j = 0; j < min(BLOCK, outputs - column); ++j) {
                   out[(row + i) * outputs + column + j] = block[i * BLOCK + j] + layer->conv_out_bias[column + j];
                 }
               }
             });
    }
  }
}

// Runs a layer of the audio encoder on ``x`` [length, dim].
void encode_audio(const EncoderLayer* layer, bf16* x, int64_t length, const float* cosine, const float* sine) {
  const int64_t dim = layer->dim, head_dim = layer->head_dim, width = layer->heads * head_dim, size = padded(length);
  static Buffer<bf16> buffers[4];
  bf16 *normalized = buffers[0].get(length * dim), *qkv = buffers[1].get(length * 3 * width);
  bf16 *attended = buffers[2].get(length * width);
  constexpr int64_t ROWS = 128;
#pragma omp parallel
  {
    TileScope tiles;
#pragma omp for schedule(dynamic)
    for (int64_t row = 0; row < length; row += ROWS) {
      const int64_t rows = min(ROWS, length - row);
      layer_norm(x + row * dim, rows, dim, 1e-5f, normalized + row * dim);
      const Inputs inputs(normalized + row * dim, dim);
      for (int64_t part = 0; part < 3; ++part) {
        const bf16* weights = layer->qkv + part * width * dim;
        const float* bias = layer->qkv_bias + part * width;
        bf16* out = qkv + row * 3 * width + part * width;
        auto rotary = rotate(out, 3 * width, head_dim, cosine + row * head_dim, sine + row * head_dim);
        if (part == 2) {
          linear(inputs, dim, rows, weights, width, write(out, 3 * width, bias));
        } else {
          linear(inputs, dim, rows, weights, width, [&](int64_t i, int64_t column, int64_t count, float* block) {
            for (int64_t j = 0; j < count * BLOCK; ++j) block[j] += bias[column + j % BLOCK];
            rotary(i, column, count, block);
          });
        }
      }
    }
#pragma omp for schedule(dynamic)
    for (int64_t head = 0; head < layer->heads; ++head) {
      bf16* packed_keys = scratch().packed_keys.get(size * head_dim);
      bf16* packed_values = scratch().packed_values.get(size * head_dim);
      const float key_norm = pack_keys(qkv + width + head * head_dim, 3 * width, length, head_dim, packed_keys);
      pack_values(qkv + 2 * width + head * head_dim, 3 * width, length, head_dim, packed_values);
      attend(qkv + head * head_dim, 3 * width, length, head_dim, packed_keys, key_norm, packed_values, length,
             head_dim, nullptr, 0,
             [&](int64_t row, int64_t column, int64_t count, const float* result, const float* inverse_sums) {
               for (int64_t i = 0; i < count; ++i, result += BLOCK) {
                 const __m512 scale = _mm512_set1_ps(inverse_sums[i]);
                 store(attended + (row + i) * width + head * head_dim + column,
                       _mm512_mul_ps(_mm512_load_ps(result), scale), _mm512_mul_ps(_mm512_load_ps(result + 16), scale));
               }
             });
    }
#pragma omp for schedule(dynamic)
    for (int64_t row = 0; row < length; row += ROWS) {
      const int64_t rows = min(ROWS, length - row);
      Scratch& s = scratch();
      bf16 *target = x + row * dim, *hidden = s.hidden.get(ROWS * 8 * dim), *gated = s.values.get(ROWS * 4 * dim);
      bf16* input = normalized + row * dim;
      linear(Inputs(attended + row * width, width), width, rows, layer->out, dim,
             accumulate(target, dim, layer->out_bias));
      layer_norm(target, rows, dim, 1e-5f, input);
      quantize(input, rows, dim, false, 0, s.quantized);
      linear(s.quantized, dim, rows, layer->expand, 8 * dim, write(hidden, 8 * dim, layer->expand_bias));
      glu(hidden, rows, 4 * dim, &silu, gated);
      quantize(gated, rows, 4 * dim, false, 0, s.quantized);
      linear(s.quantized, 4 * dim, rows, layer->contract, dim, accumulate(target, dim, layer->contract_bias));
    }
  }
}

}  // extern "C"
