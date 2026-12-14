#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>
#include <math_constants.h>

#include <cfloat>
#include <cstdint>
#include <limits>
#include <tuple>

namespace {

constexpr int kThreads = 128;
constexpr int kSoftmaxThreads = 256;
constexpr int kItemsPerThread = 4;
constexpr int kTileSize = kThreads * kItemsPerThread;
constexpr int kMaxTopK = 32;
constexpr unsigned kWarpMask = 0xffffffffu;

struct Normalizer {
    float maximum;
    float sum;
};

struct MaxFloat {
    __device__ float operator()(float a, float b) const {
        return fmaxf(a, b);
    }
};

struct MaxKey {
    __device__ uint64_t operator()(uint64_t a, uint64_t b) const {
        return a > b ? a : b;
    }
};

using KeyReduce = cub::BlockReduce<uint64_t, kThreads>;
using TileSort = cub::BlockRadixSort<uint64_t, kThreads, kItemsPerThread>;

union TopKStorage {
    KeyReduce::TempStorage keys;
    TileSort::TempStorage sort;
};

struct SelectionStorage {
    uint64_t best[kMaxTopK];
    uint64_t tile[kMaxTopK];
    uint64_t merged[kMaxTopK];
};

struct CombineSoftmaxTiles {
    __device__ Normalizer operator()(Normalizer a, Normalizer b) const {
        // Empty states have a finite maximum and a zero sum.
        const bool a_larger = a.maximum >= b.maximum;
        const Normalizer larger = a_larger ? a : b;
        const Normalizer smaller = a_larger ? b : a;
        return {larger.maximum, larger.sum + smaller.sum * __expf(smaller.maximum - larger.maximum)};
    }
};

using SoftmaxFloatReduce = cub::BlockReduce<float, kSoftmaxThreads>;
using SoftmaxTileReduce = cub::BlockReduce<Normalizer, kSoftmaxThreads>;

union SoftmaxStorage {
    SoftmaxFloatReduce::TempStorage floats;
    SoftmaxTileReduce::TempStorage tiles;
};

template <typename Scalar, bool Online>
__global__ void softmax_kernel(const Scalar* __restrict__ input, float* __restrict__ output, int columns) {
    __shared__ SoftmaxStorage scratch;
    __shared__ float maximum;
    __shared__ float inverse_sum;
    const int64_t offset = static_cast<int64_t>(blockIdx.x) * columns;
    const Scalar* row = input + offset;

    if constexpr (Online) {
        Normalizer local{-FLT_MAX, 0.0f};
        for (int64_t col = threadIdx.x; col < columns; col += 4 * kSoftmaxThreads) {
            const float x0 = static_cast<float>(row[col]);
            const int64_t col1 = col + kSoftmaxThreads;
            const int64_t col2 = col + 2 * kSoftmaxThreads;
            const int64_t col3 = col + 3 * kSoftmaxThreads;
            const float x1 = col1 < columns ? static_cast<float>(row[col1]) : -CUDART_INF_F;
            const float x2 = col2 < columns ? static_cast<float>(row[col2]) : -CUDART_INF_F;
            const float x3 = col3 < columns ? static_cast<float>(row[col3]) : -CUDART_INF_F;

            // Compute four independent exponentials before updating the running state.
            const float tile_max = fmaxf(fmaxf(x0, x1), fmaxf(x2, x3));
            const float tile_sum = (__expf(x0 - tile_max) + __expf(x1 - tile_max)) +
                                   (__expf(x2 - tile_max) + __expf(x3 - tile_max));
            local = CombineSoftmaxTiles{}(local, {tile_max, tile_sum});
        }
        const Normalizer total = SoftmaxTileReduce(scratch.tiles).Reduce(local, CombineSoftmaxTiles{});
        if (threadIdx.x == 0) {
            maximum = total.maximum;
            inverse_sum = 1.0f / total.sum;
        }
    } else {
        float local_max = -FLT_MAX;
        #pragma unroll 4
        for (int64_t col = threadIdx.x; col < columns; col += kSoftmaxThreads) {
            local_max = fmaxf(local_max, static_cast<float>(row[col]));
        }
        const float row_max = SoftmaxFloatReduce(scratch.floats).Reduce(local_max, MaxFloat{});
        if (threadIdx.x == 0) {
            maximum = row_max;
        }
        __syncthreads();

        float local_sum = 0.0f;
        #pragma unroll 4
        for (int64_t col = threadIdx.x; col < columns; col += kSoftmaxThreads) {
            local_sum += __expf(static_cast<float>(row[col]) - maximum);
        }
        const float sum = SoftmaxFloatReduce(scratch.floats).Sum(local_sum);
        if (threadIdx.x == 0) {
            inverse_sum = 1.0f / sum;
        }
    }
    __syncthreads();

    #pragma unroll 4
    for (int64_t col = threadIdx.x; col < columns; col += kSoftmaxThreads) {
        output[offset + col] = __expf(static_cast<float>(row[col]) - maximum) * inverse_sum;
    }
}

__device__ uint64_t candidate_key(float value, uint32_t index) {
    // Map IEEE float bits to unsigned order. Both signed zeros share one rank.
    const uint32_t bits = value == 0.0f ? 0u : __float_as_uint(value);
    const uint32_t ordered = bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
    return (static_cast<uint64_t>(ordered) << 32) | (~index);
}

__device__ uint32_t candidate_index(uint64_t key) {
    return ~static_cast<uint32_t>(key);
}

__device__ int count_greater(const uint64_t* sorted, int count, uint64_t key) {
    int first = 0;
    int last = count;
    while (first < last) {
        const int middle = (first + last) / 2;
        if (sorted[middle] > key) {
            first = middle + 1;
        } else {
            last = middle;
        }
    }
    return first;
}

// First warp merges two descending, disjoint candidate lists. Zero is padding.
__device__ void merge_tile(SelectionStorage& candidates, int k, int lane, uint64_t tile_key) {
    candidates.tile[lane] = tile_key;
    candidates.merged[lane] = 0;
    __syncwarp(kWarpMask);
    if (lane < k) {
        const uint64_t best_key = candidates.best[lane];
        if (best_key != 0) {
            const int rank = lane + count_greater(candidates.tile, k, best_key);
            if (rank < k) {
                candidates.merged[rank] = best_key;
            }
        }
        if (tile_key != 0) {
            const int rank = lane + count_greater(candidates.best, k, tile_key);
            if (rank < k) {
                candidates.merged[rank] = tile_key;
            }
        }
    }
    __syncwarp(kWarpMask);
    candidates.best[lane] = candidates.merged[lane];
    __syncwarp(kWarpMask);
}

template <typename Scalar>
__global__ void select_kernel(const Scalar* input, float* values, int64_t* indices, int columns, int k) {
    __shared__ TopKStorage scratch;
    __shared__ SelectionStorage candidates;

    const int thread = threadIdx.x;
    const Scalar* row = input + static_cast<int64_t>(blockIdx.x) * columns;
    uint64_t local_best = 0;

    if (k > 1 && thread < kMaxTopK) {
        candidates.best[thread] = 0;
    }
    for (int64_t tile = 0; tile < columns; tile += kTileSize) {
        uint64_t keys[kItemsPerThread];
        #pragma unroll
        for (int item = 0; item < kItemsPerThread; ++item) {
            const int64_t col = tile + thread + item * kThreads;
            const uint64_t key = col < columns
                ? candidate_key(static_cast<float>(row[col]), static_cast<uint32_t>(col))
                : 0;
            keys[item] = key;
            if (k == 1 && key > local_best) {
                local_best = key;
            }
        }
        if (k > 1) {
            TileSort(scratch.sort).SortDescendingBlockedToStriped(keys);
            if (thread < kMaxTopK) {
                merge_tile(candidates, k, thread, keys[0]);
            }
            __syncthreads();
        }
    }
    if (k == 1) {
        const auto key = KeyReduce(scratch.keys).Reduce(local_best, MaxKey{});
        if (thread == 0) {
            candidates.best[0] = key;
        }
        __syncthreads();
    }
    if (thread < k) {
        const uint32_t col = candidate_index(candidates.best[thread]);
        const int64_t output_index = static_cast<int64_t>(blockIdx.x) * k + thread;
        values[output_index] = static_cast<float>(row[col]);
        indices[output_index] = col;
    }
}

template <int K>
struct SmallCandidates {
    uint64_t keys[K];

    __device__ void insert(uint64_t key) {
        if (key <= keys[K - 1]) {
            return;
        }
        #pragma unroll
        for (int i = 0; i < K; ++i) {
            const uint64_t previous = keys[i];
            keys[i] = key > previous ? key : previous;
            key = key > previous ? previous : key;
        }
    }
};

template <int K>
struct MergeSmallCandidates {
    __device__ SmallCandidates<K> operator()(const SmallCandidates<K>& a, const SmallCandidates<K>& b) const {
        SmallCandidates<K> merged;
        int i = 0;
        int j = 0;
        #pragma unroll
        for (int rank = 0; rank < K; ++rank) {
            const bool take_a = a.keys[i] >= b.keys[j];
            merged.keys[rank] = take_a ? a.keys[i] : b.keys[j];
            i += take_a;
            j += !take_a;
        }
        return merged;
    }
};

using FusedTileSort = cub::BlockRadixSort<uint64_t, kSoftmaxThreads, kItemsPerThread>;

template <int K>
using SmallReduce = cub::BlockReduce<SmallCandidates<K>, kSoftmaxThreads>;

template <int Capacity>
union FusedStorage {
    SoftmaxFloatReduce::TempStorage floats;
    SoftmaxTileReduce::TempStorage normalizer;
    typename SmallReduce<Capacity>::TempStorage small;
    FusedTileSort::TempStorage sort;
};

// Capacity is 1 or 5 for register-resident candidates, and 0 for tile sorting.
template <typename Scalar, bool Online, int Capacity>
__global__ void fused_kernel(const Scalar* __restrict__ input, float* __restrict__ values,
                             int64_t* __restrict__ indices, int columns, int k) {
    constexpr int threads = kSoftmaxThreads;
    constexpr int local_capacity = Capacity == 0 ? 1 : Capacity;
    __shared__ FusedStorage<local_capacity> scratch;
    __shared__ float maximum;
    __shared__ float inverse_sum;
    __shared__ SelectionStorage candidates;
    const int thread = threadIdx.x;
    const Scalar* row = input + static_cast<int64_t>(blockIdx.x) * columns;

    if constexpr (!Online) {
        float local_max = -FLT_MAX;
        #pragma unroll 4
        for (int64_t col = thread; col < columns; col += threads) {
            local_max = fmaxf(local_max, static_cast<float>(row[col]));
        }
        const float result = SoftmaxFloatReduce(scratch.floats).Reduce(local_max, MaxFloat{});
        if (thread == 0) {
            maximum = result;
        }
        __syncthreads();
    }

    SmallCandidates<local_capacity> local_best{};
    Normalizer online_stats{-FLT_MAX, 0.0f};
    float safe_sum = 0.0f;
    if constexpr (Capacity == 0) {
        if (thread < kMaxTopK) {
            candidates.best[thread] = 0;
        }
    }

    for (int64_t tile = 0; tile < columns; tile += threads * kItemsPerThread) {
        uint64_t keys[kItemsPerThread];
        float logits[kItemsPerThread];
        #pragma unroll
        for (int item = 0; item < kItemsPerThread; ++item) {
            const int64_t col = tile + thread + item * threads;
            const bool valid = col < columns;
            logits[item] = valid ? static_cast<float>(row[col]) : -CUDART_INF_F;
            keys[item] = valid ? candidate_key(logits[item], static_cast<uint32_t>(col)) : 0;
        }
        if constexpr (Online) {
            if (tile + thread < columns) {
                const float tile_max = fmaxf(fmaxf(logits[0], logits[1]), fmaxf(logits[2], logits[3]));
                const float tile_sum = (__expf(logits[0] - tile_max) + __expf(logits[1] - tile_max)) +
                                       (__expf(logits[2] - tile_max) + __expf(logits[3] - tile_max));
                online_stats = CombineSoftmaxTiles{}(online_stats, {tile_max, tile_sum});
            }
        } else {
            safe_sum += (__expf(logits[0] - maximum) + __expf(logits[1] - maximum)) +
                        (__expf(logits[2] - maximum) + __expf(logits[3] - maximum));
        }

        if constexpr (Capacity > 0) {
            #pragma unroll
            for (int item = 0; item < kItemsPerThread; ++item) {
                local_best.insert(keys[item]);
            }
        } else {
            FusedTileSort(scratch.sort).SortDescendingBlockedToStriped(keys);
            if (thread < kMaxTopK) {
                merge_tile(candidates, k, thread, keys[0]);
            }
            __syncthreads();
        }
    }

    if constexpr (Capacity > 0) {
        const auto selected = SmallReduce<local_capacity>(scratch.small).Reduce(
            local_best, MergeSmallCandidates<local_capacity>{});
        if (thread == 0) {
            #pragma unroll
            for (int i = 0; i < Capacity; ++i) {
                candidates.best[i] = selected.keys[i];
            }
        }
        __syncthreads();
    }

    if constexpr (Online) {
        const Normalizer total = SoftmaxTileReduce(scratch.normalizer).Reduce(online_stats, CombineSoftmaxTiles{});
        if (thread == 0) {
            maximum = total.maximum;
            inverse_sum = 1.0f / total.sum;
        }
    } else {
        const float sum = SoftmaxFloatReduce(scratch.floats).Sum(safe_sum);
        if (thread == 0) {
            inverse_sum = 1.0f / sum;
        }
    }
    __syncthreads();

    if (thread < k) {
        const uint32_t col = candidate_index(candidates.best[thread]);
        const int64_t output_index = static_cast<int64_t>(blockIdx.x) * k + thread;
        values[output_index] = __expf(static_cast<float>(row[col]) - maximum) * inverse_sum;
        indices[output_index] = col;
    }
}

template <typename Scalar, bool Online>
void launch_fused(const Scalar* input, float* values, int64_t* indices,
                  int rows, int columns, int k, cudaStream_t stream) {
    if (k == 1) {
        fused_kernel<Scalar, Online, 1><<<rows, kSoftmaxThreads, 0, stream>>>(input, values, indices, columns, k);
    } else if (k == 5) {
        fused_kernel<Scalar, Online, 5><<<rows, kSoftmaxThreads, 0, stream>>>(input, values, indices, columns, k);
    } else {
        fused_kernel<Scalar, Online, 0><<<rows, kSoftmaxThreads, 0, stream>>>(input, values, indices, columns, k);
    }
}

void validate_input(const at::Tensor& logits) {
    TORCH_CHECK(logits.is_cuda() && logits.is_contiguous() && logits.dim() == 2,
                "expected a contiguous [rows, columns] CUDA tensor");
    const int64_t max_dimension = std::numeric_limits<int>::max();
    TORCH_CHECK(logits.size(0) > 0 && logits.size(0) <= max_dimension &&
                logits.size(1) > 0 && logits.size(1) <= max_dimension,
                "rows and columns must be positive and fit in int32");
    const auto type = logits.scalar_type();
    TORCH_CHECK(type == at::kFloat || type == at::kHalf || type == at::kBFloat16,
                "logits must have dtype float16, bfloat16, or float32");
}

template <bool Fused>
std::tuple<at::Tensor, at::Tensor> select_cuda(const at::Tensor& logits, int64_t k, bool online) {
    validate_input(logits);
    TORCH_CHECK(k >= 1 && k <= kMaxTopK && k <= logits.size(1),
                "native selection requires 1 <= k <= min(32, columns)");
    const c10::cuda::CUDAGuard guard(logits.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(logits.get_device()).stream();
    const int rows = static_cast<int>(logits.size(0));
    const int columns = static_cast<int>(logits.size(1));
    auto values = at::empty({rows, k}, logits.options().dtype(at::kFloat));
    auto indices = at::empty({rows, k}, logits.options().dtype(at::kLong));

    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, logits.scalar_type(), "row_topk", [&] {
        const auto* input = logits.data_ptr<scalar_t>();
        auto* out_values = values.data_ptr<float>();
        auto* out_indices = indices.data_ptr<int64_t>();
        if constexpr (Fused) {
            if (online) {
                launch_fused<scalar_t, true>(input, out_values, out_indices, rows, columns, k, stream);
            } else {
                launch_fused<scalar_t, false>(input, out_values, out_indices, rows, columns, k, stream);
            }
        } else {
            select_kernel<scalar_t><<<rows, kThreads, 0, stream>>>(input, out_values, out_indices, columns, k);
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {values, indices};
}

}  // namespace

at::Tensor softmax_cuda(const at::Tensor& logits, bool online) {
    validate_input(logits);
    const c10::cuda::CUDAGuard guard(logits.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(logits.get_device()).stream();
    const int rows = static_cast<int>(logits.size(0));
    const int columns = static_cast<int>(logits.size(1));
    auto output = at::empty(logits.sizes(), logits.options().dtype(at::kFloat));

    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, logits.scalar_type(), "row_softmax", [&] {
        if (online) {
            softmax_kernel<scalar_t, true><<<rows, kSoftmaxThreads, 0, stream>>>(
                logits.data_ptr<scalar_t>(), output.data_ptr<float>(), columns);
        } else {
            softmax_kernel<scalar_t, false><<<rows, kSoftmaxThreads, 0, stream>>>(
                logits.data_ptr<scalar_t>(), output.data_ptr<float>(), columns);
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

std::tuple<at::Tensor, at::Tensor> topk_cuda(const at::Tensor& logits, int64_t k) {
    return select_cuda<false>(logits, k, false);
}

std::tuple<at::Tensor, at::Tensor> fused_cuda(const at::Tensor& logits, int64_t k, bool online) {
    return select_cuda<true>(logits, k, online);
}
