#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef __AVX2__
#include <immintrin.h>
#endif

using i64 = std::int64_t;
using Clock = std::chrono::steady_clock;

struct Result {
    int token;
    i64 score;
    std::size_t candidates;
};

// Benchmark domain:
// abs(weight) <= 8000, abs(query) <= 1000,
// dimensions <= 2048.
//
// These bounds make the SIMD int32 accumulators safe.

template <typename Weight>
i64 dot(const Weight* weights, const int16_t* query, int dim) {
    int j = 0;
    i64 total = 0;

#ifdef __AVX2__
    __m256i acc = _mm256_setzero_si256();

    for (; j + 16 <= dim; j += 16) {
        __m256i w;

        if constexpr (sizeof(Weight) == 1) {
            __m128i packed = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(weights + j)
            );

            w = _mm256_cvtepi8_epi16(packed);
        } else {
            w = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(weights + j)
            );
        }

        __m256i x = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(query + j)
        );

        acc = _mm256_add_epi32(
            acc,
            _mm256_madd_epi16(w, x)
        );
    }

    alignas(32) int32_t lanes[8];

    _mm256_store_si256(
        reinterpret_cast<__m256i*>(lanes),
        acc
    );

    for (int32_t lane : lanes) {
        total += lane;
    }
#endif

    for (; j < dim; ++j) {
        total += i64(weights[j]) * query[j];
    }

    return total;
}

i64 scalar_dot(
    const int16_t* weights,
    const int16_t* query,
    int dim
) {
    i64 result = 0;

    for (int j = 0; j < dim; ++j) {
        result += i64(weights[j]) * query[j];
    }

    return result;
}

class Projection {
public:
    static constexpr int group_size = 64;

    int vocab;
    int dim;
    int scale;
    int groups;
    int global_residual = 0;

    std::vector<int16_t> weights;
    std::vector<int8_t> coarse;
    std::vector<uint16_t> residual;

    Projection(int v, int d, int shift)
        : vocab(v),
          dim(d),
          scale(1 << shift),
          groups((d + group_size - 1) / group_size),
          weights(std::size_t(v) * d),
          coarse(std::size_t(v) * d),
          residual(std::size_t(v) * groups, 0) {

        std::mt19937 rng(42);
        std::uniform_int_distribution<int> dist(-8000, 8000);

        for (int i = 0; i < vocab; ++i) {
            for (int j = 0; j < dim; ++j) {
                std::size_t k = std::size_t(i) * dim + j;

                int value = dist(rng);
                weights[k] = static_cast<int16_t>(value);

                int q = value >= 0
                    ? (value + scale / 2) / scale
                    : -((-value + scale / 2) / scale);

                q = std::clamp(q, -128, 127);

                coarse[k] = static_cast<int8_t>(q);

                int r = std::abs(value - scale * q);
                global_residual = std::max(global_residual, r);

                std::size_t g =
                    std::size_t(i) * groups + j / group_size;

                residual[g] = std::max(
                    residual[g],
                    static_cast<uint16_t>(r)
                );
            }
        }
    }

    Result reference(const int16_t* query) const {
        Result best{
            0,
            std::numeric_limits<i64>::min(),
            static_cast<std::size_t>(vocab)
        };

        for (int i = 0; i < vocab; ++i) {
            i64 score = dot(
                weights.data() + std::size_t(i) * dim,
                query,
                dim
            );

            if (score > best.score) {
                best.token = i;
                best.score = score;
            }
        }

        return best;
    }

    Result select(const int16_t* query) const {
        std::vector<i64> magnitudes(groups, 0);
        std::vector<i64> upper(vocab);

        for (int j = 0; j < dim; ++j) {
            magnitudes[j / group_size] += std::abs(int(query[j]));
        }

        i64 threshold = std::numeric_limits<i64>::min();

        for (int i = 0; i < vocab; ++i) {
            i64 approximate = scale * dot(
                coarse.data() + std::size_t(i) * dim,
                query,
                dim
            );

            i64 error = 0;

            for (int g = 0; g < groups; ++g) {
                error +=
                    residual[std::size_t(i) * groups + g]
                    * magnitudes[g];
            }

            upper[i] = approximate + error;

            threshold = std::max(
                threshold,
                approximate - error
            );
        }

        Result best{
            0,
            std::numeric_limits<i64>::min(),
            0
        };

        for (int i = 0; i < vocab; ++i) {
            if (upper[i] < threshold) {
                continue;
            }

            ++best.candidates;

            i64 score = dot(
                weights.data() + std::size_t(i) * dim,
                query,
                dim
            );

            if (score > best.score) {
                best.token = i;
                best.score = score;
            }
        }

        return best;
    }
    Result select_staged(const int16_t* query) const {
        std::vector<i64> magnitudes(groups, 0);
        std::vector<i64> approximate(vocab);

        i64 magnitude = 0;

        for (int j = 0; j < dim; ++j) {
            int value = std::abs(int(query[j]));
            magnitude += value;
            magnitudes[j / group_size] += value;
        }

        const i64 global_error = global_residual * magnitude;

        int seed = 0;

        for (int i = 0; i < vocab; ++i) {
            approximate[i] = scale * dot(
                coarse.data() + std::size_t(i) * dim,
                query,
                dim
            );

            if (approximate[i] > approximate[seed]) {
                seed = i;
            }
        }

        Result best{
            seed,
            dot(weights.data() + std::size_t(seed) * dim, query, dim),
            1
        };

        auto cannot_win = [&](int token, i64 upper) {
            return upper < best.score ||
                (upper == best.score && token > best.token);
        };

        for (int i = 0; i < vocab; ++i) {
            if (i == seed ||
                cannot_win(i, approximate[i] + global_error)) {
                continue;
            }

            i64 error = 0;

            for (int g = 0; g < groups; ++g) {
                error += residual[std::size_t(i) * groups + g]
                    * magnitudes[g];
            }

            if (cannot_win(i, approximate[i] + error)) {
                continue;
            }

            ++best.candidates;

            i64 score = dot(
                weights.data() + std::size_t(i) * dim,
                query,
                dim
            );

            if (score > best.score ||
                (score == best.score && i < best.token)) {
                best.token = i;
                best.score = score;
            }
        }

        return best;
    }
};

int main(int argc, char** argv) {
    int vocab = argc > 1 ? std::atoi(argv[1]) : 8192;
    int dim = argc > 2 ? std::atoi(argv[2]) : 512;
    int queries = argc > 3 ? std::atoi(argv[3]) : 32;
    int shift = argc > 4 ? std::atoi(argv[4]) : 6;

    if (vocab < 1 || dim < 1 || dim > 2048 ||
        queries < 1 || shift < 6 || shift > 8) {
        std::cerr << "Invalid benchmark parameters\n";
        return 2;
    }

    const bool staged =
        argc > 5 && std::string(argv[5]) == "staged";

    Projection projection(vocab, dim, shift);

    std::mt19937 rng(123);
    std::uniform_int_distribution<int> dist(-1000, 1000);

    std::vector<int16_t> query(dim);

    double reference_ms = 0;
    double strata_ms = 0;

    std::size_t remaining = 0;
    int mismatches = 0;

    for (int q = -2; q < queries; ++q) {
        for (auto& value : query) {
            value = static_cast<int16_t>(dist(rng));
        }

        if (q == -2) {
            for (int i = 0; i < vocab; ++i) {
                auto* row = projection.weights.data()
                    + std::size_t(i) * dim;

                if (dot(row, query.data(), dim)
                    != scalar_dot(row, query.data(), dim)) {
                    std::cerr << "SIMD validation failed\n";
                    return 1;
                }
            }
        }

        Result reference{};
        Result strata{};

        auto run_reference = [&]() {
            auto start = Clock::now();
            reference = projection.reference(query.data());
            auto end = Clock::now();

            if (q >= 0) {
                reference_ms +=
                    std::chrono::duration<double, std::milli>(
                        end - start
                    ).count();
            }
        };

        auto run_strata = [&]() {
            auto start = Clock::now();
            strata = staged
                ? projection.select_staged(query.data())
                : projection.select(query.data());
            auto end = Clock::now();

            if (q >= 0) {
                strata_ms +=
                    std::chrono::duration<double, std::milli>(
                        end - start
                    ).count();
            }
        };

        if (q % 2 == 0) {
            run_reference();
            run_strata();
        } else {
            run_strata();
            run_reference();
        }

        if (reference.token != strata.token ||
            reference.score != strata.score) {
            ++mismatches;
        }

        if (q >= 0) {
            remaining += strata.candidates;
        }
    }

    double total = double(vocab) * queries;
    double eliminated = 100.0 * (1.0 - remaining / total);

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Strata native projection experiment\n";
    std::cout << "-----------------------------------\n";

#ifdef __AVX2__
    std::cout << "Backend:         AVX2\n";
#else
    std::cout << "Backend:         Scalar\n";
#endif

    std::cout << "Vocabulary:      " << vocab << "\n";
    std::cout << "Dimensions:      " << dim << "\n";
    std::cout << "Queries:         " << queries << "\n";
    std::cout << "Shift:           " << shift << "\n";
    std::cout << "Method:          " << (staged ? "staged" : "grouped") << "\n";
    std::cout << "Reference:       " << reference_ms / queries
              << " ms/query\n";
    std::cout << "Strata:          " << strata_ms / queries
              << " ms/query\n";
    std::cout << "Speedup:         " << reference_ms / strata_ms
              << "x\n";
    std::cout << "Elimination:     " << eliminated << "%\n";
    std::cout << "Mean candidates: " << double(remaining) / queries
              << "\n";
    std::cout << "Mismatches:      " << mismatches << "\n";

    return mismatches != 0;
}
