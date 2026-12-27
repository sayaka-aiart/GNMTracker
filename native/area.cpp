// Separable box filter for the optional Windows x64 tracking path.
// Intersect each output footprint with the source grid at the original origin.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <atomic>
#include <memory>
#include <new>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <emmintrin.h>
#include <intrin.h>
#include <tmmintrin.h>
#include <smmintrin.h>

struct Span {
    int start, count;
    float weight[6];
};

// The accepted step is in (1, 4), so even a fractional cell covers at most five pixels.
static Span span_at(int index, double step, int limit) {
    const double left = index * step, right = left + step;
    const double extent = std::min(step, limit - left);
    int first = std::min(int(std::ceil(left)), limit - 1);
    int last = std::min(int(std::floor(right)), limit - 1);
    Span cell = {first, 0, {}};
    // Ignore negligible slivers at the same 1/1000 pixel precision
    // as the reference resizer. Keep full pixels in increasing order.
    if (first - left > 0.001) {
        --cell.start;
        cell.weight[cell.count++] = float((first - left) / extent);
    }
    for (int k = first; k < last; ++k)
        cell.weight[cell.count++] = float(1.0 / extent);
    if (right - last > 0.001)
        cell.weight[cell.count++] = float(std::min({right - last, 1.0, extent}) / extent);
    return cell;
}

static inline __m128 pixel(const uint8_t *row, int x, int width) {
    // Read BGR together. For the last pixel read from one byte earlier
    // to stay entirely inside the row even at a page boundary.
    uint32_t word;
    const bool last = (x == width - 1);
    std::memcpy(&word, row + x * 3 - last, 4);
    if (last)
        word >>= 8;
    __m128i v = _mm_cvtsi32_si128(int(word));
    v = _mm_unpacklo_epi8(v, _mm_setzero_si128());
    return _mm_cvtepi32_ps(_mm_unpacklo_epi16(v, _mm_setzero_si128()));
}

// The BGR triplets used by one box fit in 16 bytes. Read once and keep
// arithmetic in the same order as the scalar edge path. Shorter spans
// have zero-filled trailing weights.
template <int Tap, bool extend> static inline __m128 weighted(__m128i pixels, const Span &cell) {
    __m128i v = _mm_srli_si128(pixels, 3 * Tap);
    if constexpr (extend) {
        v = _mm_cvtepu8_epi32(v);
    } else {
        v = _mm_unpacklo_epi8(v, _mm_setzero_si128());
        v = _mm_unpacklo_epi16(v, _mm_setzero_si128());
    }
    return _mm_mul_ps(_mm_cvtepi32_ps(v), _mm_set1_ps(cell.weight[Tap]));
}

template <int Taps, bool extend, bool first, bool keep>
static void interior(const uint8_t *row, const Span *map, __m128 *buf, int n, __m128 beta,
                     __m128 *total) {
    for (int i = 0; i < n; ++i) {
        const Span &c = map[i];
        const __m128i pixels = _mm_loadu_si128(reinterpret_cast<const __m128i *>(row + 3 * c.start));
        __m128 v = _mm_add_ps(weighted<0, extend>(pixels, c), weighted<1, extend>(pixels, c));
        v = _mm_add_ps(v, weighted<2, extend>(pixels, c));
        if constexpr (Taps >= 4)
            v = _mm_add_ps(v, weighted<3, extend>(pixels, c));
        if constexpr (Taps >= 5)
            v = _mm_add_ps(v, weighted<4, extend>(pixels, c));
        if constexpr (keep)
            buf[i] = v;
        if constexpr (first)
            total[i] = _mm_mul_ps(v, beta);
        else
            total[i] = _mm_add_ps(total[i], _mm_mul_ps(v, beta));
    }
}

// Accumulate vertically while the horizontal sum is in a register. Only
// the last source row of a box can be shared with the next output row.
template <bool first, bool keep>
static void horizontal(const uint8_t *row, int w, const Span *map, __m128 *buf, int n, int wide,
                       int taps, bool extend, __m128 beta, __m128 *total) {
    // Select once per row. The fallback keeps the original SSE2 expansion.
    if (extend) {
        if (taps <= 3)
            interior<3, true, first, keep>(row, map, buf, wide, beta, total);
        else if (taps == 4)
            interior<4, true, first, keep>(row, map, buf, wide, beta, total);
        else
            interior<5, true, first, keep>(row, map, buf, wide, beta, total);
    } else {
        if (taps <= 3)
            interior<3, false, first, keep>(row, map, buf, wide, beta, total);
        else if (taps == 4)
            interior<4, false, first, keep>(row, map, buf, wide, beta, total);
        else
            interior<5, false, first, keep>(row, map, buf, wide, beta, total);
    }

    // Never load a full register across the actual right edge of the row.
    for (int i = wide; i < n; ++i) {
        const Span &cell = map[i];
        __m128 v = _mm_mul_ps(pixel(row, cell.start, w), _mm_set1_ps(cell.weight[0]));
        for (int j = 1; j < cell.count; ++j)
            v = _mm_add_ps(v, _mm_mul_ps(pixel(row, cell.start + j, w), _mm_set1_ps(cell.weight[j])));
        if constexpr (keep)
            buf[i] = v;
        if constexpr (first)
            total[i] = _mm_mul_ps(v, beta);
        else
            total[i] = _mm_add_ps(total[i], _mm_mul_ps(v, beta));
    }
}

// A helper that loses its time slice must not hold up a captured frame.
// Each helper publishes only complete strips, in owned staging memory.
// The caller can recompute any unpublished strip directly into the output.
constexpr int rows = 16;
constexpr int max_bands = 4096 / rows;
static int features() {
    int cpu[4]{};
    __cpuid(cpu, 1);
    return cpu[2];
}

struct Filter {
    int w, h, count, wide, taps;
    bool shuffle, extend;
    double step;
    std::vector<Span> columns;

    void init(int width, int height, int n, int x0, double ratio) {
        static const int flags = features();
        shuffle = (flags & (1 << 9)) != 0;  // SSSE3
        extend = (flags & (1 << 19)) != 0;  // SSE4.1
        w = width;
        h = height;
        count = n;
        step = ratio;
        columns.resize(n);
        wide = taps = 0;
        for (int i = 0; i < n; ++i) {
            columns[i] = span_at(i + x0, step, w);
            taps = std::max(taps, columns[i].count);
            if (columns[i].start <= w - 6)
                ++wide;
        }
    }

    void render(const uint8_t *src, int stride, int sy0, uint8_t *dst, int out_w, int dx, int dy,
                int first, int last, __m128 *row) const noexcept {
        __m128 *total = row + count;
        int cached = -1;
        for (int y = first; y < last; ++y) {
            const Span cell = span_at(y, step, h);
            for (int j = 0; j < cell.count; ++j) {
                const int sy = cell.start + j;
                const __m128 beta = _mm_set1_ps(cell.weight[j]);
                if (j == 0 && cached == sy) {
                    for (int i = 0; i < count; ++i)
                        total[i] = _mm_mul_ps(row[i], beta);
                    continue;
                }
                const uint8_t *from = src + int64_t(sy - sy0) * stride;
                if (j == 0) {
                    horizontal<true, false>(from, w, columns.data(), row, count, wide,
                                            taps, extend, beta, total);
                } else if (j + 1 == cell.count) {
                    horizontal<false, true>(from, w, columns.data(), row, count, wide,
                                            taps, extend, beta, total);
                    cached = sy;
                } else {
                    horizontal<false, false>(from, w, columns.data(), row, count, wide,
                                            taps, extend, beta, total);
                }
            }
            uint8_t *to = dst + 3 * ((y - dy) * out_w + dx);
            // Fold four BGRx results into twelve bytes. Never overstore a
            // neighbouring strip, including on a tightly packed final row.
            int i = 0;
            if (shuffle) {
                const auto pack = _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
                for (; i + 4 <= count; i += 4) {
                    const auto a = _mm_packs_epi32(_mm_cvtps_epi32(total[i]),
                                                   _mm_cvtps_epi32(total[i + 1]));
                    const auto b = _mm_packs_epi32(_mm_cvtps_epi32(total[i + 2]),
                                                   _mm_cvtps_epi32(total[i + 3]));
                    const auto bgr = _mm_shuffle_epi8(_mm_packus_epi16(a, b), pack);
                    std::memcpy(to + 3 * i, &bgr, 12);
                }
            }
            for (; i < count; ++i) {
                __m128i p = _mm_cvtps_epi32(total[i]);
                p = _mm_packs_epi32(p, p);
                uint32_t bgr = uint32_t(_mm_cvtsi128_si32(_mm_packus_epi16(p, p)));
                std::memcpy(to + 3 * i, &bgr, 3);
            }
        }
    }
};

struct Batch {
    Filter filter;
    std::vector<uint8_t> input, result;
    std::vector<__m128> scratch;
    int sy0, y0, end;
    std::atomic<int> active{0}, next{0};
    std::atomic<bool> ready[max_bands];

    void help(int slot) noexcept {
        const int count = filter.count;
        for (;;) {
            const int y = next.fetch_add(rows, std::memory_order_relaxed);
            if (y >= end)
                break;
            filter.render(input.data(), 3 * filter.w, sy0, result.data(), count, 0, y0, y,
                          std::min(y + rows, end), scratch.data() + 2 * slot * count);
            ready[(y - y0) / rows].store(true, std::memory_order_release);
        }
    }
};

struct Ticket {
    std::shared_ptr<Batch> batch;
    int slot;
};

static void CALLBACK resize_worker(PTP_CALLBACK_INSTANCE, void *data) {
    std::unique_ptr<Ticket> ticket(static_cast<Ticket *>(data));
    HANDLE thread = GetCurrentThread();
    const bool raised = GetThreadPriority(thread) == THREAD_PRIORITY_NORMAL &&
                        SetThreadPriority(thread, THREAD_PRIORITY_ABOVE_NORMAL);
    ticket->batch->help(ticket->slot);
    if (raised)
        SetThreadPriority(thread, THREAD_PRIORITY_NORMAL);
    ticket->batch->active.fetch_sub(1, std::memory_order_acq_rel);
}

extern "C" __declspec(dllexport) int gnm_resize_bgr_v1(const uint8_t *src, int w, int h, int stride,
                                                       uint8_t *dst, int out_w, int out_h, int x0,
                                                       int y0, double scale) {
    if (!src || !dst || w < 2 || w > 4096 || h < 2 || h > 4096 || stride < 3 * w || x0 < 0 ||
        x0 >= out_w || y0 < 0 || y0 >= out_h || !(scale > 0.25 && scale < 0.976) ||
        out_w != std::nearbyint(w * scale) || out_h != std::nearbyint(h * scale))
        return 0;
    try {
        const double step = 1.0 / scale;
        const int count = out_w - x0;
        static const DWORD cpus = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
        // A worker may still be publishing a strip that the caller replaced.
        // Give the next frame a second, independent staging area in that case.
        // Both busy: render locally. No third batch, waiting or worker access
        // to the caller's image. Retain the usual single batch on larger inputs.
        static thread_local std::shared_ptr<Batch> primary, reserve;
        auto busy = [](const auto &p) { return p && p->active.load(std::memory_order_acquire); };
        const bool delayed = busy(primary);
        if (cpus < 6 || (out_h - y0) * count < 120000 ||
            (delayed && (w * h > 2560 * 1440 || busy(reserve)))) {
            Filter filter;
            filter.init(w, h, count, x0, step);
            std::vector<__m128> scratch(2 * count);
            filter.render(src, stride, 0, dst, out_w, x0, 0, y0, out_h, scratch.data());
            return 1;
        }
        auto &pool = delayed ? reserve : primary;
        if (!pool)
            pool = std::make_shared<Batch>();
        Batch &job = *pool;
        const int helpers = cpus < 12 ? 1 : 2;
        auto &f = job.filter;
        f.init(w, h, count, x0, step);
        const int left = std::min(w - 2, f.columns[0].start);
        f.w -= left;
        for (auto &col : f.columns)
            col.start -= left;
        job.sy0 = span_at(y0, step, h).start;
        job.y0 = y0;
        job.end = out_h;
        const int packed = 3 * f.w;
        // Keep the high water mark while the session is active. A changing
        // facial ROI must not clear megabytes of scratch space on each grow.
        const size_t bytes = size_t(h - job.sy0) * packed;
        if (job.input.size() < bytes)
            job.input.resize(bytes);
        for (int y = job.sy0; y < h; ++y)
            std::memcpy(job.input.data() + (y - job.sy0) * packed, src + int64_t(y) * stride + 3 * left,
                        packed);
        const size_t output_bytes = size_t(out_h - y0) * count * 3;
        if (job.result.size() < output_bytes)
            job.result.resize(output_bytes);
        job.scratch.resize(2 * (helpers + 1) * count);
        job.next = y0;
        for (int y = y0; y < out_h; y += rows)
            job.ready[(y - y0) / rows] = false;
        // Protect the DLL if the caller exits with outstanding work.
        static HMODULE module = [] {
            HMODULE handle{};
            GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                   GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               reinterpret_cast<LPCWSTR>(&resize_worker), &handle);
            return handle;
        }();
        TP_CALLBACK_ENVIRON env;
        InitializeThreadpoolEnvironment(&env);
        if (module)
            SetThreadpoolCallbackLibrary(&env, module);
        for (int k = 1; k <= helpers && module; ++k) {
            Ticket *ticket = new (std::nothrow) Ticket{pool, k};
            if (!ticket)
                break;
            ++job.active;
            if (!TrySubmitThreadpoolCallback(resize_worker, ticket, &env)) {
                --job.active;
                delete ticket;
            }
        }
        DestroyThreadpoolEnvironment(&env);
        // The caller owns the NumPy destination. Once the strip queue is
        // exhausted, at most one strip per helper can still be in flight.
        bool local[max_bands]{};
        for (;;) {
            const int y = job.next.fetch_add(rows, std::memory_order_relaxed);
            if (y >= out_h)
                break;
            f.render(job.input.data(), packed, job.sy0, dst, out_w, x0, 0, y, std::min(y + rows, out_h),
                     job.scratch.data());
            local[(y - y0) / rows] = true;
        }
        for (int y = y0; y < out_h; y += rows) {
            const int i = (y - y0) / rows;
            if (local[i])
                continue;
            const int end = std::min(y + rows, out_h);
            if (job.ready[i].load(std::memory_order_acquire)) {
                for (int j = y; j < end; ++j)
                    std::memcpy(dst + 3 * (j * out_w + x0), job.result.data() + 3 * (j - y0) * count,
                                3 * count);
            } else {
                f.render(job.input.data(), packed, job.sy0, dst, out_w, x0, 0, y, end,
                         job.scratch.data());
            }
        }
    } catch (...) {
        return 0;
    }
    return 1;
}
