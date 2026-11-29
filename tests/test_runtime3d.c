#include "engine/runtime3d.h"
#include <math.h>
#include <stdio.h>

static int s_failures = 0;

#define CHECK(cond)                                                         \
    do {                                                                    \
        if (!(cond)) {                                                      \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            s_failures++;                                                   \
        }                                                                   \
    } while (0)

static bool near_d(double a, double b, double eps) {
    return fabs(a - b) <= eps;
}

static void test_msaa_resolution(void) {
    VkSampleCountFlags mask_1_2_4 = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT;
    VkSampleCountFlags mask_1_2   = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT;

    // Default recommendation respected when supported
    CHECK(engine_3d_resolve_msaa_samples(2u, nullptr, mask_1_2_4) == VK_SAMPLE_COUNT_2_BIT);
    CHECK(engine_3d_resolve_msaa_samples(4u, nullptr, mask_1_2_4) == VK_SAMPLE_COUNT_4_BIT);
    // Clamps cleanly down to highest supported sample count
    CHECK(engine_3d_resolve_msaa_samples(8u, nullptr, mask_1_2) == VK_SAMPLE_COUNT_2_BIT);
    // Valid env override takes priority
    CHECK(engine_3d_resolve_msaa_samples(4u, "1", mask_1_2_4) == VK_SAMPLE_COUNT_1_BIT);
    CHECK(engine_3d_resolve_msaa_samples(2u, "4", mask_1_2_4) == VK_SAMPLE_COUNT_4_BIT);
    CHECK(engine_3d_resolve_msaa_samples(2u, "8", mask_1_2_4) == VK_SAMPLE_COUNT_4_BIT);
    // Invalid env strings fall back cleanly to recommendation
    CHECK(engine_3d_resolve_msaa_samples(2u, "3", mask_1_2_4) == VK_SAMPLE_COUNT_2_BIT);
    CHECK(engine_3d_resolve_msaa_samples(4u, "bogus", mask_1_2_4) == VK_SAMPLE_COUNT_4_BIT);
    CHECK(engine_3d_resolve_msaa_samples(0u, "", mask_1_2_4) == VK_SAMPLE_COUNT_2_BIT);
}

static void test_dt_clamping_and_rss(void) {
    uint64_t last_ns = 0ull;
    // First sample yields nominal 1/60s and initializes last_ns
    float dt0 = engine_3d_compute_dt_s(&last_ns, 1000000000ull);
    CHECK(near_d((double)dt0, 1.0 / 60.0, 1e-5));
    CHECK(last_ns == 1000000000ull);

    // 16 ms normal frame
    float dt1 = engine_3d_compute_dt_s(&last_ns, 1016000000ull);
    CHECK(near_d((double)dt1, 0.016, 1e-5));

    // Sub-millisecond delta clamps to 1 ms
    float dt_min = engine_3d_compute_dt_s(&last_ns, 1016100000ull);
    CHECK(near_d((double)dt_min, 0.001, 1e-5));

    // Huge stall clamps to 100 ms
    float dt_max = engine_3d_compute_dt_s(&last_ns, 2500000000ull);
    CHECK(near_d((double)dt_max, 0.100, 1e-5));

    // /proc/self/status reports positive RSS and HWM >= RSS on Linux
    uint64_t rss_kib = 0u;
    uint64_t hwm_kib = 0u;
    engine_3d_read_rss_kib(&rss_kib, &hwm_kib);
    CHECK(rss_kib > 0u);
    CHECK(hwm_kib >= rss_kib);
}

static void test_bench_accumulator(void) {
    EngineBenchAccum b = {0};
    engine_bench_init(&b, 5u, 2u);

    // Warmup frames 1..2 ignored for GPU stats
    CHECK(!engine_bench_tick(&b, 1000000000ull, 100000ull, 200000ull, 300000ull, 1ull));
    CHECK(!engine_bench_tick(&b, 1010000000ull, 100000ull, 200000ull, 300000ull, 2ull));
    CHECK(b.samples == 0u);

    // Measured frames 3..5 (with duplicate seq 3 skipped once)
    CHECK(!engine_bench_tick(&b, 1020000000ull, 1000000ull, 3000000ull, 4000000ull, 3ull));
    CHECK(!engine_bench_tick(&b, 1030000000ull, 9999999ull, 9999999ull, 9999999ull, 3ull)); // duplicate seq ignored
    CHECK(engine_bench_tick(&b,  1040000000ull, 2000000ull, 4000000ull, 6000000ull, 4ull)); // frame 5 -> done!
    CHECK(b.done);
    // Subsequent ticks after done must return false
    CHECK(!engine_bench_tick(&b, 1050000000ull, 1000000ull, 1000000ull, 2000000ull, 5ull));

    EngineBenchSummary sum = {0};
    engine_bench_summary(&b, 1040000000ull, &sum);
    CHECK(sum.frames == 5u);
    CHECK(sum.samples == 2u);
    CHECK(near_d(sum.wall_ms, 40.0, 1e-3));
    CHECK(near_d(sum.avg_tot_us,  5000.0, 1e-3));
    CHECK(near_d(sum.min_tot_us,  4000.0, 1e-3));
    CHECK(near_d(sum.max_tot_us,  6000.0, 1e-3));
    CHECK(near_d(sum.avg_comp_us, 1500.0, 1e-3));
    CHECK(near_d(sum.avg_rend_us, 3500.0, 1e-3));
    CHECK(sum.rss_kib > 0u && sum.hwm_kib >= sum.rss_kib);
}

static void test_quit_helper(void) {
    int run_rc = -1;
    const char *why = nullptr;
    bool stop = false;
    EngineKeyContext ctx = {
        .run_rc = &run_rc,
        .why    = &why,
        .stop   = &stop,
    };
    engine_request_quit(&ctx, "esc key");
    CHECK(run_rc == 0);
    CHECK(stop);
    CHECK(why != nullptr && why[0] == 'e');
    // Null safe
    engine_request_quit(nullptr, nullptr);
}

int main(void) {
    test_msaa_resolution();
    test_dt_clamping_and_rss();
    test_bench_accumulator();
    test_quit_helper();

    if (s_failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", s_failures);
        return 1;
    }
    printf("test_runtime3d: all checks passed\n");
    return 0;
}
