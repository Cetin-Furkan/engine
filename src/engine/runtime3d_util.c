#include "engine/runtime3d.h"
#include <stdio.h>
#include <stdlib.h>

VkSampleCountFlagBits engine_3d_resolve_msaa_samples(
    uint32_t recommended, const char *env_val, VkSampleCountFlags supported_mask) {
    uint32_t want = recommended >= 1u ? recommended : 2u;
    if (env_val != nullptr && env_val[0] != '\0') {
        char *end = nullptr;
        unsigned long v = strtoul(env_val, &end, 10);
        if (end != env_val && *end == '\0' && (v == 1ul || v == 2ul || v == 4ul || v == 8ul)) {
            want = (uint32_t)v;
        }
    }
    if (want >= 8u && (supported_mask & VK_SAMPLE_COUNT_8_BIT) != 0u) {
        return VK_SAMPLE_COUNT_8_BIT;
    }
    if (want >= 4u && (supported_mask & VK_SAMPLE_COUNT_4_BIT) != 0u) {
        return VK_SAMPLE_COUNT_4_BIT;
    }
    if (want >= 2u && (supported_mask & VK_SAMPLE_COUNT_2_BIT) != 0u) {
        return VK_SAMPLE_COUNT_2_BIT;
    }
    return VK_SAMPLE_COUNT_1_BIT;
}

float engine_3d_compute_dt_s(uint64_t *io_last_ns, uint64_t now_ns) {
    float dt_s = 1.0f / 60.0f;
    if (io_last_ns == nullptr) {
        return dt_s;
    }
    uint64_t prev = *io_last_ns;
    if (prev != 0ull && now_ns > prev) {
        double raw = (double)(now_ns - prev) * 1.0e-9;
        if (raw < 0.001) {
            raw = 0.001;
        }
        if (raw > 0.100) {
            raw = 0.100;
        }
        dt_s = (float)raw;
    }
    *io_last_ns = now_ns;
    return dt_s;
}

void engine_3d_read_rss_kib(uint64_t *out_rss_kib, uint64_t *out_hwm_kib) {
    uint64_t rss = 0u;
    uint64_t hwm = 0u;
    FILE *fp = fopen("/proc/self/status", "r");
    if (fp != nullptr) {
        char line[256];
        while (fgets(line, sizeof line, fp) != nullptr) {
            unsigned long long v = 0ull;
            if (sscanf(line, "VmRSS: %llu kB", &v) == 1) {
                rss = (uint64_t)v;
            } else if (sscanf(line, "VmHWM: %llu kB", &v) == 1) {
                hwm = (uint64_t)v;
            }
        }
        fclose(fp);
    }
    if (out_rss_kib != nullptr) {
        *out_rss_kib = rss;
    }
    if (out_hwm_kib != nullptr) {
        *out_hwm_kib = hwm;
    }
}

void engine_bench_init(EngineBenchAccum *b, uint32_t target_frames, uint32_t warmup_frames) {
    if (b == nullptr) {
        return;
    }
    *b = (EngineBenchAccum){
        .target_frames = target_frames,
        .warmup_frames = warmup_frames,
        .min_tot_ns    = UINT64_MAX,
    };
}

bool engine_bench_tick(EngineBenchAccum *b, uint64_t now_ns,
                       uint64_t comp_ns, uint64_t rend_ns,
                       uint64_t tot_ns, uint64_t seq) {
    if (b == nullptr || b->target_frames == 0u || b->done) {
        return false;
    }
    if (b->frames == 0u) {
        b->t0_ns = now_ns;
    }
    b->frames++;
    if (b->frames > b->warmup_frames && seq != b->last_seq && tot_ns > 0ull) {
        b->last_seq     = seq;
        b->sum_tot_ns  += tot_ns;
        b->sum_comp_ns += comp_ns;
        b->sum_rend_ns += rend_ns;
        if (tot_ns < b->min_tot_ns) {
            b->min_tot_ns = tot_ns;
        }
        if (tot_ns > b->max_tot_ns) {
            b->max_tot_ns = tot_ns;
        }
        b->samples++;
    }
    if (b->frames >= b->target_frames) {
        b->done = true;
        return true;
    }
    return false;
}

void engine_bench_summary(const EngineBenchAccum *b, uint64_t now_ns, EngineBenchSummary *out) {
    if (out == nullptr) {
        return;
    }
    *out = (EngineBenchSummary){0};
    if (b != nullptr) {
        out->frames  = b->frames;
        out->samples = b->samples;
        out->wall_ms = (b->t0_ns != 0ull && now_ns > b->t0_ns)
            ? ((double)(now_ns - b->t0_ns) / 1000000.0)
            : 0.0;
        if (b->samples > 0u) {
            double denom = 1000.0 * (double)b->samples;
            out->avg_tot_us  = (double)b->sum_tot_ns  / denom;
            out->avg_comp_us = (double)b->sum_comp_ns / denom;
            out->avg_rend_us = (double)b->sum_rend_ns / denom;
            out->min_tot_us  = (b->min_tot_ns == UINT64_MAX) ? 0.0 : ((double)b->min_tot_ns / 1000.0);
            out->max_tot_us  = (double)b->max_tot_ns / 1000.0;
        }
    }
    engine_3d_read_rss_kib(&out->rss_kib, &out->hwm_kib);
}
