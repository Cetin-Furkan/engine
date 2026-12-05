#if !defined(__STDC_VERSION__) || __STDC_VERSION__ < 202311L
#error "tests/bench_deepseek_physics.c requires ISO C23 (-std=c23)"
#endif

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

enum {
    BENCH_MAX_ROWS     = 256,
    BENCH_MAX_TOKENS   = 32,
    BENCH_PATH_CAP     = 1024,
    BENCH_STR_CAP      = 96
};

typedef enum {
    APP_GRANBOX = 0,
    APP_CONCRETE = 1,
    APP_CONCRETE_RVE = 2
} BenchApp;

typedef struct {
    char key[64];
    char val[128];
} KvPair;

typedef struct {
    char     suite[32];
    char     app[24];
    char     case_name[64];
    char     solver[32];
    char     ablation[32];
    char     load_mode[32];
    uint32_t capacity;
    uint32_t box_count;
    uint64_t vram_bytes;
    uint64_t bond_vram_bytes;
    double   ms_per_step;
    double   gpu_ns_step;
    double   l2_error;
    double   l2_disp_error;
    double   l2_stress_error;
    double   newton3_residual;
    double   peak_stress_pa;
    double   eff_stiffness_pa;
    double   crack_frac;
    double   itz_sand_debond;
    double   itz_stone_debond;
    double   anisotropy;
    double   promoted_frac;
    double   p_wave_us;
    double   energy;
    uint64_t contact_count;
    uint64_t dropped_pairs;
    uint64_t overflow_pairs;
    double   wall_ms;
    bool     debug_validation;
    bool     passed;
    char     note[128];
} BenchRow;

typedef struct {
    BenchRow rows[BENCH_MAX_ROWS];
    size_t   count;
    uint32_t pass_count;
    uint32_t fail_count;
    bool     any_debug_vk;
} BenchTable;

typedef struct {
    bool        full_mode;
    bool        json_mode;
    bool        quiet_mode;
    const char *bin_dir_override;
    const char *csv_path;
} BenchOpts;

static double monotonic_ms(void) {
    struct timespec ts = {0};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1.0e-6;
}

static bool dir_has_bins(const char *dir) {
    if (dir == nullptr || dir[0] == '\0') {
        return false;
    }
    static const char *const k_names[3] = {"granbox", "concrete", "concrete_rve"};
    char path[BENCH_PATH_CAP];
    for (size_t i = 0; i < 3; ++i) {
        int n = snprintf(path, sizeof(path), "%s/%s", dir, k_names[i]);
        if (n <= 0 || (size_t)n >= sizeof(path)) {
            return false;
        }
        if (access(path, X_OK) != 0) {
            return false;
        }
    }
    return true;
}

static bool resolve_bin_dir(const char *override_dir, char *out_dir, size_t out_cap) {
    if (out_dir == nullptr || out_cap == 0) {
        return false;
    }
    if (override_dir != nullptr) {
        if (!dir_has_bins(override_dir)) {
            fprintf(stderr, "[bench_deepseek_physics] --bin-dir '%s' missing executable granbox/concrete/concrete_rve\n",
                    override_dir);
            return false;
        }
        size_t len = strlen(override_dir);
        if (len >= out_cap) {
            fprintf(stderr, "[bench_deepseek_physics] --bin-dir '%s' exceeds path capacity (%zu >= %zu)\n",
                    override_dir, len, out_cap);
            return false;
        }
        memcpy(out_dir, override_dir, len + 1u);
        return true;
    }

    char exe_path[BENCH_PATH_CAP];
    ssize_t rlen = readlink("/proc/self/exe", exe_path, sizeof(exe_path) - 1);
    if (rlen > 0 && (size_t)rlen < sizeof(exe_path)) {
        exe_path[rlen] = '\0';
        char *slash = strrchr(exe_path, '/');
        if (slash != nullptr) {
            *slash = '\0';
            if (dir_has_bins(exe_path)) {
                size_t len = strlen(exe_path);
                if (len < out_cap) {
                    memcpy(out_dir, exe_path, len + 1u);
                    return true;
                }
            }
            char cand[BENCH_PATH_CAP];
#ifdef ENGINE_BUILD_MODE
            {
                int n = snprintf(cand, sizeof(cand), "%s/%s/bin", exe_path, ENGINE_BUILD_MODE);
                if (n > 0 && (size_t)n < sizeof(cand) && (size_t)n < out_cap && dir_has_bins(cand)) {
                    memcpy(out_dir, cand, (size_t)n + 1u);
                    return true;
                }
            }
#endif
            static const char *const k_sub[2] = {"debug/bin", "release/bin"};
            for (size_t i = 0; i < 2; ++i) {
                int n = snprintf(cand, sizeof(cand), "%s/%s", exe_path, k_sub[i]);
                if (n > 0 && (size_t)n < sizeof(cand) && (size_t)n < out_cap && dir_has_bins(cand)) {
                    memcpy(out_dir, cand, (size_t)n + 1u);
                    return true;
                }
            }
        }
    }

#ifdef ENGINE_BUILD_MODE
    {
        char cand[BENCH_PATH_CAP];
        int n = snprintf(cand, sizeof(cand), "build/%s/bin", ENGINE_BUILD_MODE);
        if (n > 0 && (size_t)n < sizeof(cand) && (size_t)n < out_cap && dir_has_bins(cand)) {
            memcpy(out_dir, cand, (size_t)n + 1u);
            return true;
        }
    }
#endif
    if (dir_has_bins("build/debug/bin")) {
        static const char k_dbg[] = "build/debug/bin";
        if (sizeof(k_dbg) <= out_cap) {
            memcpy(out_dir, k_dbg, sizeof(k_dbg));
            return true;
        }
    }
    if (dir_has_bins("build/release/bin")) {
        static const char k_rel[] = "build/release/bin";
        if (sizeof(k_rel) <= out_cap) {
            memcpy(out_dir, k_rel, sizeof(k_rel));
            return true;
        }
    }

    fprintf(stderr, "[bench_deepseek_physics] failed to locate sibling granbox/concrete/concrete_rve binaries\n");
    return false;
}

static int run_child_capture(const char *bin_path,
                             const char *const *extra_args,
                             size_t extra_count,
                             char **out_buf,
                             size_t *out_len,
                             double *out_wall_ms) {
    *out_buf = nullptr;
    *out_len = 0;
    *out_wall_ms = 0.0;

    int pfd[2] = {-1, -1};
    if (pipe2(pfd, O_CLOEXEC) != 0) {
        fprintf(stderr, "[bench_deepseek_physics] pipe2 failed: %s\n", strerror(errno));
        return -1;
    }

    double t0 = monotonic_ms();
    pid_t pid = fork();
    if (pid < 0) {
        fprintf(stderr, "[bench_deepseek_physics] fork failed: %s\n", strerror(errno));
        close(pfd[0]);
        close(pfd[1]);
        return -1;
    }

    if (pid == 0) {
        if (dup2(pfd[1], STDOUT_FILENO) < 0 || dup2(pfd[1], STDERR_FILENO) < 0) {
            _exit(126);
        }
        close(pfd[0]);
        close(pfd[1]);

        setenv("WAYLAND_DISPLAY", "", 1);
        if (getenv("VK_LAYER_PATH") == nullptr &&
            access("/usr/local/share/vulkan/explicit_layer.d", F_OK) == 0 &&
            access("/usr/share/vulkan/explicit_layer.d", F_OK) == 0) {
            setenv("VK_LAYER_PATH", "/usr/local/share/vulkan/explicit_layer.d", 1);
        }

        const char *argv_child[48];
        if (extra_count + 2 > sizeof(argv_child) / sizeof(argv_child[0])) {
            _exit(125);
        }
        argv_child[0] = bin_path;
        for (size_t i = 0; i < extra_count; ++i) {
            argv_child[i + 1] = extra_args[i];
        }
        argv_child[extra_count + 1] = nullptr;

        execv(bin_path, (char *const *)(uintptr_t)argv_child);
        _exit(127);
    }

    close(pfd[1]);

    size_t cap = 8192;
    size_t len = 0;
    char *buf = malloc(cap);
    if (buf == nullptr) {
        close(pfd[0]);
        int st = 0;
        (void)waitpid(pid, &st, 0);
        return -1;
    }

    for (;;) {
        if (len + 4096 + 1 > cap) {
            size_t ncap = cap * 2;
            char *nbuf = realloc(buf, ncap);
            if (nbuf == nullptr) {
                free(buf);
                close(pfd[0]);
                int st = 0;
                (void)waitpid(pid, &st, 0);
                return -1;
            }
            buf = nbuf;
            cap = ncap;
        }
        ssize_t n = read(pfd[0], buf + len, 4096);
        if (n > 0) {
            len += (size_t)n;
        } else if (n == 0) {
            break;
        } else if (errno != EINTR) {
            break;
        }
    }
    close(pfd[0]);
    buf[len] = '\0';

    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) {
            free(buf);
            return -1;
        }
    }
    *out_wall_ms = monotonic_ms() - t0;
    *out_buf = buf;
    *out_len = len;

    if (WIFEXITED(status)) {
        return WEXITSTATUS(status);
    }
    if (WIFSIGNALED(status)) {
        return 128 + WTERMSIG(status);
    }
    return -1;
}

static bool parse_double_exact(const char *s, double *out) {
    if (s == nullptr || s[0] == '\0') {
        return false;
    }
    errno = 0;
    char *end = nullptr;
    double v = strtod(s, &end);
    if (errno == ERANGE || end == s || *end != '\0' || !isfinite(v)) {
        return false;
    }
    *out = v;
    return true;
}

static bool parse_u64_exact(const char *s, uint64_t *out) {
    if (s == nullptr || s[0] == '\0' || s[0] == '-') {
        return false;
    }
    errno = 0;
    char *end = nullptr;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno == ERANGE || end == s || *end != '\0') {
        return false;
    }
    *out = (uint64_t)v;
    return true;
}

static const char *find_tagged_line(const char *buf, const char *tag, size_t *out_len) {
    const char *p = strstr(buf, tag);
    if (p == nullptr) {
        return nullptr;
    }
    const char *eol = strchr(p, '\n');
    size_t len = (eol != nullptr) ? (size_t)(eol - p) : strlen(p);
    while (len > 0 && (p[len - 1] == '\r' || p[len - 1] == ' ')) {
        len--;
    }
    *out_len = len;
    return p;
}

static size_t parse_kv_tokens(const char *line, size_t line_len, KvPair *pairs, size_t max_pairs) {
    size_t count = 0;
    size_t i = 0;
    while (i < line_len && count < max_pairs) {
        while (i < line_len && (line[i] == ' ' || line[i] == '\t')) {
            i++;
        }
        if (i >= line_len) {
            break;
        }
        if (line[i] == '[') {
            while (i < line_len && line[i] != ']') {
                i++;
            }
            if (i < line_len) {
                i++;
            }
            continue;
        }
        size_t tstart = i;
        while (i < line_len && line[i] != ' ' && line[i] != '\t') {
            i++;
        }
        size_t tlen = i - tstart;
        const char *eq = memchr(line + tstart, '=', tlen);
        if (eq == nullptr) {
            continue;
        }
        size_t klen = (size_t)(eq - (line + tstart));
        size_t vlen = tlen - klen - 1;
        if (klen > 0 && klen < sizeof(pairs[0].key) && vlen > 0 && vlen < sizeof(pairs[0].val)) {
            memcpy(pairs[count].key, line + tstart, klen);
            pairs[count].key[klen] = '\0';
            memcpy(pairs[count].val, eq + 1, vlen);
            pairs[count].val[vlen] = '\0';
            count++;
        }
    }
    return count;
}

static const char *kv_find(const KvPair *pairs, size_t count, const char *key) {
    for (size_t i = 0; i < count; ++i) {
        if (strcmp(pairs[i].key, key) == 0) {
            return pairs[i].val;
        }
    }
    return nullptr;
}

static bool kv_get_double(const KvPair *pairs, size_t count, const char *key, double *out, bool *all_ok) {
    const char *v = kv_find(pairs, count, key);
    if (v == nullptr) {
        *all_ok = false;
        return false;
    }
    double d = 0.0;
    if (!parse_double_exact(v, &d)) {
        *all_ok = false;
        return false;
    }
    *out = d;
    return true;
}

static bool kv_get_u64(const KvPair *pairs, size_t count, const char *key, uint64_t *out, bool *all_ok) {
    const char *v = kv_find(pairs, count, key);
    if (v == nullptr) {
        *all_ok = false;
        return false;
    }
    uint64_t u = 0;
    if (!parse_u64_exact(v, &u)) {
        *all_ok = false;
        return false;
    }
    *out = u;
    return true;
}

static double safe_d(double v) {
    return isfinite(v) ? v : 0.0;
}

static bool exec_and_parse(const char *bin_dir,
                           BenchApp app,
                           const char *suite,
                           const char *case_name,
                           const char *solver,
                           const char *ablation,
                           const char *load_mode,
                           const char *const *args,
                           size_t arg_count,
                           BenchRow *out_row) {
    memset(out_row, 0, sizeof(*out_row));
    snprintf(out_row->suite, sizeof(out_row->suite), "%s", suite);
    snprintf(out_row->case_name, sizeof(out_row->case_name), "%s", case_name);
    snprintf(out_row->solver, sizeof(out_row->solver), "%s", solver);
    snprintf(out_row->ablation, sizeof(out_row->ablation), "%s", ablation != nullptr ? ablation : "none");
    snprintf(out_row->load_mode, sizeof(out_row->load_mode), "%s", load_mode != nullptr ? load_mode : "default");

    const char *bin_name = (app == APP_GRANBOX) ? "granbox" :
                           (app == APP_CONCRETE) ? "concrete" : "concrete_rve";
    snprintf(out_row->app, sizeof(out_row->app), "%s", bin_name);

    char bin_path[BENCH_PATH_CAP];
    int pn = snprintf(bin_path, sizeof(bin_path), "%s/%s", bin_dir, bin_name);
    if (pn <= 0 || (size_t)pn >= sizeof(bin_path)) {
        snprintf(out_row->note, sizeof(out_row->note), "path overflow");
        return false;
    }

    char *output = nullptr;
    size_t output_len = 0;
    double wall_ms = 0.0;
    int rc = run_child_capture(bin_path, args, arg_count, &output, &output_len, &wall_ms);
    out_row->wall_ms = safe_d(wall_ms);

    if (output == nullptr) {
        snprintf(out_row->note, sizeof(out_row->note), "subprocess capture failed (rc=%d)", rc);
        return false;
    }

    out_row->debug_validation = (strstr(output, "[Vulkan Debug]") != nullptr);

    if (rc != 0) {
        snprintf(out_row->note, sizeof(out_row->note), "nonzero exit rc=%d", rc);
        free(output);
        return false;
    }

    if (strstr(output, "VUID-") != nullptr ||
        strstr(output, "SYNC-HAZARD-") != nullptr ||
        strstr(output, "GPUAV-") != nullptr ||
        strstr(output, "[Vulkan Error]") != nullptr) {
        snprintf(out_row->note, sizeof(out_row->note), "vulkan validation error detected");
        free(output);
        return false;
    }

    const char *tag = (app == APP_GRANBOX) ? "[GranboxBench]" :
                      (app == APP_CONCRETE) ? "[ConcreteBench]" : "[RveBench]";
    size_t line_len = 0;
    const char *line = find_tagged_line(output, tag, &line_len);
    if (line == nullptr) {
        snprintf(out_row->note, sizeof(out_row->note), "missing %s line", tag);
        free(output);
        return false;
    }

    KvPair pairs[BENCH_MAX_TOKENS];
    size_t n_pairs = parse_kv_tokens(line, line_len, pairs, BENCH_MAX_TOKENS);
    bool ok = true;

    if (app == APP_GRANBOX) {
        uint64_t bodies = 0;
        kv_get_u64(pairs, n_pairs, "bodies", &bodies, &ok);
        kv_get_u64(pairs, n_pairs, "vram_bytes", &out_row->vram_bytes, &ok);
        kv_get_double(pairs, n_pairs, "ms_per_step", &out_row->ms_per_step, &ok);
        kv_get_double(pairs, n_pairs, "gpu_ns_step", &out_row->gpu_ns_step, &ok);
        kv_get_u64(pairs, n_pairs, "contact_count", &out_row->contact_count, &ok);
        kv_get_double(pairs, n_pairs, "energy", &out_row->energy, &ok);
        kv_get_double(pairs, n_pairs, "momentum_residual", &out_row->newton3_residual, &ok);
        kv_get_double(pairs, n_pairs, "l2_error", &out_row->l2_error, &ok);
        kv_get_u64(pairs, n_pairs, "overflow_pairs", &out_row->overflow_pairs, &ok);
        kv_get_u64(pairs, n_pairs, "dropped_pairs", &out_row->dropped_pairs, &ok);
        out_row->capacity = (uint32_t)bodies;
        out_row->bond_vram_bytes = out_row->vram_bytes;
    } else if (app == APP_CONCRETE) {
        uint64_t grid_n = 0;
        double gpu_ms_step = 0.0;
        kv_get_u64(pairs, n_pairs, "grid_n", &grid_n, &ok);
        kv_get_u64(pairs, n_pairs, "bond_vram_bytes", &out_row->bond_vram_bytes, &ok);
        kv_get_u64(pairs, n_pairs, "total_vram_bytes", &out_row->vram_bytes, &ok);
        kv_get_double(pairs, n_pairs, "gpu_ms_step", &gpu_ms_step, &ok);
        kv_get_double(pairs, n_pairs, "p_wave_arrival_us", &out_row->p_wave_us, &ok);
        kv_get_double(pairs, n_pairs, "peak_stress_pa", &out_row->peak_stress_pa, &ok);
        kv_get_double(pairs, n_pairs, "crack_frac", &out_row->crack_frac, &ok);
        kv_get_double(pairs, n_pairs, "l2_disp_error", &out_row->l2_disp_error, &ok);
        kv_get_double(pairs, n_pairs, "l2_stress_error", &out_row->l2_stress_error, &ok);
        out_row->capacity = (uint32_t)(grid_n * grid_n * grid_n);
        out_row->ms_per_step = gpu_ms_step;
        out_row->gpu_ns_step = gpu_ms_step * 1.0e6;
        out_row->l2_error = fmax(out_row->l2_disp_error, out_row->l2_stress_error);
    } else {
        uint64_t box_cnt = 0;
        uint64_t sand_cnt = 0;
        uint64_t stone_cnt = 0;
        double dilat = 0.0, shear = 0.0, top_f = 0.0, bot_f = 0.0;
        kv_get_u64(pairs, n_pairs, "box_count", &box_cnt, &ok);
        kv_get_u64(pairs, n_pairs, "sand_count", &sand_cnt, &ok);
        kv_get_u64(pairs, n_pairs, "stone_count", &stone_cnt, &ok);
        kv_get_u64(pairs, n_pairs, "vram_bytes", &out_row->vram_bytes, &ok);
        kv_get_double(pairs, n_pairs, "ms_per_step", &out_row->ms_per_step, &ok);
        kv_get_double(pairs, n_pairs, "gpu_ns_step", &out_row->gpu_ns_step, &ok);
        kv_get_double(pairs, n_pairs, "peak_stress_pa", &out_row->peak_stress_pa, &ok);
        kv_get_double(pairs, n_pairs, "effective_stiffness_pa", &out_row->eff_stiffness_pa, &ok);
        kv_get_double(pairs, n_pairs, "dilatation", &dilat, &ok);
        kv_get_double(pairs, n_pairs, "shear_stress_pa", &shear, &ok);
        kv_get_double(pairs, n_pairs, "binder_damage_frac", &out_row->crack_frac, &ok);
        kv_get_double(pairs, n_pairs, "itz_sand_debond_frac", &out_row->itz_sand_debond, &ok);
        kv_get_double(pairs, n_pairs, "itz_stone_debond_frac", &out_row->itz_stone_debond, &ok);
        kv_get_double(pairs, n_pairs, "force_chain_anisotropy", &out_row->anisotropy, &ok);
        kv_get_double(pairs, n_pairs, "top_force_n", &top_f, &ok);
        kv_get_double(pairs, n_pairs, "bot_force_n", &bot_f, &ok);
        kv_get_double(pairs, n_pairs, "l2_stress_error", &out_row->l2_stress_error, &ok);
        kv_get_double(pairs, n_pairs, "l2_disp_error", &out_row->l2_disp_error, &ok);
        kv_get_double(pairs, n_pairs, "promoted_frac", &out_row->promoted_frac, &ok);
        kv_get_double(pairs, n_pairs, "newton3_residual", &out_row->newton3_residual, &ok);
        out_row->box_count = (uint32_t)box_cnt;
        out_row->capacity = (uint32_t)(box_cnt * 1728u + sand_cnt + stone_cnt);
        out_row->l2_error = fmax(out_row->l2_stress_error, out_row->l2_disp_error);
        out_row->bond_vram_bytes = out_row->vram_bytes;
    }

    if (!ok) {
        snprintf(out_row->note, sizeof(out_row->note), "missing or non-finite metric in %s", tag);
    } else {
        snprintf(out_row->note, sizeof(out_row->note), "ok");
    }
    free(output);
    return ok;
}

static void record_row(BenchTable *tbl, const BenchRow *row, const BenchOpts *opts) {
    if (row->debug_validation) {
        tbl->any_debug_vk = true;
    }
    if (row->passed) {
        tbl->pass_count++;
    } else {
        tbl->fail_count++;
    }
    if (tbl->count < BENCH_MAX_ROWS) {
        tbl->rows[tbl->count++] = *row;
    }
    if (!opts->quiet_mode) {
        printf("[BenchRow] suite=%s app=%s case=%s solver=%s ablation=%s load=%s capacity=%u "
               "vram_bytes=%llu bond_vram_bytes=%llu ms_per_step=%.6f gpu_ns_step=%.2f "
               "l2_error=%.6f l2_disp_error=%.6f l2_stress_error=%.6f newton3_residual=%.6e "
               "peak_stress_pa=%.2f crack_frac=%.6f promoted_frac=%.6f p_wave_arrival_us=%.4f "
               "contact_count=%llu dropped_pairs=%llu overflow_pairs=%llu wall_ms=%.2f status=%s\n",
               row->suite, row->app, row->case_name, row->solver, row->ablation, row->load_mode,
               row->capacity,
               (unsigned long long)row->vram_bytes,
               (unsigned long long)row->bond_vram_bytes,
               safe_d(row->ms_per_step),
               safe_d(row->gpu_ns_step),
               safe_d(row->l2_error),
               safe_d(row->l2_disp_error),
               safe_d(row->l2_stress_error),
               safe_d(row->newton3_residual),
               safe_d(row->peak_stress_pa),
               safe_d(row->crack_frac),
               safe_d(row->promoted_frac),
               safe_d(row->p_wave_us),
               (unsigned long long)row->contact_count,
               (unsigned long long)row->dropped_pairs,
               (unsigned long long)row->overflow_pairs,
               safe_d(row->wall_ms),
               row->passed ? "PASS" : "FAIL");
        if (!row->passed) {
            fprintf(stderr, "[BenchFail] %s/%s (%s): %s\n", row->app, row->case_name, row->solver, row->note);
        }
        if (opts->json_mode) {
            printf("{\"type\":\"row\",\"suite\":\"%s\",\"app\":\"%s\",\"case\":\"%s\",\"solver\":\"%s\","
                   "\"ablation\":\"%s\",\"capacity\":%u,\"vram_bytes\":%llu,\"bond_vram_bytes\":%llu,"
                   "\"ms_per_step\":%.6f,\"gpu_ns_step\":%.2f,\"l2_error\":%.6f,"
                   "\"newton3_residual\":%.6e,\"peak_stress_pa\":%.2f,\"crack_frac\":%.6f,"
                   "\"promoted_frac\":%.6f,\"passed\":%s}\n",
                   row->suite, row->app, row->case_name, row->solver, row->ablation,
                   row->capacity, (unsigned long long)row->vram_bytes, (unsigned long long)row->bond_vram_bytes,
                   safe_d(row->ms_per_step), safe_d(row->gpu_ns_step), safe_d(row->l2_error),
                   safe_d(row->newton3_residual), safe_d(row->peak_stress_pa), safe_d(row->crack_frac),
                   safe_d(row->promoted_frac), row->passed ? "true" : "false");
        }
    }
}

static bool write_csv(const char *path, const BenchTable *tbl) {
    FILE *fp = fopen(path, "w");
    if (fp == nullptr) {
        fprintf(stderr, "[bench_deepseek_physics] cannot open CSV '%s': %s\n", path, strerror(errno));
        return false;
    }
    fprintf(fp, "suite,app,case_name,solver,ablation,load_mode,capacity,vram_bytes,bond_vram_bytes,"
                "ms_per_step,gpu_ns_step,l2_error,l2_disp_error,l2_stress_error,newton3_residual,"
                "peak_stress_pa,crack_frac,promoted_frac,p_wave_arrival_us,contact_count,dropped_pairs,status\n");
    for (size_t i = 0; i < tbl->count; ++i) {
        const BenchRow *r = &tbl->rows[i];
        fprintf(fp, "%s,%s,%s,%s,%s,%s,%u,%llu,%llu,%.6f,%.2f,%.6f,%.6f,%.6f,%.6e,%.2f,%.6f,%.6f,%.4f,%llu,%llu,%s\n",
                r->suite, r->app, r->case_name, r->solver, r->ablation, r->load_mode,
                r->capacity, (unsigned long long)r->vram_bytes, (unsigned long long)r->bond_vram_bytes,
                safe_d(r->ms_per_step), safe_d(r->gpu_ns_step), safe_d(r->l2_error),
                safe_d(r->l2_disp_error), safe_d(r->l2_stress_error), safe_d(r->newton3_residual),
                safe_d(r->peak_stress_pa), safe_d(r->crack_frac), safe_d(r->promoted_frac),
                safe_d(r->p_wave_us), (unsigned long long)r->contact_count, (unsigned long long)r->dropped_pairs,
                r->passed ? "PASS" : "FAIL");
    }
    fclose(fp);
    return true;
}

static void check_cond(BenchRow *r, bool cond, const char *reason) {
    if (!cond) {
        if (r->passed) {
            snprintf(r->note, sizeof(r->note), "%s", reason);
        }
        r->passed = false;
    }
}

static void run_smoke_suite(const char *bin_dir,
                            const BenchOpts *opts,
                            BenchTable *tbl,
                            double *out_gran_sp,
                            double *out_conc_sp,
                            double *out_rve_sp) {
    /* 1. granbox smoke: exact vs dsa/mla/nsa + N=1000 mla + onesided_topk ablation */
    static const char *const k_g_solvers[4] = {"exact", "dsa", "mla", "nsa"};
    BenchRow g_base[4] = {0};
    for (size_t i = 0; i < 4; ++i) {
        char sflag[64];
        snprintf(sflag, sizeof(sflag), "--solver=%s", k_g_solvers[i]);
        const char *args[] = {sflag, "--bodies=500", "--bench=20", "--seed=1"};
        g_base[i].passed = exec_and_parse(bin_dir, APP_GRANBOX, "smoke", "granbox_n500",
                                          k_g_solvers[i], "none", "mixed", args, 4, &g_base[i]);
        check_cond(&g_base[i], g_base[i].dropped_pairs == 0u, "dropped_pairs != 0");
        check_cond(&g_base[i], g_base[i].newton3_residual <= 1.0e-4, "momentum_residual > 1e-4");
        check_cond(&g_base[i], g_base[i].l2_error <= 0.05, "l2_error > 0.05");
        if (i == 2) {
            check_cond(&g_base[i], (double)g_base[i].vram_bytes <= 0.85 * (double)g_base[0].vram_bytes,
                       "mla vram reduction insufficient");
        }
        record_row(tbl, &g_base[i], opts);
    }
    if (g_base[2].gpu_ns_step > 1.0) {
        *out_gran_sp = g_base[0].gpu_ns_step / g_base[2].gpu_ns_step;
    }

    {
        BenchRow r = {0};
        const char *args[] = {"--solver=mla", "--bodies=1000", "--bench=10", "--seed=1"};
        r.passed = exec_and_parse(bin_dir, APP_GRANBOX, "smoke", "granbox_n1000", "mla", "none", "mixed", args, 4, &r);
        check_cond(&r, r.dropped_pairs == 0u, "dropped_pairs != 0");
        check_cond(&r, r.newton3_residual <= 1.0e-4, "momentum_residual > 1e-4");
        record_row(tbl, &r, opts);
    }

    {
        BenchRow r = {0};
        const char *args[] = {"--solver=dsa", "--ablation=onesided_topk", "--bodies=500", "--bench=320", "--seed=1"};
        r.passed = exec_and_parse(bin_dir, APP_GRANBOX, "smoke_ablation", "granbox_onesided_topk",
                                  "dsa", "onesided_topk", "mixed", args, 5, &r);
        check_cond(&r, r.newton3_residual > 1.0e-2, "onesided_topk did not violate Newton 3rd law");
        record_row(tbl, &r, opts);
    }

    /* 2. concrete smoke: exact vs mla_quant/engram_nsa + grid=32 + fp16_accum ablation */
    static const char *const k_c_solvers[3] = {"exact", "mla_quant", "engram_nsa"};
    BenchRow c_base[3] = {0};
    for (size_t i = 0; i < 3; ++i) {
        char sflag[64];
        snprintf(sflag, sizeof(sflag), "--solver=%s", k_c_solvers[i]);
        const char *args[] = {sflag, "--grid=24", "--load=pulse", "--bench=20"};
        c_base[i].passed = exec_and_parse(bin_dir, APP_CONCRETE, "smoke", "concrete_g24",
                                          k_c_solvers[i], "none", "pulse", args, 4, &c_base[i]);
        check_cond(&c_base[i], c_base[i].l2_disp_error <= 0.12 && c_base[i].l2_stress_error <= 0.12,
                   "l2 error > 0.12");
        if (i > 0 && c_base[0].bond_vram_bytes > 0) {
            check_cond(&c_base[i], (double)c_base[i].bond_vram_bytes <= 0.40 * (double)c_base[0].bond_vram_bytes,
                       "bond vram reduction > 0.40x");
        }
        record_row(tbl, &c_base[i], opts);
    }
    if (c_base[2].gpu_ns_step > 1.0) {
        *out_conc_sp = c_base[0].gpu_ns_step / c_base[2].gpu_ns_step;
    }

    {
        BenchRow r = {0};
        const char *args[] = {"--solver=engram_nsa", "--grid=32", "--load=pulse", "--bench=8"};
        r.passed = exec_and_parse(bin_dir, APP_CONCRETE, "smoke", "concrete_g32",
                                  "engram_nsa", "none", "pulse", args, 4, &r);
        check_cond(&r, r.vram_bytes > c_base[2].vram_bytes, "32^3 vram did not scale above 24^3");
        record_row(tbl, &r, opts);
    }

    {
        BenchRow r = {0};
        const char *args[] = {"--solver=mla_quant", "--ablation=fp16_accum", "--grid=16", "--load=pulse", "--bench=20"};
        r.passed = exec_and_parse(bin_dir, APP_CONCRETE, "smoke_ablation", "concrete_fp16_accum",
                                  "mla_quant", "fp16_accum", "pulse", args, 5, &r);
        check_cond(&r, r.l2_stress_error > 0.10, "fp16_accum did not degrade stress accuracy");
        record_row(tbl, &r, opts);
    }

    /* 3. concrete_rve smoke: L0 weak vs powerful, L1 exact vs meta, L2 4x4x4 meta */
    BenchRow r_wk = {0}, r_pw = {0}, r_l1_ex = {0}, r_l1_mt = {0}, r_l2 = {0};
    {
        const char *args[] = {"--level=0", "--binder=weak", "--bench=20"};
        r_wk.passed = exec_and_parse(bin_dir, APP_CONCRETE_RVE, "smoke", "rve_l0_weak",
                                     "exact", "none", "uniaxial_comp", args, 3, &r_wk);
        check_cond(&r_wk, r_wk.newton3_residual <= 1.0e-4, "N3L > 1e-4");
        check_cond(&r_wk, r_wk.peak_stress_pa > 0.0, "peak_stress_pa <= 0");
        record_row(tbl, &r_wk, opts);
    }
    {
        const char *args[] = {"--level=0", "--binder=powerful", "--bench=20"};
        r_pw.passed = exec_and_parse(bin_dir, APP_CONCRETE_RVE, "smoke", "rve_l0_powerful",
                                     "exact", "none", "uniaxial_comp", args, 3, &r_pw);
        check_cond(&r_pw, r_pw.newton3_residual <= 1.0e-4, "N3L > 1e-4");
        check_cond(&r_pw, r_pw.peak_stress_pa > r_wk.peak_stress_pa, "powerful peak <= weak peak");
        record_row(tbl, &r_pw, opts);
    }
    {
        const char *args[] = {"--level=1", "--grid=2x2x2", "--solver=exact", "--bench=15"};
        r_l1_ex.passed = exec_and_parse(bin_dir, APP_CONCRETE_RVE, "smoke", "rve_l1_exact",
                                        "exact", "none", "uniaxial_comp", args, 4, &r_l1_ex);
        check_cond(&r_l1_ex, r_l1_ex.newton3_residual <= 1.0e-4, "N3L > 1e-4");
        record_row(tbl, &r_l1_ex, opts);
    }
    {
        const char *args[] = {"--level=1", "--grid=2x2x2", "--solver=meta", "--bench=15"};
        r_l1_mt.passed = exec_and_parse(bin_dir, APP_CONCRETE_RVE, "smoke", "rve_l1_meta",
                                        "meta", "none", "uniaxial_comp", args, 4, &r_l1_mt);
        check_cond(&r_l1_mt, r_l1_mt.newton3_residual <= 1.0e-4, "N3L > 1e-4");
        check_cond(&r_l1_mt, r_l1_mt.vram_bytes < r_l1_ex.vram_bytes, "meta vram >= exact vram");
        check_cond(&r_l1_mt, r_l1_mt.l2_stress_error <= 0.10, "l2_stress_error > 0.10");
        record_row(tbl, &r_l1_mt, opts);
    }
    if (r_l1_mt.gpu_ns_step > 1.0) {
        *out_rve_sp = r_l1_ex.gpu_ns_step / r_l1_mt.gpu_ns_step;
    }
    {
        const char *args[] = {"--level=2", "--grid=4x4x4", "--solver=meta", "--bench=10"};
        r_l2.passed = exec_and_parse(bin_dir, APP_CONCRETE_RVE, "smoke", "rve_l2_4x4x4",
                                     "meta", "none", "uniaxial_comp", args, 4, &r_l2);
        check_cond(&r_l2, r_l2.newton3_residual <= 1.0e-4, "N3L > 1e-4");
        check_cond(&r_l2, r_l2.peak_stress_pa > 0.0, "peak_stress_pa <= 0");
        check_cond(&r_l2, r_l2.promoted_frac >= 0.0 && r_l2.promoted_frac <= 1.0, "promoted_frac out of range");
        record_row(tbl, &r_l2, opts);
    }
}

static void run_full_suite(const char *bin_dir,
                           const BenchOpts *opts,
                           BenchTable *tbl,
                           double *out_gran_sp,
                           double *out_conc_sp,
                           double *out_rve_sp) {
    /* =====================================================================
     * Suite A: granbox DEM Scaling (500 -> 1000 -> 4096 -> 8192 -> 16384)
     * ===================================================================== */
    static const uint32_t k_g_n[3]      = {500u, 1000u, 4096u};
    static const uint32_t k_g_steps[3]  = {120u, 120u, 60u};
    static const char *const k_g_s[4]   = {"exact", "dsa", "mla", "nsa"};

    for (size_t ni = 0; ni < 3; ++ni) {
        char bflag[32], tflag[32], cname[48];
        snprintf(bflag, sizeof(bflag), "--bodies=%u", k_g_n[ni]);
        snprintf(tflag, sizeof(tflag), "--bench=%u", k_g_steps[ni]);
        snprintf(cname, sizeof(cname), "granbox_staged_n%u", k_g_n[ni]);

        BenchRow ref = {0};
        for (size_t si = 0; si < 4; ++si) {
            char sflag[32];
            snprintf(sflag, sizeof(sflag), "--solver=%s", k_g_s[si]);
            const char *args[] = {sflag, bflag, "--drop=staged", tflag, "--seed=1"};
            BenchRow r = {0};
            r.passed = exec_and_parse(bin_dir, APP_GRANBOX, "granbox_scale", cname,
                                      k_g_s[si], "none", "staged", args, 5, &r);
            check_cond(&r, r.dropped_pairs == 0u, "dropped_pairs != 0");
            check_cond(&r, r.newton3_residual <= 1.0e-5, "momentum_residual > 1e-5");
            check_cond(&r, r.l2_error <= 0.10, "l2_error > 0.10");
            if (si == 0) {
                ref = r;
            } else {
                if (si == 2) {
                    double vr_lim = 0.85;
                    check_cond(&r, (double)r.vram_bytes <= vr_lim * (double)ref.vram_bytes, "mla vram ratio");
                }
                if (!r.debug_validation && !ref.debug_validation && k_g_n[ni] >= 1000u && r.gpu_ns_step > 1.0) {
                    double min_sp = (k_g_n[ni] >= 4096u) ? 2.0 : 1.25;
                    check_cond(&r, (ref.gpu_ns_step / r.gpu_ns_step) >= min_sp, "release speedup below target");
                }
                if (k_g_n[ni] == 4096u && si == 2 && r.gpu_ns_step > 1.0) {
                    *out_gran_sp = ref.gpu_ns_step / r.gpu_ns_step;
                }
            }
            record_row(tbl, &r, opts);
        }
    }

    static const uint32_t k_g_hi[2] = {8192u, 16384u};
    for (size_t ni = 0; ni < 2; ++ni) {
        char bflag[32], cname[48];
        snprintf(bflag, sizeof(bflag), "--bodies=%u", k_g_hi[ni]);
        snprintf(cname, sizeof(cname), "granbox_staged_n%u", k_g_hi[ni]);
        for (size_t si = 1; si < 4; ++si) {
            char sflag[32];
            snprintf(sflag, sizeof(sflag), "--solver=%s", k_g_s[si]);
            const char *args[] = {sflag, bflag, "--drop=staged", "--bench=30", "--seed=1"};
            BenchRow r = {0};
            r.passed = exec_and_parse(bin_dir, APP_GRANBOX, "granbox_high_cap", cname,
                                      k_g_s[si], "none", "staged", args, 5, &r);
            check_cond(&r, r.dropped_pairs == 0u, "dropped_pairs != 0");
            check_cond(&r, r.newton3_residual <= 1.0e-5, "momentum_residual > 1e-5");
            record_row(tbl, &r, opts);
        }
    }

    /* Settled compaction (--vibe --substeps=8) */
    for (size_t si = 0; si < 4; ++si) {
        char sflag[32];
        snprintf(sflag, sizeof(sflag), "--solver=%s", k_g_s[si]);
        const char *args[] = {sflag, "--bodies=500", "--drop=staged", "--vibe", "--substeps=8", "--bench=200", "--seed=1"};
        BenchRow r = {0};
        r.passed = exec_and_parse(bin_dir, APP_GRANBOX, "granbox_settled", "granbox_vibe_n500",
                                  k_g_s[si], "none", "staged_vibe", args, 7, &r);
        check_cond(&r, r.dropped_pairs == 0u, "dropped_pairs != 0");
        check_cond(&r, r.newton3_residual <= 1.0e-5, "momentum_residual > 1e-5");
        check_cond(&r, r.contact_count > 0u, "settled contact_count == 0");
        record_row(tbl, &r, opts);
    }

    /* =====================================================================
     * Suite B: concrete OSB-PD Scaling (8 -> 16 -> 24 -> 32 -> 48 -> 64)
     * ===================================================================== */
    static const char *const k_c_s[3] = {"exact", "mla_quant", "engram_nsa"};
    {
        BenchRow c_ex = {0};
        for (size_t si = 0; si < 3; ++si) {
            char sflag[32];
            snprintf(sflag, sizeof(sflag), "--solver=%s", k_c_s[si]);
            const char *args[] = {sflag, "--grid=24", "--load=pulse", "--bench=250"};
            BenchRow r = {0};
            r.passed = exec_and_parse(bin_dir, APP_CONCRETE, "concrete_t303", "concrete_pulse_g24",
                                      k_c_s[si], "none", "pulse", args, 4, &r);
            check_cond(&r, r.l2_disp_error <= 0.12 && r.l2_stress_error <= 0.12, "l2 error > 0.12");
            if (si == 0) {
                c_ex = r;
            } else {
                check_cond(&r, (double)r.bond_vram_bytes <= 0.35 * (double)c_ex.bond_vram_bytes,
                           "bond vram ratio > 0.35x");
                if (!r.debug_validation && !c_ex.debug_validation && r.gpu_ns_step > 1.0) {
                    check_cond(&r, (c_ex.gpu_ns_step / r.gpu_ns_step) >= 1.15, "T3-03 speedup < 1.15x");
                }
                if (si == 2 && r.gpu_ns_step > 1.0) {
                    *out_conc_sp = c_ex.gpu_ns_step / r.gpu_ns_step;
                }
            }
            record_row(tbl, &r, opts);
        }
    }

    {
        const char *args_ex[] = {"--solver=exact", "--grid=24", "--load=crush", "--preset=std", "--bench=400"};
        BenchRow rex = {0};
        rex.passed = exec_and_parse(bin_dir, APP_CONCRETE, "concrete_crush", "concrete_crush_std_g24",
                                    "exact", "none", "crush_std", args_ex, 5, &rex);
        check_cond(&rex, rex.crack_frac > 0.01, "std crush crack_frac <= 0.01");
        record_row(tbl, &rex, opts);

        for (size_t si = 1; si < 3; ++si) {
            char sflag[32];
            snprintf(sflag, sizeof(sflag), "--solver=%s", k_c_s[si]);
            const char *args[] = {sflag, "--grid=24", "--load=crush", "--preset=std", "--bench=400"};
            BenchRow r = {0};
            r.passed = exec_and_parse(bin_dir, APP_CONCRETE, "concrete_crush", "concrete_crush_std_g24",
                                      k_c_s[si], "none", "crush_std", args, 5, &r);
            check_cond(&r, r.crack_frac > 0.01, "std crush crack_frac <= 0.01");
            record_row(tbl, &r, opts);
        }
    }

    for (size_t si = 0; si < 3; ++si) {
        char sflag[32];
        snprintf(sflag, sizeof(sflag), "--solver=%s", k_c_s[si]);
        const char *args_r[] = {sflag, "--grid=24", "--load=ramp", "--bench=100"};
        BenchRow rr = {0};
        rr.passed = exec_and_parse(bin_dir, APP_CONCRETE, "concrete_ramp", "concrete_ramp_g24",
                                   k_c_s[si], "none", "ramp", args_r, 4, &rr);
        check_cond(&rr, rr.l2_disp_error <= 0.12 && rr.l2_stress_error <= 0.12, "ramp l2 > 0.12");
        record_row(tbl, &rr, opts);
    }

    for (size_t si = 0; si < 3; ++si) {
        char sflag[32];
        snprintf(sflag, sizeof(sflag), "--solver=%s", k_c_s[si]);
        const char *args_cc[] = {sflag, "--grid=24", "--load=crush", "--preset=contrast", "--bench=120"};
        BenchRow rcc = {0};
        rcc.passed = exec_and_parse(bin_dir, APP_CONCRETE, "concrete_contrast", "concrete_crush_contrast_g24",
                                    k_c_s[si], "none", "crush_contrast", args_cc, 5, &rcc);
        check_cond(&rcc, rcc.crack_frac > 0.0, "contrast crush crack_frac == 0");
        record_row(tbl, &rcc, opts);
    }

    {
        const char *args_uhpc[] = {"--solver=exact", "--grid=24", "--load=crush", "--preset=uhpc", "--bench=120"};
        BenchRow ru = {0};
        ru.passed = exec_and_parse(bin_dir, APP_CONCRETE, "concrete_uhpc", "concrete_crush_uhpc_g24",
                                   "exact", "none", "crush_uhpc", args_uhpc, 5, &ru);
        check_cond(&ru, ru.peak_stress_pa > 0.0, "uhpc peak_stress <= 0");
        record_row(tbl, &ru, opts);
    }

    static const uint32_t k_c_grids[6] = {8u, 16u, 24u, 32u, 48u, 64u};
    for (size_t gi = 0; gi < 6; ++gi) {
        char gflag[32], cname[48];
        snprintf(gflag, sizeof(gflag), "--grid=%u", k_c_grids[gi]);
        snprintf(cname, sizeof(cname), "concrete_scale_g%u", k_c_grids[gi]);
        size_t s_start = (k_c_grids[gi] <= 48u) ? 0u : 1u;
        for (size_t si = s_start; si < 3; ++si) {
            char sflag[32];
            snprintf(sflag, sizeof(sflag), "--solver=%s", k_c_s[si]);
            const char *args[] = {sflag, gflag, "--load=pulse", "--bench=20"};
            BenchRow r = {0};
            r.passed = exec_and_parse(bin_dir, APP_CONCRETE, "concrete_scale", cname,
                                      k_c_s[si], "none", "pulse", args, 4, &r);
            if (k_c_grids[gi] == 48u && si > 0) {
                check_cond(&r, r.vram_bytes <= 536870912ULL, "48^3 VRAM > 512 MiB");
            }
            if (k_c_grids[gi] == 64u && si > 0) {
                check_cond(&r, r.vram_bytes <= 1610612736ULL, "64^3 VRAM > 1.5 GiB");
            }
            record_row(tbl, &r, opts);
        }
    }

    /* =====================================================================
     * Suite C: concrete_rve Multi-Scale Protocol (L0 -> L1 -> L2 + ENGR0001)
     * ===================================================================== */
    char engram_path[BENCH_PATH_CAP];
    snprintf(engram_path, sizeof(engram_path), "/tmp/bench_deepseek_rve_l0_%ld.engram", (long)getpid());
    (void)remove(engram_path);

    {
        static const char *const k_binders[3] = {"weak", "standard", "powerful"};
        double prev_peak = 0.0;
        for (size_t bi = 0; bi < 3; ++bi) {
            char bflag[32], cname[48];
            snprintf(bflag, sizeof(bflag), "--binder=%s", k_binders[bi]);
            snprintf(cname, sizeof(cname), "rve_l0_binder_%s", k_binders[bi]);
            char eflag[BENCH_PATH_CAP + 32];
            snprintf(eflag, sizeof(eflag), "--export-engram=%s", engram_path);
            const char *args_std[] = {"--level=0", bflag, "--load=uniaxial_comp", "--bench=150", eflag};
            const char *args_oth[] = {"--level=0", bflag, "--load=uniaxial_comp", "--bench=150"};
            BenchRow r = {0};
            r.passed = exec_and_parse(bin_dir, APP_CONCRETE_RVE, "rve_l0", cname,
                                      "exact", "none", "uniaxial_comp",
                                      (bi == 1) ? args_std : args_oth,
                                      (bi == 1) ? 5u : 4u, &r);
            check_cond(&r, r.newton3_residual <= 1.0e-4, "N3L > 1e-4");
            check_cond(&r, r.peak_stress_pa > prev_peak, "binder strength monotonicity failed");
            prev_peak = r.peak_stress_pa;
            record_row(tbl, &r, opts);
        }
    }

    {
        static const char *const k_adh_s[2] = {"weak", "strong"};
        for (size_t i = 0; i < 2; ++i) {
            char as[32], ast[32], cname[48];
            snprintf(as, sizeof(as), "--adhesion-sand=%s", k_adh_s[i]);
            snprintf(ast, sizeof(ast), "--adhesion-stone=%s", k_adh_s[i]);
            snprintf(cname, sizeof(cname), "rve_l0_itz_%s", k_adh_s[i]);
            const char *args[] = {"--level=0", "--binder=standard", as, ast, "--load=uniaxial_comp", "--bench=150"};
            BenchRow r = {0};
            r.passed = exec_and_parse(bin_dir, APP_CONCRETE_RVE, "rve_l0", cname,
                                      "exact", "none", "uniaxial_comp", args, 6, &r);
            check_cond(&r, r.newton3_residual <= 1.0e-4, "N3L > 1e-4");
            record_row(tbl, &r, opts);
        }
    }

    {
        static const char *const k_l0_modes[3] = {"triaxial", "direct_shear", "hydrostatic"};
        for (size_t mi = 0; mi < 3; ++mi) {
            char lflag[32], cname[48];
            snprintf(lflag, sizeof(lflag), "--load=%s", k_l0_modes[mi]);
            snprintf(cname, sizeof(cname), "rve_l0_%s", k_l0_modes[mi]);
            const char *args[] = {"--level=0", "--binder=standard", lflag, "--bench=150"};
            BenchRow r = {0};
            r.passed = exec_and_parse(bin_dir, APP_CONCRETE_RVE, "rve_l0", cname,
                                      "exact", "none", k_l0_modes[mi], args, 4, &r);
            check_cond(&r, r.newton3_residual <= 1.0e-4, "N3L > 1e-4");
            check_cond(&r, r.peak_stress_pa > 0.0, "L0 peak_stress <= 0");
            record_row(tbl, &r, opts);
        }
    }

    char engram_load_flag[BENCH_PATH_CAP + 16];
    snprintf(engram_load_flag, sizeof(engram_load_flag), "--engram=%s", engram_path);
    struct stat st_eng = {0};
    bool have_engram = (stat(engram_path, &st_eng) == 0 && st_eng.st_size == 132544);

    static const char *const k_loads[4]   = {"uniaxial_comp", "triaxial", "direct_shear", "hydrostatic"};
    static const char *const k_r_s[4]     = {"exact", "mla_quant", "engram_nsa", "meta"};
    for (size_t li = 0; li < 4; ++li) {
        char lflag[32], cname[48];
        snprintf(lflag, sizeof(lflag), "--load=%s", k_loads[li]);
        snprintf(cname, sizeof(cname), "rve_l1_%s", k_loads[li]);
        BenchRow rex = {0};
        for (size_t si = 0; si < 4; ++si) {
            char sflag[32];
            snprintf(sflag, sizeof(sflag), "--solver=%s", k_r_s[si]);
            const char *args_noeng[] = {"--level=1", "--grid=2x2x2", sflag, lflag, "--bench=120"};
            const char *args_eng[]   = {"--level=1", "--grid=2x2x2", sflag, lflag, "--bench=120", engram_load_flag};
            bool use_eng = (have_engram && si >= 2);
            BenchRow r = {0};
            r.passed = exec_and_parse(bin_dir, APP_CONCRETE_RVE, "rve_l1", cname,
                                      k_r_s[si], "none", k_loads[li],
                                      use_eng ? args_eng : args_noeng,
                                      use_eng ? 6u : 5u, &r);
            check_cond(&r, r.newton3_residual <= 1.0e-4, "N3L > 1e-4");
            if (si == 0) {
                rex = r;
            } else {
                check_cond(&r, (double)r.vram_bytes <= 0.80 * (double)rex.vram_bytes, "L1 vram > 0.80x exact");
                check_cond(&r, r.l2_stress_error <= 0.10, "L1 l2_stress_error > 0.10");
                if (!r.debug_validation && !rex.debug_validation && r.gpu_ns_step > 1.0) {
                    check_cond(&r, r.gpu_ns_step < rex.gpu_ns_step, "L1 meta slower than exact");
                }
                if (li == 0 && si == 3 && r.gpu_ns_step > 1.0) {
                    *out_rve_sp = rex.gpu_ns_step / r.gpu_ns_step;
                }
            }
            record_row(tbl, &r, opts);
        }
    }

    /* L2 4x4x4, 6x6x6 (3 repeats for determinism), 8x8x8 */
    {
        const char *args4[] = {"--level=2", "--grid=4x4x4", "--solver=meta", "--bench=30", engram_load_flag};
        BenchRow r4 = {0};
        r4.passed = exec_and_parse(bin_dir, APP_CONCRETE_RVE, "rve_l2", "rve_l2_4x4x4",
                                   "meta", "none", "uniaxial_comp", args4, have_engram ? 5u : 4u, &r4);
        check_cond(&r4, r4.newton3_residual <= 1.0e-4, "N3L > 1e-4");
        check_cond(&r4, r4.promoted_frac > 0.0 && r4.promoted_frac <= 0.25, "L2 promoted_frac out of (0, 0.25]");
        record_row(tbl, &r4, opts);

        double peak_rep[3] = {0.0, 0.0, 0.0};
        for (size_t rep = 0; rep < 3; ++rep) {
            char cname[48];
            snprintf(cname, sizeof(cname), "rve_l2_6x6x6_r%zu", rep + 1u);
            const char *args6[] = {"--level=2", "--grid=6x6x6", "--solver=meta", "--bench=30", "--seed=1", engram_load_flag};
            BenchRow r6 = {0};
            r6.passed = exec_and_parse(bin_dir, APP_CONCRETE_RVE, "rve_l2", cname,
                                       "meta", "none", "uniaxial_comp", args6, have_engram ? 6u : 5u, &r6);
            check_cond(&r6, r6.newton3_residual <= 1.0e-4, "N3L > 1e-4");
            peak_rep[rep] = r6.peak_stress_pa;
            if (rep > 0) {
                check_cond(&r6, fabs(peak_rep[rep] - peak_rep[0]) <= 1.0e-3, "L2 6x6x6 non-deterministic repeat");
            }
            record_row(tbl, &r6, opts);
        }

        const char *args8[] = {"--level=2", "--grid=8x8x8", "--solver=meta", "--bench=30", engram_load_flag};
        BenchRow r8 = {0};
        r8.passed = exec_and_parse(bin_dir, APP_CONCRETE_RVE, "rve_l2", "rve_l2_8x8x8",
                                   "meta", "none", "uniaxial_comp", args8, have_engram ? 5u : 4u, &r8);
        check_cond(&r8, r8.newton3_residual <= 1.0e-4, "N3L > 1e-4");
        check_cond(&r8, r8.peak_stress_pa > 0.0, "L2 8x8x8 peak_stress <= 0");
        record_row(tbl, &r8, opts);
    }

    /* =====================================================================
     * Suite D: All 7 Conceptual Failure Ablations
     * ===================================================================== */
    {
        BenchRow r_dsa_ref = {0}, r_mla_120 = {0}, r_mla_300 = {0};
        const char *a_dsa[] = {"--solver=dsa", "--bodies=500", "--bench=320", "--seed=1"};
        r_dsa_ref.passed = exec_and_parse(bin_dir, APP_GRANBOX, "ablation_ref", "gran_dsa_ref",
                                          "dsa", "none", "mixed", a_dsa, 4, &r_dsa_ref);
        record_row(tbl, &r_dsa_ref, opts);

        const char *a_os[] = {"--solver=dsa", "--ablation=onesided_topk", "--bodies=500", "--bench=320", "--seed=1"};
        BenchRow r_os = {0};
        r_os.passed = exec_and_parse(bin_dir, APP_GRANBOX, "ablation", "gran_onesided_topk",
                                     "dsa", "onesided_topk", "mixed", a_os, 5, &r_os);
        check_cond(&r_os, r_os.newton3_residual > 1.0e-2, "onesided_topk failed to break N3L");
        record_row(tbl, &r_os, opts);

        const char *a_m120[] = {"--solver=mla", "--bodies=500", "--bench=120", "--seed=1"};
        r_mla_120.passed = exec_and_parse(bin_dir, APP_GRANBOX, "ablation_ref", "gran_mla_120_ref",
                                          "mla", "none", "mixed", a_m120, 4, &r_mla_120);
        record_row(tbl, &r_mla_120, opts);

        const char *a_cp[] = {"--solver=mla", "--ablation=coupled_pose", "--bodies=500", "--bench=120", "--seed=1"};
        BenchRow r_cp = {0};
        r_cp.passed = exec_and_parse(bin_dir, APP_GRANBOX, "ablation", "gran_coupled_pose",
                                     "mla", "coupled_pose", "mixed", a_cp, 5, &r_cp);
        check_cond(&r_cp, r_cp.l2_error > r_mla_120.l2_error, "coupled_pose did not increase l2_error");
        record_row(tbl, &r_cp, opts);

        const char *a_m300[] = {"--solver=mla", "--bodies=500", "--bench=300", "--seed=1"};
        r_mla_300.passed = exec_and_parse(bin_dir, APP_GRANBOX, "ablation_ref", "gran_mla_300_ref",
                                          "mla", "none", "mixed", a_m300, 4, &r_mla_300);
        record_row(tbl, &r_mla_300, opts);

        const char *a_f16[] = {"--solver=mla", "--ablation=fp16_accum", "--bodies=500", "--bench=300", "--seed=1"};
        BenchRow r_f16 = {0};
        r_f16.passed = exec_and_parse(bin_dir, APP_GRANBOX, "ablation", "gran_fp16_accum",
                                      "mla", "fp16_accum", "mixed", a_f16, 5, &r_f16);
        check_cond(&r_f16, r_f16.l2_error > r_mla_300.l2_error || r_f16.newton3_residual > r_mla_300.newton3_residual * 10.0,
                   "granbox fp16_accum did not degrade");
        record_row(tbl, &r_f16, opts);
    }

    {
        BenchRow c_ref_p = {0}, c_ref_cr = {0};
        const char *ap[] = {"--solver=engram_nsa", "--grid=24", "--load=pulse", "--bench=100"};
        c_ref_p.passed = exec_and_parse(bin_dir, APP_CONCRETE, "ablation_ref", "conc_pulse_ref",
                                        "engram_nsa", "none", "pulse", ap, 4, &c_ref_p);
        record_row(tbl, &c_ref_p, opts);

        const char *acr[] = {"--solver=engram_nsa", "--grid=24", "--load=crush", "--preset=std", "--bench=120"};
        c_ref_cr.passed = exec_and_parse(bin_dir, APP_CONCRETE, "ablation_ref", "conc_crush_ref",
                                         "engram_nsa", "none", "crush", acr, 5, &c_ref_cr);
        record_row(tbl, &c_ref_cr, opts);

        static const char *const k_c_abs[5] = {
            "fp16_accum", "no_crack_promote", "no_engram_gate", "coarse_quant", "no_matrix_absorb"
        };
        for (size_t ai = 0; ai < 5; ++ai) {
            char aflag[64], cname[64];
            snprintf(aflag, sizeof(aflag), "--ablation=%s", k_c_abs[ai]);
            snprintf(cname, sizeof(cname), "conc_%s", k_c_abs[ai]);
            bool use_crush = (ai == 1u);
            const char *args_p[]  = {"--solver=engram_nsa", aflag, "--grid=24", "--load=pulse", "--bench=100"};
            const char *args_cr[] = {"--solver=engram_nsa", aflag, "--grid=24", "--load=crush", "--preset=std", "--bench=120"};
            BenchRow r = {0};
            r.passed = exec_and_parse(bin_dir, APP_CONCRETE, "ablation", cname,
                                      "engram_nsa", k_c_abs[ai], use_crush ? "crush" : "pulse",
                                      use_crush ? args_cr : args_p, use_crush ? 6u : 5u, &r);
            if (use_crush) {
                check_cond(&r, r.crack_frac <= 1.0e-6 && c_ref_cr.crack_frac > 0.0, "no_crack_promote allowed cracks");
            } else {
                check_cond(&r, r.l2_stress_error > c_ref_p.l2_stress_error, "concrete ablation did not degrade l2_stress");
            }
            record_row(tbl, &r, opts);
        }
    }

    {
        BenchRow rve_ref = {0};
        const char *ar[] = {"--level=1", "--grid=2x2x2", "--solver=meta", "--bench=60"};
        rve_ref.passed = exec_and_parse(bin_dir, APP_CONCRETE_RVE, "ablation_ref", "rve_l1_ref",
                                        "meta", "none", "uniaxial_comp", ar, 4, &rve_ref);
        record_row(tbl, &rve_ref, opts);

        static const char *const k_r_abs[5] = {
            "fp16_accum", "no_crack_promote", "no_engram_gate", "coarse_quant", "no_matrix_absorb"
        };
        for (size_t ai = 0; ai < 5; ++ai) {
            char aflag[64], cname[64];
            snprintf(aflag, sizeof(aflag), "--ablation=%s", k_r_abs[ai]);
            snprintf(cname, sizeof(cname), "rve_l1_%s", k_r_abs[ai]);
            const char *args[] = {"--level=1", "--grid=2x2x2", "--solver=meta", aflag, "--bench=60"};
            BenchRow r = {0};
            r.passed = exec_and_parse(bin_dir, APP_CONCRETE_RVE, "ablation", cname,
                                      "meta", k_r_abs[ai], "uniaxial_comp", args, 5, &r);
            check_cond(&r, fabs(r.l2_stress_error - rve_ref.l2_stress_error) > 1.0e-4 ||
                           fabs(r.peak_stress_pa - rve_ref.peak_stress_pa) > 1.0e4,
                       "rve ablation showed zero effect");
            record_row(tbl, &r, opts);
        }

        const char *al2[] = {"--level=2", "--grid=4x4x4", "--solver=meta", "--ablation=no_crack_promote", "--bench=30"};
        BenchRow rl2np = {0};
        rl2np.passed = exec_and_parse(bin_dir, APP_CONCRETE_RVE, "ablation", "rve_l2_no_crack_promote",
                                      "meta", "no_crack_promote", "uniaxial_comp", al2, 5, &rl2np);
        check_cond(&rl2np, rl2np.promoted_frac == 0.0, "L2 no_crack_promote promoted_frac != 0");
        record_row(tbl, &rl2np, opts);
    }

    (void)remove(engram_path);
}

static void print_usage(void) {
    printf("Usage: bench_deepseek_physics [OPTIONS]\n"
           "Empirical Vulkan 1.4 benchmark & ablation harness for DeepSeek-inspired DEM/OSB-PD/RVE physics.\n\n"
           "Options:\n"
           "  --smoke           Run fast curated smoke suite (default when no mode flag given)\n"
           "  --full            Run exhaustive scaling, ENGR0001 roundtrip, and all 7 ablations\n"
           "  --bin-dir=<dir>   Override directory containing granbox, concrete, concrete_rve\n"
           "  --csv=<path>      Write CSV benchmark table to <path>\n"
           "  --json            Emit JSONL rows and summary alongside KV output\n"
           "  --quiet           Print only final [BenchSummary] and failure diagnostics\n"
           "  --help, -h        Show this help message and exit 0\n\n"
           "Emitted Metrics:\n"
           "  vram_bytes, bond_vram_bytes, ms_per_step, gpu_ns_step, capacity,\n"
           "  l2_error, newton3_residual, peak_stress_pa, crack_frac, promoted_frac\n");
}

int main(int argc, char **argv) {
    BenchOpts opts = {
        .full_mode = false,
        .json_mode = false,
        .quiet_mode = false,
        .bin_dir_override = nullptr,
        .csv_path = nullptr,
    };

    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0) {
            print_usage();
            return 0;
        } else if (strcmp(arg, "--smoke") == 0) {
            opts.full_mode = false;
        } else if (strcmp(arg, "--full") == 0) {
            opts.full_mode = true;
        } else if (strcmp(arg, "--json") == 0) {
            opts.json_mode = true;
        } else if (strcmp(arg, "--quiet") == 0) {
            opts.quiet_mode = true;
        } else if (strncmp(arg, "--bin-dir=", 10) == 0 && arg[10] != '\0') {
            opts.bin_dir_override = arg + 10;
        } else if (strncmp(arg, "--csv=", 6) == 0 && arg[6] != '\0') {
            opts.csv_path = arg + 6;
        } else {
            fprintf(stderr, "[bench_deepseek_physics] unknown or invalid argument: %s\n", arg);
            return 2;
        }
    }

    char bin_dir[BENCH_PATH_CAP];
    if (!resolve_bin_dir(opts.bin_dir_override, bin_dir, sizeof(bin_dir))) {
        return 1;
    }

    BenchTable *tbl = calloc(1, sizeof(BenchTable));
    if (tbl == nullptr) {
        fprintf(stderr, "[bench_deepseek_physics] out of memory\n");
        return 1;
    }

    double gran_sp = 1.0, conc_sp = 1.0, rve_sp = 1.0;
    double t0 = monotonic_ms();
    if (opts.full_mode) {
        run_full_suite(bin_dir, &opts, tbl, &gran_sp, &conc_sp, &rve_sp);
    } else {
        run_smoke_suite(bin_dir, &opts, tbl, &gran_sp, &conc_sp, &rve_sp);
    }
    double total_wall_ms = monotonic_ms() - t0;

    if (opts.csv_path != nullptr && !write_csv(opts.csv_path, tbl)) {
        free(tbl);
        return 1;
    }

    uint64_t rep_vram = 0;
    uint32_t max_cap = 0;
    double rep_ms = 0.0, rep_ns = 0.0, max_clean_l2 = 0.0, max_n3l = 0.0, max_peak = 0.0, max_crack = 0.0;
    for (size_t i = 0; i < tbl->count; ++i) {
        const BenchRow *r = &tbl->rows[i];
        if (r->vram_bytes > rep_vram) rep_vram = r->vram_bytes;
        if (r->capacity > max_cap) max_cap = r->capacity;
        if (strcmp(r->ablation, "none") == 0) {
            if (r->l2_error > max_clean_l2) max_clean_l2 = r->l2_error;
            if (r->newton3_residual > max_n3l) max_n3l = r->newton3_residual;
            if (r->peak_stress_pa > max_peak) max_peak = r->peak_stress_pa;
            if (r->crack_frac > max_crack) max_crack = r->crack_frac;
        }
        if (rep_ms == 0.0 && r->ms_per_step > 0.0) {
            rep_ms = r->ms_per_step;
            rep_ns = r->gpu_ns_step;
        }
    }

    printf("[BenchSummary] mode=%s rows=%zu vram_bytes=%llu ms_per_step=%.6f gpu_ns_step=%.2f "
           "capacity=%u l2_error=%.6f newton3_residual=%.6e peak_stress_pa=%.2f crack_frac=%.6f "
           "granbox_speedup=%.4f concrete_speedup=%.4f rve_speedup=%.4f "
           "wall_ms=%.2f debug_vk=%u pass_count=%u fail_count=%u\n",
           opts.full_mode ? "full" : "smoke",
           tbl->count,
           (unsigned long long)rep_vram,
           safe_d(rep_ms),
           safe_d(rep_ns),
           max_cap,
           safe_d(max_clean_l2),
           safe_d(max_n3l),
           safe_d(max_peak),
           safe_d(max_crack),
           safe_d(gran_sp),
           safe_d(conc_sp),
           safe_d(rve_sp),
           safe_d(total_wall_ms),
           tbl->any_debug_vk ? 1u : 0u,
           tbl->pass_count,
           tbl->fail_count);

    if (opts.json_mode) {
        printf("{\"type\":\"summary\",\"mode\":\"%s\",\"rows\":%zu,\"vram_bytes\":%llu,"
               "\"ms_per_step\":%.6f,\"gpu_ns_step\":%.2f,\"capacity\":%u,\"l2_error\":%.6f,"
               "\"granbox_speedup\":%.4f,\"concrete_speedup\":%.4f,\"rve_speedup\":%.4f,"
               "\"pass_count\":%u,\"fail_count\":%u}\n",
               opts.full_mode ? "full" : "smoke",
               tbl->count, (unsigned long long)rep_vram, safe_d(rep_ms), safe_d(rep_ns),
               max_cap, safe_d(max_clean_l2), safe_d(gran_sp), safe_d(conc_sp), safe_d(rve_sp),
               tbl->pass_count, tbl->fail_count);
    }

    uint32_t fails = tbl->fail_count;
    free(tbl);
    return (fails == 0u) ? 0 : 1;
}
