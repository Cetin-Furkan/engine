#include "gltf/gltf.h"
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

// Increment when export options change so stale cached GLBs regenerate automatically.
static constexpr uint32_t k_blend_cache_schema_ver   = 3u;
static constexpr uint32_t k_blend_timeout_default_ms = 60000u;
static constexpr uint32_t k_blend_timeout_min_ms     = 500u;
static constexpr uint32_t k_blend_timeout_max_ms     = 300000u;

static GltfWaitPidfdFn s_wait_hook = nullptr;
static void           *s_wait_user = nullptr;

void gltf_blend_set_wait_hook(GltfWaitPidfdFn fn, void *user) {
    s_wait_hook = fn;
    s_wait_user = user;
}

static uint64_t blend_mono_ns(void) {
    struct timespec ts = {0};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static uint32_t blend_timeout_ms(void) {
    const char *env = getenv("ENGINE_BLENDER_TIMEOUT_MS");
    if (env == nullptr || env[0] == '\0') {
        return k_blend_timeout_default_ms;
    }
    char *end = nullptr;
    errno = 0;
    unsigned long v = strtoul(env, &end, 10);
    if (errno != 0 || end == env || *end != '\0') {
        return k_blend_timeout_default_ms;
    }
    if (v < k_blend_timeout_min_ms) {
        return k_blend_timeout_min_ms;
    }
    if (v > k_blend_timeout_max_ms) {
        return k_blend_timeout_max_ms;
    }
    return (uint32_t)v;
}

static int poll_pidfd_fallback(int pidfd, uint32_t timeout_ms) {
    const uint64_t deadline = blend_mono_ns() + (uint64_t)timeout_ms * 1000000ull;
    for (;;) {
        uint64_t now = blend_mono_ns();
        if (now >= deadline) {
            return -ETIMEDOUT;
        }
        uint64_t rem_ns = deadline - now;
        int wait_ms = rem_ns >= 1000000000ull ? 1000 : (int)((rem_ns + 999999ull) / 1000000ull);
        if (wait_ms < 1) {
            wait_ms = 1;
        }
        struct pollfd pfd = { .fd = pidfd, .events = POLLIN };
        int rc = poll(&pfd, 1u, wait_ms);
        if (rc > 0) {
            return 0;
        }
        if (rc < 0 && errno != EINTR) {
            return -errno;
        }
    }
}

static void terminate_and_reap(int pidfd, pid_t pid) {
    if (pidfd >= 0) {
        (void)syscall(__NR_pidfd_send_signal, pidfd, SIGTERM, nullptr, 0u);
        if (poll_pidfd_fallback(pidfd, 500u) != 0) {
            (void)syscall(__NR_pidfd_send_signal, pidfd, SIGKILL, nullptr, 0u);
        }
        siginfo_t si = {0};
        while (waitid(P_PIDFD, (id_t)pidfd, &si, WEXITED) < 0) {
            if (errno != EINTR) {
                break;
            }
        }
        return;
    }
    (void)kill(pid, SIGTERM);
    (void)kill(pid, SIGKILL);
    int st = 0;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
}

// Version-adaptive Blender Python exporter (supports Blender 3.6, 4.x, and 5.x LTS).
// Introspects bpy.ops.export_scene.gltf RNA properties so every supported PBR /
// Geometry Nodes / modifier / tangent / material feature exports cleanly.
static const char k_blend_export_py[] =
    "import bpy, sys\n"
    "argv = sys.argv\n"
    "out_path = argv[argv.index('--') + 1]\n"
    "props = set(p.identifier for p in bpy.ops.export_scene.gltf.get_rna_type().properties)\n"
    "wanted = {\n"
    "    'filepath': out_path,\n"
    "    'export_format': 'GLB',\n"
    "    'export_yup': True,\n"
    "    'export_apply': True,\n"
    "    'export_gn_mesh': True,\n"
    "    'export_texcoords': True,\n"
    "    'export_normals': True,\n"
    "    'export_tangents': True,\n"
    "    'export_materials': 'EXPORT',\n"
    "    'export_image_format': 'AUTO',\n"
    "    'export_attributes': True,\n"
    "    'export_all_vertex_colors': False,\n"
    "    'export_vertex_color': 'MATERIAL',\n"
    "    'export_cameras': False,\n"
    "    'export_lights': True,\n"
    "    'export_animations': True,\n"
    "    'export_skins': True,\n"
    "    'export_morph': False,\n"
    "    'export_draco_mesh_compression_enable': False,\n"
    "    'export_meshopt_compression_enable': False,\n"
    "    'use_visible': True,\n"
    "}\n"
    "kwargs = {k: v for k, v in wanted.items() if k in props}\n"
    "res = bpy.ops.export_scene.gltf(**kwargs)\n"
    "if 'FINISHED' not in res:\n"
    "    sys.exit(2)\n";

static uint64_t fnv1a_update(uint64_t h, const void *data, size_t n) {
    const uint8_t *b = (const uint8_t *)data;
    for (size_t i = 0u; i < n; ++i) {
        h ^= (uint64_t)b[i];
        h *= 1099511628211ull;
    }
    return h;
}

static void mkdir_p(const char *dir) {
    char tmp[512];
    int n = snprintf(tmp, sizeof tmp, "%s", dir);
    if (n <= 0 || (size_t)n >= sizeof tmp) {
        return;
    }
    for (size_t i = 1u; i < (size_t)n; ++i) {
        if (tmp[i] != '/') {
            continue;
        }
        tmp[i] = '\0';
        (void)mkdir(tmp, 0755);
        tmp[i] = '/';
    }
    (void)mkdir(tmp, 0755);
}

static void cache_base_dir(char *out, size_t cap) {
    const char *xdg = getenv("XDG_CACHE_HOME");
    if (xdg != nullptr && xdg[0] != '\0') {
        snprintf(out, cap, "%s/engine/blend_glb", xdg);
        return;
    }
    const char *home = getenv("HOME");
    if (home != nullptr && home[0] != '\0') {
        snprintf(out, cap, "%s/.cache/engine/blend_glb", home);
        return;
    }
    snprintf(out, cap, "/tmp/engine_blend_glb");
}

int gltf_blend_export_to_glb(const char *blend_path, char *out_glb_path, size_t out_cap) {
    if (blend_path == nullptr || blend_path[0] == '\0' ||
        out_glb_path == nullptr || out_cap < 32u) {
        return -1;
    }

    struct stat st = {0};
    if (stat(blend_path, &st) != 0 || !S_ISREG(st.st_mode)) {
        fprintf(stderr, "[Blender] Cannot stat '%s': %s\n", blend_path, strerror(errno));
        return -1;
    }

    char abs_path[PATH_MAX];
    const char *key_path = realpath(blend_path, abs_path) != nullptr ? abs_path : blend_path;

    uint64_t h = 14695981039346656037ull;
    h = fnv1a_update(h, key_path, strlen(key_path));
    h = fnv1a_update(h, &st.st_size, sizeof st.st_size);
    h = fnv1a_update(h, &st.st_mtim.tv_sec, sizeof st.st_mtim.tv_sec);
    h = fnv1a_update(h, &st.st_mtim.tv_nsec, sizeof st.st_mtim.tv_nsec);
    h = fnv1a_update(h, &k_blend_cache_schema_ver, sizeof k_blend_cache_schema_ver);

    char dir[384];
    cache_base_dir(dir, sizeof dir);
    mkdir_p(dir);

    int wrote = snprintf(out_glb_path, out_cap, "%s/%016llx.glb",
                         dir, (unsigned long long)h);
    if (wrote <= 0 || (size_t)wrote >= out_cap) {
        return -1;
    }

    struct stat cst = {0};
    if (stat(out_glb_path, &cst) == 0 && S_ISREG(cst.st_mode) && cst.st_size >= 20) {
        printf("[Blender] Cache hit for '%s' -> '%s' (%.1f KiB)\n",
               blend_path, out_glb_path, (double)cst.st_size / 1024.0);
        fflush(stdout);
        return 0;
    }

    char tmp_glb[576];
    int tw = snprintf(tmp_glb, sizeof tmp_glb, "%s/%016llx.%ld.tmp.glb",
                      dir, (unsigned long long)h, (long)getpid());
    if (tw <= 0 || (size_t)tw >= sizeof tmp_glb) {
        return -1;
    }

    const char *blender_bin = getenv("ENGINE_BLENDER");
    if (blender_bin == nullptr || blender_bin[0] == '\0') {
        blender_bin = "blender";
    }

    printf("[Blender] Exporting '%s' via headless %s -> cached GLB...\n", blend_path, blender_bin);
    fflush(stdout);

    const uint32_t timeout_ms = blend_timeout_ms();
    const pid_t    parent_pid = getpid();

    pid_t pid = fork();
    if (pid < 0) {
        fprintf(stderr, "[Blender] fork() failed: %s\n", strerror(errno));
        return -1;
    }
    if (pid == 0) {
        // Restore unmasked default signals (parent thread masks SIGINT/SIGTERM for signalfd)
        // and bind child lifetime to parent via PR_SET_PDEATHSIG with parent-death race check.
        sigset_t empty;
        sigemptyset(&empty);
        (void)sigprocmask(SIG_SETMASK, &empty, nullptr);
        (void)signal(SIGINT,  SIG_DFL);
        (void)signal(SIGTERM, SIG_DFL);
        (void)signal(SIGHUP,  SIG_DFL);
        (void)signal(SIGPIPE, SIG_DFL);
        (void)prctl(PR_SET_PDEATHSIG, SIGTERM);
        if (getppid() != parent_pid) {
            _exit(127);
        }

        // Silence noisy Blender startup banner on stdout while preserving real errors on stderr.
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            (void)dup2(devnull, STDOUT_FILENO);
            close(devnull);
        }
        char *const argv[] = {
            (char *)blender_bin,
            (char *)"--background",
            (char *)"--factory-startup",
            (char *)blend_path,
            (char *)"--python-expr",
            (char *)k_blend_export_py,
            (char *)"--",
            tmp_glb,
            nullptr,
        };
        execvp(blender_bin, argv);
        static const char k_exec_err[] = "[Blender] Failed to execute blender; install Blender or export .glb/.gltf.\n";
        (void)write(STDERR_FILENO, k_exec_err, sizeof(k_exec_err) - 1u);
        _exit(127);
    }

    // Kernel pidfd (O_CLOEXEC by default) stays valid even if child already exited as zombie
    // because this parent has not reaped it yet, eliminating PID reuse races.
    int pidfd = (int)syscall(__NR_pidfd_open, pid, 0u);
    int wait_rc = 0;
    if (pidfd >= 0) {
        if (s_wait_hook != nullptr) {
            wait_rc = s_wait_hook(pidfd, timeout_ms, s_wait_user);
            if (wait_rc == -ENOTSUP || wait_rc == -EOPNOTSUPP || wait_rc == -ENOSPC) {
                wait_rc = poll_pidfd_fallback(pidfd, timeout_ms);
            }
        } else {
            wait_rc = poll_pidfd_fallback(pidfd, timeout_ms);
        }
    }

    if (wait_rc != 0) {
        fprintf(stderr, "[Blender] Export %s for '%s' (timeout=%u ms, rc=%d); terminating child.\n",
                wait_rc == -ECANCELED ? "canceled" : "timed out",
                blend_path, timeout_ms, wait_rc);
        terminate_and_reap(pidfd, pid);
        if (pidfd >= 0) {
            close(pidfd);
        }
        unlink(tmp_glb);
        return -1;
    }

    bool ok_exit = false;
    int exit_code = -1;
    if (pidfd >= 0) {
        siginfo_t si = {0};
        while (waitid(P_PIDFD, (id_t)pidfd, &si, WEXITED) < 0) {
            if (errno == EINTR) {
                continue;
            }
            close(pidfd);
            unlink(tmp_glb);
            return -1;
        }
        close(pidfd);
        ok_exit   = (si.si_code == CLD_EXITED && si.si_status == 0);
        exit_code = (si.si_code == CLD_EXITED) ? si.si_status : -si.si_status;
    } else {
        int status = 0;
        while (waitpid(pid, &status, 0) < 0) {
            if (errno == EINTR) {
                continue;
            }
            unlink(tmp_glb);
            return -1;
        }
        ok_exit   = (WIFEXITED(status) && WEXITSTATUS(status) == 0);
        exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    }

    if (!ok_exit) {
        fprintf(stderr, "[Blender] Export failed for '%s' (exit=%d)\n", blend_path, exit_code);
        unlink(tmp_glb);
        return -1;
    }

    struct stat tst = {0};
    if (stat(tmp_glb, &tst) != 0 || tst.st_size < 20) {
        fprintf(stderr, "[Blender] Export produced empty output for '%s'\n", blend_path);
        unlink(tmp_glb);
        return -1;
    }

    if (rename(tmp_glb, out_glb_path) != 0) {
        unlink(tmp_glb);
        fprintf(stderr, "[Blender] Failed to commit cache file '%s': %s\n",
                out_glb_path, strerror(errno));
        return -1;
    }

    printf("[Blender] Exported '%s' -> '%s' (%.1f KiB)\n",
           blend_path, out_glb_path, (double)tst.st_size / 1024.0);
    fflush(stdout);
    return 0;
}
