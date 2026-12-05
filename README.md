# Engine (`v0.4.0`)

**Pure ISO C23 (`-std=c23`) · Linux 7.3+/7.4 Raw `io_uring` · Raw Wayland Wire · DRM Timeline Explicit Sync · Vulkan 1.4 BDA + Push Descriptors + Lazy Bindless PBR · Slang 2026 (SPIR-V 1.6) · Hardware-Aware Gold Functions (`generic` & `iris_xe`)**

`Engine` is a 3D, 2D, physics, networking, and geospatial simulation/graphics platform written from scratch in strict ISO C23 and Slang 2026. A clean `make release` builds the two core showcase executables from the same `src/` + `hw/` platform core (and `make all-targets` / `make all-targets-iris-xe` builds all **13** standalone apps & tools):
- **`build/release/bin/engine` (`4.94 MiB` / `5,176,536 B`)**: Full 10-world + 5 `.world` Showcase Suite + glTF 2.0 / Blender `.blend` Rigged PBR Studio (`examples/demo/`), with all **`56` SPIR-V 1.6 shader modules** in `build/release/gen/` and the SDF font `#embed`ded directly inside the executable.
- **`build/release/bin/minimal` (`0.44 MiB` / `459,112 B`)**: Pure-seam standalone application (`examples/minimal/`, `2` `#embed`ded SPIR-V 1.6 modules) supplying **only** the 7 `[REQUIRED]` hooks in [`include/engine/app.h`](include/engine/app.h), advancing on the issued `8 ms` simulation cursor, drawing a single transient BDA vertex buffer, handling `click` + `key`, settling into `Loop idle`, and containing zero demo, terrain, scene, physics, lighting, graph, post, ecs, gizmo, texture, gltf, gpu, engine-3d, FreeType, or image-codec symbols.
- **Standalone Showcase Apps & Simulators (`make all-targets` / `make all-targets-iris-xe`)**:
  - **`bin/cinema_sanctuary`**: **Tier 3 Cinema — Submerged Tiled Stairwell Sanctuary** (`examples/cinema_sanctuary/`) running in `~15.8 ms` (`~63 FPS`) on Intel Iris Xe with **48-step shadow-mapped raymarched volumetric god-rays**, **physical underwater Snell's-window Gerstner water ceiling**, **12,300 3D instanced grass blades & 6-species backlit wildflowers**, **28-tap Vogel optical Bokeh Depth-of-Field**, **900 illuminated floating motes**, **5-mip Karis bloom**, and **AgX Punchy filmic grading**.
  - **`bin/game`**: **Cinematic Golden-Hour Sunlit Temple Courtyard** third-person action showcase (Tier 3 Cinema PBR, wet rainwater flagstone SSR, bronze tripod braziers + dynamic firelight, GPU billboard particle VFX + translucent sword ribbon, exponential height fog & Mie scattering, dynamic over-the-shoulder trauma camera).
  - **`bin/fluid_flip`**: **100% GPU 3D Position-Based Fluid (PBF) Dam-Break & Wave-Tank Simulator** (`examples/fluid_flip/`) running `24,576` particles in `~6.8 ms/frame` on Intel Iris Xe using Gold 3-pass Wave16 hierarchical prefix sums (`shaders/gold/gold_prefix_sum.comp.slang`) and `libgold_app.a`.
  - **`bin/gi_studio`**: **Interactive Cinema GI, SSR & Material Laboratory** (`examples/gi_studio/`) built purely on `Engine3DRuntime` + `libengine.a` + `libgold_app.a` (21-object Cornell-adjacent studio, real-time PBR metallic/roughness & anisotropy/clearcoat sweeps, live GI/SSR/Tier/Sky toggles, `~24.4 ms` Tier 3 Cinema on Iris Xe).
  - **`bin/lapse`**: **Mars 418: The Quiet Earth** (`examples/lapse/`), a pure-Vulkan 2D narrative card game with zero-wakeup `Loop idle` quiescence.
  - **`bin/concrete`, `bin/concrete_rve`, `bin/granbox`, `bin/aggregates`, `bin/sand`, `bin/sim_server`**: 100% GPU peridynamics/granular physics simulators plus a pure Linux 7.4 `io_uring` multi-client Controller/Spectator + Authenticated Admin Control Plane remote compute server (`examples/sim_net/`).

It uses **no windowing libraries** (`SDL`, `GLFW`), **no protocol wrappers** (`libwayland-client`), **no ring wrappers** (`liburing`), **no Vulkan WSI swapchain** (`VK_KHR_swapchain`), and **zero `VkDescriptorPool` / `VkDescriptorSet` allocations in the platform core, `bin/minimal`, or untextured worlds (`World 0`)** (an optional single persistent `UPDATE_AFTER_BIND | PARTIALLY_BOUND` bindless set is created lazily only when PBR textures are loaded). A single thread talks straight to the Linux kernel over a registered `io_uring` instance, speaks the Wayland binary wire protocol over a `16 KiB` packet ring, presents exported `DMA-BUF` images synchronized with Linux DRM `drm_syncobj` timelines (polling GPU retirement with `timeout = 0` — zero blocking waits on the frame-thread success path), addresses structured GPU buffers via raw 64-bit GPU pointers (`VK_KHR_buffer_device_address`), sets dynamic raster/depth state via Vulkan 1.4 Extended Dynamic State, and binds sampled depth/shadow/visibility views inline through `VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT` layouts (`vkCmdPushDescriptorSet2`).

> **Measured Release Hardware (`v0.4.0`)**: All release figures, benchmarks, and [`doc/IDLE_VERIFICATION_LOG.txt`](doc/IDLE_VERIFICATION_LOG.txt) were measured on **Intel(R) Iris(R) Xe Graphics (`TGL GT2`, 11th Gen Intel Core i7-1165G7, Mesa 26.2.6, Vulkan 1.4.354, Linux 7.4)** running the `UMA_IGPU` profile (`HW_TARGET=generic` portable baseline into `build/<mode>/`, and `HW_TARGET=iris_xe` Tiger Lake AVX-512 + Iris Xe Wave16 hardware-specialized build into `build/<mode>-iris_xe/`). `DISCRETE_DIRECT` and `HYBRID_MUXLESS` remain active execution profiles in `src/` (exercised via `ENGINE_GPU_PROFILE=discrete|hybrid` overrides on this host; separate native discrete/hybrid hardware logs are not attached to this commit).

---

## Documentation Map

| Document | What It Covers |
| :--- | :--- |
| **[`doc/PLATFORM_AND_RENDER_INTERNALS.md`](doc/PLATFORM_AND_RENDER_INTERNALS.md)** | Low-level walkthrough of `src/`: `io_uring` arena flags & `EngineRelay`, `16 KiB` Wayland wire packet ring, WSI-free `DMA-BUF` + DRM syncobj swapchain, `timeout = 0` timeline polling, 4-slice transient BDA ring, `#embed`ded Slang 2026 pipelines, and the `--print-gc-sections` dead-code gate. |
| **[`doc/WORKFLOW_CONTROLS_AND_EXTENSIBILITY.md`](doc/WORKFLOW_CONTROLS_AND_EXTENSIBILITY.md)** | `EngineApp` (`include/engine/app.h`: 7 `[REQUIRED]` + 24 `[OPTIONAL]` hooks), `examples/minimal/` vs `examples/demo/`, keyboard/mouse routing, capability masking (`PolicyMask` & sealing), `F1`–`F10` world switching, `.world` / `sheet.world` / `.manifest` / `window.chrome` DSLs, and C23 `WorldBuilder`. |
| **[`TERRAIN_BACKEND_ARCHITECTURE.md`](TERRAIN_BACKEND_ARCHITECTURE.md)** | World 8's $24\times 24\text{ km}$ Baklan & Beşparmak Dağı `.epack`/`.gmpack` streaming backend, `RelPtr2D` packed tile-relative offsets, 64-bit tile headers, 64-byte `GpuMathStreamCell` host closures, GPU `vkCmdDrawIndirectCount` culling, Brown-Conrady calibration, MVS, and WGS84 fusion. |
| **[`doc/ARCHITECTURE_COMPARISON.md`](doc/ARCHITECTURE_COMPARISON.md)** | Concrete layer-by-layer comparison of `Engine` (`v0.4.0`) against Unreal/Unity/Godot, `SDL3`/`GLFW` + `VkSwapchainKHR` stacks, and `GDAL` + `Cesium` + offline photogrammetry pipelines—including honest trade-offs. |
| **[`doc/V02_GPU_PROFILES_AND_2026_ALGORITHMS.md`](doc/V02_GPU_PROFILES_AND_2026_ALGORITHMS.md)** | Dual-architecture profile specification (`UMA_IGPU`, `DISCRETE_DIRECT`, `HYBRID_MUXLESS`), hardware-aware `hw/{generic,iris_xe}` Gold Functions, and implemented mathematical kernels (`.epack` v1, quantized meshlets, `SSILVB`, Split `HRC`, single-owner GPU `AVBD`, tangent-quad `2DGS`). |
| **[`doc/IDLE_VERIFICATION_LOG.txt`](doc/IDLE_VERIFICATION_LOG.txt)** | Measured `v0.4.0` Wayland boot & `Loop idle` logs for both `build/release/bin/minimal` and `build/release/bin/engine --world=0` on Intel Iris Xe (`TGL GT2`), verifying `sim_timer=0` and zero GPU submits after `Loop idle`. |
| **[`doc/BENCHMARK_V01_VS_V02_M1.md`](doc/BENCHMARK_V01_VS_V02_M1.md)** .. **[`doc/BENCHMARK_V02_M5.md`](doc/BENCHMARK_V02_M5.md)** | Milestone-by-milestone empirical progression reports (`M1` through `M5`) measured on Intel Iris Xe (`TGL GT2`). |
| **[`pointers.md`](pointers.md)** | Layout reference for `RelPtr2D` (packed 64-bit tile offset), `GpuMathTileHeader` (64-bit compact node header), and `GpuMathStreamCell` (64-byte host closure). |
| **[`doc/engineers_note.md`](doc/engineers_note.md)** | Build segregation (`build/debug` vs `build/release`), semantic version tagging, and Vulkan/DRM runtime contracts. |

---

## Table of Contents

1. [Why We Built Directly on Linux 7.1+ and Vulkan 1.4](#1-why-we-built-directly-on-linux-71-and-vulkan-14)
2. [How `Engine` Compares to Other Engines & Stacks](#2-how-engine-compares-to-other-engines--stacks)
3. [How the Platform Works (`src/` vs Hosted Programs)](#3-how-the-platform-works-src-vs-hosted-programs)
4. [What `v0.4.0` Delivers in This Binary](#4-what-v040-delivers-in-this-binary)
5. [Roadmap (`v0.5+` — Not in `v0.4.0`)](#5-roadmap-v05--not-in-v040)
6. [Quick Start: Build, Test, Run & GPU Selection](#6-quick-start-build-test-run--gpu-selection)
7. [Selectable Worlds (`--world=0..9` & Live `F1`–`F10` Switching)](#7-selectable-worlds---world09--live-f1f10-switching)
8. [Interactive Controls Reference](#8-interactive-controls-reference)
9. [Repository Directory Layout](#9-repository-directory-layout)

---

## 1. Why We Built Directly on Linux 7.1+ and Vulkan 1.4

Conventional Linux graphics stacks pass every frame through five or six general-purpose layers (`App -> Scene Graph -> SDL3/GLFW -> libwayland-client -> epoll/threads -> VkSwapchainKHR/vkWaitForFences -> VkDescriptorSet`). Together they introduce continuous idle wakeups, hidden `vkWaitForFences` / `vkDeviceWaitIdle` stalls during resize and upload, descriptor-pool bookkeeping, and pointer serialization copies between SSD, CPU RAM, and GPU VRAM.

`Engine` talks directly to Linux 7.1+ (`io_uring` + DRM `drm_syncobj` + `DMA-BUF`) and Vulkan 1.4 (`VK_KHR_buffer_device_address` + `VK_KHR_maintenance5` + inline push descriptors):
- **Zero-wakeup `Loop idle`**: When motion settles and keys are released, `sim_timer_set(ring, false)` cancels the kernel multishot `IORING_OP_TIMEOUT`. Once the final dirty frame and Wayland wire send retire, `[Engine] Loop idle.` prints with `sim_timer=0` and **zero** further GPU submits occur until external input or `inotify` arrives.
- **Zero blocking waits on the success path**: `bda_transient_begin_frame`, staged `scene_gpu` DMA uploads, and `orphan` slot retirement poll `vkGetSemaphoreCounterValue` with `timeout = 0`. Blocking drains (`vkDeviceWaitIdle`) run only on shutdown, on a real resize of the GI or visibility-buffer attachments, or after a failed DMA submit.
- **Single-owner GPU pose**: In GPU `AVBD` mode (`KEY_8`), the CPU builds the CSR constraint graph and greedy coloring without integrating positions; `physics_avbd.comp.slang` solves into mapped BDA ring buffers, and the CPU copies solved positions back on a later frame only after `vkGetSemaphoreCounterValue` (`timeout = 0`) confirms retirement (1-frame latency).

---

## 2. How `Engine` Compares to Other Engines & Stacks

| Area | Typical Engine (`UE5` / `Unity` / `Godot`) | Custom Native (`SDL3`/`GLFW` + Vulkan WSI) | **`Engine` (`v0.4.0`)** |
| :--- | :--- | :--- | :--- |
| **Compiled Footprint** | `80 MiB` – `500+ MiB` + external shader/pak folders | `5 MiB` – `30 MiB` + wrapper `.so`s + external `.spv`s | **`4.94 MiB` (`engine`, `56` `.spv` `#embed`ded)** · **`0.44 MiB` (`minimal`, `2` `.spv`)** |
| **Host RAM Footprint** | `400 MiB` – `2+ GiB` even on an empty viewport | `120 MiB` – `300+ MiB` | **`26.89 MiB` RSS (`World 0`)** · **`30.04 MiB` RSS (`showcase.world` w/ Hi-Z GI + AVBD + `.hpack` streaming)** |
| **Idle Resource Usage** | Continuous tick loop (`60–240 Hz` CPU/GPU wakeups) | Poll loop or coarse event wait | **`0.0%` CPU & `0.0%` GPU**. Cancels multishot `IORING_OP_TIMEOUT`, logs `Loop idle` (`sim_timer=0`) |
| **OS I/O & Timers** | Thread pools + `epoll`/`poll` + mutexes/`futex` | `poll()` on socket + blocking file `read()` | **Single-issuer `io_uring`** (`NO_MMAP`, `DEFER_TASKRUN`, `REGISTERED_FD_ONLY`, `1 ns` timer slack) |
| **Windowing & Swapchain** | Wrapper $\to$ `libwayland` + `VkSwapchainKHR` | `libwayland` + `VkSwapchainKHR` + `vkWaitForFences` | **Hand-rolled `16 KiB` Wayland wire ring + exported `DMA-BUF` + `wp_linux_drm_syncobj_v1` timelines** |
| **Window Titlebar** | XWayland / `libdecor` (`wl_shm` CPU software copy) | Compositor SSD or `libdecor` `wl_shm` | **GPU fragment shader into its own `DMA-BUF` on a desynced `wl_subsurface`** |
| **GPU Resource Binding** | Descriptor pools / global bindless descriptor heaps | `VkDescriptorSet` + `vkUpdateDescriptorSets` | **Core/Minimal: `0` pools/sets** (`BDA` + `PUSH_DESCRIPTOR_BIT`). Optional PBR: 1 lazy `UPDATE_AFTER_BIND` bindless set (`1024` tex / `18` samplers) |
| **Spatial Data Pointers** | Host `void*` + deserialization & pointer fixup passes | Separate disk, CPU, and GPU data structures | **`RelPtr2D` (packed 64-bit tile offset)** + 64b tile headers + 64B `GpuMathStreamCell` host closures |
| **Dead Code Policy** | Millions of lines of unexercised engine branches | Unused helpers silently kept or stripped | **Hard linker gate**: build fails (`[Link Error]`) if *any* function in `src/` is unused in `bin/engine` |

---

## 3. How the Platform Works (`src/` vs Hosted Programs)

### One Null-Safe Seam (`include/engine/app.h`)
The repository is separated across [`EngineApp`](include/engine/app.h):
- **Platform Core (`main.c`, `src/{system,ring,wayland,vulkan,input,chrome,frame}`)**: Owns CPU/`io_uring` probing, the `16 KiB` Wayland packet ring, `DMA-BUF` + DRM syncobj swapchain (`64`-slot generation-tagged orphan cap), Vulkan 1.4 BDA pools (`4`-slice non-blocking transient ring + coalescing free-list), `FrameClock` (`8 ms` quanta, `FRAME_SIM_MAX_STEPS = 5`), and hardware GPU timestamp queries (`vkResetQueryPool`).
- **Optional First-Class GPU/Math Subsystems (`src/{backend,scene,lighting,physics,graph,post,ecs,gizmo,texture,gltf,gpu,engine}`)**: Linked only by programs that call them (`bin/engine`, `bin/game`), and stripped cleanly (`0` symbols) from pure-platform programs (`bin/minimal`).
- **Two Hosted Programs**:
  1. **`examples/minimal/` (`build/<mode>/bin/minimal`)**: Supplies **only** the **7 `[REQUIRED]` hooks** (`init`, `shutdown`, `draw`, `advance`, `busy`, `click`, `key`), leaving all **24 `[OPTIONAL]` hooks** null to exercise platform defaults (`1`-sample `B8G8R8A8_SRGB` pass, `bda_transient_begin_frame`/`abort_frame`, default tap routing, and `Loop idle`).
  2. **`examples/demo/` (`build/<mode>/bin/engine`)**: Supplies the 10 worlds (`--world=0..9`), `WorkspacePolicy`, `WorldBuilder`, SDF text, and full 3D/2D/Hybrid + World 8 terrain/survey integration.

### Non-Blocking Failure Contracts
- **Wayland `16 KiB` Send Ring**: If `WaylandContext::tx_ring` (`ENG_WL_SEND_RING_CAP = 16,384 B`, `64` packets) is full, `wayland_queue_send` / `tx_enqueue_packet` fails (`-ENOSPC`) without dropping or corrupting already-queued packets (and `wayland_put_raw` returns `false` if the `4,096 B` `send_bytes` request stage fills).
- **Transient BDA Ring (`4` Slices)**: If a requested transient slice exceeds capacity or its timeline point has not yet retired (`timeout = 0` poll), `bda_alloc_transient` returns a null `BdaSlice` (`cpu == nullptr, gpu == 0`); callers skip that transient draw and the frame still presents.
- **Orphan Table Cap (`64` Slots)**: At `k_orphan_max_cap = 64`, `make_orphan_room` refuses a new slot (`-1`) immediately without blocking and without sliding existing `SlotRef` handles.
- **Device Lost (`VK_ERROR_DEVICE_LOST`)**: `vulkan_report_device_fault` logs BDA telemetry and queries `VK_EXT_device_fault` diagnostics when enabled, then returns cleanly without hanging so `frame_submit_slot_commands` fails fast.

---

## 4. What `v0.4.0` Delivers in This Binary

- **Hardware-Aware Compile Tree & Gold Functions (`hw/{generic,iris_xe}`, `include/gold/`, `src/gold/`, `src/gold_app/`, `shaders/gold/`)**:
  - **Segregated hardware-aware builds**: `HW_TARGET=generic` (default portable x86-64 + SPIR-V 1.6 into `build/<mode>/`) and `HW_TARGET=iris_xe` (Tiger Lake AVX-512F/BW/VL/VBMI2/BMI2/F16C/MOVDIR64B/CRC32C + Intel Iris Xe TGL GT2 96-EU Wave16/32 + `VK_EXT_subgroup_size_control` full-subgroups into `build/<mode>-iris_xe/`).
  - **Core CPU Gold Library (`include/gold/gold_cpu.h`)**: Hardware-accelerated, bit-exact parity-tested (`test_gold`) kernels promoted into core subsystems — `gold_store64_atomic` (`MOVDIR64B`), `gold_zero_nt` (non-temporal cache-line zeroing), `gold_find_u32`/`gold_find_u64` (AVX-512), `gold_crc32c` (hardware SSE4.2), `gold_fnv1a64`, `gold_morton2d_encode32/decode32` & `gold_morton3d_encode30/decode30` (`PDEP`/`PEXT`), `gold_f32_to_f16_rtne`/`gold_f16_to_f32` (`F16C`), `gold_pack_rgb9e5`/`unpack_rgb9e5`, `gold_oct_encode/decode_snorm16/snorm8`, `gold_planar_delta_encode/decode_u16`, `gold_ascii_scan_clean`, and `gold_mat3x4_mul_batch`.
  - **App-Level & Slang Gold Library (`libgold_app.a`, `shaders/gold/`)**: Reusable SDF font (`GoldFont`), GPU-instanced UI (`GoldUiContext`), 3D orbit/damped camera (`GoldOrbitCam`), open-addressing Engram table (`GoldEngram`), and shared Slang kernels (`gold_math.slang`, `gold_subgroup.slang`, 3-pass Wave16 hierarchical `gold_prefix_sum.comp.slang`).
- **Pure Linux 7.4 `io_uring` Server Control Plane (`examples/sim_net/`, `bin/sim_server`)**: Rewritten zero-wrapper raw `io_uring` reactor (`SINGLE_ISSUER | DEFER_TASKRUN | NO_SQARRAY | SUBMIT_ALL | CQSIZE`, generation-tagged `user_data`, `IORING_REGISTER_SYNC_CANCEL`, multishot `ACCEPT`, multishot `RECV` + `PBUF_RING` `INC`, `SENDMSG`/`SENDMSG_ZC`), Gold CRC32C header+payload framing & F16C/AVX-512 planar delta codec, **multi-client Controller + Spectator broadcasting**, TCP keepalive/heartbeat eviction, lockstep backpressure, and an **Authenticated Live Admin Control Plane** (`LIST_SESSIONS`, `HEALTH_TELEMETRY`, `PAUSE/RESUME/STEP/RESET`, `SET_PARAMS`, `KICK`, `DRAIN_SHUTDOWN`).
- **Cinematic Realism, Tier 3 Cinema Grade & Standalone Showcase Apps (`examples/game/`, `examples/fluid_flip/`, `examples/gi_studio/`, `examples/demo/world/*.world`)**:
  - **Tier 3 Cinema Atmosphere & Post (`shaders/lighting.slang`, `src/post/`)**: Analytic exponential height fog + Rayleigh/Mie aerial perspective + volumetric sun scattering, Vulkan screen-Y-down TBN handedness fix, baked mean roughness/metallic proxy radiance unlocking accurate SSR & multi-bounce GI, AgX Punchy CDL `pow`-before-luma ordering, smooth Rec.2020→Rec.709 gamut compression, and subtle filmic lens/vignette polish.
  - **Cinematic `bin/game`**: Overhauled into a **Golden-Hour Sunlit Temple Courtyard** with wet rainwater flagstone SSR, fluted temple columns & architraves, sculpted bronze tripod braziers + flickering dynamic firelight, carbon-kevlar + anisotropic titanium character armor + SSS + held glowing greatsword, GPU billboard fire/ember/dust/spark VFX + translucent sword ribbon, and dynamic trauma-shake over-the-shoulder camera (`~33.2 ms` Tier 3 Cinema on Iris Xe).
  - **Standalone `bin/fluid_flip` & `bin/gi_studio`**: 100% GPU 3D Position-Based Fluid wave tank (`24,576` particles in `~6.8 ms/frame` on Iris Xe via Gold Wave16 3-pass prefix sum) and standalone `Engine3DRuntime` Cinema GI/SSR/Material Lab (`~24.4 ms` Tier 3 Cinema, `31.1 MiB RSS`), plus 4 new `.world` showcases (`--world=furnace|lights|kinetic|sanctuary`) and new `.world` DSL directives (`sky`, `sun`, `fog`, `quality`, `gi`, `visbuf`, `bloom`).
- **Upgraded Core AVBD & DeepSeek Granular/Concrete Physics (`src/physics/`, `examples/{granbox,concrete,concrete_rve,aggregates,sand}`)**: O(1) open-addressing warm-start hash table & O(1) spatial-hash self-collision, Welsh-Powell 64-color bitmask graph coloring, SPD spring Hessian + scale-invariant $LDL^\top$ regularization, Coulomb stick-slip friction, velocity-level restitution, adaptive primal acceleration warm-start, sub-stepping, and Wave16 subgroup reductions + Gold 3-pass prefix sums across the granular & peridynamics solvers (`bench_deepseek_physics --smoke`: `16/16` pass).
- **Pure Empty Boot (`World 0`) & Second Hosted Program (`bin/minimal`)**: `./build/release/bin/engine` boots `World 0` at **`26.89 MiB` RSS** with zero objects and `0.00 MiB` lazy GI/post/physics/terrain/texture/gpu_exec allocations (`3` submits -> `Loop idle`), while `./build/release/bin/minimal` exercises the issued `8 ms` sim cursor, 1 transient BDA draw, `click`/`key`, and `Loop idle` in a `0.44 MiB` binary with zero demo/FreeType/terrain/physics/lighting/graph/post/ecs/gizmo/texture/gltf/gpu/engine-3d symbols.
- **Autonomous GPU Instruction Executor & Indirect GPU-Driven Pipelines (`src/gpu/`, `shaders/gpu_exec.comp.slang`)**: Persistent GPU-resident instruction stream (`GPU_OP_AVBD_TO_SCENE_DEFORM`, `GPU_OP_PACK_INDIRECT_DISPATCH`, `GPU_OP_FILL_U32`, `GPU_OP_COPY_U32`) executing GPU-to-GPU work (`physics_channel_solved_bda()` $\to$ `scene_deform_slot_bda()` soft-tissue deformation and indirect workgroup packing) in a single compute pass with **zero CPU readback or polling**, paired with multi-workgroup + `vkCmdDispatchIndirect` Scene Culling, Hi-Z, 4-Cascade GPU Shadow Culling, always-on MSAA Early-Z pre-pass, zero-copy BDA shader material/instance pointers with trimmed live ranges (eliminating register spills on Iris Xe), multi-island GPU `AVBD` with dual SLM caches, and 4-slot batched indirect `2DGS`/terrain filtering.
- **Vulkan 1.4 Core, Render Graph v2 & Zero-Staging `HostImageCopy` (`src/vulkan/`, `src/graph/`, `src/texture/`)**: `VK_EXT_host_image_copy` direct linear-to-optimal texture uploads with batched mipgen, `VulkanTimelineCache` per-frame zero-syscall timeline retirement polling (`vulkan_timeline_{poll,cached,retired}`), `VK_EXT_subgroup_size_control` Wave32/Wave16 compute pipelines (`vulkan_compute_pipeline_ex`), `VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE`, `SLANG_OPT=-O1` register-friendly SPIR-V 1.6 codegen, and Render Graph v2 wave barrier coalescing (`TOP_OF_PIPE` start + stage-exact end timestamps, 4 stage-exact memory barriers).
- **Reusable Opt-In 3D Engine Runtime & O(dirty) ECS$\to$GPU BDA Streaming (`src/engine/`, `src/ecs/ecs_gpu.c`)**: `Engine3DRuntime` (`include/engine/runtime3d.h`) unifies the pooled Reverse-Z Depth + MSAA Coverage + Linear HDR targets, ordered LIFO init/shutdown, timeline claim/abort fan-out, RG post chain, `EngineBenchAccum`, and Wayland-agnostic `ring_wait_pidfd()` across hosted 3D apps (`examples/demo/` and `examples/game/`), while `EcsRenderable` SoA components stream dirty-only 96 B records into a lazy 4-slice timeline-guarded BDA `EcsGpuStream`.
- **glTF 2.0 (`.gltf`/`.glb`), Native Blender (`.blend`) Rigged Animation Importer & Extended Vulkan 1.4 Bindless PBR (`src/gltf/`, `src/texture/`)**: Zero-dependency ISO C23 JSON + binary `.glb`/`.gltf` importer and direct `.blend` loader (auto-detecting raw/gzip/zstd Blender files and exporting via headless Blender with version-adaptive RNA introspection into an FNV-1a-keyed `$XDG_CACHE_HOME/engine/blend_glb/` cache with modifiers/Geometry Nodes applied, tangents, `skins[]` armatures, `animations[]` clips, and `KHR_lights_punctual` Point/Spot/Sun lights exported). Parses glTF `skins[]` (`inverseBindMatrices`, `JOINTS_0`/`WEIGHTS_0`) and keyframe `animations[]` (`STEP`, `LINEAR` lerp/shortest-arc SLERP, and `CUBICSPLINE` Hermite) with live per-frame GPU bone-matrix skinning (`R` play/pause, `F5` cycle/restart clip). Handles Blender Y-up$\to$Z-up scene graphs into SoA ECS parent-child hierarchies (including interactive `ECS_KIND_LIGHT` entities), Lengyel/MikkTSpace tangent generation, `KHR_materials_emissive_strength`, `KHR_materials_ior`, `KHR_materials_unlit`, `KHR_texture_transform`, `EXT_texture_webp`, `ALPHA_MASK`, sorted `ALPHA_BLEND` translucency, `doubleSided` dynamic culling (`vkCmdSetCullMode`), and negative-determinant mirrored nodes (`FLIP_WINDING`). Backed by a lazy Vulkan 1.4 `UPDATE_AFTER_BIND | PARTIALLY_BOUND` Bindless Texture Heap (`1024` `Texture2D` + `18` `SamplerState`, PNG/JPEG/WebP decode, GPU `vkCmdBlitImage2` mipmaps, 128-byte BDA `PbrMaterialGpu` supporting **Subsurface Scattering (SSS + backlit thickness transmission)**, **Dual-Lobe `KHR_materials_clearcoat`**, and **Anisotropic Brushed GGX (`KHR_materials_anisotropy`)**) shading identically across both Hardware MSAA and `1x R32_UINT` Visibility Buffer (with analytical barycentric `SampleGrad` UV derivatives). Load any model directly with `--model=<file.blend|.glb|.gltf>`, overlay it onto any world, or place it in `.world` files via `model <path> [x y z [scale S]]` with live `L` hot-reload; includes `examples/demo/models/pbr_showcase.blend` and `examples/demo/world/showcase.world`.
- **Zero-Overhead 128-Bone Multi-Skeleton GPU Skinning, Out-of-Core `.hpack` Meshlet Streaming & Heterogeneous 3D Soft-Body Humanoid (`examples/demo/world/showcase.world`, `src/scene/meshlet/stream_pack.c`)**:
  - **Zero extra vertex bytes (`128` bones/skeleton, `8` skeletons/frame)**: Packs 3-bone smooth Linear Blend Skinning weights (`0x80000000 | b0:7 | b1:7 | b2:7 | w0:5 | w1:5`) directly into `ScenePackedVertex.pad0`, bump-allocating up to `8` independent skeletons (`256` total bones/frame) inside `SceneSkinPalette` (`12,480 B`) to transform positions, exact 3×3 cofactor normals/tangents, 4-cascade CSM shadows, and per-meshlet dominant-bone GPU culling.
  - **Out-of-core `.hpack` (`HPK1`) streaming over fixed-fd `io_uring`**: Meshes a single seamless $C^2$-continuous classical 8-head anatomical SDF human via Dual Surface Nets + Newton-Raphson projection into `56` spatial chunks (`85,940` LOD2 tris on disk in a `3.14 MiB` `.hpack` archive), streaming visible/close-up chunks asynchronously via `ENG_HSTREAM_FD_SLOT` into a bounded `14`-slot timeline-guarded LRU VRAM cache (`1.53 MiB` VRAM + `282 KiB` LOD0) while holding total process memory to **`30.04 MiB` RSS**.
  - **Connected Analytical 2-Bone IK + Layered 90-Node GPU `AVBD` Soft Body**: Dragging limbs (`W`) solves exact Law-of-Cosines 2-Bone IK without socket detachment; `R` toggles organic breathing/contrapposto motion; a 90-node heterogeneous 3D GPU `AVBD` lattice (rigid bones, firm muscle, soft flesh with unilateral bone-core clearance barriers) layers Shepard-RBF tissue deformation in humanoid root space (`Left-Click` poke, `F5` jiggle test, `G` biomechanical stiffness heatmap).
- **Zero-Allocation Cache-Aligned SoA ECS & 3D Transform Hierarchy (`src/ecs/`)**: 32-bit generational `EcsEntity` handles (`12-bit index` + `20-bit generation`, `ECS_MAX_ENTITIES = 1024`), `alignas(64)` Structure-of-Arrays component storage, O(1) sparse-to-dense swap-remove, cycle-safe world-pose-preserving parenting (`P` / `Shift+P`), zero-recursion topological depth-bucket propagation computing exact row-major `3×4` affine world matrices (`SceneInstance` & transient BDA `CubeXform`), `3×3` cofactor normal matrices, and Arvo world AABBs + bounding spheres.
- **Interactive 3D Transform Gizmos, 3D Debug Overlays & GPU Debug Views (`src/gizmo/`, `shaders/lighting.slang`)**: Perspective-invariant Translate (X/Y/Z shafts+cones, XY/XZ/YZ plane quads, free screen center), Rotate (X/Y/Z torus rings + swept angle pie wedge + screen roll), and Local Scale gizmos with zero-wakeup pointer hover highlighting, `World`/`Local` toggle (`O` / `Shift+Space`), `Ctrl` precision snapping (`25` units / `15°` / `0.25×`), live HUD Entity Inspector, `B` / `Shift+F11` 3D debug overlays (Arvo AABBs, parent→child hierarchy arrows, local XYZ triads), and `F12` GPU Diagnostic Debug Views (`Albedo`, `World Normals`, `Roughness`, `Linear Depth`, `Indirect GI`, `32b VBAO`, `Shadow Vis`, `Meshlet IDs`, `CSM Cascades`) that cleanly bypass Bloom/AgX.
- **Zero-Allocation C23 Per-Pass Render Graph & Hardware GPU Profiler (`src/graph/`)**: Fixed-capacity DAG (`RgGraph`) with automatic Vulkan 1.4 Synchronization2 RAW/WAW/WAR barrier batching, look-ahead RAR visibility merging (0 redundant barriers across consecutive read-only passes), `VK_KHR_unified_image_layouts` awareness, skipped-producer `UNDEFINED` safety, RenderDoc debug labels, and double-buffered hardware `VkQueryPool` per-pass microsecond timings (`F11` live HUD profiler & `--bench` `rg_passes`).
- **Linear HDR, Reverse-Z Infinite Perspective & Unified Compute Post-Processing (`src/post/`)**: Renders 3D geometry with true floating-point Reverse-Z (`D32_SFLOAT`, clear `0.0`, `VK_COMPARE_OP_GREATER_OR_EQUAL`, Subgroup min-Hi-Z) into packed `VK_FORMAT_B10G11R11_UFLOAT_PACK32` (`4 B/px`, automatic `R16G16B16A16_SFLOAT` fallback), runs a `0.42 ms` compute post chain (Fused Karis-Average SPD Bloom Downsample Mips 0..5 + 256-Bin Center-Weighted Log-Luminance Histogram, `9 µs` Subgroup `WavePrefixSum`/`WaveActiveSum` `[10%..95%]` Temporal Auto-Exposure, Energy-Conserving Jimenez 3×3 Tent Upsample, and single-point Troy Sobotka AgX "Punchy" + Triangular-PDF IGN 8-bit Anti-Banding Dither), followed by a separate crisp `1x B8G8R8A8_SRGB` Overlay Pass (`hud`, `text`). Live `9` (Bloom) and `Shift+9` (Auto-Exposure) toggles.
- **Hardware-Adaptive Execution Profiles & Progressive Lazy BDA Slabs (`UMA_IGPU` · `DISCRETE_DIRECT` · `HYBRID_MUXLESS`)**: Measured on **Intel Iris Xe (`TGL GT2`)** under `UMA_IGPU` (progressive `HOST_CACHED` LLC BDA slabs starting at `4 MiB` and doubling geometrically up to `40 MiB` on demand, `2 MiB` 4-slice transient ring, `2x MSAA` default). `DISCRETE_DIRECT` (`8 -> 64 MiB` VRAM slabs, `4x MSAA`) and `HYBRID_MUXLESS` (partial-damage `prime_copy`) remain selectable via `ENGINE_GPU_PROFILE`.
- **Quantized `32 B/vert` PBR Meshlets, MSAA Depth Pre-Pass, Subgroup `Hi-Z` & `R32_UINT` Visibility Buffer (`src/scene/`)**: `64`-vertex / `124`-triangle meshlets (`uint16` local AABB, octahedral `snorm16` normals & tangents + bitangent handedness, `float32` `UV0`, `rgba8` vertex color, and packed 128-bone 3-weight skinning in `pad0`), non-blocking staged DMA uploads, timeline-guarded pre-baked streaming slots (`scene_alloc_stream_slot` / `scene_upload_stream_slot`), Subgroup `Hi-Z` + Two-Phase `vkCmdDrawIndirectCount` culling, Hardware MSAA Depth Pre-Pass (`zpre_gfx`, 0 extra `.spv`s) + Early-Z floor/sky rejection, fused single-pass multi-light + IBL shading, sorted `ALPHA_BLEND` pass, and `Y`-key toggle between MSAA indirect and `1x R32_UINT` Visibility Buffer deferred shading (`vkCmdPushDescriptorSet2` + Vulkan 1.4 Extended Dynamic State + analytical `SampleGrad`). On Intel Iris Xe (`TGL GT2`, `1280×688`), `showcase.world` runs in **`16.68 ms` avg (`15.41 ms` min = `64.9 FPS`) in MSAA 2×** and **`14.60 ms` avg (`13.66 ms` min = `73.2 FPS`) in VisBuf**; `pbr_showcase.blend` runs in **`10.08 ms` avg (`9.15 ms` min = `109.3 FPS`) in MSAA 2×**.
- **3-Tier Render Quality Architecture, Level 2 Frontier Lighting & Surface Realism (`include/lighting/tier.h`, `src/lighting/{tier,gpu/ssr}/`, `src/scene/geom/`, `src/texture/relief/`, `shaders/{brdf,shadows,reflections,surface}/`)**: Switch live between **Level 1 (`Fast`)**, **Level 2 (`Realistic`, default)**, and **Level 3 (`Cinema` foundation)** via `ENGINE_QUALITY=1|2|3|fast|realistic|cinema` or `` ` `` (and `1`/`2`/`3` in `bin/game`). Level 1 keeps the low-power baseline (`0.00 MiB` SSR overhead, zero POM); Level 2 enables **Wide-Gamut `Rec.2020` working space $\to$ official Blender/EaryChow `Rec.2020` AgX Punchy**, **JCGT 2025 EON energy-preserving Oren-Nayar rough diffuse** (exact White Furnace unity), **OpenPBR `F82-Tint` Fresnel + exact Direct & Indirect Multi-Scatter GGX**, **Kaplanyan-Hill geometric normal-derivative Specular AA**, **Karis Representative-Point Sphere Area-Light Specular**, **Blocker-Search PCSS soft penumbrae (with analytical Isidoro receiver-plane depth bias) + Adaptive Hi-Z Sun Contact Shadows**, **Hemisphere-Normalized Oat/Jimenez Bent-Cone Specular Occlusion + SSILVB rough-glossy corner bounce**, **Half-Res Bounded Spherical-Cap GGX VNDF Hi-Z SSR + 4-Neighbor BRDF Spatial Reuse + Variance-Clamped Temporal Stabilization** (`~1.5 ms` on Iris Xe, `7.84 MiB` lazy VRAM), **Strictly Contractive Multi-Bounce GI + Dynamic Local-Light Radiance Feedback** via a 5-mip Karis-weighted `prev_hdr` pyramid (`HdrMipFeed`), **True Beveled/Chamfered Geometry & Face-Weighted Smooth Curvature** (`src/scene/geom/` + `curvature_bevel.slang`), and **Zero-Extra-Slot Micro-Relief POM + Soft Sun Self-Shadowing Micro-Grooves + Toksvig (2005) Normal-Variance AA** (height packed in `tex_normal.a` + `src/texture/relief/` Scharr NH & multi-ring cavity AO bakers + `parallax_relief.slang`).
- **Physical Atmospheric Sky, Compute IBL (`SH9` + Split-Sum GGX), Tiled 128-Bit Multi-Light PBR, 4-Cascade Shadow Atlas & Hi-Z Real-Geometry `SSILVB` + Split `HRC` GI (`src/lighting/`)**: Rayleigh+Mie+Ozone physical sky (`[`/`]` Sun azimuth, `Shift+[`/`]` Sun elevation, `'` Sky presets: `Studio Daylight`, `Golden Hour`, `Sunset Twilight`, `High Noon`), on-GPU dirty-tracked `IblBake` (`128²` GGX BRDF LUT, `256²` 6-mip Octahedral Specular Env with Fdez-Agüera multi-scattering energy conservation, single-workgroup `WaveActiveSum` L2 `SH9` diffuse irradiance in a 256 B BDA buffer; `0 µs` steady-state), `16×16` screen-tile 128-bit bitmask compute light culler (`lighting_light_cull.comp.slang`) evaluating up to `128` Point/Spot/Directional lights via `firstbitlow` (`;` / `Shift+;` spawn gizmo-editable lights + native Blender `KHR_lights_punctual`), per-cascade frustum-culled 4-cascade `2×2` `D32_SFLOAT` Shadow Atlas (`2048²` UMA / `4096²` Discrete) with texel-snapped concentric cascades, `0.12` inter-cascade blending, and precomputed static Vogel-disk PCF, plus **True Hi-Z Screen-Space Real-Geometry Depth+Normal GI** (cooperative `10×10` SLM Hi-Z Mip 0 tile reconstruction with 4-neighbor edge-preserving normals for arbitrary meshes, deformed soft bodies, and rigged `.glb`/`.blend` characters beyond the 32-proxy limit, 4-step Hi-Z Mip 1 screen-space ray tracing in Split `HRC` C0/C1, 13-tap 5×5 diamond cross-bilateral denoiser in `1.77 ms`, and hardware-tiled `RGBA16F` GI texture output sampled in 1 bilinear tap in `SceneHDR`). At **`1280×720`**, [`lighting_compute_hrc_rays()`](include/lighting/lighting.h) (`ensure_gi_slab`) traces **`107,520` rays** on `UMA_IGPU` (`640×360` GI, `160×90` C0 probes) and **`431,360` rays** on `DISCRETE_DIRECT` (`960×540` GI, `320×180` C0 probes; `102,400` and `412,160` rays on the `1280×688` client area below the `32 px` chrome bar). Live `H`-key toggle.
- **Single-Owner GPU `AVBD` Physics (`src/physics/`)**: Coupled 3D rigid, 3D heterogeneous volumetric soft-body (`avbd_build_heterogeneous_soft_3d`), and 2D soft-body Augmented Vertex Block Descent ($3 \times 3$ $L D L^\top$ register solver + CSR graph coloring + fused `groupshared` SLM compute in `physics_avbd.comp.slang`). In GPU mode, the GPU buffer is the sole owner of integrated positions, read back on a later frame after `timeout = 0` timeline retirement (`1`-frame latency; `KEY_8` switches between GPU owner and CPU fallback).
- **$24\times 24\text{ km}$ `.epack` DEM Terrain, Compute `ZNCC` MVS & Tangent-Quad `2DGS` Surfels (`World 8`, `src/backend/`)**:
  - Committed `examples/demo/maps/baklan_besparmak.gmpack` (`58,601,472 B` / `55.89 MiB`, 59 MB decimal) transcodes to `33.32 MiB` `.epack` v1 (`341` quadtree tiles $\times$ `100 KiB`, addressed by `RelPtr2D` packed tile offsets and `64 B` `GpuMathStreamCell` host closures) and streams asynchronously via `io_uring` (`0 µs` render stall), with offline C23 self-synthesis if absent.
  - Refines tiles via Brown-Conrady calibration, Slang compute plane-sweep `ZNCC` MVS (`survey_mvs.comp.slang`), and WGS84 Wendland $C^2$ RBF, and renders steep cliffs/survey beacons as **32-byte oriented tangent quads shaded with an `exp(-0.5 r²)` Gaussian alpha falloff** (`survey_2dgs.{vert,frag}.slang`, `WavePrefixCountBits` culling, live `KEY_7` toggle).

---

## 5. Roadmap (`v0.5+` — Not in `v0.4.0`)

The following capabilities are **active `v0.5+` work** and are **not** claimed as part of `v0.4.0`:
1. **GPU-Compressed KTX2 (`BC7`/`ASTC`) Textures & Async Mip Streaming**: Zero-transcode block-compressed texture residency over `io_uring` for multi-gigabyte PBR scenes.
2. **Hardware `VK_KHR_ray_query` (`VkAccelerationStructureKHR`) Off-Screen GI & Reflections**: Optional hardware TLAS/BLAS ray tracing on RT-capable GPUs complementing the current screen-space Hi-Z `SSILVB` + Split `HRC` solver for off-screen bounces and sharp glossy reflections.
3. **Additional Hardware-Aware Targets (`hw/rdna3/`, `hw/ada/`, `hw/arm_sve/`), Compute Audio & Native Discrete/Muxless Telemetry**: Extending the `hw/<target>/` compile tree beyond `generic` and `iris_xe`, native PipeWire/ALSA audio, and commit-pinned benchmark logs on physical discrete NVIDIA/AMD and muxless hardware alongside this Intel Iris Xe baseline.

---

## 6. Quick Start: Build, Test, Run & GPU Selection

### System Prerequisites
- **OS & Session**: Linux kernel `7.1+` (measured on `7.4`) inside an active Wayland session (`$WAYLAND_DISPLAY` with `zwp_linux_dmabuf_v1` and `wp_linux_drm_syncobj_v1`).
- **Toolchain**: `gcc` (`>= 14`, `-std=c23` + `#embed`), `slangc` (SPIR-V 1.6), Vulkan 1.4 loader & headers, `xkbcommon` (platform core), plus `freetype2`, `harfbuzz`, `fontconfig`, `libpng`, `libjpeg`, `libwebp` (`examples/demo/`, `src/backend/`, `src/texture/`), and optional `blender` CLI on `$PATH` for direct `.blend` loading.

### Build & Verify
```bash
# 1. Build portable debug binaries (HW_TARGET=generic -> build/debug/bin/{engine,minimal})
make

# 2. Build portable LTO release binaries (build/release/bin/engine [4.94 MiB] + build/release/bin/minimal [0.44 MiB])
make release

# 3. Build Intel Iris Xe / Tiger Lake hardware-aware LTO release binaries (build/release-iris_xe/bin/*)
make release-iris-xe
make all-targets-iris-xe    # All 13 binaries compiled with AVX-512/BMI2/F16C/CRC32C + Iris Xe Wave16

# 4. Build all 13 portable binaries (engine, minimal, game, lapse, fluid_flip, gi_studio, sim_server, physics sims)
make all-targets

# 5. Run all 38 automated unit, GPU, Gold parity, network, symbol-purity, doc-truth & Loop-idle test suites
make test
make test-gold-iris-xe      # Verify generic vs iris_xe bit-exact parity & speedups
```

### Run & Select GPUs
```bash
# Run the standalone minimal EngineApp program (7 required hooks, BDA draw, Loop idle)
./build/release/bin/minimal

# Run the new v0.4.0 standalone showcase applications (Iris Xe specialized)
./build/release-iris_xe/bin/cinema_sanctuary # Tier 3 Cinema Submerged Stairwell (VolRays + Bokeh DoF + Snell Water)
./build/release-iris_xe/bin/game             # Golden-Hour Sunlit Temple Courtyard (Tier 3 Cinema)
./build/release-iris_xe/bin/fluid_flip      # 100% GPU 3D PBF Wave Tank (24,576 particles, Gold Wave16)
./build/release-iris_xe/bin/gi_studio       # Interactive Cinema GI, SSR & Material Laboratory
./build/release-iris_xe/bin/lapse           # Mars 418: The Quiet Earth (2D card game)
./build/release-iris_xe/bin/sim_server      # Headless pure-io_uring remote compute + admin control server

# Default demo boot: Pure Empty Engine (World 0 — blank viewport, sealed policy)
./build/release/bin/engine

# Launch the v0.4.0 Showcase .world scenes (or the .hpack Humanoid showcase)
./build/release-iris_xe/bin/engine --world=sanctuary   # Tier 3 Cinema, 90-node GPU AVBD, GI + SSR
./build/release-iris_xe/bin/engine --world=furnace     # PBR Metallic/Roughness & SSR Calibration Furnace
./build/release-iris_xe/bin/engine --world=lights      # 48-Light Tiled 128-bit Compute Cathedral
./build/release-iris_xe/bin/engine --world=kinetic     # GPU AVBD Rigid + Soft-Body Kinetic Lab
./build/release-iris_xe/bin/engine --world=showcase    # PBR + Soft-Body + Virtualized .hpack Humanoid

# Load a Blender (.blend) or glTF 2.0 (.glb / .gltf) PBR scene directly (Model Studio or overlaid on any world)
./build/release/bin/engine --model=examples/demo/models/pbr_showcase.blend
ENGINE_VISBUF=1 ./build/release/bin/engine --model=examples/demo/models/pbr_showcase.blend
./build/release/bin/engine --world=7 --model=examples/demo/models/pbr_showcase.blend

# List and launch built-in demo worlds (0..9)
./build/release/bin/engine --list-worlds
./build/release/bin/engine --world=8               # Baklan & Beşparmak Dağı DEM + Survey Map
./build/release/bin/engine --world=5               # Hybrid 3D + 2D Soft-Body & Draw Sandbox

# Override quality tier, execution profile, MSAA, VisBuf, Hi-Z, GI, AVBD physics, or 2DGS survey policy
ENGINE_QUALITY=1|2|3|fast|realistic|cinema ./build/release/bin/engine --world=sanctuary
ENGINE_GPU_PROFILE=auto|uma|discrete|hybrid ./build/release/bin/engine --world=8
ENGINE_MSAA=1 ENGINE_VISBUF=1 ENGINE_HIZ=auto ENGINE_GI=auto|1|0 ./build/release/bin/engine --world=7
ENGINE_PHYSICS=auto|gpu|cpu ./build/release/bin/engine --world=2
ENGINE_2DGS=auto|1|0 ./build/release/bin/engine --world=8
```

---

## 7. Selectable Worlds (`--world=0..9` & Live `F1`–`F10` Switching)

Press **`F1`–`F9`** inside `bin/engine` to switch straight into Worlds `1..9`, or **`F10` / `0`** to return to `World 0` in place without recreating the Vulkan device:

| World Flag | Alias | Mode | `Tab` Switch | `PERM_DRAW` | What It Demonstrates |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `--world=0` | `pure` / `empty` | `MODE_3D` | **Sealed** | Off | **Pure Empty Engine (Default)**: Zero 3D/2D objects, no grid, no gimbal, no HUD, sealed `PERM_NONE` policy. |
| `--world=1` | `draw3d` | `MODE_3D` | Locked | **ON** | **3D Click-to-Draw Studio**: Ground clicks place vertices; clicking the first corner or pressing `F` ear-clips a 3D face. |
| `--world=2` | `gravity3d` | `MODE_3D` | Locked | Off (`KP9`) | **3D Gravity & Elastic Solids**: 6 solid kinds and cubes under single-owner GPU `AVBD` physics (`KEY_8` toggles GPU/CPU owner). |
| `--world=3` | `soft2d` | `MODE_2D` | Locked | Off (`KP9`) | **2D Soft Bodies & Polygons**: 3 deformable `AVBD` soft patches (`spring=22, 58, 145`) and SAT convex polygons. |
| `--world=4` | `draw2d` | `MODE_2D` | Locked | **ON** | **2D Polygon Workshop**: Open 2D ear-clipped drawing canvas surrounded by live soft-body patches. |
| `--world=5` | `hybrid` | `MODE_HYBRID` | Open | **ON** | **Hybrid 3D + 2D Sandbox**: Simultaneous 3D falling solids, 2D soft patches, and click-to-draw faces. |
| `--world=6` | `bounce` | `MODE_3D` | Open | Off (`KP9`) | **Restitution Staircase & Bumper Lab**: Graded restitution lineup (`0.14..0.92`) paired with a 2D bumper arena. |
| `--world=7` | `procedural` | `MODE_HYBRID` | Open | **ON** | **Procedural C23 Cathedral**: Built purely via `WorldBuilder` (`builder.c`) with zero external `.world` files. |
| `--world=8` | `besparmak` / `map` | `MODE_3D` | Locked | Survey 2-Pt | **Baklan & Beşparmak Dağı $24\times 24\text{ km}$ DEM & Survey**: 341-tile `io_uring` `.epack` terrain, compute MVS, and tangent-quad `2DGS` surfels. |
| `--world=9` | `sandbox` | `MODE_3D` | Open | Off (`KP9`) | **Full Interactive Sandbox**: Persistent `live.world`, `sheet.world`, 3D math/CSV plots, and HarfBuzz/FreeType SDF text. |

---

## 8. Interactive Controls Reference

| Input | `bin/minimal` | `bin/engine` (`MODE_3D` / `MODE_2D` / `MODE_HYBRID`) |
| :--- | :--- | :--- |
| **Left Click** | Move BDA prism to `(origin_x, origin_y)` + `24`-tick spin | Pick/shove object, poke 3D soft-body tissue (`showcase.world`), place polygon vertex (`PERM_DRAW`), or set World 8 geodesic points |
| **`Space` / `1..4`** | Cycle prism palette + `24`-tick spin | `1..6` spawn/select 3D solids (`MODE_3D` / `MODE_HYBRID`) |
| **`R` / `Home` / `F5` / `G`** | Recenter prism to `(0, 0)` + `24`-tick spin | `R` toggles spin / humanoid breathing / glTF & Blender animation play/pause; `Home` / `KP1` restores camera; `F5` jiggle test / cycle & restart animation clip; `G` glow / stiffness heatmap |
| **`Esc` / `Q`** | Cleanly exit loop (`*ctx->stop = true`) | `Esc` cancels/clears; `Q`/`E` & `C`/`V` orbit camera yaw & pitch |
| **`F1..F9` / `F10`, `0`** | — | Switch live to World `1..9` / `World 0` |
| **`Y` / `H` / `` ` `` / `7` / `8`** | — | Toggle `R32_UINT` VisBuf (`Y`), `SSILVB`+`HRC` GI (`H`), Render Quality Tier L1/L2/L3 (`` ` ``), `2DGS` surfels (`7`), GPU/CPU `AVBD` owner (`8`) |
| **`9` / `Shift+9` / `F11` / `F12`** | — | Bloom (`9`), Auto-Exposure (`Shift+9`), GPU Profiler (`F11`), Debug Views (`F12`, `Shift+F12` resets to Lit) |
| **`Space` / `W`/`U`/`I` / `O` / `Ctrl`** | — | Cycle/pick 3D Gizmo (`Move`/`Rotate`/`Scale`), toggle `World`/`Local` (`O` or `Shift+Space`), hold `Ctrl` to snap |
| **`N` / `P` / `Shift+P` / `B`** | — | Cycle ECS entity (`N`/`Shift+N`), parent (`P`) / detach (`Shift+P`) preserving pose, 3D AABB+Hierarchy overlay (`B` / `Shift+F11`) |
| **`[`/`]` / `'` / `;`** | — | Rotate Physical Sky Sun azimuth (`Shift+[`/`]` elevation), cycle Sky/IBL presets (`'`), spawn gizmo-editable Point/Spot light (`;` / `Shift+;`) |
| **`K` / `M` / `L` / `T`** | — | Contours (`K`), cycle math/CSV plot (`M`), hot-reload files (`L`), place SDF text box (`Hold T` + 2 clicks) |

---

## 9. Repository Directory Layout

```text
main.c               Process entrypoint: CLI configure, signal block, ordered boot & reverse-LIFO shutdown
Makefile             Segregated debug/release + HW_TARGET=generic|iris_xe build, libengine.a, libgold_app.a, dead-code gate
VERSION              Semantic version string (0.4.0)
hw/                  Hardware-aware compile tree (hw_config.h, generic/, iris_xe/ CPU + Slang Wave16/32 profiles)
chrome/              Declarative window.chrome specification for the GPU subsurface titlebar
doc/                 Architecture guides, benchmark reports & measured IDLE_VERIFICATION_LOG.txt

include/
├── backend/         RelPtr2D packed tile offsets, 64B GpuMathStreamCell closures, .epack & survey APIs
├── chrome/          Window bar layout, layer/control spec & GPU pass headers
├── ecs/             Cache-aligned SoA ECS, 32-bit generational handles, EcsRenderable & O(dirty) EcsGpuStream BDA
├── engine/          app.h (7 [REQUIRED] + 24 [OPTIONAL] hooks) + runtime3d.h (opt-in Engine3DRuntime & target pool)
├── frame/           64B FrameClock, SlotRef generation handles & frame subsystem entrypoints
├── gizmo/           3D Transform Gizmos (Move/Rotate/Scale), analytic picking, 3D debug-draw & transient BDA GPU pass
├── gltf/            Strict C23 glTF 2.0 (.gltf/.glb) parser, Lengyel tangent gen & cached headless Blender (.blend) importer
├── gold/            Core CPU Gold Functions (gold_cpu.h) & App Gold APIs (gold_app_{font,ui,cam3d,engram}.h)
├── gpu/             Autonomous GPU instruction & indirect-dispatch executor (zero-readback GPU-to-GPU command stream)
├── graph/           Zero-allocation C23 per-pass Render Graph, Sync2 barrier planner & GPU pass profiler
├── input/           Lock-free seqlock GPU input page & Wayland seat/pointer/keyboard headers
├── lighting/        Physical Sky, Compute IBL (SH9 + GGX), Tiled 128-bit Multi-Light, 4-Cascade CSM, SSILVB & Split HRC GI
├── physics/         AVBD 3x3 LDL^T solver, Welsh-Powell 64-color CSR, Coulomb friction & single-owner GPU BDA compute API
├── post/            Linear HDR (B10G11R11F), Fused SPD Bloom, Subgroup Auto-Exposure & AgX Post API
├── ring/            Registered io_uring context, SQ/CQ/PBUF arenas, multishot timeout & file chains
├── scene/           64v/124t quantized 32B skinned PBR meshlets, .hpack out-of-core streaming, Subgroup Hi-Z & VisBuf API
├── system/          CPU topology/ISA probe, io_uring kernel feature query & VMA/hugepage tuning
├── texture/         Lazy Vulkan 1.4 Bindless PBR Texture Heap (1024 tex / 18 samplers), PNG/JPEG/WebP decode & BDA materials
├── util/            Zero-allocation FmtBuf integer/string formatting
├── vulkan/          Vulkan 1.4 context, device scorer, 4-slice non-blocking BDA system & pipeline bank
└── wayland/         Raw Wayland wire codec, 16 KiB send ring, DMA-BUF tranches & DRM syncobj timelines

src/                 Platform core (system, ring, wayland, vulkan, input, chrome, frame), gold_app/ & optional GPU/runtime subsystems
shaders/             54 shared/demo Slang 2026 shaders (+ 2 text -> 56 SPIR-V 1.6 in gen/) + shaders/gold/ reusable Wave16/32 kernels
examples/minimal/    Second standalone EngineApp program (7 required hooks, 2 shaders in gen_minimal/)
examples/demo/       Full 10-world + 5 showcase .world scenes (showcase, furnace, lights, kinetic, sanctuary) + Model Studio
examples/cinema_sanctuary/ Tier 3 Cinema Submerged Tiled Stairwell (48-step VolRays, 28-tap Bokeh DoF, Snell water, 12.3k 3D flora)
examples/game/       Cinematic Golden-Hour Sunlit Temple Courtyard 3rd-person action showcase
examples/fluid_flip/ Standalone 100% GPU 3D PBF fluid wave-tank simulator (24,576 particles, Gold Wave16 prefix sum)
examples/gi_studio/  Standalone interactive Cinema GI, SSR & Material Laboratory on Engine3DRuntime + Gold Functions
examples/lapse/      Mars 418: The Quiet Earth (pure-Vulkan 2D narrative card game with Loop idle quiescence)
examples/sim_net/    Pure Linux 7.4 io_uring remote compute server + multi-client Controller/Spectator + Admin Control Plane
examples/{concrete,concrete_rve,granbox,aggregates,sand}/  100% GPU peridynamics & polyhedral granular physics simulators
tests/               38 automated C23 test suites (Gold parity, fluid_flip, gi_studio, sim_net, physics, GPU, wire, truth gate, etc.)
```
