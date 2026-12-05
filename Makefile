# Modular C23 Engine Makefile with Isolated Build & Mode Support

.DEFAULT_GOAL := all

DEPS_CACHE_DIR := .dependencies
CONFIG_MK      := $(DEPS_CACHE_DIR)/config.mk

# Automatically trigger environment check if config.mk is missing
-include $(CONFIG_MK)

$(CONFIG_MK): scripts/check_env.sh
	@./scripts/check_env.sh

# Fallbacks if config.mk has not been created yet
CC        ?= gcc
AR        ?= $(if $(findstring gcc,$(CC)),gcc-ar,ar)
C23_FLAGS ?= -std=c23

# Versioning & Git Metadata
BASE_VERSION := $(shell cat VERSION 2>/dev/null || echo "0.1.0")
GIT_HASH     := $(shell git rev-parse --short HEAD 2>/dev/null || echo "initial")
GIT_DIRTY    := $(shell git diff --quiet 2>/dev/null || echo "-dirty")

# Build Mode: debug (default) or release
MODE ?= debug

# Hardware-Aware Compile Target: generic (portable baseline) or iris_xe (Intel Iris Xe TGL GT2 + Tiger Lake AVX-512)
HW_TARGET ?= generic
HW_PROFILE_MK := hw/$(HW_TARGET)/hw_profile.mk
ifeq ($(wildcard $(HW_PROFILE_MK)),)
    $(error Unknown HW_TARGET='$(HW_TARGET)' — expected one of: generic, iris_xe (missing $(HW_PROFILE_MK)))
endif
include $(HW_PROFILE_MK)

# Baseline x86-64 unless HW_TARGET != generic, ARCH=, or NATIVE=1 is set.
ARCH_FLAG := $(HW_ARCH_FLAG)
ifneq ($(ARCH),)
    ARCH_FLAG := -march=$(ARCH)
else ifeq ($(NATIVE),1)
    ARCH_FLAG := -march=native
endif

ifeq ($(MODE),release)
    OPT_FLAGS    := -O3 -DNDEBUG $(ARCH_FLAG) -flto=auto -DENGINE_RELEASE=1
    FULL_VERSION := $(BASE_VERSION)
else
    OPT_FLAGS    := -O0 -g3 $(ARCH_FLAG) -DENGINE_DEBUG=1
    FULL_VERSION := $(BASE_VERSION)-dev+$(GIT_HASH)$(GIT_DIRTY)
endif

# Build Output Directories (segregated by mode and hardware target)
BUILD_DIR      ?= build/$(MODE)$(HW_BUILD_SUFFIX)
OBJ_DIR        := $(BUILD_DIR)/obj
DEP_DIR        := $(BUILD_DIR)/deps
BIN_DIR        := $(BUILD_DIR)/bin
LIB_ENGINE     := $(BUILD_DIR)/libengine.a
LIB_GOLD_APP   := $(BUILD_DIR)/libgold_app.a
TARGET         := $(BIN_DIR)/engine
MINIMAL_TARGET := $(BIN_DIR)/minimal
GAME_TARGET    := $(BIN_DIR)/game
LAPSE_TARGET    := $(BIN_DIR)/lapse
CONCRETE_TARGET := $(BIN_DIR)/concrete
AGG_TARGET      := $(BIN_DIR)/aggregates
SAND_TARGET     := $(BIN_DIR)/sand
GRANBOX_TARGET        := $(BIN_DIR)/granbox
CONCRETE_RVE_TARGET   := $(BIN_DIR)/concrete_rve
SIM_SERVER_TARGET     := $(BIN_DIR)/sim_server
FLUID_FLIP_TARGET       := $(BIN_DIR)/fluid_flip
GI_STUDIO_TARGET        := $(BIN_DIR)/gi_studio
CINEMA_SANCTUARY_TARGET := $(BIN_DIR)/cinema_sanctuary
BENCH_DEEPSEEK_TARGET   := $(BIN_DIR)/bench_deepseek_physics

# Clean include paths and preprocessor flags (demo headers are scoped to examples/demo)
GEN_DIR              := $(BUILD_DIR)/gen
GOLD_GEN_DIR         := $(BUILD_DIR)/gen_gold
MINIMAL_GEN_DIR      := $(BUILD_DIR)/gen_minimal
GAME_GEN_DIR         := $(BUILD_DIR)/gen_game
LAPSE_GEN_DIR        := $(BUILD_DIR)/gen_lapse
CONCRETE_GEN_DIR     := $(BUILD_DIR)/gen_concrete
AGG_GEN_DIR          := $(BUILD_DIR)/gen_aggregates
SAND_GEN_DIR         := $(BUILD_DIR)/gen_sand
GRANBOX_GEN_DIR      := $(BUILD_DIR)/gen_granbox
CONCRETE_RVE_GEN_DIR := $(BUILD_DIR)/gen_concrete_rve
FLUID_FLIP_GEN_DIR       := $(BUILD_DIR)/gen_fluid_flip
CINEMA_SANCTUARY_GEN_DIR := $(BUILD_DIR)/gen_cinema_sanctuary
INCLUDES        := -Iinclude -Isrc -Ihw
ifneq ($(VULKAN_INCLUDE_DIR),)
    INCLUDES += -I$(VULKAN_INCLUDE_DIR)
endif

SLANGC    ?= $(or $(SLANG_BIN),slangc)
SLANG_OPT := -O1

$(GOLD_GEN_DIR)/%.spv: shaders/gold/%.slang
	@mkdir -p $(dir $@)
	@set -e; \
	case "$<" in \
		*.vert.slang) $(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6 -stage vertex -entry main -fvk-use-entrypoint-name -depfile "$(GOLD_GEN_DIR)/$*.d" -o "$@" "$<" ;; \
		*.frag.slang) $(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6 -stage fragment -entry main -fvk-use-entrypoint-name -depfile "$(GOLD_GEN_DIR)/$*.d" -o "$@" "$<" ;; \
		*.comp.slang) $(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6+spvGroupNonUniform+spvGroupNonUniformArithmetic+spvGroupNonUniformBallot+spvGroupNonUniformVote+spvGroupNonUniformShuffle -fvk-use-scalar-layout -stage compute -entry main -fvk-use-entrypoint-name -depfile "$(GOLD_GEN_DIR)/$*.d" -Ishaders/gold -o "$@" "$<" ;; \
		*) echo "unknown shader stage: $<" >&2; exit 1 ;; \
	esac

-include $(wildcard $(GOLD_GEN_DIR)/*.d)

GOLD_SPVS := $(GOLD_GEN_DIR)/gold_ui.vert.spv \
             $(GOLD_GEN_DIR)/gold_ui.frag.spv \
             $(GOLD_GEN_DIR)/gold_text.vert.spv \
             $(GOLD_GEN_DIR)/gold_text.frag.spv \
             $(GOLD_GEN_DIR)/gold_prefix_sum.comp.spv \
             $(GOLD_GEN_DIR)/gold_hiz.comp.spv \
             $(GOLD_GEN_DIR)/gold_cull_compact.comp.spv \
             $(GOLD_GEN_DIR)/gold_emit_indirect.comp.spv

$(GEN_DIR)/%.spv: shaders/%.slang
	@mkdir -p $(dir $@)
	@set -e; \
	case "$<" in \
		*.vert.slang) stage=vertex ;; \
		*.frag.slang) stage=fragment ;; \
		*.comp.slang) stage=compute ;; \
		*) echo "unknown shader stage: $<" >&2; exit 1 ;; \
	esac; \
	$(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6 -warnings-disable 41012 -stage "$$stage" -entry main -fvk-use-entrypoint-name -depfile "$(GEN_DIR)/$*.d" -Ishaders -o "$@" "$<"

# Autonomous GPU executor + subgroup-accelerated compute/fragment shaders (Vulkan 1.4 / SPIR-V 1.6).
$(GEN_DIR)/gpu_exec.comp.spv: shaders/gpu_exec.comp.slang
	@mkdir -p $(dir $@)
	$(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6+spvGroupNonUniform+spvGroupNonUniformArithmetic+spvGroupNonUniformBallot -stage compute -entry main -fvk-use-entrypoint-name -depfile "$(GEN_DIR)/gpu_exec.comp.d" -Ishaders -o "$@" "$<"

$(GEN_DIR)/scene_cull.comp.spv: shaders/scene_cull.comp.slang
	@mkdir -p $(dir $@)
	$(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6+spvGroupNonUniform+spvGroupNonUniformBallot+spvGroupNonUniformArithmetic -stage compute -entry main -fvk-use-entrypoint-name -depfile "$(GEN_DIR)/scene_cull.comp.d" -Ishaders -o "$@" "$<"

$(GEN_DIR)/scene_hiz.comp.spv: shaders/scene_hiz.comp.slang
	@mkdir -p $(dir $@)
	$(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6+spvGroupNonUniform+spvGroupNonUniformShuffle -stage compute -entry main -fvk-use-entrypoint-name -depfile "$(GEN_DIR)/scene_hiz.comp.d" -Ishaders -o "$@" "$<"

$(GEN_DIR)/survey_2dgs_cull.comp.spv: shaders/survey_2dgs_cull.comp.slang
	@mkdir -p $(dir $@)
	$(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6+spvGroupNonUniform+spvGroupNonUniformBallot+spvGroupNonUniformArithmetic -stage compute -entry main -fvk-use-entrypoint-name -depfile "$(GEN_DIR)/survey_2dgs_cull.comp.d" -Ishaders -o "$@" "$<"

$(GEN_DIR)/terrain_cull.comp.spv: shaders/terrain_cull.comp.slang shaders/camera.slang shaders/terrain_math.slang
	@mkdir -p $(dir $@)
	$(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6+spvGroupNonUniform+spvGroupNonUniformBallot+spvGroupNonUniformArithmetic -stage compute -entry main -fvk-use-entrypoint-name -depfile "$(GEN_DIR)/terrain_cull.comp.d" -Ishaders -o "$@" "$<"

$(GEN_DIR)/physics_avbd.comp.spv: shaders/physics_avbd.comp.slang
	@mkdir -p $(dir $@)
	$(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6+spvGroupNonUniform+spvGroupNonUniformArithmetic -stage compute -entry main -fvk-use-entrypoint-name -depfile "$(GEN_DIR)/physics_avbd.comp.d" -Ishaders -o "$@" "$<"

$(GEN_DIR)/post_bloom_down.comp.spv: shaders/post_bloom_down.comp.slang
	@mkdir -p $(dir $@)
	$(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6+spvGroupNonUniform+spvGroupNonUniformShuffle+spvGroupNonUniformArithmetic+spvGroupNonUniformVote -stage compute -entry main -fvk-use-entrypoint-name -depfile "$(GEN_DIR)/post_bloom_down.comp.d" -Ishaders -o "$@" "$<"

$(GEN_DIR)/post_exposure.comp.spv: shaders/post_exposure.comp.slang
	@mkdir -p $(dir $@)
	$(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6+spvGroupNonUniform+spvGroupNonUniformArithmetic -stage compute -entry main -fvk-use-entrypoint-name -depfile "$(GEN_DIR)/post_exposure.comp.d" -Ishaders -o "$@" "$<"

$(GEN_DIR)/lighting_ibl_sh.comp.spv: shaders/lighting_ibl_sh.comp.slang shaders/lighting_sky.slang
	@mkdir -p $(dir $@)
	$(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6+spvGroupNonUniform+spvGroupNonUniformArithmetic -stage compute -entry main -fvk-use-entrypoint-name -depfile "$(GEN_DIR)/lighting_ibl_sh.comp.d" -Ishaders -o "$@" "$<"

$(GEN_DIR)/lighting_light_cull.comp.spv: shaders/lighting_light_cull.comp.slang shaders/camera.slang shaders/lighting_types.slang
	@mkdir -p $(dir $@)
	$(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6+spvGroupNonUniform+spvGroupNonUniformBallot+spvGroupNonUniformArithmetic -stage compute -entry main -fvk-use-entrypoint-name -depfile "$(GEN_DIR)/lighting_light_cull.comp.d" -Ishaders -o "$@" "$<"

LIGHTING_HDRS := shaders/lighting.slang shaders/lighting_types.slang shaders/lighting_proxy.slang \
                 shaders/lighting_gi_shadow.slang shaders/lighting_sky.slang \
                 shaders/brdf/color_space.slang shaders/brdf/eon.slang \
                 shaders/brdf/f82_multiscatter.slang shaders/brdf/specular_aa.slang \
                 shaders/brdf/area_light.slang shaders/shadows/pcss.slang \
                 shaders/shadows/contact_shadow.slang shaders/reflections/bent_cone.slang \
                 shaders/reflections/bounded_vndf.slang

$(GEN_DIR)/lighting_gbuf.comp.spv: shaders/lighting_gbuf.comp.slang shaders/lighting_gi_common.slang shaders/camera.slang shaders/terrain_math.slang $(LIGHTING_HDRS)
	@mkdir -p $(dir $@)
	$(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6 -stage compute -entry main -fvk-use-entrypoint-name -depfile "$(GEN_DIR)/lighting_gbuf.comp.d" -Ishaders -o "$@" "$<"

$(GEN_DIR)/lighting_hdr_mip.comp.spv: shaders/reflections/lighting_hdr_mip.comp.slang shaders/brdf/color_space.slang
	@mkdir -p $(dir $@)
	$(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6+spvGroupNonUniform+spvGroupNonUniformShuffle -stage compute -entry main -fvk-use-entrypoint-name -depfile "$(GEN_DIR)/lighting_hdr_mip.comp.d" -Ishaders -o "$@" "$<"

$(GEN_DIR)/lighting_ssr.comp.spv: shaders/reflections/lighting_ssr.comp.slang shaders/lighting_gi_common.slang shaders/camera.slang shaders/terrain_math.slang $(LIGHTING_HDRS)
	@mkdir -p $(dir $@)
	$(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6 -stage compute -entry main -fvk-use-entrypoint-name -depfile "$(GEN_DIR)/lighting_ssr.comp.d" -Ishaders -o "$@" "$<"

# Bindless PBR fragment shaders use NonUniformResourceIndex across Texture2D/SamplerState arrays.
$(GEN_DIR)/scene_visbuf.frag.spv: shaders/scene_visbuf.frag.slang shaders/scene_common.slang shaders/pbr_bindless.slang
	@mkdir -p $(dir $@)
	$(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6 -warnings-disable 41012 -stage fragment -entry main -fvk-use-entrypoint-name -depfile "$(GEN_DIR)/scene_visbuf.frag.d" -Ishaders -o "$@" "$<"

SURFACE_HDRS := shaders/surface/curvature_bevel.slang shaders/surface/parallax_relief.slang

$(GEN_DIR)/scene_visbuf_resolve.frag.spv: shaders/scene_visbuf_resolve.frag.slang shaders/scene_common.slang $(SURFACE_HDRS) $(LIGHTING_HDRS) shaders/pbr_bindless.slang
	@mkdir -p $(dir $@)
	$(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6 -warnings-disable 41012 -stage fragment -entry main -fvk-use-entrypoint-name -depfile "$(GEN_DIR)/scene_visbuf_resolve.frag.d" -Ishaders -o "$@" "$<"

$(GEN_DIR)/scene_meshlet.frag.spv: shaders/scene_meshlet.frag.slang shaders/scene_common.slang $(SURFACE_HDRS) $(LIGHTING_HDRS) shaders/pbr_bindless.slang
	@mkdir -p $(dir $@)
	$(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6+spvDemoteToHelperInvocation+spvGroupNonUniform+spvGroupNonUniformBallot+spvGroupNonUniformVote -warnings-disable 41012 -stage fragment -entry main -fvk-use-entrypoint-name -depfile "$(GEN_DIR)/scene_meshlet.frag.d" -Ishaders -o "$@" "$<"

$(GEN_DIR)/bevel.comp.spv: shaders/face_grid.slang
$(GEN_DIR)/heat.comp.spv: shaders/heat_nbr.slang shaders/face_grid.slang
$(GEN_DIR)/cube.vert.spv: shaders/camera.slang shaders/material.slang shaders/face_grid.slang
$(GEN_DIR)/cube.frag.spv: $(LIGHTING_HDRS)
$(GEN_DIR)/cube_shadow.vert.spv: shaders/camera.slang shaders/face_grid.slang
$(GEN_DIR)/plane.frag.spv: shaders/camera.slang $(LIGHTING_HDRS)
$(GEN_DIR)/shape.vert.spv: shaders/camera.slang shaders/material.slang
$(GEN_DIR)/plot.vert.spv: shaders/camera.slang
$(GEN_DIR)/gimbal.vert.spv: shaders/camera.slang
$(GEN_DIR)/terrain_filter.comp.spv: shaders/terrain_math.slang
$(GEN_DIR)/terrain_cull.comp.spv: shaders/camera.slang shaders/terrain_math.slang
$(GEN_DIR)/terrain.vert.spv: shaders/camera.slang shaders/terrain_math.slang
$(GEN_DIR)/terrain.frag.spv: shaders/camera.slang shaders/terrain_math.slang $(LIGHTING_HDRS)
$(GEN_DIR)/scene_cull.comp.spv: shaders/scene_common.slang shaders/camera.slang shaders/material.slang
$(GEN_DIR)/scene_hiz.comp.spv: shaders/scene_common.slang shaders/camera.slang shaders/material.slang
$(GEN_DIR)/scene_visbuf.vert.spv: shaders/scene_common.slang shaders/camera.slang shaders/material.slang
$(GEN_DIR)/scene_visbuf.frag.spv: shaders/scene_common.slang shaders/camera.slang shaders/material.slang
$(GEN_DIR)/scene_visbuf_resolve.frag.spv: shaders/scene_common.slang shaders/camera.slang shaders/material.slang $(LIGHTING_HDRS)
$(GEN_DIR)/scene_meshlet.vert.spv: shaders/scene_common.slang shaders/camera.slang shaders/material.slang
$(GEN_DIR)/scene_meshlet.frag.spv: $(LIGHTING_HDRS)
$(GEN_DIR)/scene_shadow.vert.spv: shaders/scene_common.slang shaders/camera.slang shaders/material.slang
$(GEN_DIR)/lighting_gbuf.comp.spv: shaders/lighting_gi_common.slang shaders/camera.slang shaders/terrain_math.slang $(LIGHTING_HDRS)
$(GEN_DIR)/lighting_hrc.comp.spv: shaders/lighting_gi_common.slang shaders/camera.slang shaders/terrain_math.slang $(LIGHTING_HDRS)
$(GEN_DIR)/lighting_ssilvb.comp.spv: shaders/lighting_gi_common.slang shaders/camera.slang shaders/terrain_math.slang $(LIGHTING_HDRS)
$(GEN_DIR)/lighting_ibl_env.comp.spv: shaders/lighting_sky.slang
$(GEN_DIR)/lighting_light_cull.comp.spv: shaders/camera.slang shaders/lighting_types.slang
$(GEN_DIR)/survey_2dgs_cull.comp.spv: shaders/camera.slang
$(GEN_DIR)/survey_2dgs.vert.spv: shaders/camera.slang
$(GEN_DIR)/survey_2dgs.frag.spv: shaders/camera.slang shaders/terrain_math.slang $(LIGHTING_HDRS)
$(GEN_DIR)/post_bloom_down.comp.spv: shaders/post_common.slang shaders/brdf/color_space.slang
$(GEN_DIR)/post_exposure.comp.spv: shaders/post_common.slang shaders/brdf/color_space.slang
$(GEN_DIR)/post_composite.frag.spv: shaders/post_common.slang shaders/brdf/color_space.slang
$(GAME_GEN_DIR)/game_sky.frag.spv: shaders/camera.slang shaders/lighting_sky.slang shaders/brdf/color_space.slang
$(GEN_DIR)/gizmo.vert.spv: shaders/camera.slang

-include $(wildcard $(GEN_DIR)/*.d)

$(OBJ_DIR)/examples/demo/render/cube.o: $(GEN_DIR)/cube.vert.spv $(GEN_DIR)/cube.frag.spv $(GEN_DIR)/cube_shadow.vert.spv $(GEN_DIR)/bevel.comp.spv $(GEN_DIR)/heat.comp.spv
$(OBJ_DIR)/examples/demo/render/solid.o: $(GEN_DIR)/solid.comp.spv
$(OBJ_DIR)/examples/demo/render/shape.o: $(GEN_DIR)/shape.vert.spv $(GEN_DIR)/shape.frag.spv
$(OBJ_DIR)/examples/demo/render/plane.o: $(GEN_DIR)/plane.vert.spv $(GEN_DIR)/plane.frag.spv
$(OBJ_DIR)/examples/demo/render/plot.o: $(GEN_DIR)/plot.vert.spv $(GEN_DIR)/plot.frag.spv $(GEN_DIR)/plot.comp.spv
$(OBJ_DIR)/examples/demo/render/gimbal.o: $(GEN_DIR)/gimbal.vert.spv $(GEN_DIR)/gimbal.frag.spv
$(OBJ_DIR)/examples/demo/render/terrain.o: $(GEN_DIR)/terrain.vert.spv $(GEN_DIR)/terrain.frag.spv
$(OBJ_DIR)/examples/demo/render/hud.o: $(GEN_DIR)/hud.vert.spv $(GEN_DIR)/hud.frag.spv
$(OBJ_DIR)/examples/demo/render/grid.o: $(GEN_DIR)/grid.comp.spv

$(GEN_DIR)/text.vert.spv: examples/demo/text/draw/text.vert.slang
	@mkdir -p $(dir $@)
	$(SLANGC) $(SLANG_OPT) -target spirv -profile spirv_1_6 -stage vertex -entry main -fvk-use-entrypoint-name -depfile "$(GEN_DIR)/text.vert.d" -Ishaders -o "$@" "$<"

$(GEN_DIR)/text.frag.spv: examples/demo/text/draw/text.frag.slang
	@mkdir -p $(dir $@)
	$(SLANGC) $(SLANG_OPT) -target spirv -profile spirv_1_6 -stage fragment -entry main -fvk-use-entrypoint-name -depfile "$(GEN_DIR)/text.frag.d" -Ishaders -o "$@" "$<"

$(MINIMAL_GEN_DIR)/%.spv: examples/minimal/%.slang
	@mkdir -p $(dir $@)
	@set -e; \
	case "$<" in \
		*.vert.slang) stage=vertex ;; \
		*.frag.slang) stage=fragment ;; \
		*.comp.slang) stage=compute ;; \
		*) echo "unknown shader stage: $<" >&2; exit 1 ;; \
	esac; \
	$(SLANGC) $(SLANG_OPT) -target spirv -profile spirv_1_6 -stage "$$stage" -entry main -fvk-use-entrypoint-name -depfile "$(MINIMAL_GEN_DIR)/$*.d" -o "$@" "$<"

-include $(wildcard $(MINIMAL_GEN_DIR)/*.d)

$(GAME_GEN_DIR)/%.spv: examples/game/shaders/%.slang
	@mkdir -p $(dir $@)
	@set -e; \
	case "$<" in \
		*.vert.slang) stage=vertex ;; \
		*.frag.slang) stage=fragment ;; \
		*.comp.slang) stage=compute ;; \
		*) echo "unknown shader stage: $<" >&2; exit 1 ;; \
	esac; \
	$(SLANGC) $(SLANG_OPT) -target spirv -profile spirv_1_6 -stage "$$stage" -entry main -fvk-use-entrypoint-name -depfile "$(GAME_GEN_DIR)/$*.d" -Ishaders -o "$@" "$<"

-include $(wildcard $(GAME_GEN_DIR)/*.d)

$(LAPSE_GEN_DIR)/%.spv: examples/lapse/shaders/%.slang
	@mkdir -p $(dir $@)
	@set -e; \
	case "$<" in \
		*.vert.slang) stage=vertex ;; \
		*.frag.slang) stage=fragment ;; \
		*.comp.slang) stage=compute ;; \
		*) echo "unknown shader stage: $<" >&2; exit 1 ;; \
	esac; \
	$(SLANGC) $(SLANG_OPT) -target spirv -profile spirv_1_6 -stage "$$stage" -entry main -fvk-use-entrypoint-name -depfile "$(LAPSE_GEN_DIR)/$*.d" -o "$@" "$<"

-include $(wildcard $(LAPSE_GEN_DIR)/*.d)

$(CONCRETE_GEN_DIR)/%.spv: examples/concrete/shaders/%.slang examples/concrete/shaders/pd_common.slang
	@mkdir -p $(dir $@)
	@set -e; \
	case "$<" in \
		*.vert.slang) $(SLANGC) $(SLANG_OPT) -target spirv -profile spirv_1_6 -stage vertex -entry main -fvk-use-entrypoint-name -depfile "$(CONCRETE_GEN_DIR)/$*.d" -Iexamples/concrete/shaders -o "$@" "$<" ;; \
		*.frag.slang) $(SLANGC) $(SLANG_OPT) -target spirv -profile spirv_1_6 -stage fragment -entry main -fvk-use-entrypoint-name -depfile "$(CONCRETE_GEN_DIR)/$*.d" -Iexamples/concrete/shaders -o "$@" "$<" ;; \
		*.comp.slang) $(SLANGC) $(SLANG_OPT) -target spirv -profile spirv_1_6+spvGroupNonUniform+spvGroupNonUniformArithmetic+spvGroupNonUniformBallot+spvGroupNonUniformVote -fvk-use-scalar-layout -warnings-disable 41012 -stage compute -entry main -fvk-use-entrypoint-name -depfile "$(CONCRETE_GEN_DIR)/$*.d" -Iexamples/concrete/shaders -o "$@" "$<" ;; \
		*) echo "unknown shader stage: $<" >&2; exit 1 ;; \
	esac

-include $(wildcard $(CONCRETE_GEN_DIR)/*.d)

$(AGG_GEN_DIR)/%.spv: examples/aggregates/shaders/%.slang examples/aggregates/shaders/agg_common.slang
	@mkdir -p $(dir $@)
	@set -e; \
	case "$<" in \
		*.vert.slang) $(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6 -stage vertex -entry main -fvk-use-entrypoint-name -depfile "$(AGG_GEN_DIR)/$*.d" -Iexamples/aggregates/shaders -o "$@" "$<" ;; \
		*.frag.slang) $(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6 -stage fragment -entry main -fvk-use-entrypoint-name -depfile "$(AGG_GEN_DIR)/$*.d" -Iexamples/aggregates/shaders -o "$@" "$<" ;; \
		*.comp.slang) $(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6+spvGroupNonUniform+spvGroupNonUniformArithmetic+spvGroupNonUniformBallot+spvGroupNonUniformVote -stage compute -entry main -fvk-use-entrypoint-name -depfile "$(AGG_GEN_DIR)/$*.d" -Iexamples/aggregates/shaders -o "$@" "$<" ;; \
		*) echo "unknown shader stage: $<" >&2; exit 1 ;; \
	esac

-include $(wildcard $(AGG_GEN_DIR)/*.d)

$(SAND_GEN_DIR)/%.spv: examples/sand/shaders/%.slang examples/sand/shaders/sand_common.slang
	@mkdir -p $(dir $@)
	@set -e; \
	case "$<" in \
		*.vert.slang) $(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6 -stage vertex -entry main -fvk-use-entrypoint-name -depfile "$(SAND_GEN_DIR)/$*.d" -Iexamples/sand/shaders -o "$@" "$<" ;; \
		*.frag.slang) $(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6 -stage fragment -entry main -fvk-use-entrypoint-name -depfile "$(SAND_GEN_DIR)/$*.d" -Iexamples/sand/shaders -o "$@" "$<" ;; \
		*.comp.slang) $(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6+spvGroupNonUniform+spvGroupNonUniformArithmetic+spvGroupNonUniformBallot+spvGroupNonUniformVote -stage compute -entry main -fvk-use-entrypoint-name -depfile "$(SAND_GEN_DIR)/$*.d" -Iexamples/sand/shaders -o "$@" "$<" ;; \
		*) echo "unknown shader stage: $<" >&2; exit 1 ;; \
	esac

-include $(wildcard $(SAND_GEN_DIR)/*.d)

$(GRANBOX_GEN_DIR)/%.spv: examples/granbox/shaders/%.slang examples/granbox/shaders/gran_common.slang
	@mkdir -p $(dir $@)
	@set -e; \
	case "$<" in \
		*.vert.slang) $(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6 -stage vertex -entry main -fvk-use-entrypoint-name -depfile "$(GRANBOX_GEN_DIR)/$*.d" -Iexamples/granbox/shaders -o "$@" "$<" ;; \
		*.frag.slang) $(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6 -stage fragment -entry main -fvk-use-entrypoint-name -depfile "$(GRANBOX_GEN_DIR)/$*.d" -Iexamples/granbox/shaders -o "$@" "$<" ;; \
		*.comp.slang) $(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6+spvGroupNonUniform+spvGroupNonUniformArithmetic+spvGroupNonUniformBallot+spvGroupNonUniformVote -warnings-disable 41012 -stage compute -entry main -fvk-use-entrypoint-name -depfile "$(GRANBOX_GEN_DIR)/$*.d" -Iexamples/granbox/shaders -o "$@" "$<" ;; \
		*) echo "unknown shader stage: $<" >&2; exit 1 ;; \
	esac

-include $(wildcard $(GRANBOX_GEN_DIR)/*.d)

$(CONCRETE_RVE_GEN_DIR)/rve_meta_%.comp.spv: examples/concrete_rve/meta/rve_meta_%.comp.slang examples/concrete_rve/meta/rve_meta_common.slang examples/concrete_rve/shaders/rve_common.slang
	@mkdir -p $(dir $@)
	$(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6+spvGroupNonUniform+spvGroupNonUniformArithmetic+spvGroupNonUniformBallot+spvGroupNonUniformVote -fvk-use-scalar-layout -stage compute -entry main -fvk-use-entrypoint-name -depfile "$(CONCRETE_RVE_GEN_DIR)/rve_meta_$*.comp.d" -Iexamples/concrete_rve/meta -Iexamples/concrete_rve/shaders -o "$@" "$<"

$(CONCRETE_RVE_GEN_DIR)/%.spv: examples/concrete_rve/shaders/%.slang examples/concrete_rve/shaders/rve_common.slang
	@mkdir -p $(dir $@)
	@set -e; \
	case "$<" in \
		*.vert.slang) $(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6 -stage vertex -entry main -fvk-use-entrypoint-name -depfile "$(CONCRETE_RVE_GEN_DIR)/$*.d" -Iexamples/concrete_rve/shaders -o "$@" "$<" ;; \
		*.frag.slang) $(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6 -stage fragment -entry main -fvk-use-entrypoint-name -depfile "$(CONCRETE_RVE_GEN_DIR)/$*.d" -Iexamples/concrete_rve/shaders -o "$@" "$<" ;; \
		*.comp.slang) $(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6+spvGroupNonUniform+spvGroupNonUniformArithmetic+spvGroupNonUniformBallot+spvGroupNonUniformVote -stage compute -entry main -fvk-use-entrypoint-name -depfile "$(CONCRETE_RVE_GEN_DIR)/$*.d" -Iexamples/concrete_rve/shaders -o "$@" "$<" ;; \
		*) echo "unknown shader stage: $<" >&2; exit 1 ;; \
	esac

-include $(wildcard $(CONCRETE_RVE_GEN_DIR)/*.d)

$(FLUID_FLIP_GEN_DIR)/%.spv: examples/fluid_flip/shaders/%.slang examples/fluid_flip/shaders/pbf_common.slang
	@mkdir -p $(dir $@)
	@set -e; \
	case "$<" in \
		*.vert.slang) $(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6 -fvk-use-scalar-layout -stage vertex -entry main -fvk-use-entrypoint-name -depfile "$(FLUID_FLIP_GEN_DIR)/$*.d" -Iexamples/fluid_flip/shaders -Ishaders/gold -o "$@" "$<" ;; \
		*.frag.slang) $(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6 -fvk-use-scalar-layout -stage fragment -entry main -fvk-use-entrypoint-name -depfile "$(FLUID_FLIP_GEN_DIR)/$*.d" -Iexamples/fluid_flip/shaders -Ishaders/gold -o "$@" "$<" ;; \
		*.comp.slang) $(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6+spvGroupNonUniform+spvGroupNonUniformArithmetic+spvGroupNonUniformBallot+spvGroupNonUniformVote -fvk-use-scalar-layout -stage compute -entry main -fvk-use-entrypoint-name -depfile "$(FLUID_FLIP_GEN_DIR)/$*.d" -Iexamples/fluid_flip/shaders -Ishaders/gold -o "$@" "$<" ;; \
		*) echo "unknown shader stage: $<" >&2; exit 1 ;; \
	esac

-include $(wildcard $(FLUID_FLIP_GEN_DIR)/*.d)

FLUID_FLIP_COMPUTE_SPVS := $(FLUID_FLIP_GEN_DIR)/pbf_predict_hash.comp.spv \
                           $(FLUID_FLIP_GEN_DIR)/pbf_scatter.comp.spv \
                           $(FLUID_FLIP_GEN_DIR)/pbf_lambda.comp.spv \
                           $(FLUID_FLIP_GEN_DIR)/pbf_delta.comp.spv \
                           $(FLUID_FLIP_GEN_DIR)/pbf_finish.comp.spv
FLUID_FLIP_RENDER_SPVS  := $(FLUID_FLIP_GEN_DIR)/fluid_particle.vert.spv \
                           $(FLUID_FLIP_GEN_DIR)/fluid_particle.frag.spv \
                           $(FLUID_FLIP_GEN_DIR)/fluid_tank.vert.spv \
                           $(FLUID_FLIP_GEN_DIR)/fluid_tank.frag.spv
$(OBJ_DIR)/examples/fluid_flip/gpu/pbf_sim.o: $(FLUID_FLIP_COMPUTE_SPVS)
$(OBJ_DIR)/examples/fluid_flip/render/renderer.o: $(FLUID_FLIP_RENDER_SPVS)

$(CINEMA_SANCTUARY_GEN_DIR)/%.spv: examples/cinema_sanctuary/shaders/%.slang examples/cinema_sanctuary/shaders/cinema_common.slang
	@mkdir -p $(dir $@)
	@set -e; \
	case "$<" in \
		*.vert.slang) $(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6 -fvk-use-scalar-layout -stage vertex -entry main -fvk-use-entrypoint-name -depfile "$(CINEMA_SANCTUARY_GEN_DIR)/$*.d" -Iexamples/cinema_sanctuary/shaders -Ishaders/gold -o "$@" "$<" ;; \
		*.frag.slang) $(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6 -fvk-use-scalar-layout -stage fragment -entry main -fvk-use-entrypoint-name -depfile "$(CINEMA_SANCTUARY_GEN_DIR)/$*.d" -Iexamples/cinema_sanctuary/shaders -Ishaders/gold -o "$@" "$<" ;; \
		*.comp.slang) $(SLANGC) $(SLANG_OPT) $(HW_SLANG_FLAGS) -target spirv -profile spirv_1_6+spvGroupNonUniform+spvGroupNonUniformArithmetic+spvGroupNonUniformBallot+spvGroupNonUniformVote -fvk-use-scalar-layout -stage compute -entry main -fvk-use-entrypoint-name -depfile "$(CINEMA_SANCTUARY_GEN_DIR)/$*.d" -Iexamples/cinema_sanctuary/shaders -Ishaders/gold -o "$@" "$<" ;; \
		*) echo "unknown cinema_sanctuary shader stage: $<" >&2; exit 1 ;; \
	esac

-include $(wildcard $(CINEMA_SANCTUARY_GEN_DIR)/*.d)

CINEMA_SANCTUARY_SPVS := $(CINEMA_SANCTUARY_GEN_DIR)/shadow_depth.vert.spv \
                         $(CINEMA_SANCTUARY_GEN_DIR)/arch.vert.spv \
                         $(CINEMA_SANCTUARY_GEN_DIR)/arch.frag.spv \
                         $(CINEMA_SANCTUARY_GEN_DIR)/flora.vert.spv \
                         $(CINEMA_SANCTUARY_GEN_DIR)/flora.frag.spv \
                         $(CINEMA_SANCTUARY_GEN_DIR)/water.vert.spv \
                         $(CINEMA_SANCTUARY_GEN_DIR)/water.frag.spv \
                         $(CINEMA_SANCTUARY_GEN_DIR)/motes.vert.spv \
                         $(CINEMA_SANCTUARY_GEN_DIR)/motes.frag.spv \
                         $(CINEMA_SANCTUARY_GEN_DIR)/vol_rays.comp.spv \
                         $(CINEMA_SANCTUARY_GEN_DIR)/vol_blur.comp.spv \
                         $(CINEMA_SANCTUARY_GEN_DIR)/dof_coc.comp.spv \
                         $(CINEMA_SANCTUARY_GEN_DIR)/dof_bokeh.comp.spv \
                         $(CINEMA_SANCTUARY_GEN_DIR)/bloom_down.comp.spv \
                         $(CINEMA_SANCTUARY_GEN_DIR)/bloom_up.comp.spv \
                         $(CINEMA_SANCTUARY_GEN_DIR)/cinema_post.vert.spv \
                         $(CINEMA_SANCTUARY_GEN_DIR)/cinema_post.frag.spv
$(OBJ_DIR)/examples/cinema_sanctuary/render/cinema_renderer.o: $(CINEMA_SANCTUARY_SPVS)

$(OBJ_DIR)/examples/demo/text/draw/draw.o: $(GEN_DIR)/text.vert.spv $(GEN_DIR)/text.frag.spv
$(OBJ_DIR)/examples/demo/text/face/face.o: examples/demo/text/face/bundled/InterVariable.ttf
$(OBJ_DIR)/examples/minimal/minimal.o: $(MINIMAL_GEN_DIR)/minimal.vert.spv $(MINIMAL_GEN_DIR)/minimal.frag.spv
$(OBJ_DIR)/examples/game/game.o: $(GAME_GEN_DIR)/game_sky.vert.spv $(GAME_GEN_DIR)/game_sky.frag.spv $(GAME_GEN_DIR)/game_hud.vert.spv $(GAME_GEN_DIR)/game_hud.frag.spv
$(OBJ_DIR)/examples/lapse/render/renderer.o: $(LAPSE_GEN_DIR)/lapse_bg.vert.spv $(LAPSE_GEN_DIR)/lapse_bg.frag.spv $(LAPSE_GEN_DIR)/lapse_ui.vert.spv $(LAPSE_GEN_DIR)/lapse_ui.frag.spv $(LAPSE_GEN_DIR)/lapse_card.vert.spv $(LAPSE_GEN_DIR)/lapse_card.frag.spv $(LAPSE_GEN_DIR)/lapse_text.vert.spv $(LAPSE_GEN_DIR)/lapse_text.frag.spv
$(OBJ_DIR)/examples/lapse/render/font.o: examples/demo/text/face/bundled/InterVariable.ttf
CONCRETE_COMPUTE_SPVS := $(CONCRETE_GEN_DIR)/pd_dilatation.comp.spv \
                         $(CONCRETE_GEN_DIR)/pd_force.comp.spv \
                         $(CONCRETE_GEN_DIR)/pd_integrate.comp.spv \
                         $(CONCRETE_GEN_DIR)/pd_mla_dilatation.comp.spv \
                         $(CONCRETE_GEN_DIR)/pd_mla_force.comp.spv \
                         $(CONCRETE_GEN_DIR)/pd_nsa_cmp_engram.comp.spv \
                         $(CONCRETE_GEN_DIR)/pd_nsa_dilatation.comp.spv \
                         $(CONCRETE_GEN_DIR)/pd_nsa_force.comp.spv
$(OBJ_DIR)/examples/concrete/sim/gpu_sim.o: $(CONCRETE_COMPUTE_SPVS)
$(OBJ_DIR)/examples/concrete/render/renderer.o: $(CONCRETE_GEN_DIR)/concrete_part.vert.spv $(CONCRETE_GEN_DIR)/concrete_part.frag.spv $(CONCRETE_GEN_DIR)/concrete_box.vert.spv $(CONCRETE_GEN_DIR)/concrete_box.frag.spv $(CONCRETE_GEN_DIR)/concrete_ui.vert.spv $(CONCRETE_GEN_DIR)/concrete_ui.frag.spv $(CONCRETE_GEN_DIR)/concrete_text.vert.spv $(CONCRETE_GEN_DIR)/concrete_text.frag.spv
$(OBJ_DIR)/examples/concrete/render/font.o: examples/demo/text/face/bundled/InterVariable.ttf
$(OBJ_DIR)/examples/aggregates/gpu/agg_gen.o: $(AGG_GEN_DIR)/agg_seed.comp.spv $(AGG_GEN_DIR)/agg_mesh.comp.spv $(AGG_GEN_DIR)/agg_stats.comp.spv $(AGG_GEN_DIR)/agg_finalize.comp.spv
$(OBJ_DIR)/examples/aggregates/render/renderer.o: $(AGG_GEN_DIR)/agg_rock.vert.spv $(AGG_GEN_DIR)/agg_rock.frag.spv $(AGG_GEN_DIR)/agg_floor.vert.spv $(AGG_GEN_DIR)/agg_floor.frag.spv $(AGG_GEN_DIR)/agg_ui.vert.spv $(AGG_GEN_DIR)/agg_ui.frag.spv $(AGG_GEN_DIR)/agg_text.vert.spv $(AGG_GEN_DIR)/agg_text.frag.spv
$(OBJ_DIR)/examples/aggregates/render/font.o: examples/demo/text/face/bundled/InterVariable.ttf
$(OBJ_DIR)/examples/sand/gpu/sand_gen.o: $(SAND_GEN_DIR)/sand_seed.comp.spv $(SAND_GEN_DIR)/sand_mesh.comp.spv $(SAND_GEN_DIR)/sand_stats.comp.spv $(SAND_GEN_DIR)/sand_finalize.comp.spv
$(OBJ_DIR)/examples/sand/render/renderer.o: $(SAND_GEN_DIR)/sand_grain.vert.spv $(SAND_GEN_DIR)/sand_grain.frag.spv $(SAND_GEN_DIR)/sand_floor.vert.spv $(SAND_GEN_DIR)/sand_floor.frag.spv $(SAND_GEN_DIR)/sand_ui.vert.spv $(SAND_GEN_DIR)/sand_ui.frag.spv $(SAND_GEN_DIR)/sand_text.vert.spv $(SAND_GEN_DIR)/sand_text.frag.spv
$(OBJ_DIR)/examples/sand/render/font.o: examples/demo/text/face/bundled/InterVariable.ttf
GRANBOX_COMPUTE_SPVS := $(GRANBOX_GEN_DIR)/gran_gen_seed.comp.spv \
                        $(GRANBOX_GEN_DIR)/gran_gen_mesh.comp.spv \
                        $(GRANBOX_GEN_DIR)/gran_grid_clear.comp.spv \
                        $(GRANBOX_GEN_DIR)/gran_dem_step.comp.spv \
                        $(GRANBOX_GEN_DIR)/gran_ds_grid_clear.comp.spv \
                        $(GRANBOX_GEN_DIR)/gran_ds_grid_count.comp.spv \
                        $(GRANBOX_GEN_DIR)/gran_ds_grid_prefix.comp.spv \
                        $(GRANBOX_GEN_DIR)/gran_ds_grid_scatter.comp.spv \
                        $(GRANBOX_GEN_DIR)/gran_dsa_index.comp.spv \
                        $(GRANBOX_GEN_DIR)/gran_dsa_sym_pairs.comp.spv \
                        $(GRANBOX_GEN_DIR)/gran_dsa_edge_prefix.comp.spv \
                        $(GRANBOX_GEN_DIR)/gran_dsa_narrowphase.comp.spv \
                        $(GRANBOX_GEN_DIR)/gran_dsa_integrate.comp.spv \
                        $(GRANBOX_GEN_DIR)/gran_mla_cull.comp.spv \
                        $(GRANBOX_GEN_DIR)/gran_mla_step_fast.comp.spv \
                        $(GRANBOX_GEN_DIR)/gran_mla_overflow.comp.spv \
                        $(GRANBOX_GEN_DIR)/gran_mla_step.comp.spv \
                        $(GRANBOX_GEN_DIR)/gran_nsa_compress.comp.spv \
                        $(GRANBOX_GEN_DIR)/gran_nsa_pairs.comp.spv \
                        $(GRANBOX_GEN_DIR)/gran_nsa_narrowphase.comp.spv \
                        $(GRANBOX_GEN_DIR)/gran_nsa_integrate.comp.spv
$(OBJ_DIR)/examples/granbox/gpu/box_sim.o: $(GRANBOX_COMPUTE_SPVS)
$(OBJ_DIR)/examples/granbox/render/renderer.o: $(GRANBOX_GEN_DIR)/gran_body.vert.spv $(GRANBOX_GEN_DIR)/gran_body.frag.spv $(GRANBOX_GEN_DIR)/gran_box.vert.spv $(GRANBOX_GEN_DIR)/gran_box.frag.spv $(GRANBOX_GEN_DIR)/gran_ui.vert.spv $(GRANBOX_GEN_DIR)/gran_ui.frag.spv $(GRANBOX_GEN_DIR)/gran_text.vert.spv $(GRANBOX_GEN_DIR)/gran_text.frag.spv
$(OBJ_DIR)/examples/granbox/render/font.o: examples/demo/text/face/bundled/InterVariable.ttf
CONCRETE_RVE_COMPUTE_SPVS := $(CONCRETE_RVE_GEN_DIR)/rve_gen_seed.comp.spv \
                             $(CONCRETE_RVE_GEN_DIR)/rve_gen_mesh.comp.spv \
                             $(CONCRETE_RVE_GEN_DIR)/rve_grid_clear.comp.spv \
                             $(CONCRETE_RVE_GEN_DIR)/rve_grid_insert.comp.spv \
                             $(CONCRETE_RVE_GEN_DIR)/rve_dilatation.comp.spv \
                             $(CONCRETE_RVE_GEN_DIR)/rve_itz_eval.comp.spv \
                             $(CONCRETE_RVE_GEN_DIR)/rve_binder_force.comp.spv \
                             $(CONCRETE_RVE_GEN_DIR)/rve_grain_step.comp.spv \
                             $(CONCRETE_RVE_GEN_DIR)/rve_integrate.comp.spv \
                             $(CONCRETE_RVE_GEN_DIR)/rve_reduce_boxes.comp.spv \
                             $(CONCRETE_RVE_GEN_DIR)/rve_reduce_global.comp.spv
CONCRETE_RVE_META_SPVS := $(CONCRETE_RVE_GEN_DIR)/rve_meta_grid_clear.comp.spv \
                          $(CONCRETE_RVE_GEN_DIR)/rve_meta_grid_insert.comp.spv \
                          $(CONCRETE_RVE_GEN_DIR)/rve_meta_nsa_cmp_engram.comp.spv \
                          $(CONCRETE_RVE_GEN_DIR)/rve_meta_dilatation.comp.spv \
                          $(CONCRETE_RVE_GEN_DIR)/rve_meta_itz_eval.comp.spv \
                          $(CONCRETE_RVE_GEN_DIR)/rve_meta_force.comp.spv \
                          $(CONCRETE_RVE_GEN_DIR)/rve_meta_grain_step.comp.spv \
                          $(CONCRETE_RVE_GEN_DIR)/rve_meta_integrate.comp.spv \
                          $(CONCRETE_RVE_GEN_DIR)/rve_meta_reduce_boxes.comp.spv \
                          $(CONCRETE_RVE_GEN_DIR)/rve_meta_reduce_global.comp.spv \
                          $(CONCRETE_RVE_GEN_DIR)/rve_meta_l2_macro.comp.spv
$(OBJ_DIR)/examples/concrete_rve/sim/rve_gpu.o: $(CONCRETE_RVE_COMPUTE_SPVS)
$(OBJ_DIR)/examples/concrete_rve/meta/rve_meta_gpu.o: $(CONCRETE_RVE_GEN_DIR)/rve_gen_seed.comp.spv $(CONCRETE_RVE_META_SPVS)
$(OBJ_DIR)/examples/concrete_rve/render/renderer.o: $(CONCRETE_RVE_GEN_DIR)/rve_grain.vert.spv \
                                                    $(CONCRETE_RVE_GEN_DIR)/rve_grain.frag.spv \
                                                    $(CONCRETE_RVE_GEN_DIR)/rve_binder.vert.spv \
                                                    $(CONCRETE_RVE_GEN_DIR)/rve_binder.frag.spv \
                                                    $(CONCRETE_RVE_GEN_DIR)/rve_box.vert.spv \
                                                    $(CONCRETE_RVE_GEN_DIR)/rve_box.frag.spv \
                                                    $(CONCRETE_RVE_GEN_DIR)/rve_ui.vert.spv \
                                                    $(CONCRETE_RVE_GEN_DIR)/rve_ui.frag.spv \
                                                    $(CONCRETE_RVE_GEN_DIR)/rve_text.vert.spv \
                                                    $(CONCRETE_RVE_GEN_DIR)/rve_text.frag.spv
$(OBJ_DIR)/examples/concrete_rve/render/font.o: examples/demo/text/face/bundled/InterVariable.ttf
$(OBJ_DIR)/src/chrome/gpu.o: $(GEN_DIR)/chrome.vert.spv $(GEN_DIR)/chrome.frag.spv
$(OBJ_DIR)/src/gpu/exec.o: $(GEN_DIR)/gpu_exec.comp.spv
$(OBJ_DIR)/src/backend/math/gpu/directory.o: $(GEN_DIR)/terrain_filter.comp.spv $(GEN_DIR)/terrain_cull.comp.spv
$(OBJ_DIR)/src/backend/terrain/survey/gpu_survey.o: $(GEN_DIR)/survey_mvs.comp.spv $(GEN_DIR)/survey_2dgs_cull.comp.spv $(GEN_DIR)/survey_2dgs.vert.spv $(GEN_DIR)/survey_2dgs.frag.spv
$(OBJ_DIR)/src/scene/gpu/pipelines.o: $(GEN_DIR)/scene_cull.comp.spv $(GEN_DIR)/scene_hiz.comp.spv $(GEN_DIR)/scene_visbuf.vert.spv $(GEN_DIR)/scene_visbuf.frag.spv $(GEN_DIR)/scene_visbuf_resolve.vert.spv $(GEN_DIR)/scene_visbuf_resolve.frag.spv $(GEN_DIR)/scene_meshlet.vert.spv $(GEN_DIR)/scene_meshlet.frag.spv $(GEN_DIR)/scene_shadow.vert.spv
$(OBJ_DIR)/src/lighting/gpu/lighting_gpu.o: $(GEN_DIR)/lighting_gbuf.comp.spv $(GEN_DIR)/lighting_hrc.comp.spv $(GEN_DIR)/lighting_ssilvb.comp.spv
$(OBJ_DIR)/src/lighting/gpu/ssr/ssr_resources.o: $(GEN_DIR)/lighting_hdr_mip.comp.spv $(GEN_DIR)/lighting_ssr.comp.spv
$(OBJ_DIR)/src/lighting/gpu/ibl.o: $(GEN_DIR)/lighting_ibl_brdf.comp.spv $(GEN_DIR)/lighting_ibl_env.comp.spv $(GEN_DIR)/lighting_ibl_sh.comp.spv
$(OBJ_DIR)/src/lighting/gpu/light_cull.o: $(GEN_DIR)/lighting_light_cull.comp.spv
$(OBJ_DIR)/src/physics/gpu/avbd_gpu.o: $(GEN_DIR)/physics_avbd.comp.spv
$(OBJ_DIR)/src/post/post.o: $(GEN_DIR)/post_bloom_down.comp.spv $(GEN_DIR)/post_exposure.comp.spv $(GEN_DIR)/post_bloom_up.comp.spv $(GEN_DIR)/plane.vert.spv $(GEN_DIR)/post_composite.frag.spv
$(OBJ_DIR)/src/gizmo/gizmo_gpu.o: $(GEN_DIR)/gizmo.vert.spv $(GEN_DIR)/gizmo.frag.spv

# Scoped Platform vs Hosted-Program Dependencies
XKB_CFLAGS    := $(shell pkg-config --cflags xkbcommon)
XKB_LIBS      := $(shell pkg-config --libs xkbcommon)
PNG_CFLAGS    := $(shell pkg-config --cflags libpng)
IMG_PKGS      := libpng libjpeg libwebp
IMG_CFLAGS    := $(shell pkg-config --cflags $(IMG_PKGS))
IMG_LIBS      := $(shell pkg-config --libs $(IMG_PKGS))
FT_CFLAGS     := $(shell pkg-config --cflags freetype2)
FT_LIBS       := $(shell pkg-config --libs freetype2)
DEMO_PKGS     := freetype2 harfbuzz fontconfig $(IMG_PKGS)
DEMO_INCLUDES := -Iexamples/demo/include -Iexamples/demo
DEMO_CFLAGS   := $(DEMO_INCLUDES) $(shell pkg-config --cflags $(DEMO_PKGS))
DEMO_LIBS     := $(shell pkg-config --libs $(DEMO_PKGS))
TEXT_LIBS     := $(DEMO_LIBS) $(XKB_LIBS)

EMBED_DIR    := $(GEN_DIR)
EXTRA_CFLAGS :=

# Compiler & Preprocessor Flags
CFLAGS ?= $(C23_FLAGS) -D_GNU_SOURCE -Wall -Wextra -Wunused-function -Werror=unused-function -Wmissing-declarations \
          $(OPT_FLAGS) $(HW_CFLAGS) $(INCLUDES) $(XKB_CFLAGS) \
          -ffunction-sections -fdata-sections \
          -DENGINE_VERSION_STR=\"$(FULL_VERSION)\" \
          -DENGINE_BUILD_MODE=\"$(MODE)\"

$(OBJ_DIR)/src/backend/%.o: EXTRA_CFLAGS := $(PNG_CFLAGS)
$(OBJ_DIR)/src/texture/%.o: EXTRA_CFLAGS := $(IMG_CFLAGS)
$(OBJ_DIR)/src/gold_app/%.o: EXTRA_CFLAGS := $(FT_CFLAGS) --embed-dir=examples/demo/text/face/bundled
$(OBJ_DIR)/src/gold_app/%.o: EMBED_DIR := $(GOLD_GEN_DIR)
$(OBJ_DIR)/src/gold_app/gold_ui.o: $(GOLD_GEN_DIR)/gold_ui.vert.spv $(GOLD_GEN_DIR)/gold_ui.frag.spv $(GOLD_GEN_DIR)/gold_text.vert.spv $(GOLD_GEN_DIR)/gold_text.frag.spv
$(OBJ_DIR)/src/gold_app/gold_cam3d.o: $(GOLD_GEN_DIR)/gold_prefix_sum.comp.spv
$(OBJ_DIR)/src/gold_app/gold_gpu_driven.o: $(GOLD_GEN_DIR)/gold_hiz.comp.spv $(GOLD_GEN_DIR)/gold_cull_compact.comp.spv $(GOLD_GEN_DIR)/gold_emit_indirect.comp.spv
$(OBJ_DIR)/src/gold_app/gold_font.o: examples/demo/text/face/bundled/InterVariable.ttf
$(OBJ_DIR)/examples/demo/%.o: EXTRA_CFLAGS := $(DEMO_CFLAGS)
$(OBJ_DIR)/examples/minimal/%.o: EMBED_DIR := $(MINIMAL_GEN_DIR)
$(OBJ_DIR)/examples/game/%.o: EXTRA_CFLAGS := -Iexamples/game
$(OBJ_DIR)/examples/game/%.o: EMBED_DIR := $(GAME_GEN_DIR)
$(OBJ_DIR)/examples/lapse/%.o: EXTRA_CFLAGS := -Iexamples/lapse $(FT_CFLAGS) --embed-dir=examples/demo/text/face/bundled
$(OBJ_DIR)/examples/lapse/%.o: EMBED_DIR := $(LAPSE_GEN_DIR)
$(OBJ_DIR)/examples/concrete/%.o: EXTRA_CFLAGS := -Iexamples/concrete -Iexamples $(FT_CFLAGS) --embed-dir=examples/demo/text/face/bundled
$(OBJ_DIR)/examples/concrete/%.o: EMBED_DIR := $(CONCRETE_GEN_DIR)
$(OBJ_DIR)/examples/aggregates/%.o: EXTRA_CFLAGS := -Iexamples/aggregates $(FT_CFLAGS) --embed-dir=examples/demo/text/face/bundled
$(OBJ_DIR)/examples/aggregates/%.o: EMBED_DIR := $(AGG_GEN_DIR)
$(OBJ_DIR)/examples/sand/%.o: EXTRA_CFLAGS := -Iexamples/sand $(FT_CFLAGS) --embed-dir=examples/demo/text/face/bundled
$(OBJ_DIR)/examples/sand/%.o: EMBED_DIR := $(SAND_GEN_DIR)
$(OBJ_DIR)/examples/granbox/%.o: EXTRA_CFLAGS := -Iexamples/granbox -Iexamples $(FT_CFLAGS) --embed-dir=examples/demo/text/face/bundled
$(OBJ_DIR)/examples/granbox/%.o: EMBED_DIR := $(GRANBOX_GEN_DIR)
$(OBJ_DIR)/examples/concrete_rve/%.o: EXTRA_CFLAGS := -Iexamples/concrete_rve -Iexamples $(FT_CFLAGS) --embed-dir=examples/demo/text/face/bundled
$(OBJ_DIR)/examples/concrete_rve/%.o: EMBED_DIR := $(CONCRETE_RVE_GEN_DIR)
$(OBJ_DIR)/examples/fluid_flip/%.o: EXTRA_CFLAGS := -Iexamples/fluid_flip $(FT_CFLAGS)
$(OBJ_DIR)/examples/fluid_flip/%.o: EMBED_DIR := $(FLUID_FLIP_GEN_DIR)
$(OBJ_DIR)/examples/gi_studio/%.o: EXTRA_CFLAGS := -Iexamples/gi_studio $(FT_CFLAGS)
$(OBJ_DIR)/examples/cinema_sanctuary/%.o: EXTRA_CFLAGS := -Iexamples/cinema_sanctuary $(FT_CFLAGS)
$(OBJ_DIR)/examples/cinema_sanctuary/%.o: EMBED_DIR := $(CINEMA_SANCTUARY_GEN_DIR)
$(OBJ_DIR)/examples/sim_net/%.o: EXTRA_CFLAGS := -Iexamples

# Linker Flags
LDFLAGS ?= -Wl,--gc-sections
ifeq ($(MODE),release)
    LDFLAGS += -flto=auto
endif

PLATFORM_LIBS :=
ifneq ($(VULKAN_LIB),)
    PLATFORM_LIBS += -lvulkan
else
    PLATFORM_LIBS += -lvulkan
endif
PLATFORM_LIBS += $(XKB_LIBS) -lm

MAIN_SRC      := main.c
ENGINE_SRCS   := $(filter-out src/gold_app/%,$(shell find src -name '*.c')) $(HW_GOLD_CPU_SRC)
GOLD_APP_SRCS := $(shell find src/gold_app -name '*.c') $(HW_GOLD_APP_SRC)
DEMO_SRCS     := $(shell find examples/demo -name '*.c')
MINIMAL_SRCS := $(shell find examples/minimal -name '*.c')
GAME_SRCS    := $(shell find examples/game -name '*.c')
LAPSE_SRCS    := $(shell find examples/lapse -name '*.c')
CONCRETE_SRCS := $(shell find examples/concrete -name '*.c')
AGG_SRCS      := $(shell find examples/aggregates -name '*.c')
SAND_SRCS     := $(shell find examples/sand -name '*.c')
GRANBOX_SRCS      := $(shell find examples/granbox -name '*.c')
CONCRETE_RVE_SRCS := $(shell find examples/concrete_rve -name '*.c')
FLUID_FLIP_SRCS       := $(shell find examples/fluid_flip -name '*.c')
GI_STUDIO_SRCS        := $(shell find examples/gi_studio -name '*.c')
CINEMA_SANCTUARY_SRCS := $(shell find examples/cinema_sanctuary -name '*.c')
SIM_NET_LIB_SRCS  := examples/sim_net/uring_io.c \
                     examples/sim_net/sim_codec.c \
                     examples/sim_net/sim_proto.c \
                     examples/sim_net/sim_client.c \
                     examples/sim_net/sim_server.c
SIM_SERVER_NET_SRCS := examples/sim_net/uring_io.c \
                       examples/sim_net/sim_codec.c \
                       examples/sim_net/sim_proto.c \
                       examples/sim_net/sim_server.c \
                       examples/sim_net/headless_vk.c
SIM_SERVER_MAIN_SRC := examples/sim_net/sim_server_main.c

MAIN_OBJ          := $(MAIN_SRC:%.c=$(OBJ_DIR)/%.o)
ENGINE_OBJS       := $(ENGINE_SRCS:%.c=$(OBJ_DIR)/%.o)
GOLD_APP_OBJS     := $(GOLD_APP_SRCS:%.c=$(OBJ_DIR)/%.o)
DEMO_OBJS         := $(DEMO_SRCS:%.c=$(OBJ_DIR)/%.o)
MINIMAL_OBJS      := $(MINIMAL_SRCS:%.c=$(OBJ_DIR)/%.o)
GAME_OBJS         := $(GAME_SRCS:%.c=$(OBJ_DIR)/%.o)
LAPSE_OBJS        := $(LAPSE_SRCS:%.c=$(OBJ_DIR)/%.o)
CONCRETE_OBJS     := $(CONCRETE_SRCS:%.c=$(OBJ_DIR)/%.o)
AGG_OBJS          := $(AGG_SRCS:%.c=$(OBJ_DIR)/%.o)
SAND_OBJS         := $(SAND_SRCS:%.c=$(OBJ_DIR)/%.o)
GRANBOX_OBJS      := $(GRANBOX_SRCS:%.c=$(OBJ_DIR)/%.o)
CONCRETE_RVE_OBJS := $(CONCRETE_RVE_SRCS:%.c=$(OBJ_DIR)/%.o)
FLUID_FLIP_OBJS       := $(FLUID_FLIP_SRCS:%.c=$(OBJ_DIR)/%.o)
GI_STUDIO_OBJS        := $(GI_STUDIO_SRCS:%.c=$(OBJ_DIR)/%.o)
CINEMA_SANCTUARY_OBJS := $(CINEMA_SANCTUARY_SRCS:%.c=$(OBJ_DIR)/%.o)
SIM_NET_LIB_OBJS  := $(SIM_NET_LIB_SRCS:%.c=$(OBJ_DIR)/%.o)
SIM_SERVER_NET_OBJS := $(SIM_SERVER_NET_SRCS:%.c=$(OBJ_DIR)/%.o)
SIM_SERVER_HEADLESS_OBJS := \
    $(SIM_SERVER_MAIN_SRC:%.c=$(OBJ_DIR)/%.o) \
    $(SIM_SERVER_NET_OBJS) \
    $(HW_GOLD_CPU_SRC:%.c=$(OBJ_DIR)/%.o) \
    $(HW_GOLD_APP_SRC:%.c=$(OBJ_DIR)/%.o) \
    $(OBJ_DIR)/examples/granbox/gpu/archetypes.o \
    $(OBJ_DIR)/examples/granbox/gpu/box_sim.o \
    $(OBJ_DIR)/examples/granbox/gpu/gran_net_backend.o \
    $(OBJ_DIR)/examples/concrete/mesostructure/materials.o \
    $(OBJ_DIR)/examples/concrete/mesostructure/gravel_gen.o \
    $(OBJ_DIR)/examples/concrete/mesostructure/sand_matrix.o \
    $(OBJ_DIR)/examples/concrete/sim/concrete_engram.o \
    $(OBJ_DIR)/examples/concrete/sim/gpu_sim.o \
    $(OBJ_DIR)/examples/concrete/sim/concrete_net_backend.o \
    $(OBJ_DIR)/examples/concrete_rve/sim/rve_meso.o \
    $(OBJ_DIR)/examples/concrete_rve/sim/rve_gpu.o \
    $(OBJ_DIR)/examples/concrete_rve/sim/rve_net_backend.o
OBJS              := $(MAIN_OBJ) $(ENGINE_OBJS) $(DEMO_OBJS)
ALL_SRCS          := $(MAIN_SRC) $(ENGINE_SRCS) $(GOLD_APP_SRCS) $(DEMO_SRCS) $(MINIMAL_SRCS) $(GAME_SRCS) $(LAPSE_SRCS) $(CONCRETE_SRCS) $(AGG_SRCS) $(SAND_SRCS) $(GRANBOX_SRCS) $(CONCRETE_RVE_SRCS) $(FLUID_FLIP_SRCS) $(GI_STUDIO_SRCS) $(CINEMA_SANCTUARY_SRCS) $(SIM_NET_LIB_SRCS) examples/sim_net/headless_vk.c $(SIM_SERVER_MAIN_SRC)
DEPS         := $(ALL_SRCS:%.c=$(DEP_DIR)/%.d)

all: $(TARGET) $(MINIMAL_TARGET)

iris-xe:
	@$(MAKE) HW_TARGET=iris_xe all

release-iris-xe:
	@$(MAKE) MODE=release HW_TARGET=iris_xe all

test-iris-xe:
	@$(MAKE) HW_TARGET=iris_xe test

test-gold: $(CONFIG_MK) $(GOLD_SPVS)
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) --embed-dir=$(GOLD_GEN_DIR) -I$(GOLD_GEN_DIR) -o $(BUILD_DIR)/test_gold tests/test_gold.c \
		$(HW_GOLD_CPU_SRC) $(HW_GOLD_APP_SRC) \
		src/gold_app/gold_cam3d.c src/gold_app/gold_engram.c \
		src/vulkan/core/core.c src/vulkan/core/instance.c src/vulkan/core/types.c \
		src/vulkan/device/device.c src/vulkan/memory/memory.c src/vulkan/memory/bda.c \
		src/vulkan/pipe/pipe.c -lvulkan -lm
	./$(BUILD_DIR)/test_gold

test-gold-iris-xe:
	@$(MAKE) MODE=release HW_TARGET=iris_xe test-gold

minimal: $(MINIMAL_TARGET)

game: $(GAME_TARGET)

game-release:
	@$(MAKE) MODE=release game

lapse: $(LAPSE_TARGET)

lapse-release:
	@$(MAKE) MODE=release lapse

concrete: $(CONCRETE_TARGET)

concrete-release:
	@$(MAKE) MODE=release concrete

aggregates: $(AGG_TARGET)

aggregates-release:
	@$(MAKE) MODE=release aggregates

sand: $(SAND_TARGET)

sand-release:
	@$(MAKE) MODE=release sand

granbox: $(GRANBOX_TARGET)

granbox-release:
	@$(MAKE) MODE=release granbox

concrete_rve: $(CONCRETE_RVE_TARGET)

concrete_rve-release:
	@$(MAKE) MODE=release concrete_rve

sim_server: $(SIM_SERVER_TARGET)

sim_server-release:
	@$(MAKE) MODE=release sim_server

fluid_flip: $(FLUID_FLIP_TARGET)

fluid_flip-release:
	@$(MAKE) MODE=release fluid_flip

gi_studio: $(GI_STUDIO_TARGET)

gi_studio-release:
	@$(MAKE) MODE=release gi_studio

cinema_sanctuary: $(CINEMA_SANCTUARY_TARGET)

cinema_sanctuary-release:
	@$(MAKE) MODE=release cinema_sanctuary

all-targets: $(TARGET) $(MINIMAL_TARGET) $(GAME_TARGET) $(LAPSE_TARGET) $(CONCRETE_TARGET) $(AGG_TARGET) $(SAND_TARGET) $(GRANBOX_TARGET) $(CONCRETE_RVE_TARGET) $(SIM_SERVER_TARGET) $(FLUID_FLIP_TARGET) $(GI_STUDIO_TARGET) $(CINEMA_SANCTUARY_TARGET) $(BENCH_DEEPSEEK_TARGET)

all-targets-iris-xe:
	@$(MAKE) MODE=release HW_TARGET=iris_xe all-targets

colab-bundle:
	@./scripts/package_colab_server.sh build/sim_server_colab.tar.gz

bench_deepseek_physics: $(BENCH_DEEPSEEK_TARGET)

bench_deepseek_physics-release:
	@$(MAKE) MODE=release bench_deepseek_physics

$(LIB_ENGINE): $(ENGINE_OBJS)
	@mkdir -p $(dir $@)
	@rm -f $@
	$(AR) rcs $@ $(ENGINE_OBJS)

$(LIB_GOLD_APP): $(GOLD_APP_OBJS)
	@mkdir -p $(dir $@)
	@rm -f $@
	$(AR) rcs $@ $(GOLD_APP_OBJS)

$(TARGET): $(OBJS)
	@mkdir -p $(BIN_DIR)
	@if ! $(CC) $(CFLAGS) -o $@ $(OBJS) $(LDFLAGS) $(PLATFORM_LIBS) $(DEMO_LIBS) -Wl,--print-gc-sections > $(BUILD_DIR)/link.log 2>&1; then \
		cat $(BUILD_DIR)/link.log >&2; \
		exit 1; \
	fi
	@dead=$$(grep -E "removing unused section '\.text\.[^']*' in file '.*(src/vulkan|src/frame|src/ring|src/wayland|src/input|src/chrome|src/system|src/backend|src/scene|src/lighting|src/physics|src/graph|src/post|src/ecs|src/gizmo|src/texture|src/gltf|src/gpu|src/engine)" $(BUILD_DIR)/link.log || true); \
	if [ -n "$$dead" ]; then \
		echo -e "\033[0;31m[Link Error] Dead/hallucinated functions detected:\033[0m" >&2; \
		echo "$$dead" >&2; rm -f $@; exit 1; \
	fi
ifneq ($(NATIVE),1)
	objcopy --remove-section .note.gnu.property $@
endif

$(MINIMAL_TARGET): $(MAIN_OBJ) $(MINIMAL_OBJS) $(LIB_ENGINE)
	@mkdir -p $(BIN_DIR)
	$(CC) $(CFLAGS) -o $@ $(MAIN_OBJ) $(MINIMAL_OBJS) $(LIB_ENGINE) $(LDFLAGS) $(PLATFORM_LIBS)
ifneq ($(NATIVE),1)
	objcopy --remove-section .note.gnu.property $@
endif

$(GAME_TARGET): $(MAIN_OBJ) $(GAME_OBJS) $(LIB_ENGINE)
	@mkdir -p $(BIN_DIR)
	$(CC) $(CFLAGS) -o $@ $(MAIN_OBJ) $(GAME_OBJS) $(LIB_ENGINE) $(LDFLAGS) $(PLATFORM_LIBS) $(IMG_LIBS)
ifneq ($(NATIVE),1)
	objcopy --remove-section .note.gnu.property $@
endif

$(LAPSE_TARGET): $(MAIN_OBJ) $(LAPSE_OBJS) $(LIB_ENGINE)
	@mkdir -p $(BIN_DIR)
	$(CC) $(CFLAGS) -o $@ $(MAIN_OBJ) $(LAPSE_OBJS) $(LIB_ENGINE) $(LDFLAGS) $(PLATFORM_LIBS) $(FT_LIBS)
ifneq ($(NATIVE),1)
	objcopy --remove-section .note.gnu.property $@
endif

$(CONCRETE_TARGET): $(MAIN_OBJ) $(CONCRETE_OBJS) $(SIM_NET_LIB_OBJS) $(HW_GOLD_APP_SRC:%.c=$(OBJ_DIR)/%.o) $(LIB_ENGINE)
	@mkdir -p $(BIN_DIR)
	$(CC) $(CFLAGS) -o $@ $(MAIN_OBJ) $(CONCRETE_OBJS) $(SIM_NET_LIB_OBJS) $(HW_GOLD_APP_SRC:%.c=$(OBJ_DIR)/%.o) $(LIB_ENGINE) $(LDFLAGS) $(PLATFORM_LIBS) $(FT_LIBS)
ifneq ($(NATIVE),1)
	objcopy --remove-section .note.gnu.property $@
endif

$(AGG_TARGET): $(MAIN_OBJ) $(AGG_OBJS) $(LIB_ENGINE)
	@mkdir -p $(BIN_DIR)
	$(CC) $(CFLAGS) -o $@ $(MAIN_OBJ) $(AGG_OBJS) $(LIB_ENGINE) $(LDFLAGS) $(PLATFORM_LIBS) $(FT_LIBS)
ifneq ($(NATIVE),1)
	objcopy --remove-section .note.gnu.property $@
endif

$(SAND_TARGET): $(MAIN_OBJ) $(SAND_OBJS) $(LIB_ENGINE)
	@mkdir -p $(BIN_DIR)
	$(CC) $(CFLAGS) -o $@ $(MAIN_OBJ) $(SAND_OBJS) $(LIB_ENGINE) $(LDFLAGS) $(PLATFORM_LIBS) $(FT_LIBS)
ifneq ($(NATIVE),1)
	objcopy --remove-section .note.gnu.property $@
endif

$(GRANBOX_TARGET): $(MAIN_OBJ) $(GRANBOX_OBJS) $(SIM_NET_LIB_OBJS) $(HW_GOLD_APP_SRC:%.c=$(OBJ_DIR)/%.o) $(LIB_ENGINE)
	@mkdir -p $(BIN_DIR)
	$(CC) $(CFLAGS) -o $@ $(MAIN_OBJ) $(GRANBOX_OBJS) $(SIM_NET_LIB_OBJS) $(HW_GOLD_APP_SRC:%.c=$(OBJ_DIR)/%.o) $(LIB_ENGINE) $(LDFLAGS) $(PLATFORM_LIBS) $(FT_LIBS)
ifneq ($(NATIVE),1)
	objcopy --remove-section .note.gnu.property $@
endif

$(CONCRETE_RVE_TARGET): $(MAIN_OBJ) $(CONCRETE_RVE_OBJS) $(SIM_NET_LIB_OBJS) $(HW_GOLD_APP_SRC:%.c=$(OBJ_DIR)/%.o) $(LIB_ENGINE)
	@mkdir -p $(BIN_DIR)
	$(CC) $(CFLAGS) -o $@ $(MAIN_OBJ) $(CONCRETE_RVE_OBJS) $(SIM_NET_LIB_OBJS) $(HW_GOLD_APP_SRC:%.c=$(OBJ_DIR)/%.o) $(LIB_ENGINE) $(LDFLAGS) $(PLATFORM_LIBS) $(FT_LIBS)
ifneq ($(NATIVE),1)
	objcopy --remove-section .note.gnu.property $@
endif

$(SIM_SERVER_TARGET): $(SIM_SERVER_HEADLESS_OBJS)
	@mkdir -p $(BIN_DIR)
	$(CC) $(CFLAGS) -o $@ $(SIM_SERVER_HEADLESS_OBJS) $(LDFLAGS) -lvulkan -lm
ifneq ($(NATIVE),1)
	objcopy --remove-section .note.gnu.property $@
endif

$(FLUID_FLIP_TARGET): $(MAIN_OBJ) $(FLUID_FLIP_OBJS) $(LIB_GOLD_APP) $(LIB_ENGINE)
	@mkdir -p $(BIN_DIR)
	$(CC) $(CFLAGS) -o $@ $(MAIN_OBJ) $(FLUID_FLIP_OBJS) $(LIB_GOLD_APP) $(LIB_ENGINE) $(LDFLAGS) $(PLATFORM_LIBS) $(FT_LIBS)
ifneq ($(NATIVE),1)
	objcopy --remove-section .note.gnu.property $@
endif

$(GI_STUDIO_TARGET): $(MAIN_OBJ) $(GI_STUDIO_OBJS) $(LIB_GOLD_APP) $(LIB_ENGINE)
	@mkdir -p $(BIN_DIR)
	$(CC) $(CFLAGS) -o $@ $(MAIN_OBJ) $(GI_STUDIO_OBJS) $(LIB_GOLD_APP) $(LIB_ENGINE) $(LDFLAGS) $(PLATFORM_LIBS) $(FT_LIBS) $(IMG_LIBS)
ifneq ($(NATIVE),1)
	objcopy --remove-section .note.gnu.property $@
endif

$(CINEMA_SANCTUARY_TARGET): $(MAIN_OBJ) $(CINEMA_SANCTUARY_OBJS) $(LIB_GOLD_APP) $(LIB_ENGINE)
	@mkdir -p $(BIN_DIR)
	$(CC) $(CFLAGS) -o $@ $(MAIN_OBJ) $(CINEMA_SANCTUARY_OBJS) $(LIB_GOLD_APP) $(LIB_ENGINE) $(LDFLAGS) $(PLATFORM_LIBS) $(FT_LIBS)
ifneq ($(NATIVE),1)
	objcopy --remove-section .note.gnu.property $@
endif

$(BENCH_DEEPSEEK_TARGET): tests/bench_deepseek_physics.c $(CONFIG_MK) $(GRANBOX_TARGET) $(CONCRETE_TARGET) $(CONCRETE_RVE_TARGET)
	@mkdir -p $(BIN_DIR)
	$(CC) $(CFLAGS) -o $@ tests/bench_deepseek_physics.c $(LDFLAGS) -lm

$(OBJ_DIR)/%.o: %.c $(CONFIG_MK) VERSION
	@mkdir -p $(dir $@) $(dir $(DEP_DIR)/$*.d)
	$(CC) $(CFLAGS) $(EXTRA_CFLAGS) --embed-dir=$(EMBED_DIR) -I$(EMBED_DIR) -MMD -MP -MF $(DEP_DIR)/$*.d -c $< -o $@

-include $(DEPS)

debug:
	@$(MAKE) MODE=debug all

release:
	@$(MAKE) MODE=release all

run: debug
	@echo -e "\033[0;32m==> Running Debug Engine...\033[0m"
	@./build/debug/bin/engine

run-release: release
	@echo -e "\033[0;32m==> Running Release Engine...\033[0m"
	@./build/release/bin/engine

run-minimal: debug
	@echo -e "\033[0;32m==> Running Debug Minimal App...\033[0m"
	@./build/debug/bin/minimal

run-game: game-release
	@echo -e "\033[0;32m==> Running Release Third-Person Action Game...\033[0m"
	@./build/release/bin/game

run-lapse: lapse-release
	@echo -e "\033[0;32m==> Running Mars 418: The Quiet Earth (2D Lapse Game)...\033[0m"
	@./build/release/bin/lapse

run-concrete: concrete-release
	@echo -e "\033[0;32m==> Running 3D Sliceable Concrete Elastodynamics Simulator (OSB-PD)...\033[0m"
	@./build/release/bin/concrete

run-aggregates: aggregates-release
	@echo -e "\033[0;32m==> Running 100% GPU 3D Coarse Aggregate Shape Generator (10 Real Shapes)...\033[0m"
	@./build/release/bin/aggregates

run-sand: sand-release
	@echo -e "\033[0;32m==> Running 100% GPU 3D Sand Grain Shape Generator (10 Real Morphologies)...\033[0m"
	@./build/release/bin/sand

run-granbox: granbox-release
	@echo -e "\033[0;32m==> Running 100% GPU Real-Shape Polyhedral Granular Packing Box (80 Coarse + 420 Sand)...\033[0m"
	@./build/release/bin/granbox

run-concrete_rve: concrete_rve-release
	@echo -e "\033[0;32m==> Running Multi-Scale Concrete RVE Protocol Simulator...\033[0m"
	@./build/release/bin/concrete_rve

run-sim_server: sim_server-release
	@echo -e "\033[0;32m==> Running Headless Vulkan 1.4 Remote Physics Compute Server (Raw io_uring)...\033[0m"
	@./build/release/bin/sim_server

run-fluid_flip: fluid_flip-release
	@echo -e "\033[0;32m==> Running 100% GPU 3D Position-Based Fluid Wave Tank (Gold Wave16 PBF)...\033[0m"
	@./build/release/bin/fluid_flip

run-gi_studio: gi_studio-release
	@echo -e "\033[0;32m==> Running GI Studio (Interactive Cinema GI, SSR & Material Lab)...\033[0m"
	@./build/release/bin/gi_studio

run-cinema_sanctuary: cinema_sanctuary-release
	@echo -e "\033[0;32m==> Running Cinema Sanctuary (Tier 3 Submerged Stairwell + VolRays + Bokeh DoF)...\033[0m"
	@./build/release/bin/cinema_sanctuary

release-patch:
	@./scripts/bump_version.sh patch
	@$(MAKE) MODE=release all

release-minor:
	@./scripts/bump_version.sh minor
	@$(MAKE) MODE=release all

release-major:
	@./scripts/bump_version.sh major
	@$(MAKE) MODE=release all

info: $(CONFIG_MK)
	@echo -e "\033[0;34m=== Engine Build Configuration ===\033[0m"
	@echo "  Target Binary:     $(TARGET)"
	@echo "  Active Mode:       $(MODE)"
	@echo "  Hardware Target:   $(HW_TARGET) ($(HW_ARCH_FLAG))"
	@echo "  Build Directory:   $(BUILD_DIR)"
	@echo "  Base SemVer:       $(BASE_VERSION)"
	@echo "  Full Version:      $(FULL_VERSION)"
	@echo "  Compiler:          $(CC) ($(C23_FLAGS))"
	@echo "  Kernel Version:    $(KERNEL_VERSION)"
	@echo "  Vulkan Header:     $(VULKAN_HEADER) (v$(VULKAN_VERSION))"
	@echo "  Vulkan Library:    $(VULKAN_LIB)"
	@echo "  Wayland Protocols: $(WAYLAND_PROTOCOLS_VERSION) ($(WAYLAND_PROTOCOLS_DIR))"
	@echo "  Shader Compiler:   $(SLANGC) (Native Slang 2026 / SPIR-V 1.6)"
	@echo -e "\033[0;34m==================================\033[0m"

help:
	@echo -e "\033[0;36mModular C23 Engine - Build Commands:\033[0m"
	@echo ""
	@echo -e "  \033[1mBuild & Hardware-Aware Profiles:\033[0m"
	@echo "    make                         Build debug engine + minimal (HW_TARGET=generic)"
	@echo "    make debug                   Explicit alias for make"
	@echo "    make release                 Portable release engine + minimal (-O3 -flto=auto -DNDEBUG, x86-64)"
	@echo "    make iris-xe                 Debug build using hw/iris_xe/ (Tiger Lake AVX-512 + Iris Xe Wave16)"
	@echo "    make release-iris-xe         Release LTO build using hw/iris_xe/ into build/release-iris_xe/"
	@echo "    make all-targets             Build all 13 binaries for HW_TARGET=generic"
	@echo "    make all-targets-iris-xe     Build all 13 release binaries for HW_TARGET=iris_xe"
	@echo "    make release NATIVE=1        Release with -march=native (do not copy to other PCs)"
	@echo "    make release ARCH=x86-64-v3  Release with an explicit -march"
	@echo "    make minimal                 Build standalone minimal EngineApp binary against libengine.a"
	@echo ""
	@echo -e "  \033[1mRun Targets:\033[0m"
	@echo "    make run                     Build and execute debug engine"
	@echo "    make run-release             Build and execute release engine"
	@echo "    make run-minimal             Build and execute debug minimal binary"
	@echo "    make run-cinema_sanctuary    Build and execute Tier 3 Cinema Sanctuary (VolRays + Bokeh DoF + Snell Water)"
	@echo "    make run-game                Build and execute Golden-Hour Temple Courtyard action game"
	@echo "    make run-lapse               Build and execute Mars 418: The Quiet Earth (2D card game)"
	@echo "    make run-fluid_flip          Build and execute 100% GPU 3D PBF fluid wave tank (Gold Wave16)"
	@echo "    make run-gi_studio           Build and execute GI Studio (Cinema GI, SSR & Material Lab)"
	@echo "    make run-concrete            Build and execute 3D sliceable concrete elastodynamics simulator"
	@echo "    make run-aggregates          Build and execute 100% GPU 3D coarse aggregate shape generator"
	@echo "    make run-sand                Build and execute 100% GPU 3D sand grain shape generator"
	@echo "    make run-granbox             Build and execute 100% GPU polyhedral granular packing box"
	@echo "    make run-concrete_rve        Build and execute multi-scale concrete RVE simulator"
	@echo "    make run-sim_server          Build and execute pure-io_uring remote physics compute server"
	@echo ""
	@echo -e "  \033[1mTests:\033[0m"
	@echo "    make test                    Build and run all 38 automated unit, GPU, network & truth tests"
	@echo "    make test-gold               Run Gold Functions CPU + GPU prefix-sum parity & benchmark suite"
	@echo "    make test-gold-iris-xe       Run Gold Functions suite under HW_TARGET=iris_xe"
	@echo "    make test-iris-xe            Run full test suite under HW_TARGET=iris_xe"
	@echo ""
	@echo -e "  \033[1mCleanup & Cache:\033[0m"
	@echo "    make clean                   Remove build/ directory (preserves prerequisite cache)"
	@echo "    make clear                   Alias for make clean"
	@echo "    make recheck                 Re-run environment probing & refresh .dependencies/"
	@echo "    make distclean               Remove build/ AND .dependencies/ cache"
	@echo ""
	@echo -e "  \033[1mRelease Bumping (GitHub):\033[0m"
	@echo "    make release-patch           Increment patch (0.0.1), tag git, and compile release"
	@echo "    make release-minor           Increment minor (0.1.0), tag git, and compile release"
	@echo "    make release-major           Increment major (1.0.0), tag git, and compile release"
	@echo ""
	@echo -e "  \033[1mDiagnostics:\033[0m"
	@echo "    make info                    Print current build settings, paths, and toolchains"
	@echo "    make help                    Print this guide"

clean:
	@echo "Cleaning build outputs..."
	@rm -rf build
	@echo "Build directory cleared."

clear: clean

recheck:
	rm -rf $(DEPS_CACHE_DIR)
	@$(MAKE) $(CONFIG_MK)

distclean: clean
	rm -rf $(DEPS_CACHE_DIR)

test: $(CONFIG_MK) $(GEN_DIR)/gpu_exec.comp.spv $(GOLD_SPVS) $(FLUID_FLIP_COMPUTE_SPVS) $(GRANBOX_COMPUTE_SPVS) $(CONCRETE_COMPUTE_SPVS) $(CONCRETE_RVE_COMPUTE_SPVS) $(CONCRETE_RVE_META_SPVS) $(SIM_SERVER_TARGET) $(BENCH_DEEPSEEK_TARGET)
	@mkdir -p build
	$(CC) $(CFLAGS) -o build/test_handles tests/test_handles.c
	./build/test_handles
	$(CC) $(CFLAGS) -o build/test_clock tests/test_clock.c src/frame/clock/clock.c
	./build/test_clock
	$(CC) $(CFLAGS) $(DEMO_CFLAGS) -o build/test_world tests/test_world.c examples/demo/world/table.c examples/demo/world/spin.c src/ecs/ecs.c src/ecs/transform.c $(HW_GOLD_CPU_SRC) -lm
	./build/test_world
	$(CC) $(CFLAGS) $(DEMO_CFLAGS) -o build/test_motion tests/test_motion.c examples/demo/world/motion.c examples/demo/world/fillet.c src/physics/math/avbd_math.c -lm
	./build/test_motion
	$(CC) $(CFLAGS) $(DEMO_CFLAGS) -o build/test_policy tests/test_policy.c examples/demo/world/policy.c
	./build/test_policy
	$(CC) $(CFLAGS) $(DEMO_CFLAGS) -o build/test_sheet tests/test_sheet.c examples/demo/world/sheet.c src/physics/math/avbd_math.c -lm
	./build/test_sheet
	$(CC) $(CFLAGS) $(DEMO_CFLAGS) -o build/test_text tests/test_text.c \
		examples/demo/text/face/face.c examples/demo/text/shape/shape.c \
		examples/demo/text/place/place.c $(TEXT_LIBS) -lm
	./build/test_text
	$(CC) $(CFLAGS) -o build/test_bda tests/test_bda.c -lvulkan
	./build/test_bda
	$(CC) $(CFLAGS) $(PNG_CFLAGS) -o build/test_backend tests/test_backend.c \
		$(shell find src/ring src/system -name '*.c') \
		$(HW_GOLD_CPU_SRC) \
		src/backend/math/pointer/relptr2d.c \
		src/backend/core/cell/dispatch.c \
		src/backend/terrain/storage/synth_besparmak.c \
		src/backend/terrain/storage/pack_io.c \
		src/backend/terrain/stream/lod_select.c \
		src/backend/terrain/survey/camera_model.c \
		src/backend/terrain/survey/mvs_fusion.c \
		src/backend/terrain/survey/manifest_io.c \
		src/backend/terrain/survey/surfel_2dgs.c \
		-lpng16 -lm
	./build/test_backend
	$(CC) $(CFLAGS) -o build/test_scene tests/test_scene.c \
		src/scene/meshlet/quantize.c \
		src/scene/meshlet/builder.c \
		src/scene/meshlet/stream_pack.c \
		$(HW_GOLD_CPU_SRC) \
		-lm
	./build/test_scene
	$(CC) $(CFLAGS) -o build/test_geom tests/test_geom.c \
		$(shell find src/scene/geom -name '*.c') \
		-lm
	./build/test_geom
	$(CC) $(CFLAGS) -o build/test_lighting tests/test_lighting.c \
		src/lighting/math/lighting_math.c \
		src/lighting/tier/tier.c \
		$(HW_GOLD_CPU_SRC) \
		-lm
	./build/test_lighting
	$(CC) $(CFLAGS) -o build/test_physics tests/test_physics.c \
		src/physics/math/avbd_math.c \
		-lm
	./build/test_physics
	$(CC) $(CFLAGS) -o build/test_graph tests/test_graph.c \
		src/graph/graph.c \
		src/vulkan/core/types.c \
		$(LDFLAGS) -lvulkan
	./build/test_graph
	$(CC) $(CFLAGS) -o build/test_ecs tests/test_ecs.c \
		src/ecs/ecs.c \
		src/ecs/transform.c \
		$(HW_GOLD_CPU_SRC) \
		-lm
	./build/test_ecs
	$(CC) $(CFLAGS) -o build/test_gizmo tests/test_gizmo.c \
		src/gizmo/gizmo_math.c \
		src/ecs/ecs.c \
		src/ecs/transform.c \
		$(HW_GOLD_CPU_SRC) \
		-lm
	./build/test_gizmo
	$(CC) $(CFLAGS) $(IMG_CFLAGS) -o build/test_texture tests/test_texture.c \
		src/texture/decode.c \
		$(IMG_LIBS) -lm
	./build/test_texture
	$(CC) $(CFLAGS) -o build/test_relief tests/test_relief.c \
		$(shell find src/texture/relief -name '*.c') \
		-lm
	./build/test_relief
	$(CC) $(CFLAGS) -Iexamples/lapse -o build/test_lapse tests/test_lapse.c \
		$(shell find examples/lapse/data examples/lapse/sim -name '*.c') \
		-lm
	./build/test_lapse
	$(CC) $(CFLAGS) -Iexamples/concrete -o build/test_concrete tests/test_concrete.c \
		$(shell find examples/concrete/mesostructure -name '*.c') \
		-lm
	./build/test_concrete
	$(CC) $(CFLAGS) -Iexamples/aggregates -o build/test_aggregates tests/test_aggregates.c \
		examples/aggregates/gpu/archetypes.c \
		-lm
	./build/test_aggregates
	$(CC) $(CFLAGS) -Iexamples/sand -o build/test_sand tests/test_sand.c \
		examples/sand/gpu/archetypes.c \
		-lm
	./build/test_sand
	$(CC) $(CFLAGS) -Iexamples/granbox -o build/test_granbox tests/test_granbox.c \
		examples/granbox/gpu/archetypes.c \
		-lm
	./build/test_granbox
	$(CC) $(CFLAGS) -Iexamples/granbox --embed-dir=$(GRANBOX_GEN_DIR) -I$(GRANBOX_GEN_DIR) \
		-o build/test_granbox_deepseek tests/test_granbox_deepseek.c \
		examples/granbox/gpu/archetypes.c \
		examples/granbox/gpu/box_sim.c \
		src/vulkan/core/core.c src/vulkan/core/instance.c src/vulkan/core/types.c \
		src/vulkan/device/device.c src/vulkan/memory/memory.c src/vulkan/memory/bda.c \
		src/vulkan/pipe/pipe.c $(HW_GOLD_CPU_SRC) \
		-lvulkan -lm
	./build/test_granbox_deepseek
	$(CC) $(CFLAGS) -Iexamples/concrete_rve --embed-dir=$(CONCRETE_RVE_GEN_DIR) -I$(CONCRETE_RVE_GEN_DIR) \
		-o build/test_concrete_rve tests/test_concrete_rve.c \
		examples/concrete_rve/sim/rve_meso.c \
		examples/concrete_rve/sim/rve_exact.c \
		examples/concrete_rve/sim/rve_export.c \
		examples/concrete_rve/sim/rve_gpu.c \
		src/vulkan/core/core.c src/vulkan/core/instance.c src/vulkan/core/types.c \
		src/vulkan/device/device.c src/vulkan/memory/memory.c src/vulkan/memory/bda.c \
		src/vulkan/pipe/pipe.c $(HW_GOLD_CPU_SRC) \
		-lvulkan -lm
	./build/test_concrete_rve
	$(CC) $(CFLAGS) -Iexamples/concrete -Iexamples/concrete_rve \
		--embed-dir=$(CONCRETE_GEN_DIR) -I$(CONCRETE_GEN_DIR) \
		--embed-dir=$(CONCRETE_RVE_GEN_DIR) -I$(CONCRETE_RVE_GEN_DIR) \
		-o build/test_concrete_deepseek tests/test_concrete_deepseek.c \
		$(shell find examples/concrete/mesostructure -name '*.c') \
		examples/concrete/sim/concrete_engram.c \
		examples/concrete/sim/gpu_sim.c \
		examples/concrete_rve/sim/rve_meso.c \
		examples/concrete_rve/sim/rve_export.c \
		examples/concrete_rve/sim/rve_gpu.c \
		examples/concrete_rve/meta/rve_engram.c \
		examples/concrete_rve/meta/rve_meta_gpu.c \
		src/vulkan/core/core.c src/vulkan/core/instance.c src/vulkan/core/types.c \
		src/vulkan/device/device.c src/vulkan/memory/memory.c src/vulkan/memory/bda.c \
		src/vulkan/pipe/pipe.c $(HW_GOLD_CPU_SRC) \
		-lvulkan -lm
	./build/test_concrete_deepseek
	$(CC) $(CFLAGS) -Iexamples -Iexamples/granbox -Iexamples/concrete -Iexamples/concrete_rve \
		-o build/test_sim_net tests/test_sim_net.c \
		examples/sim_net/uring_io.c \
		examples/sim_net/sim_codec.c \
		examples/sim_net/sim_proto.c \
		examples/sim_net/sim_client.c \
		src/vulkan/core/core.c src/vulkan/core/instance.c src/vulkan/core/types.c \
		src/vulkan/device/device.c src/vulkan/memory/memory.c src/vulkan/memory/bda.c \
		src/vulkan/pipe/pipe.c $(HW_GOLD_CPU_SRC) $(HW_GOLD_APP_SRC) \
		-lvulkan -lm
	./build/test_sim_net $(SIM_SERVER_TARGET)
	$(CC) $(CFLAGS) $(IMG_CFLAGS) -o build/test_gltf tests/test_gltf.c \
		src/gltf/json.c \
		src/gltf/blend.c \
		src/gltf/geom.c \
		src/gltf/gltf.c \
		src/texture/decode.c \
		src/ecs/ecs.c \
		src/ecs/transform.c \
		src/scene/meshlet/quantize.c \
		src/scene/meshlet/builder.c \
		$(HW_GOLD_CPU_SRC) \
		$(IMG_LIBS) -lm
	./build/test_gltf
	$(CC) $(CFLAGS) -o build/test_ring_dispatch tests/test_ring_dispatch.c \
		$(shell find src/ring src/system -name '*.c') $(HW_GOLD_CPU_SRC) -lm
	./build/test_ring_dispatch
	$(CC) $(CFLAGS) -o build/test_wayland_wire tests/test_wayland_wire.c \
		$(shell find src/wayland src/ring src/system -name '*.c') $(HW_GOLD_CPU_SRC) -lm
	./build/test_wayland_wire
	$(CC) $(CFLAGS) -o build/test_failure_paths tests/test_failure_paths.c \
		src/vulkan/core/types.c \
		src/vulkan/device/device.c \
		$(LDFLAGS) -lvulkan
	./build/test_failure_paths
	$(CC) $(CFLAGS) --embed-dir=$(GEN_DIR) -o build/test_gpu_exec tests/test_gpu_exec.c
	./build/test_gpu_exec
	$(CC) $(CFLAGS) -o build/test_runtime3d tests/test_runtime3d.c src/engine/runtime3d_util.c -lm
	./build/test_runtime3d
	$(CC) $(CFLAGS) --embed-dir=$(GOLD_GEN_DIR) -I$(GOLD_GEN_DIR) -o build/test_gold tests/test_gold.c \
		$(HW_GOLD_CPU_SRC) $(HW_GOLD_APP_SRC) \
		src/gold_app/gold_cam3d.c src/gold_app/gold_engram.c \
		src/vulkan/core/core.c src/vulkan/core/instance.c src/vulkan/core/types.c \
		src/vulkan/device/device.c src/vulkan/memory/memory.c src/vulkan/memory/bda.c \
		src/vulkan/pipe/pipe.c -lvulkan -lm
	./build/test_gold
	$(CC) $(CFLAGS) -Iexamples/fluid_flip --embed-dir=$(FLUID_FLIP_GEN_DIR) -I$(FLUID_FLIP_GEN_DIR) \
		--embed-dir=$(GOLD_GEN_DIR) -I$(GOLD_GEN_DIR) -o build/test_fluid_flip tests/test_fluid_flip.c \
		examples/fluid_flip/gpu/pbf_sim.c \
		src/gold_app/gold_cam3d.c \
		src/vulkan/core/core.c src/vulkan/core/instance.c src/vulkan/core/types.c \
		src/vulkan/device/device.c src/vulkan/memory/memory.c src/vulkan/memory/bda.c \
		src/vulkan/pipe/pipe.c $(HW_GOLD_CPU_SRC) -lvulkan -lm
	./build/test_fluid_flip
	$(CC) $(CFLAGS) -Iexamples/gi_studio -o build/test_gi_studio tests/test_gi_studio.c \
		examples/gi_studio/studio_scene.c -lm
	./build/test_gi_studio
	$(CC) $(CFLAGS) -Iexamples/cinema_sanctuary -o build/test_cinema_sanctuary tests/test_cinema_sanctuary.c \
		examples/cinema_sanctuary/scene/sanctuary_geo.c examples/cinema_sanctuary/scene/sanctuary_flora.c -lm
	./build/test_cinema_sanctuary
	$(CC) $(CFLAGS) -o build/test_gold_gpu_driven tests/test_gold_gpu_driven.c \
		$(LIB_GOLD_APP) $(LIB_ENGINE) -lvulkan -lxkbcommon -lm -lfreetype
	./build/test_gold_gpu_driven
	$(CC) $(CFLAGS) -o build/test_platform_truth tests/test_platform_truth.c \
		src/lighting/math/lighting_math.c $(HW_GOLD_CPU_SRC) \
		$(LDFLAGS) -lm
	./build/test_platform_truth
	$(CC) $(CFLAGS) -o build/bench_deepseek_physics tests/bench_deepseek_physics.c $(LDFLAGS) -lm
	./build/bench_deepseek_physics --smoke

$(BUILD_DIR)/test_concrete_deepseek: $(CONFIG_MK) $(CONCRETE_COMPUTE_SPVS) $(CONCRETE_RVE_GEN_DIR)/rve_gen_seed.comp.spv $(CONCRETE_RVE_META_SPVS) $(CONCRETE_RVE_COMPUTE_SPVS) tests/test_concrete_deepseek.c
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -Iexamples/concrete -Iexamples/concrete_rve \
		--embed-dir=$(CONCRETE_GEN_DIR) -I$(CONCRETE_GEN_DIR) \
		--embed-dir=$(CONCRETE_RVE_GEN_DIR) -I$(CONCRETE_RVE_GEN_DIR) \
		-o $@ tests/test_concrete_deepseek.c \
		$(shell find examples/concrete/mesostructure -name '*.c') \
		examples/concrete/sim/concrete_engram.c \
		examples/concrete/sim/gpu_sim.c \
		examples/concrete_rve/sim/rve_meso.c \
		examples/concrete_rve/sim/rve_export.c \
		examples/concrete_rve/sim/rve_gpu.c \
		examples/concrete_rve/meta/rve_engram.c \
		examples/concrete_rve/meta/rve_meta_gpu.c \
		src/vulkan/core/core.c src/vulkan/core/instance.c src/vulkan/core/types.c \
		src/vulkan/device/device.c src/vulkan/memory/memory.c src/vulkan/memory/bda.c \
		src/vulkan/pipe/pipe.c $(HW_GOLD_CPU_SRC) \
		-lvulkan -lm

bench:
	./scripts/run_benchmark.sh benchmarks/latest

.PHONY: all minimal game game-release lapse lapse-release concrete concrete-release aggregates aggregates-release sand sand-release granbox granbox-release concrete_rve concrete_rve-release sim_server sim_server-release fluid_flip fluid_flip-release gi_studio gi_studio-release cinema_sanctuary cinema_sanctuary-release all-targets all-targets-iris-xe iris-xe release-iris-xe test-iris-xe test-gold test-gold-iris-xe colab-bundle bench_deepseek_physics bench_deepseek_physics-release debug release run run-release run-minimal run-game run-lapse run-concrete run-aggregates run-sand run-granbox run-concrete_rve run-sim_server run-fluid_flip run-gi_studio run-cinema_sanctuary release-patch release-minor release-major info help clean clear recheck distclean test bench