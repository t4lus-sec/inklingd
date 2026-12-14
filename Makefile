# inklingd — Native Blackwell (sm_120a) inference engine for Inkling-2-Small EXL3

NVCC      ?= $(shell if [ -x /usr/local/cuda/bin/nvcc ]; then echo /usr/local/cuda/bin/nvcc; else command -v nvcc; fi)
CUDA_ARCH ?= sm_120a
BUILD_DIR := build

NVCC_FLAGS := -O3 -std=c++17 -arch=$(CUDA_ARCH) --expt-relaxed-constexpr -Isrc -Ikernels -Xcompiler -O3,-pthread
LDFLAGS    := -lcublas -lcublasLt -lpthread

ENGINE_OBJS := \
	$(BUILD_DIR)/main.o \
	$(BUILD_DIR)/inkling_engine.o \
	$(BUILD_DIR)/wrap_attn.o \
	$(BUILD_DIR)/wrap_dspark.o \
	$(BUILD_DIR)/wrap_exl3.o \
	$(BUILD_DIR)/wrap_ops.o \
	$(BUILD_DIR)/wrap_prompt_attn.o

COMMON_HDRS := \
	src/inkling_engine.hpp \
	src/expert_store.hpp \
	src/safetensors.hpp \
	src/tf_launchers.hpp

EXL3_HDRS := \
	kernels/exl3_experts.cu \
	kernels/exl3_decode.cuh \
	kernels/exl3_expert_items.cuh \
	kernels/exl3_grouped.cuh \
	kernels/exl3_plan.cuh \
	kernels/exl3_prompt.cuh \
	kernels/exl3_prompt_exact.cuh \
	kernels/common/cp_async.cuh \
	kernels/common/fp_pairs.cuh \
	kernels/common/qmm_frag.cuh \
	kernels/common/reduce.cuh \
	kernels/common/row_stream.cuh \
	kernels/common/vec.cuh \
	kernels/common/warp_scatter.cuh

INK2_COMMON_HDRS := \
	kernels/common/cp_async.cuh \
	kernels/common/dspark_pick.cuh \
	kernels/common/fp_pairs.cuh \
	kernels/common/qmm_frag.cuh \
	kernels/common/reduce.cuh \
	kernels/common/row_stream.cuh \
	kernels/common/vec.cuh \
	kernels/common/warp_scatter.cuh

.PHONY: all test clean

all: $(BUILD_DIR)/inkd_bench

test: $(BUILD_DIR)/test_dsa_kernels

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/inkd_bench: $(ENGINE_OBJS) | $(BUILD_DIR)
	$(NVCC) -arch=$(CUDA_ARCH) $(ENGINE_OBJS) -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_dsa_kernels: src/test_dsa_kernels.cu src/inkd_dsa.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

$(BUILD_DIR)/main.o: src/main.cpp $(COMMON_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(BUILD_DIR)/inkling_engine.o: src/inkling_engine.cu $(COMMON_HDRS) src/inkd_kernels.cuh src/inkd_dsa.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(BUILD_DIR)/wrap_attn.o: src/wrap_attn.cu src/tf_launchers.hpp kernels/inkling2/attention.cu $(INK2_COMMON_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(BUILD_DIR)/wrap_dspark.o: src/wrap_dspark.cu src/tf_launchers.hpp kernels/inkling2/dspark.cu kernels/inkling2/dspark_many.cuh $(INK2_COMMON_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(BUILD_DIR)/wrap_exl3.o: src/wrap_exl3.cu src/tf_launchers.hpp $(EXL3_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(BUILD_DIR)/wrap_ops.o: src/wrap_ops.cu src/tf_launchers.hpp kernels/inkling2/ops.cu kernels/inkling2/mix.cuh kernels/inkling2/mix_reg.cuh kernels/inkling2/rowdot_small.cuh kernels/inkling2/tobf_words.cuh $(INK2_COMMON_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(BUILD_DIR)/wrap_prompt_attn.o: src/wrap_prompt_attn.cu src/tf_launchers.hpp kernels/inkling2/prompt_attention.cu $(INK2_COMMON_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

clean:
	rm -rf $(BUILD_DIR)
