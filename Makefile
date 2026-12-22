# inklingd — Native Blackwell (sm_120a) inference & serving engine for Inkling-2-Small EXL3

NVCC      ?= $(shell if [ -x /usr/local/cuda/bin/nvcc ]; then echo /usr/local/cuda/bin/nvcc; else command -v nvcc; fi)
CXX       ?= g++
CUDA_ARCH ?= sm_120a
CUDA_HOME ?= /usr/local/cuda
BUILD_DIR := build

NVCC_FLAGS := -O3 -std=c++20 -gencode arch=compute_$(patsubst sm_%,%,$(CUDA_ARCH)),code=$(CUDA_ARCH) \
              -Isrc -Ikernels --expt-relaxed-constexpr \
              -Xcompiler "-O3 -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -pthread"
CXX_FLAGS  := -O3 -std=c++20 -Isrc -I$(CUDA_HOME)/include \
              -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -pthread
LDFLAGS    := -L$(CUDA_HOME)/lib64 -lcudart -lcublas -lcublasLt -lpthread -ldl -lrt

WRAP_OBJS := \
	$(BUILD_DIR)/wrap_ops.o \
	$(BUILD_DIR)/wrap_attn.o \
	$(BUILD_DIR)/wrap_prompt_attn.o \
	$(BUILD_DIR)/wrap_exl3.o \
	$(BUILD_DIR)/wrap_dspark.o

ENG_OBJS := $(WRAP_OBJS) $(BUILD_DIR)/inkling_engine.o

CORE_HDRS := \
	src/inkling_engine.hpp \
	src/inkd_vision_spans.hpp \
	src/expert_store.hpp \
	src/inkd_kernels.cuh \
	src/inkd_decode_fast.cuh \
	src/inkd_dsa.cuh \
	src/inkd_shadow_kv.hpp \
	src/inkd_lora.cuh \
	src/inkd_h1.hpp \
	src/inkd_suffix_draft.hpp \
	src/tf_launchers.hpp \
	src/safetensors.hpp

.PHONY: all apps tests test clean

all: $(BUILD_DIR)/inkd_bench $(BUILD_DIR)/inkd_worker

apps: $(BUILD_DIR)/inkd_bench $(BUILD_DIR)/inkd_worker $(BUILD_DIR)/inkd_loop_probe

test: $(BUILD_DIR)/test_dsa_kernels $(BUILD_DIR)/test_vision_prefix_cache

tests: $(BUILD_DIR)/test_dsa_kernels $(BUILD_DIR)/test_lora_adapter $(BUILD_DIR)/test_loop_b5 $(BUILD_DIR)/test_vision_prefix_cache

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/wrap_ops.o: src/wrap_ops.cu src/tf_launchers.hpp kernels/inkling2/ops.cu | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(BUILD_DIR)/wrap_attn.o: src/wrap_attn.cu src/tf_launchers.hpp kernels/inkling2/attention.cu | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(BUILD_DIR)/wrap_prompt_attn.o: src/wrap_prompt_attn.cu src/tf_launchers.hpp kernels/inkling2/prompt_attention.cu | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(BUILD_DIR)/wrap_exl3.o: src/wrap_exl3.cu src/tf_launchers.hpp kernels/exl3_experts.cu kernels/exl3_decode.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(BUILD_DIR)/wrap_dspark.o: src/wrap_dspark.cu src/tf_launchers.hpp kernels/inkling2/dspark.cu | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(BUILD_DIR)/inkling_engine.o: src/inkling_engine.cu $(CORE_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(BUILD_DIR)/main.o: src/main.cpp $(CORE_HDRS) | $(BUILD_DIR)
	$(CXX) $(CXX_FLAGS) -c $< -o $@

$(BUILD_DIR)/inkd_worker.o: src/inkd_worker.cpp $(CORE_HDRS) src/slot_prefix_cache.hpp | $(BUILD_DIR)
	$(CXX) $(CXX_FLAGS) -c $< -o $@

$(BUILD_DIR)/inkd_loop_probe.o: src/inkd_loop_probe.cpp $(CORE_HDRS) | $(BUILD_DIR)
	$(CXX) $(CXX_FLAGS) -c $< -o $@

$(BUILD_DIR)/inkd_bench: $(ENG_OBJS) $(BUILD_DIR)/main.o
	$(NVCC) -gencode arch=compute_$(patsubst sm_%,%,$(CUDA_ARCH)),code=$(CUDA_ARCH) $^ -o $@.tmp $(LDFLAGS) && mv -f $@.tmp $@

$(BUILD_DIR)/inkd_worker: $(ENG_OBJS) $(BUILD_DIR)/inkd_worker.o
	$(NVCC) -gencode arch=compute_$(patsubst sm_%,%,$(CUDA_ARCH)),code=$(CUDA_ARCH) $^ -o $@.tmp $(LDFLAGS) && mv -f $@.tmp $@

$(BUILD_DIR)/inkd_loop_probe: $(ENG_OBJS) $(BUILD_DIR)/inkd_loop_probe.o
	$(NVCC) -gencode arch=compute_$(patsubst sm_%,%,$(CUDA_ARCH)),code=$(CUDA_ARCH) $^ -o $@.tmp $(LDFLAGS) && mv -f $@.tmp $@

$(BUILD_DIR)/test_dsa_kernels: src/test_dsa_kernels.cu src/inkd_dsa.cuh src/inkd_shadow_kv.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_lora_adapter: src/test_lora_adapter.cu src/inkd_lora.cuh src/expert_store.hpp src/safetensors.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_loop_b5: src/test_loop_b5.cu $(WRAP_OBJS) src/tf_launchers.hpp src/inkd_kernels.cuh src/inkd_decode_fast.cuh src/inkd_lora.cuh src/expert_store.hpp src/safetensors.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $< $(WRAP_OBJS) -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_vision_prefix_cache: src/test_vision_prefix_cache.cpp src/inkd_vision_spans.hpp src/slot_prefix_cache.hpp | $(BUILD_DIR)
	$(CXX) $(CXX_FLAGS) $< -o $@

clean:
	rm -rf $(BUILD_DIR)
