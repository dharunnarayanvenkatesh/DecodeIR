GPU-Resident LLM Compiler

Eliminates per-token CPU roundtrips during LLM inference by running decode loops entirely on GPU.

The traditional approach requires CPU intervention for each token: CPU launches kernel, GPU runs forward pass, CPU syncs, CPU samples token, repeat. This approach launches the kernel once and lets the GPU loop internally, handling forward pass, sampling, and completion checks without returning to the CPU.

The architecture flows from IR Builder through Unified IR to either PTX Codegen or GPU Interpreter, which feeds into a Persistent Kernel. The Unified IR supports scalar operations like add, mul, load, and store, tensor operations like matmul, softmax, and layernorm, and decode operations like sample_token, eos_check, and kv_cache_append.

The main components are ir_builder.c which constructs IR, gpu_interpreter.cu which executes the persistent decode loop, ptx_codegen.c which generates NVIDIA assembly, and decode_setup.c which provides the host API.

Key IR operations include OP_LOOP_BEGIN and OP_LOOP_END for loop boundaries, OP_SAMPLE_TOKEN for device sampling, OP_EOS_CHECK for end detection, OP_KV_CACHE_APPEND for cache updates, and OP_UPDATE_POSITION for position increments.

Build with make and run with ./gpu_llm_compiler. Requires CUDA 11.0 or later and an NVIDIA GPU.

The main files are unified_types.h for types, ir_builder.c for IR construction, gpu_interpreter.cu for the device interpreter, ptx_codegen.c for codegen, decode_setup.c for the host API, gpu_runtime.c as a CUDA wrapper, and main.c for tests.

The design uses a single IR for all abstraction levels, persistent kernels to avoid repeated launch overhead, device-side sampling to avoid host-device transfers, and warp-per-sequence parallelism for small batches.
