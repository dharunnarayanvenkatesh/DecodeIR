/*
 * GPU-Resident Interpreter
 * Executes IR directly on GPU with persistent decode loop support
 */

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include "unified_types.h"

// ============================================================================
// DEVICE-SIDE SAMPLING
// ============================================================================

__device__ uint32_t sample_token_greedy(float *logits, uint32_t vocab_size) {
    uint32_t max_idx = 0;
    float max_val = logits[0];
    for (uint32_t i = 1; i < vocab_size; i++) {
        if (logits[i] > max_val) {
            max_val = logits[i];
            max_idx = i;
        }
    }
    return max_idx;
}

__device__ uint32_t sample_token_temperature(
    float *logits,
    uint32_t vocab_size,
    float temperature,
    uint64_t *rng_state
) {
    // Find max for numerical stability
    float max_logit = logits[0];
    for (uint32_t i = 1; i < vocab_size; i++) {
        if (logits[i] > max_logit) max_logit = logits[i];
    }
    
    // Compute softmax with temperature
    float sum = 0.0f;
    for (uint32_t i = 0; i < vocab_size; i++) {
        logits[i] = expf((logits[i] - max_logit) / temperature);
        sum += logits[i];
    }
    
    for (uint32_t i = 0; i < vocab_size; i++) {
        logits[i] /= sum;
    }
    
    // Sample using LCG
    *rng_state = (*rng_state * 1103515245ULL + 12345ULL) & 0x7fffffffULL;
    float random = (float)(*rng_state) / (float)0x7fffffffULL;
    
    float cumsum = 0.0f;
    for (uint32_t i = 0; i < vocab_size; i++) {
        cumsum += logits[i];
        if (random <= cumsum) {
            return i;
        }
    }
    
    return vocab_size - 1;
}

// ============================================================================
// KV CACHE OPERATIONS
// ============================================================================

__device__ void kv_cache_append(
    void *cache_keys,
    void *cache_values,
    void *new_key,
    void *new_value,
    uint32_t position,
    uint32_t n_heads,
    uint32_t head_dim
) {
    float *k_cache = (float*)cache_keys;
    float *v_cache = (float*)cache_values;
    float *k_new = (float*)new_key;
    float *v_new = (float*)new_value;
    
    uint32_t tid = threadIdx.x;
    uint32_t total_elems = n_heads * head_dim;
    
    for (uint32_t i = tid; i < total_elems; i += blockDim.x) {
        k_cache[position * total_elems + i] = k_new[i];
        v_cache[position * total_elems + i] = v_new[i];
    }
    
    __syncthreads();
}

// ============================================================================
// DECODE STATE CHECKS
// ============================================================================

__device__ bool should_continue_decode(DecodeState *state) {
    return !state->eos_generated && 
           state->current_length < state->max_length;
}

// ============================================================================
// PERSISTENT DECODE KERNEL
// ============================================================================

__global__ void persistent_decode_kernel(
    Inst *ir_nodes,
    uint32_t num_nodes,
    DecodeState *decode_states,
    uint32_t batch_size,
    uint32_t *output_tokens,
    uint32_t *output_lengths
) {
    uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    uint32_t lane_id = threadIdx.x % 32;
    
    if (warp_id >= batch_size) return;
    
    DecodeState *state = &decode_states[warp_id];
    
    // Initialize RNG per warp
    uint64_t rng_state = 0x123456789ABCDEFULL ^ ((uint64_t)warp_id << 32);
    
    // Register file for computation
    float reg_f32[32];
    int reg_i32[32];
    uint32_t reg_ptr = 0;
    
    // Persistent loop
    uint32_t iteration = 0;
    uint32_t max_iterations = state->max_length - state->current_length;
    
    while (should_continue_decode(state) && iteration < max_iterations) {
        iteration++;
        
        // Execute IR nodes
        for (uint32_t pc = 0; pc < num_nodes; pc++) {
            Inst *inst = &ir_nodes[pc];
            
            switch (inst->op) {
                case OP_LOOP_BEGIN:
                    // Mark loop start
                    break;
                    
                case OP_CONST:
                    if (lane_id == 0) {
                        if (inst->dest->dtype == DTYPE_F32) {
                            reg_f32[reg_ptr++] = inst->constant.f32;
                        } else {
                            reg_i32[reg_ptr++] = inst->constant.i32;
                        }
                    }
                    __syncwarp();
                    break;
                    
                case OP_ADD:
                    if (lane_id == 0) {
                        reg_f32[reg_ptr] = reg_f32[reg_ptr-2] + reg_f32[reg_ptr-1];
                        reg_ptr -= 1;
                    }
                    __syncwarp();
                    break;
                    
                case OP_MUL:
                    if (lane_id == 0) {
                        reg_f32[reg_ptr] = reg_f32[reg_ptr-2] * reg_f32[reg_ptr-1];
                        reg_ptr -= 1;
                    }
                    __syncwarp();
                    break;
                    
                case OP_FMA:
                    if (lane_id == 0) {
                        reg_f32[reg_ptr] = fmaf(reg_f32[reg_ptr-3], 
                                                reg_f32[reg_ptr-2], 
                                                reg_f32[reg_ptr-1]);
                        reg_ptr -= 2;
                    }
                    __syncwarp();
                    break;
                    
                case OP_THREAD_ID:
                    if (lane_id == 0) {
                        reg_i32[reg_ptr++] = threadIdx.x;
                    }
                    __syncwarp();
                    break;
                    
                case OP_BLOCK_ID:
                    if (lane_id == 0) {
                        reg_i32[reg_ptr++] = blockIdx.x;
                    }
                    __syncwarp();
                    break;
                    
                case OP_BARRIER:
                    __syncthreads();
                    break;
                    
                case OP_KV_CACHE_APPEND:
                    // All lanes participate in memory copy
                    kv_cache_append(
                        state->kv_cache_keys,
                        state->kv_cache_values,
                        inst->kv_append.key_vec,
                        inst->kv_append.val_vec,
                        state->current_length,
                        inst->kv_append.n_heads,
                        inst->kv_append.head_dim
                    );
                    break;
                    
                case OP_SAMPLE_TOKEN:
                    if (lane_id == 0) {
                        uint32_t next_token;
                        
                        if (inst->sample.temperature == 0.0f) {
                            next_token = sample_token_greedy(
                                inst->sample.logits,
                                inst->sample.vocab_size
                            );
                        } else {
                            next_token = sample_token_temperature(
                                inst->sample.logits,
                                inst->sample.vocab_size,
                                inst->sample.temperature,
                                &rng_state
                            );
                        }
                        
                        state->token_ids[state->current_length] = next_token;
                        reg_i32[reg_ptr++] = next_token;
                    }
                    __syncwarp();
                    break;
                    
                case OP_EOS_CHECK:
                    if (lane_id == 0) {
                        uint32_t token = reg_i32[reg_ptr - 1];
                        if (token == inst->eos_check.eos_id) {
                            state->eos_generated = true;
                        }
                    }
                    __syncwarp();
                    break;
                    
                case OP_UPDATE_POSITION:
                    if (lane_id == 0) {
                        state->current_length++;
                    }
                    __syncwarp();
                    break;
                    
                case OP_LOOP_END:
                    // Check handled by outer while loop
                    break;
                    
                case OP_RET:
                    goto exit_loop;
                    
                default:
                    // Unknown op - skip
                    break;
            }
        }
    }
    
exit_loop:
    // Write final results
    if (lane_id == 0) {
        output_lengths[warp_id] = state->current_length;
        
        for (uint32_t i = 0; i < state->current_length; i++) {
            output_tokens[warp_id * state->max_length + i] = state->token_ids[i];
        }
    }
}

// ============================================================================
// LAUNCH WRAPPER
// ============================================================================

extern "C" {

void launch_persistent_decode(
    void *d_ir_nodes,
    uint32_t num_nodes,
    void *d_decode_states,
    uint32_t batch_size,
    void *d_output_tokens,
    void *d_output_lengths
) {
    uint32_t threads_per_block = 256;
    uint32_t warps_per_block = threads_per_block / 32;
    uint32_t num_blocks = (batch_size + warps_per_block - 1) / warps_per_block;
    
    persistent_decode_kernel<<<num_blocks, threads_per_block>>>(
        (Inst*)d_ir_nodes,
        num_nodes,
        (DecodeState*)d_decode_states,
        batch_size,
        (uint32_t*)d_output_tokens,
        (uint32_t*)d_output_lengths
    );
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "Kernel launch error: %s\n", cudaGetErrorString(err));
        return;
    }
    
    cudaDeviceSynchronize();
}

} // extern "C"
