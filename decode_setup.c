/*
 * Decode Setup and Execution
 * CPU-side management of GPU-resident decode loops
 */

#include "unified_types.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>

#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

// ============================================================================
// DECODE STATE INITIALIZATION
// ============================================================================

GPUDecodeContext *decode_init(
    uint32_t *prompt_tokens,
    uint32_t prompt_length,
    uint32_t max_length,
    uint32_t vocab_size,
    uint32_t n_heads,
    uint32_t head_dim,
    float temperature
) {
    GPUDecodeContext *ctx = malloc(sizeof(GPUDecodeContext));
    ctx->batch_size = 1;
    
    // Create host decode state
    DecodeState h_state = {0};
    h_state.current_length = prompt_length;
    h_state.max_length = max_length;
    h_state.eos_generated = false;
    h_state.eos_token_id = 50256;
    h_state.temperature = temperature;
    h_state.kv_cache_capacity = max_length;
    h_state.n_heads = n_heads;
    h_state.head_dim = head_dim;
    h_state.top_k = 50;
    h_state.rng_state = 0x123456789ABCDEFULL;
    
    // Allocate device memory
    DecodeState *d_state;
    CUDA_CHECK(cudaMalloc(&d_state, sizeof(DecodeState)));
    
    // Allocate token sequence
    uint32_t *d_token_ids;
    CUDA_CHECK(cudaMalloc(&d_token_ids, max_length * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_token_ids, prompt_tokens,
                          prompt_length * sizeof(uint32_t),
                          cudaMemcpyHostToDevice));
    h_state.token_ids = d_token_ids;
    
    // Allocate KV cache
    size_t kv_size = max_length * n_heads * head_dim * sizeof(float);
    void *d_kv_keys, *d_kv_values;
    CUDA_CHECK(cudaMalloc(&d_kv_keys, kv_size));
    CUDA_CHECK(cudaMalloc(&d_kv_values, kv_size));
    CUDA_CHECK(cudaMemset(d_kv_keys, 0, kv_size));
    CUDA_CHECK(cudaMemset(d_kv_values, 0, kv_size));
    h_state.kv_cache_keys = d_kv_keys;
    h_state.kv_cache_values = d_kv_values;
    
    // Copy state to device
    CUDA_CHECK(cudaMemcpy(d_state, &h_state, sizeof(DecodeState),
                          cudaMemcpyHostToDevice));
    
    ctx->d_decode_state = d_state;
    
    // Allocate output buffers
    CUDA_CHECK(cudaMalloc(&ctx->d_output_tokens,
                          max_length * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&ctx->d_output_lengths, sizeof(uint32_t)));
    
    printf("Decode context initialized:\n");
    printf("  Prompt length: %u\n", prompt_length);
    printf("  Max length: %u\n", max_length);
    printf("  Vocab size: %u\n", vocab_size);
    printf("  Temperature: %.2f\n", temperature);
    printf("  KV cache: %zu MB\n", kv_size / (1024 * 1024));
    
    return ctx;
}

// ============================================================================
// KERNEL LAUNCH
// ============================================================================

void decode_run(GPUDecodeContext *ctx) {
    printf("\nLaunching persistent decode kernel...\n");
    
    launch_persistent_decode(
        ctx->d_ir_nodes,
        ctx->num_ir_nodes,
        ctx->d_decode_state,
        ctx->batch_size,
        ctx->d_output_tokens,
        ctx->d_output_lengths
    );
    
    printf("Decode complete.\n");
}

// ============================================================================
// OUTPUT RETRIEVAL
// ============================================================================

void decode_get_output(
    GPUDecodeContext *ctx,
    uint32_t *output_tokens,
    uint32_t *output_length
) {
    // Get final state
    DecodeState h_state;
    CUDA_CHECK(cudaMemcpy(&h_state, ctx->d_decode_state,
                          sizeof(DecodeState), cudaMemcpyDeviceToHost));
    
    *output_length = h_state.current_length;
    
    // Copy tokens
    CUDA_CHECK(cudaMemcpy(output_tokens, ctx->d_output_tokens,
                          h_state.current_length * sizeof(uint32_t),
                          cudaMemcpyDeviceToHost));
    
    printf("Generated %u tokens\n", *output_length);
}

// ============================================================================
// CLEANUP
// ============================================================================

void decode_destroy(GPUDecodeContext *ctx) {
    DecodeState h_state;
    cudaMemcpy(&h_state, ctx->d_decode_state, sizeof(DecodeState),
               cudaMemcpyDeviceToHost);
    
    cudaFree(h_state.token_ids);
    cudaFree(h_state.kv_cache_keys);
    cudaFree(h_state.kv_cache_values);
    cudaFree(ctx->d_decode_state);
    cudaFree(ctx->d_output_tokens);
    cudaFree(ctx->d_output_lengths);
    
    if (ctx->d_ir_nodes) {
        cudaFree(ctx->d_ir_nodes);
    }
    
    free(ctx);
}

// ============================================================================
// IR UPLOAD
// ============================================================================

void decode_set_ir(GPUDecodeContext *ctx, Inst *ir_nodes, uint32_t num_nodes) {
    size_t ir_size = num_nodes * sizeof(Inst);
    
    CUDA_CHECK(cudaMalloc(&ctx->d_ir_nodes, ir_size));
    CUDA_CHECK(cudaMemcpy(ctx->d_ir_nodes, ir_nodes, ir_size,
                          cudaMemcpyHostToDevice));
    
    ctx->num_ir_nodes = num_nodes;
    
    printf("IR uploaded to GPU: %u nodes (%zu bytes)\n", num_nodes, ir_size);
}
