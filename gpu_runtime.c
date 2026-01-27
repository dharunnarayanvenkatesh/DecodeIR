/*
 * GPU Runtime
 * CUDA Driver API wrapper for kernel execution
 */

#include "unified_types.h"
#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>

#define CUDA_CHECK(call) do { \
    CUresult err = call; \
    if (err != CUDA_SUCCESS) { \
        const char *str; \
        cuGetErrorString(err, &str); \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                __FILE__, __LINE__, str); \
        exit(1); \
    } \
} while(0)

struct GPUContext {
    CUdevice device;
    CUcontext context;
    CUmodule module;
    CUfunction kernel;
};

GPUContext *gpu_init(const char *ptx_code, const char *kernel_name) {
    GPUContext *ctx = malloc(sizeof(GPUContext));
    
    CUDA_CHECK(cuInit(0));
    CUDA_CHECK(cuDeviceGet(&ctx->device, 0));
    CUDA_CHECK(cuCtxCreate(&ctx->context, 0, ctx->device));
    
    CUDA_CHECK(cuModuleLoadData(&ctx->module, ptx_code));
    CUDA_CHECK(cuModuleGetFunction(&ctx->kernel, ctx->module, kernel_name));
    
    printf("GPU initialized: %s\n", kernel_name);
    
    return ctx;
}

void gpu_launch(GPUContext *ctx, void **params, int num_params,
                int grid_x, int grid_y, int block_x, int block_y) {
    CUDA_CHECK(cuLaunchKernel(
        ctx->kernel,
        grid_x, grid_y, 1,
        block_x, block_y, 1,
        0,
        NULL,
        params,
        NULL
    ));
    
    CUDA_CHECK(cuCtxSynchronize());
}

void *gpu_alloc(size_t bytes) {
    CUdeviceptr ptr;
    CUDA_CHECK(cuMemAlloc(&ptr, bytes));
    return (void*)ptr;
}

void gpu_copy_to_device(void *dst, const void *src, size_t bytes) {
    CUDA_CHECK(cuMemcpyHtoD((CUdeviceptr)dst, src, bytes));
}

void gpu_copy_to_host(void *dst, const void *src, size_t bytes) {
    CUDA_CHECK(cuMemcpyDtoH(dst, (CUdeviceptr)src, bytes));
}

void gpu_free(void *ptr) {
    CUDA_CHECK(cuMemFree((CUdeviceptr)ptr));
}

void gpu_destroy(GPUContext *ctx) {
    cuModuleUnload(ctx->module);
    cuCtxDestroy(ctx->context);
    free(ctx);
}
