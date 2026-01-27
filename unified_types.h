/*
 * Unified GPU Compiler - Core Types
 * Complete type system for GPU-resident LLM inference
 */

#ifndef UNIFIED_TYPES_H
#define UNIFIED_TYPES_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

// ============================================================================
// MEMORY MANAGEMENT
// ============================================================================

typedef struct ArenaBlock {
    struct ArenaBlock *next;
    size_t used;
    size_t size;
    char data[];
} ArenaBlock;

typedef struct {
    ArenaBlock *current;
    size_t block_size;
} Arena;

Arena *arena_create(size_t block_size);
void *arena_alloc(Arena *a, size_t size);
void arena_destroy(Arena *a);
char *arena_strdup(Arena *a, const char *str);

// ============================================================================
// DATA TYPES
// ============================================================================

typedef enum {
    DTYPE_F32,
    DTYPE_F16,
    DTYPE_BF16,
    DTYPE_I32,
    DTYPE_I8,
    DTYPE_BOOL,
} DType;

typedef enum {
    LAYOUT_SCALAR,
    LAYOUT_ROW_MAJOR,
    LAYOUT_COL_MAJOR,
} Layout;

typedef enum {
    MEM_REGISTER,
    MEM_GLOBAL,
    MEM_SHARED,
    MEM_CONSTANT,
} MemSpace;

#define MAX_RANK 8

typedef struct {
    uint32_t rank;
    uint32_t dims[MAX_RANK];
} Shape;

typedef struct {
    uint32_t id;
    DType dtype;
    Shape shape;
    Layout layout;
    MemSpace mem_space;
} Value;

// ============================================================================
// IR OPERATIONS
// ============================================================================

typedef enum {
    // Scalar operations
    OP_CONST,
    OP_ADD,
    OP_SUB,
    OP_MUL,
    OP_DIV,
    OP_FMA,
    OP_EXP,
    OP_SQRT,
    OP_RSQRT,
    OP_TANH,
    
    // Tensor operations
    OP_MATMUL,
    OP_SOFTMAX,
    OP_LAYERNORM,
    OP_GELU,
    OP_ATTENTION,
    
    // Memory operations
    OP_LOAD,
    OP_STORE,
    
    // Parallel primitives
    OP_THREAD_ID,
    OP_BLOCK_ID,
    OP_BARRIER,
    
    // Control flow
    OP_RET,
    OP_LT,
    
    // NEW: Decode loop primitives
    OP_LOOP_BEGIN,
    OP_LOOP_END,
    OP_KV_CACHE_APPEND,
    OP_KV_CACHE_READ,
    OP_SAMPLE_TOKEN,
    OP_EOS_CHECK,
    OP_UPDATE_POSITION,
} OpKind;

typedef struct {
    DType input_dtype;
    DType accumulator_dtype;
    DType output_dtype;
} PrecisionSpec;

typedef struct Inst Inst;
typedef struct Block Block;

struct Inst {
    OpKind op;
    Value *dest;
    Value *operands[4];
    size_t num_operands;
    
    union {
        struct {
            float f32;
            int i32;
        } constant;
        
        struct {
            int axis;
            float epsilon;
        } tensor_attrs;
        
        PrecisionSpec precision;
        
        struct {
            Block *target;
        } branch;
        
        // Decode loop attributes
        struct {
            uint32_t max_iterations;
        } loop_begin;
        
        struct {
            void *key_vec;
            void *val_vec;
            uint32_t position;
            uint32_t n_heads;
            uint32_t head_dim;
        } kv_append;
        
        struct {
            uint32_t position;
            uint32_t n_heads;
            uint32_t head_dim;
            void *output_keys;
            void *output_values;
        } kv_read;
        
        struct {
            float *logits;
            uint32_t vocab_size;
            uint32_t *output_token;
            float temperature;
            uint32_t top_k;
        } sample;
        
        struct {
            uint32_t token_id;
            uint32_t eos_id;
            bool *eos_flag_addr;
        } eos_check;
        
        struct {
            uint32_t *position_addr;
        } update_pos;
    };
};

struct Block {
    uint32_t id;
    Inst *insts;
    size_t inst_count;
    size_t inst_cap;
    Block *next;
};

typedef struct {
    char *name;
    bool is_kernel;
    
    Value *params;
    size_t param_count;
    
    Block *entry;
    Block *blocks;
    size_t block_count;
    
    uint32_t next_value_id;
    uint32_t next_block_id;
} Function;

typedef struct {
    Function *funcs;
    size_t func_count;
    size_t func_cap;
    Arena *arena;
} Module;

// ============================================================================
// DECODE STATE (GPU-resident)
// ============================================================================

typedef struct {
    uint32_t *token_ids;
    uint32_t current_length;
    uint32_t max_length;
    bool eos_generated;
    uint32_t eos_token_id;
    
    void *kv_cache_keys;
    void *kv_cache_values;
    uint32_t kv_cache_capacity;
    uint32_t n_heads;
    uint32_t head_dim;
    
    float temperature;
    uint32_t top_k;
    uint64_t rng_state;
    
    uint32_t *global_barrier_flag;
} DecodeState;

typedef struct {
    void *d_ir_nodes;
    void *d_decode_state;
    void *d_output_tokens;
    void *d_output_lengths;
    uint32_t batch_size;
    uint32_t num_ir_nodes;
} GPUDecodeContext;

// ============================================================================
// SHAPE UTILITIES
// ============================================================================

static inline bool shape_eq(Shape *a, Shape *b) {
    if (a->rank != b->rank) return false;
    for (uint32_t i = 0; i < a->rank; i++) {
        if (a->dims[i] != b->dims[i]) return false;
    }
    return true;
}

static inline uint32_t shape_total_elements(Shape *s) {
    uint32_t total = 1;
    for (uint32_t i = 0; i < s->rank; i++) {
        total *= s->dims[i];
    }
    return total;
}

static inline bool shape_is_scalar(Shape *s) {
    return s->rank == 0;
}

static inline void shape_init_scalar(Shape *s) {
    s->rank = 0;
}

static inline void shape_init(Shape *s, uint32_t rank, uint32_t *dims) {
    s->rank = rank;
    for (uint32_t i = 0; i < rank; i++) {
        s->dims[i] = dims[i];
    }
}

// ============================================================================
// GPU RUNTIME
// ============================================================================

typedef struct GPUContext GPUContext;

GPUContext *gpu_init(const char *ptx_code, const char *kernel_name);
void gpu_launch(GPUContext *ctx, void **params, int num_params,
                int grid_x, int grid_y, int block_x, int block_y);
void *gpu_alloc(size_t bytes);
void gpu_copy_to_device(void *dst, const void *src, size_t bytes);
void gpu_copy_to_host(void *dst, const void *src, size_t bytes);
void gpu_free(void *ptr);
void gpu_destroy(GPUContext *ctx);

// Persistent decode launch
void launch_persistent_decode(
    void *d_ir_nodes,
    uint32_t num_nodes,
    void *d_decode_states,
    uint32_t batch_size,
    void *d_output_tokens,
    void *d_output_lengths
);

#endif // UNIFIED_TYPES_H
