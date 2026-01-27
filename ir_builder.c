/*
 * IR Builder
 * Constructs IR for both standard operations and decode loops
 */

#include "unified_types.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

extern Arena *arena_create(size_t block_size);
extern void *arena_alloc(Arena *a, size_t size);
extern char *arena_strdup(Arena *a, const char *str);

// ============================================================================
// MODULE MANAGEMENT
// ============================================================================

Module *module_create() {
    Arena *arena = arena_create(0);
    Module *mod = arena_alloc(arena, sizeof(Module));
    mod->arena = arena;
    mod->func_cap = 16;
    mod->funcs = arena_alloc(arena, mod->func_cap * sizeof(Function));
    return mod;
}

Function *module_add_function(Module *mod, const char *name, bool is_kernel) {
    if (mod->func_count >= mod->func_cap) {
        fprintf(stderr, "Module capacity exceeded\n");
        exit(1);
    }
    
    Function *f = &mod->funcs[mod->func_count++];
    f->name = arena_strdup(mod->arena, name);
    f->is_kernel = is_kernel;
    f->next_value_id = 0;
    f->next_block_id = 0;
    return f;
}

Block *function_create_block(Module *mod, Function *f) {
    Block *b = arena_alloc(mod->arena, sizeof(Block));
    b->id = f->next_block_id++;
    b->inst_cap = 128;
    b->insts = arena_alloc(mod->arena, b->inst_cap * sizeof(Inst));
    
    if (!f->entry) {
        f->entry = b;
    }
    
    f->block_count++;
    return b;
}

// ============================================================================
// VALUE CREATION
// ============================================================================

static Value *make_value(Module *mod, Function *f, DType dtype,
                         Shape *shape, Layout layout, MemSpace mem_space) {
    Value *v = arena_alloc(mod->arena, sizeof(Value));
    v->id = f->next_value_id++;
    v->dtype = dtype;
    if (shape) {
        v->shape = *shape;
    } else {
        shape_init_scalar(&v->shape);
    }
    v->layout = layout;
    v->mem_space = mem_space;
    return v;
}

Value *value_scalar(Module *mod, Function *f, DType dtype) {
    return make_value(mod, f, dtype, NULL, LAYOUT_SCALAR, MEM_REGISTER);
}

Value *value_tensor(Module *mod, Function *f, DType dtype,
                    uint32_t rank, uint32_t *dims, MemSpace mem_space) {
    Shape shape;
    shape_init(&shape, rank, dims);
    return make_value(mod, f, dtype, &shape, LAYOUT_ROW_MAJOR, mem_space);
}

Value *function_add_param(Module *mod, Function *f, DType dtype,
                          uint32_t rank, uint32_t *dims, MemSpace mem_space) {
    if (!f->params) {
        f->params = arena_alloc(mod->arena, 16 * sizeof(Value));
    }
    
    Value *param = &f->params[f->param_count];
    param->id = f->next_value_id++;
    param->dtype = dtype;
    
    if (rank > 0) {
        shape_init(&param->shape, rank, dims);
    } else {
        shape_init_scalar(&param->shape);
    }
    
    param->layout = rank > 1 ? LAYOUT_ROW_MAJOR : LAYOUT_SCALAR;
    param->mem_space = mem_space;
    
    f->param_count++;
    return param;
}

// ============================================================================
// INSTRUCTION EMISSION
// ============================================================================

static void emit_inst(Module *mod, Block *block, Inst inst) {
    if (block->inst_count >= block->inst_cap) {
        block->inst_cap *= 2;
        Inst *new_insts = arena_alloc(mod->arena, block->inst_cap * sizeof(Inst));
        memcpy(new_insts, block->insts, block->inst_count * sizeof(Inst));
        block->insts = new_insts;
    }
    block->insts[block->inst_count++] = inst;
}

// ============================================================================
// SCALAR OPERATIONS
// ============================================================================

Value *ir_const_f32(Module *mod, Function *f, Block *block, float val) {
    Value *dest = value_scalar(mod, f, DTYPE_F32);
    Inst inst = {0};
    inst.op = OP_CONST;
    inst.dest = dest;
    inst.constant.f32 = val;
    emit_inst(mod, block, inst);
    return dest;
}

Value *ir_const_i32(Module *mod, Function *f, Block *block, int val) {
    Value *dest = value_scalar(mod, f, DTYPE_I32);
    Inst inst = {0};
    inst.op = OP_CONST;
    inst.dest = dest;
    inst.constant.i32 = val;
    emit_inst(mod, block, inst);
    return dest;
}

Value *ir_add(Module *mod, Function *f, Block *block, Value *a, Value *b) {
    Value *dest = value_scalar(mod, f, a->dtype);
    dest->shape = a->shape;
    
    Inst inst = {0};
    inst.op = OP_ADD;
    inst.dest = dest;
    inst.operands[0] = a;
    inst.operands[1] = b;
    inst.num_operands = 2;
    emit_inst(mod, block, inst);
    return dest;
}

Value *ir_mul(Module *mod, Function *f, Block *block, Value *a, Value *b) {
    Value *dest = value_scalar(mod, f, a->dtype);
    dest->shape = a->shape;
    
    Inst inst = {0};
    inst.op = OP_MUL;
    inst.dest = dest;
    inst.operands[0] = a;
    inst.operands[1] = b;
    inst.num_operands = 2;
    emit_inst(mod, block, inst);
    return dest;
}

Value *ir_fma(Module *mod, Function *f, Block *block, Value *a, Value *b, Value *c) {
    Value *dest = value_scalar(mod, f, DTYPE_F32);
    Inst inst = {0};
    inst.op = OP_FMA;
    inst.dest = dest;
    inst.operands[0] = a;
    inst.operands[1] = b;
    inst.operands[2] = c;
    inst.num_operands = 3;
    emit_inst(mod, block, inst);
    return dest;
}

Value *ir_load(Module *mod, Function *f, Block *block, Value *ptr, Value *index) {
    Value *dest = value_scalar(mod, f, DTYPE_F32);
    Inst inst = {0};
    inst.op = OP_LOAD;
    inst.dest = dest;
    inst.operands[0] = ptr;
    inst.operands[1] = index;
    inst.num_operands = 2;
    emit_inst(mod, block, inst);
    return dest;
}

void ir_store(Module *mod, Block *block, Value *ptr, Value *index, Value *val) {
    Inst inst = {0};
    inst.op = OP_STORE;
    inst.operands[0] = ptr;
    inst.operands[1] = index;
    inst.operands[2] = val;
    inst.num_operands = 3;
    emit_inst(mod, block, inst);
}

// ============================================================================
// PARALLEL PRIMITIVES
// ============================================================================

Value *ir_thread_id(Module *mod, Function *f, Block *block) {
    Value *dest = value_scalar(mod, f, DTYPE_I32);
    Inst inst = {0};
    inst.op = OP_THREAD_ID;
    inst.dest = dest;
    emit_inst(mod, block, inst);
    return dest;
}

Value *ir_block_id(Module *mod, Function *f, Block *block) {
    Value *dest = value_scalar(mod, f, DTYPE_I32);
    Inst inst = {0};
    inst.op = OP_BLOCK_ID;
    inst.dest = dest;
    emit_inst(mod, block, inst);
    return dest;
}

void ir_barrier(Module *mod, Block *block) {
    Inst inst = {0};
    inst.op = OP_BARRIER;
    emit_inst(mod, block, inst);
}

void ir_return(Module *mod, Block *block, Value *val) {
    Inst inst = {0};
    inst.op = OP_RET;
    if (val) {
        inst.operands[0] = val;
        inst.num_operands = 1;
    }
    emit_inst(mod, block, inst);
}

// ============================================================================
// DECODE LOOP OPERATIONS
// ============================================================================

void ir_loop_begin(Module *mod, Block *block, uint32_t max_iterations) {
    Inst inst = {0};
    inst.op = OP_LOOP_BEGIN;
    inst.loop_begin.max_iterations = max_iterations;
    emit_inst(mod, block, inst);
}

void ir_loop_end(Module *mod, Block *block) {
    Inst inst = {0};
    inst.op = OP_LOOP_END;
    emit_inst(mod, block, inst);
}

void ir_kv_cache_append(Module *mod, Block *block, Value *key, Value *val,
                        uint32_t n_heads, uint32_t head_dim) {
    Inst inst = {0};
    inst.op = OP_KV_CACHE_APPEND;
    inst.kv_append.key_vec = key;
    inst.kv_append.val_vec = val;
    inst.kv_append.n_heads = n_heads;
    inst.kv_append.head_dim = head_dim;
    emit_inst(mod, block, inst);
}

Value *ir_sample_token(Module *mod, Function *f, Block *block,
                       Value *logits, uint32_t vocab_size, float temperature) {
    Value *dest = value_scalar(mod, f, DTYPE_I32);
    Inst inst = {0};
    inst.op = OP_SAMPLE_TOKEN;
    inst.dest = dest;
    inst.operands[0] = logits;
    inst.num_operands = 1;
    inst.sample.vocab_size = vocab_size;
    inst.sample.temperature = temperature;
    emit_inst(mod, block, inst);
    return dest;
}

void ir_eos_check(Module *mod, Block *block, Value *token, uint32_t eos_id) {
    Inst inst = {0};
    inst.op = OP_EOS_CHECK;
    inst.operands[0] = token;
    inst.num_operands = 1;
    inst.eos_check.eos_id = eos_id;
    emit_inst(mod, block, inst);
}

void ir_update_position(Module *mod, Block *block) {
    Inst inst = {0};
    inst.op = OP_UPDATE_POSITION;
    emit_inst(mod, block, inst);
}
