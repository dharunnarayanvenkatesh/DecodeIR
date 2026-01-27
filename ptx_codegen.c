/*
 * PTX Code Generator
 * Generates NVIDIA PTX assembly from IR
 */

#include "unified_types.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <string.h>

typedef struct {
    char *buffer;
    size_t len;
    size_t cap;
} CodeBuffer;

static void emit(CodeBuffer *cb, const char *fmt, ...) {
    va_list args;
    va_start(args, fmt);
    
    while (1) {
        size_t available = cb->cap - cb->len;
        if (available == 0) {
            cb->cap = cb->cap == 0 ? 8192 : cb->cap * 2;
            cb->buffer = realloc(cb->buffer, cb->cap);
            available = cb->cap - cb->len;
        }
        
        va_list args_copy;
        va_copy(args_copy, args);
        int needed = vsnprintf(cb->buffer + cb->len, available, fmt, args_copy);
        va_end(args_copy);
        
        if (needed < 0) {
            fprintf(stderr, "Encoding error\n");
            va_end(args);
            return;
        }
        
        if ((size_t)needed < available) {
            cb->len += needed;
            break;
        }
        
        cb->cap = cb->len + needed + 1;
        cb->buffer = realloc(cb->buffer, cb->cap);
    }
    
    va_end(args);
}

static const char *dtype_to_ptx(DType dtype) {
    switch (dtype) {
        case DTYPE_F32: return ".f32";
        case DTYPE_F16: return ".f16";
        case DTYPE_I32: return ".s32";
        case DTYPE_I8: return ".s8";
        case DTYPE_BOOL: return ".pred";
        default: return ".u32";
    }
}

static const char *reg_prefix(DType dtype) {
    switch (dtype) {
        case DTYPE_F32: return "%f";
        case DTYPE_F16: return "%h";
        case DTYPE_I32:
        case DTYPE_I8: return "%r";
        case DTYPE_BOOL: return "%p";
        default: return "%r";
    }
}

static void codegen_inst(CodeBuffer *cb, Inst *inst) {
    const char *dest_prefix = inst->dest ? reg_prefix(inst->dest->dtype) : "%r";
    const char *dtype_str = inst->dest ? dtype_to_ptx(inst->dest->dtype) : ".s32";
    
    switch (inst->op) {
        case OP_CONST:
            if (inst->dest->dtype == DTYPE_F32) {
                uint32_t bits = *(uint32_t*)&inst->constant.f32;
                emit(cb, "    mov%s %s%u, 0f%08X;\n",
                     dtype_str, dest_prefix, inst->dest->id, bits);
            } else {
                emit(cb, "    mov%s %s%u, %d;\n",
                     dtype_str, dest_prefix, inst->dest->id,
                     inst->constant.i32);
            }
            break;
            
        case OP_ADD:
            emit(cb, "    add%s %s%u, %s%u, %s%u;\n",
                 dtype_str, dest_prefix, inst->dest->id,
                 reg_prefix(inst->operands[0]->dtype), inst->operands[0]->id,
                 reg_prefix(inst->operands[1]->dtype), inst->operands[1]->id);
            break;
            
        case OP_MUL:
            emit(cb, "    mul%s %s%u, %s%u, %s%u;\n",
                 dtype_str, dest_prefix, inst->dest->id,
                 reg_prefix(inst->operands[0]->dtype), inst->operands[0]->id,
                 reg_prefix(inst->operands[1]->dtype), inst->operands[1]->id);
            break;
            
        case OP_FMA:
            emit(cb, "    fma.rn%s %s%u, %s%u, %s%u, %s%u;\n",
                 dtype_str, dest_prefix, inst->dest->id,
                 reg_prefix(inst->operands[0]->dtype), inst->operands[0]->id,
                 reg_prefix(inst->operands[1]->dtype), inst->operands[1]->id,
                 reg_prefix(inst->operands[2]->dtype), inst->operands[2]->id);
            break;
            
        case OP_LOAD:
            emit(cb, "    mad.wide.u32 %%rd_temp, %s%u, 4, %%rd%u;\n",
                 reg_prefix(inst->operands[1]->dtype), inst->operands[1]->id,
                 inst->operands[0]->id);
            emit(cb, "    ld.global%s %s%u, [%%rd_temp];\n",
                 dtype_str, dest_prefix, inst->dest->id);
            break;
            
        case OP_STORE:
            emit(cb, "    mad.wide.u32 %%rd_temp, %s%u, 4, %%rd%u;\n",
                 reg_prefix(inst->operands[1]->dtype), inst->operands[1]->id,
                 inst->operands[0]->id);
            emit(cb, "    st.global%s [%%rd_temp], %s%u;\n",
                 dtype_to_ptx(inst->operands[2]->dtype),
                 reg_prefix(inst->operands[2]->dtype), inst->operands[2]->id);
            break;
            
        case OP_THREAD_ID:
            emit(cb, "    mov.u32 %s%u, %%tid.x;\n", dest_prefix, inst->dest->id);
            break;
            
        case OP_BLOCK_ID:
            emit(cb, "    mov.u32 %s%u, %%ctaid.x;\n", dest_prefix, inst->dest->id);
            break;
            
        case OP_BARRIER:
            emit(cb, "    bar.sync 0;\n");
            break;
            
        case OP_RET:
            emit(cb, "    ret;\n");
            break;
            
        case OP_LOOP_BEGIN:
        case OP_LOOP_END:
        case OP_KV_CACHE_APPEND:
        case OP_SAMPLE_TOKEN:
        case OP_EOS_CHECK:
        case OP_UPDATE_POSITION:
            emit(cb, "    // %s (handled by interpreter)\n",
                 inst->op == OP_LOOP_BEGIN ? "LOOP_BEGIN" :
                 inst->op == OP_LOOP_END ? "LOOP_END" :
                 inst->op == OP_KV_CACHE_APPEND ? "KV_CACHE_APPEND" :
                 inst->op == OP_SAMPLE_TOKEN ? "SAMPLE_TOKEN" :
                 inst->op == OP_EOS_CHECK ? "EOS_CHECK" : "UPDATE_POSITION");
            break;
            
        default:
            emit(cb, "    // Unknown op %d\n", inst->op);
    }
}

char *codegen_ptx(Module *mod) {
    CodeBuffer cb = {0};
    
    emit(&cb, ".version 7.5\n");
    emit(&cb, ".target sm_75\n");
    emit(&cb, ".address_size 64\n\n");
    
    for (size_t f = 0; f < mod->func_count; f++) {
        Function *func = &mod->funcs[f];
        
        if (!func->is_kernel) continue;
        
        emit(&cb, ".visible .entry %s(\n", func->name);
        
        for (size_t i = 0; i < func->param_count; i++) {
            Value *param = &func->params[i];
            if (i > 0) emit(&cb, ",\n");
            
            if (param->mem_space == MEM_GLOBAL) {
                emit(&cb, "    .param .u64 .ptr .global param_%u", param->id);
            } else {
                emit(&cb, "    .param%s param_%u",
                     dtype_to_ptx(param->dtype), param->id);
            }
        }
        emit(&cb, "\n) {\n");
        
        emit(&cb, "    .reg .pred %%p<64>;\n");
        emit(&cb, "    .reg .s32 %%r<128>;\n");
        emit(&cb, "    .reg .f32 %%f<256>;\n");
        emit(&cb, "    .reg .u64 %%rd<64>;\n");
        emit(&cb, "    .reg .u64 %%rd_temp;\n\n");
        
        for (size_t i = 0; i < func->param_count; i++) {
            Value *param = &func->params[i];
            if (param->mem_space == MEM_GLOBAL) {
                emit(&cb, "    ld.param.u64 %%rd%u, [param_%u];\n",
                     param->id, param->id);
            } else {
                emit(&cb, "    ld.param%s %s%u, [param_%u];\n",
                     dtype_to_ptx(param->dtype),
                     reg_prefix(param->dtype), param->id,
                     param->id);
            }
        }
        emit(&cb, "\n");
        
        Block *block = func->entry;
        while (block) {
            for (size_t i = 0; i < block->inst_count; i++) {
                codegen_inst(&cb, &block->insts[i]);
            }
            block = block->next;
        }
        
        emit(&cb, "}\n\n");
    }
    
    return cb.buffer;
}
