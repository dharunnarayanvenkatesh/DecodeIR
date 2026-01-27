/*
 * IR Printer
 * Human-readable output of IR for debugging
 */

#include "unified_types.h"
#include <stdio.h>

static const char *dtype_name(DType dtype) {
    switch (dtype) {
        case DTYPE_F32: return "f32";
        case DTYPE_F16: return "f16";
        case DTYPE_BF16: return "bf16";
        case DTYPE_I32: return "i32";
        case DTYPE_I8: return "i8";
        case DTYPE_BOOL: return "bool";
        default: return "unknown";
    }
}

static const char *op_name(OpKind op) {
    switch (op) {
        case OP_CONST: return "const";
        case OP_ADD: return "add";
        case OP_SUB: return "sub";
        case OP_MUL: return "mul";
        case OP_DIV: return "div";
        case OP_FMA: return "fma";
        case OP_EXP: return "exp";
        case OP_SQRT: return "sqrt";
        case OP_RSQRT: return "rsqrt";
        case OP_TANH: return "tanh";
        case OP_MATMUL: return "matmul";
        case OP_SOFTMAX: return "softmax";
        case OP_LAYERNORM: return "layernorm";
        case OP_GELU: return "gelu";
        case OP_ATTENTION: return "attention";
        case OP_LOAD: return "load";
        case OP_STORE: return "store";
        case OP_THREAD_ID: return "thread_id";
        case OP_BLOCK_ID: return "block_id";
        case OP_BARRIER: return "barrier";
        case OP_RET: return "ret";
        case OP_LT: return "lt";
        case OP_LOOP_BEGIN: return "loop_begin";
        case OP_LOOP_END: return "loop_end";
        case OP_KV_CACHE_APPEND: return "kv_cache_append";
        case OP_KV_CACHE_READ: return "kv_cache_read";
        case OP_SAMPLE_TOKEN: return "sample_token";
        case OP_EOS_CHECK: return "eos_check";
        case OP_UPDATE_POSITION: return "update_position";
        default: return "unknown";
    }
}

static void print_shape(Shape *s) {
    if (s->rank == 0) {
        printf("scalar");
        return;
    }
    printf("[");
    for (uint32_t i = 0; i < s->rank; i++) {
        if (i > 0) printf(",");
        printf("%u", s->dims[i]);
    }
    printf("]");
}

static void print_value(Value *v) {
    printf("%%%u:%s", v->id, dtype_name(v->dtype));
    if (!shape_is_scalar(&v->shape)) {
        printf("<");
        print_shape(&v->shape);
        printf(">");
    }
}

void print_function(Function *f) {
    printf("\n=== %s %s ===\n", f->is_kernel ? "kernel" : "device", f->name);
    
    printf("(");
    for (size_t i = 0; i < f->param_count; i++) {
        if (i > 0) printf(", ");
        print_value(&f->params[i]);
    }
    printf(")\n\n");
    
    Block *block = f->entry;
    while (block) {
        printf("bb%u:\n", block->id);
        
        for (size_t i = 0; i < block->inst_count; i++) {
            Inst *inst = &block->insts[i];
            
            if (inst->dest) {
                printf("  ");
                print_value(inst->dest);
                printf(" = ");
            } else {
                printf("  ");
            }
            
            printf("%s", op_name(inst->op));
            
            if (inst->op == OP_CONST) {
                if (inst->dest->dtype == DTYPE_F32) {
                    printf(" %f", inst->constant.f32);
                } else {
                    printf(" %d", inst->constant.i32);
                }
            } else if (inst->num_operands > 0) {
                for (size_t j = 0; j < inst->num_operands; j++) {
                    printf(" ");
                    print_value(inst->operands[j]);
                }
            }
            
            // Print op-specific attributes
            switch (inst->op) {
                case OP_LOOP_BEGIN:
                    printf(" max_iter=%u", inst->loop_begin.max_iterations);
                    break;
                case OP_SAMPLE_TOKEN:
                    printf(" vocab=%u temp=%.2f",
                           inst->sample.vocab_size,
                           inst->sample.temperature);
                    break;
                case OP_EOS_CHECK:
                    printf(" eos_id=%u", inst->eos_check.eos_id);
                    break;
                case OP_KV_CACHE_APPEND:
                    printf(" heads=%u dim=%u",
                           inst->kv_append.n_heads,
                           inst->kv_append.head_dim);
                    break;
                default:
                    break;
            }
            
            printf("\n");
        }
        
        block = block->next;
    }
    printf("\n");
}

void print_module(Module *mod) {
    printf("\n========================================\n");
    printf("MODULE: %zu functions\n", mod->func_count);
    printf("========================================\n");
    
    for (size_t i = 0; i < mod->func_count; i++) {
        print_function(&mod->funcs[i]);
    }
}
