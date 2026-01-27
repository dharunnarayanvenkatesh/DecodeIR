/*
 * Arena Allocator
 * Fast bump allocator for compiler data structures
 */

#include "unified_types.h"
#include <stdlib.h>
#include <string.h>

#define ARENA_BLOCK_SIZE (2 * 1024 * 1024)
#define ALIGN_UP(n, a) (((n) + (a) - 1) & ~((a) - 1))

Arena *arena_create(size_t block_size) {
    Arena *a = malloc(sizeof(Arena));
    a->block_size = block_size > 0 ? block_size : ARENA_BLOCK_SIZE;
    a->current = NULL;
    return a;
}

void *arena_alloc(Arena *a, size_t size) {
    size = ALIGN_UP(size, 8);
    
    if (!a->current || a->current->used + size > a->current->size) {
        size_t block_size = size > a->block_size ? size : a->block_size;
        ArenaBlock *block = malloc(sizeof(ArenaBlock) + block_size);
        block->next = a->current;
        block->used = 0;
        block->size = block_size;
        a->current = block;
    }
    
    void *ptr = a->current->data + a->current->used;
    a->current->used += size;
    memset(ptr, 0, size);
    return ptr;
}

void arena_destroy(Arena *a) {
    ArenaBlock *block = a->current;
    while (block) {
        ArenaBlock *next = block->next;
        free(block);
        block = next;
    }
    free(a);
}

char *arena_strdup(Arena *a, const char *str) {
    size_t len = strlen(str);
    char *copy = arena_alloc(a, len + 1);
    memcpy(copy, str, len);
    copy[len] = '\0';
    return copy;
}
