# Makefile for GPU-Resident LLM Compiler
# Complete build system for all components

NVCC = nvcc
CC = gcc

# Compiler flags
NVCC_FLAGS = -arch=sm_75 -O2 -std=c++11 -Xcompiler -Wall
CC_FLAGS = -Wall -Wextra -O2 -std=c11

# CUDA paths
CUDA_PATH = /usr/local/cuda
CUDA_INC = -I$(CUDA_PATH)/include
CUDA_LIB = -L$(CUDA_PATH)/lib64 -lcudart -lcuda

# Source files
C_SRCS = arena.c \
         ir_builder.c \
         ptx_codegen.c \
         decode_setup.c \
         ir_printer.c \
         gpu_runtime.c \
         main.c

CU_SRCS = gpu_interpreter.cu

# Object files
C_OBJS = $(C_SRCS:.c=.o)
CU_OBJS = $(CU_SRCS:.cu=.o)

# Target
TARGET = gpu_llm_compiler

all: $(TARGET)

$(TARGET): $(C_OBJS) $(CU_OBJS)
	$(NVCC) $(NVCC_FLAGS) -o $@ $^ $(CUDA_LIB)

# Compile C files
%.o: %.c unified_types.h
	$(CC) $(CC_FLAGS) $(CUDA_INC) -c $< -o $@

# Compile CUDA files
%.o: %.cu unified_types.h
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

clean:
	rm -f $(C_OBJS) $(CU_OBJS) $(TARGET)

run: $(TARGET)
	./$(TARGET)

test: $(TARGET)
	@echo "Running complete test suite..."
	./$(TARGET)

# Individual tests
test-vector: $(TARGET)
	@echo "Testing vector addition..."
	./$(TARGET) 2>&1 | grep -A 20 "TEST 1"

test-decode: $(TARGET)
	@echo "Testing decode loop..."
	./$(TARGET) 2>&1 | grep -A 20 "TEST 2"

test-e2e: $(TARGET)
	@echo "Testing end-to-end..."
	./$(TARGET) 2>&1 | grep -A 20 "TEST 3"

.PHONY: all clean run test test-vector test-decode test-e2e
