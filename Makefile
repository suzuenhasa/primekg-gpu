NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= sm_75
NVCCFLAGS = -O3 -std=c++17 -arch=$(ARCH) -Xcompiler "-O3 -march=native -fopenmp -Wall -Wextra" -lgomp

all: primekg-gpu

primekg-gpu: src/primekg_gpu.cu
	$(NVCC) $(NVCCFLAGS) $< -o $@

clean:
	rm -f primekg-gpu

.PHONY: all clean
