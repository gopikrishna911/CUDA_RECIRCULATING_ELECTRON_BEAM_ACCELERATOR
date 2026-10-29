# Build the tracker and the verification codes. Run "make" in the repository root.
# Other GPUs: make CUDA_ARCH=sm_89 (the paper used sm_86, RTX A5000, and sm_89, RTX 4060 Laptop).

CUDA_ARCH ?= sm_86
NVCC      ?= nvcc
NVFLAGS    = -O3 -std=c++17 -arch=$(CUDA_ARCH) --fmad=false --prec-div=true --prec-sqrt=true \
             -DMT_EDGE_DEG=0.0 -DMT_RAP=0.025 -DMT_ZGAP=0.025 -Xcompiler -fopenmp
SRC        = recirc_tracker.cu cavity_field.cu magnet.cu magnet_fieldmap.cu
HDR        = $(wildcard *.h *.cuh)

recirc_tracker: $(SRC) $(HDR)
	$(NVCC) $(NVFLAGS) $(SRC) -o $@

verify: v2_poisson v3_magnet_matrix beam_path

v2_poisson: verification/v2_poisson.cu $(SRC) $(HDR)
	$(NVCC) $(NVFLAGS) -I. verification/v2_poisson.cu cavity_field.cu magnet.cu magnet_fieldmap.cu -o $@

v3_magnet_matrix: verification/v3_magnet_matrix.cpp $(HDR)
	g++ -O2 -std=c++17 -I. verification/v3_magnet_matrix.cpp -o $@

beam_path: verification/beam_path.cpp $(HDR)
	g++ -O2 -std=c++17 -I. verification/beam_path.cpp -o $@

clean:
	rm -f recirc_tracker v2_poisson v3_magnet_matrix beam_path

.PHONY: verify clean
