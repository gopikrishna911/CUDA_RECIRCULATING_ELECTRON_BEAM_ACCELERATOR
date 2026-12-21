# Build the tracker and the verification codes. Run "make" in the repository root; the binaries go to work/, the
# folder every run starts from. Other GPUs: make CUDA_ARCH=sm_89 (the paper used sm_86, RTX A5000, and sm_89, RTX 4060
# Laptop).

CUDA_ARCH ?= sm_86
NVCC      ?= nvcc
NVFLAGS    = -O3 -std=c++17 -arch=$(CUDA_ARCH) --fmad=false --prec-div=true --prec-sqrt=true \
             -DMT_EDGE_DEG=0.0 -DMT_RAP=0.025 -DMT_ZGAP=0.025 -Xcompiler -fopenmp
LIB        = src/cavity_field.cu src/magnet.cu src/magnet_fieldmap.cu
SRC        = src/recirc_tracker.cu $(LIB)
HDR        = $(wildcard src/*.h src/*.cuh)

work/recirc_tracker: $(SRC) $(HDR)
	$(NVCC) $(NVFLAGS) $(SRC) -lcufft -o $@

verify: work/v2_poisson work/v3_magnet_matrix work/beam_path

# Lens-only interpass kick (xlin=1) with the Poisson or Gaussian kick: the tracker with runs/patch_xlin_xmode.py applied
work/recirc_tracker_xlin: runs/patch_xlin_xmode.py $(SRC) $(HDR)
	python3 runs/patch_xlin_xmode.py src/recirc_tracker.cu work/recirc_tracker_xlin.cu
	$(NVCC) $(NVFLAGS) -Isrc work/recirc_tracker_xlin.cu $(LIB) -lcufft -o $@

# Kicks of each source pass separately, with the tracker's own xmode=1,2 field code (runs/poisson_numbers.sh)
work/xkicks: analysis/make_xkicks.py src/recirc_tracker.cu $(HDR)
	python3 analysis/make_xkicks.py src/recirc_tracker.cu work/xkicks.cu
	$(NVCC) $(NVFLAGS) -diag-suppress 550 -Isrc work/xkicks.cu -lcufft -o $@

work/v2_poisson: verification/v2_poisson.cu $(SRC) $(HDR)
	$(NVCC) $(NVFLAGS) -Isrc verification/v2_poisson.cu $(LIB) -o $@

work/v3_magnet_matrix: verification/v3_magnet_matrix.cpp $(HDR)
	g++ -O2 -std=c++17 -Isrc verification/v3_magnet_matrix.cpp -o $@

work/beam_path: verification/beam_path.cpp $(HDR)
	g++ -O2 -std=c++17 -Isrc verification/beam_path.cpp -o $@

clean:
	rm -f work/recirc_tracker work/v2_poisson work/v3_magnet_matrix work/beam_path work/recirc_tracker_xlin work/xkicks

.PHONY: verify clean
