#!/usr/bin/env bash
# run_xcheck.sh -- implementation test of the interpass kick with xmode=1 (one Gaussian per pass) and
# xmode=2 (rest-frame Poisson grid per pass).
# The tracker's own xmode=1,2 code (device and host parts, the source loader and the XKick struct, cut from
# src/recirc_tracker.cu by make_xcheck.py and compiled for the GPU) against xref.py (an independent NumPy
# calculation with the same steps), particle by particle, on one set of centre dumps. Every 950th record of
# each pass is a test particle; all records of the other passes are the sources.
# Expected: largest relative difference about 1e-5 or below for both modes. The xcheck lines also give the
# kernel time per test particle.
# Run from work/, with the prefix of the fgsld dumps (default: fgsld in work/):
#   bash ../verification/harness/run_xcheck.sh path/to/fgsld
set -e
H=$(realpath ../verification/harness); P=$(realpath -m "${1:-fgsld}"); D=xcheck_run
ls ${P}_p01_centre.bin > /dev/null
mkdir -p $D
python3 $H/make_xcheck.py ../src/recirc_tracker.cu $D/xcheck.cu
nvcc -O3 -std=c++17 -arch=${CUDA_ARCH:-sm_86} --fmad=false --prec-div=true --prec-sqrt=true -Xcompiler -fopenmp \
     -diag-suppress 550 -I../src $D/xcheck.cu -lcufft -o $D/xcheck
cd $D
./xcheck $P 250 1 950 > xcheck_x1.log || { tail -n 5 xcheck_x1.log; exit 1; }
python3 $H/xref.py $P 250 1 950 ref_x1.npz 192 96 > ref_x1.log
python3 $H/compare_xcheck.py xcheck_x1.txt ref_x1.npz
./xcheck $P 250 2 950 > xcheck_x2.log || { tail -n 5 xcheck_x2.log; exit 1; }
python3 $H/xref.py $P 250 2 950 ref_x2.npz 192 96 > ref_x2.log
python3 $H/compare_xcheck.py xcheck_x2.txt ref_x2.npz
grep xcheck xcheck_x1.log xcheck_x2.log
