#!/usr/bin/env bash
# run_harness.sh -- implementation test of the interpass kick (Sec. III C).
# The tracker's own kick code (the kick function, the source loader and the kernel's centre-plane kick block,
# cut from src/recirc_tracker.cu by make_harness.py and compiled for the CPU in single precision) against
# analysis/crossing_dump.py --soft-lab, particle by particle, on ten synthetic 1500-particle centre dumps
# (make_syn.py, seed 7). Every particle is both a test particle and a source.
# Expected: largest vertical-kick difference about 2e-6 mrad (fixed kernel); with "old", about 4e-7 mrad.
# Run from work/:   bash ../verification/harness/run_harness.sh         (fixed kernel, as in the source)
#                   bash ../verification/harness/run_harness.sh old     (old softening put back, script without --soft-lab)
set -e
H=../verification/harness; D=harness_run${1:+_$1}
mkdir -p $D
python3 $H/make_syn.py $D
python3 $H/make_harness.py ../src/recirc_tracker.cu $D/xharness.cpp $1
g++ -O2 -std=c++17 $D/xharness.cpp -o $D/xharness
SL=--soft-lab; [ "$1" = old ] && SL=
cd $D
./xharness syn 1 20000 > xharness.log
python3 ../../analysis/crossing_dump.py --prefix syn --ninj 1 --nsrc 20000 $SL > crossing_syn.txt
cd ..
python3 $H/compare.py $D
