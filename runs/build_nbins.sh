#!/usr/bin/env bash
# build_nbins.sh -- the six test binaries for the N2 and N4 convergence runs, from the current source.
#   recirc_tracker_dt2 / _dt05   cavity time step dt = 2.0e-12 / 0.5e-12 s   (src/constants.h, line "constexpr double dt")
#   recirc_tracker_mt3 / _mt075  magnet Boris step MT_DT = 3.0e-13 / 0.75e-13 s (compile flag; src/constants.h untouched)
#   recirc_tracker_dy2 / _dy05   space-charge cell 2 / 0.5 mm: INJ_Ny, INJ_Nz, CAV_Ny, CAV_Nz = 31 / 121
# src/constants.h is copied to src/constants.h.orig, edited for one build at a time and restored after each; the script
# stops (and restores) if an edit does not change exactly the expected lines. The main binary is not rebuilt.
# CPU only; safe while GPU runs are going. Run from the repository root:   bash runs/build_nbins.sh
cd "$(dirname "$0")/.." || exit 1
FLAGS="-O3 -std=c++17 -arch=sm_86 --fmad=false --prec-div=true --prec-sqrt=true -DMT_EDGE_DEG=0.0 -DMT_RAP=0.025 -DMT_ZGAP=0.025 -Xcompiler -fopenmp"
SRC="src/recirc_tracker.cu src/cavity_field.cu src/magnet.cu src/magnet_fieldmap.cu"
NVCC=${NVCC:-nvcc}
# src/constants.h must be in its production state before anything is copied (catches a skipped restore elsewhere)
grep -qE "^constexpr[[:space:]]+double[[:space:]]+dt[[:space:]]*=[[:space:]]*1\.0e-12;" src/constants.h || { echo "STOP: src/constants.h dt is not 1.0e-12"; exit 1; }
[ "$(grep -cE "^[[:space:]]*constexpr[[:space:]]+int[[:space:]]+(INJ_Ny|INJ_Nz|CAV_Ny|CAV_Nz)[[:space:]]*=[[:space:]]*61;" src/constants.h)" = 4 ] || { echo "STOP: src/constants.h grid is not 61 points"; exit 1; }
grep -qE "constexpr[[:space:]]+double[[:space:]]+R[[:space:]]*=[[:space:]]*0\.030?;" src/constants.h || { echo "STOP: src/constants.h R is not 0.030"; exit 1; }
cp src/constants.h src/constants.h.orig || exit 1
restore() { cp src/constants.h.orig src/constants.h; }
fail() { echo "STOP: $1"; restore; exit 1; }
changed() { diff src/constants.h.orig src/constants.h | grep -c '^>'; }

for pair in "dt2 2.0" "dt05 0.5"; do
  set -- $pair; tag=$1; v=$2
  sed -i -E "s/^(constexpr[[:space:]]+double[[:space:]]+dt[[:space:]]*=[[:space:]]*)1\.0e-12;/\1${v}e-12;/" src/constants.h
  [ "$(changed)" = 1 ] || fail "the dt edit for $tag did not change exactly one line"
  grep -n "^constexpr double dt" src/constants.h
  $NVCC $FLAGS $SRC -o work/recirc_tracker_$tag || fail "build $tag"
  restore; echo "built recirc_tracker_$tag"
done

$NVCC $FLAGS -DMT_DT=3.0e-13  $SRC -o work/recirc_tracker_mt3   || fail "build mt3";   echo "built recirc_tracker_mt3"
$NVCC $FLAGS -DMT_DT=0.75e-13 $SRC -o work/recirc_tracker_mt075 || fail "build mt075"; echo "built recirc_tracker_mt075"

for pair in "dy2 31" "dy05 121"; do
  set -- $pair; tag=$1; n=$2
  sed -i -E "s/^([[:space:]]*constexpr[[:space:]]+int[[:space:]]+(INJ_Ny|INJ_Nz|CAV_Ny|CAV_Nz)[[:space:]]*=[[:space:]]*)61;/\1${n};/" src/constants.h
  [ "$(changed)" = 4 ] || fail "the grid edit for $tag did not change exactly four lines"
  grep -nE "^[[:space:]]*constexpr[[:space:]]+int[[:space:]]+(INJ_Ny|INJ_Nz|CAV_Ny|CAV_Nz)" src/constants.h
  $NVCC $FLAGS $SRC -o work/recirc_tracker_$tag || fail "build $tag"
  restore; echo "built recirc_tracker_$tag"
done

diff -q src/constants.h src/constants.h.orig > /dev/null && echo "src/constants.h restored (identical to src/constants.h.orig)"
ls -l work/recirc_tracker_dt2 work/recirc_tracker_dt05 work/recirc_tracker_mt3 work/recirc_tracker_mt075 work/recirc_tracker_dy2 work/recirc_tracker_dy05
