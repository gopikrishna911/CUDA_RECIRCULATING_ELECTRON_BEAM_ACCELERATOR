#!/usr/bin/env bash
# build_nbins.sh -- the six test binaries for the N2 and N4 convergence runs, from the current source.
#   recirc_tracker_dt2 / _dt05   cavity time step dt = 2.0e-12 / 0.5e-12 s   (constants.h, line "constexpr double dt")
#   recirc_tracker_mt3 / _mt075  magnet Boris step MT_DT = 3.0e-13 / 0.75e-13 s (compile flag; constants.h untouched)
#   recirc_tracker_dy2 / _dy05   space-charge cell 2 / 0.5 mm: INJ_Ny, INJ_Nz, CAV_Ny, CAV_Nz = 31 / 121
# constants.h is copied to constants.h.orig, edited for one build at a time and restored after each; the script
# stops (and restores) if an edit does not change exactly the expected lines. The main binary is not rebuilt.
# CPU only; safe while GPU runs are going. Run in the run folder:   bash build_nbins.sh
cd "$(dirname "$0")" || exit 1
FLAGS="-O3 -std=c++17 -arch=sm_86 --fmad=false --prec-div=true --prec-sqrt=true -DMT_EDGE_DEG=0.0 -DMT_RAP=0.025 -DMT_ZGAP=0.025 -Xcompiler -fopenmp"
SRC="recirc_tracker.cu cavity_field.cu magnet.cu magnet_fieldmap.cu"
NVCC=${NVCC:-nvcc}
# constants.h must be in its production state before anything is copied (catches a skipped restore elsewhere)
grep -qE "^constexpr[[:space:]]+double[[:space:]]+dt[[:space:]]*=[[:space:]]*1\.0e-12;" constants.h || { echo "STOP: constants.h dt is not 1.0e-12"; exit 1; }
[ "$(grep -cE "^[[:space:]]*constexpr[[:space:]]+int[[:space:]]+(INJ_Ny|INJ_Nz|CAV_Ny|CAV_Nz)[[:space:]]*=[[:space:]]*61;" constants.h)" = 4 ] || { echo "STOP: constants.h grid is not 61 points"; exit 1; }
grep -qE "constexpr[[:space:]]+double[[:space:]]+R[[:space:]]*=[[:space:]]*0\.030?;" constants.h || { echo "STOP: constants.h R is not 0.030"; exit 1; }
cp constants.h constants.h.orig || exit 1
restore() { cp constants.h.orig constants.h; }
fail() { echo "STOP: $1"; restore; exit 1; }
changed() { diff constants.h.orig constants.h | grep -c '^>'; }

for pair in "dt2 2.0" "dt05 0.5"; do
  set -- $pair; tag=$1; v=$2
  sed -i -E "s/^(constexpr[[:space:]]+double[[:space:]]+dt[[:space:]]*=[[:space:]]*)1\.0e-12;/\1${v}e-12;/" constants.h
  [ "$(changed)" = 1 ] || fail "the dt edit for $tag did not change exactly one line"
  grep -n "^constexpr double dt" constants.h
  $NVCC $FLAGS $SRC -o recirc_tracker_$tag || fail "build $tag"
  restore; echo "built recirc_tracker_$tag"
done

$NVCC $FLAGS -DMT_DT=3.0e-13  $SRC -o recirc_tracker_mt3   || fail "build mt3";   echo "built recirc_tracker_mt3"
$NVCC $FLAGS -DMT_DT=0.75e-13 $SRC -o recirc_tracker_mt075 || fail "build mt075"; echo "built recirc_tracker_mt075"

for pair in "dy2 31" "dy05 121"; do
  set -- $pair; tag=$1; n=$2
  sed -i -E "s/^([[:space:]]*constexpr[[:space:]]+int[[:space:]]+(INJ_Ny|INJ_Nz|CAV_Ny|CAV_Nz)[[:space:]]*=[[:space:]]*)61;/\1${n};/" constants.h
  [ "$(changed)" = 4 ] || fail "the grid edit for $tag did not change exactly four lines"
  grep -nE "^[[:space:]]*constexpr[[:space:]]+int[[:space:]]+(INJ_Ny|INJ_Nz|CAV_Ny|CAV_Nz)" constants.h
  $NVCC $FLAGS $SRC -o recirc_tracker_$tag || fail "build $tag"
  restore; echo "built recirc_tracker_$tag"
done

diff -q constants.h constants.h.orig > /dev/null && echo "constants.h restored (identical to constants.h.orig)"
ls -l recirc_tracker_dt2 recirc_tracker_dt05 recirc_tracker_mt3 recirc_tracker_mt075 recirc_tracker_dy2 recirc_tracker_dy05
