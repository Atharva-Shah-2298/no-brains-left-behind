#!/bin/bash
# AFNI 3dSkullStrip -> binary brain mask on the input grid. CPU only (--gpu ignored).
# Usage: run_afni_3dskullstrip.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# Binaries: AFNI linux_rocky_8 build (glibc 2.28; the linux_ubuntu_24_64 build needs glibc 2.38,
# grg1 has 2.35) + libGLw/libXm from Ubuntu 22.04 debs (dpkg -x, no root) on LD_LIBRARY_PATH.
# Species presets = the modes listed in `3dSkullStrip -help`: -monkey, -marmoset, -rat
# ("By default, no_touchup is used with the rat"). Species without a mode get the closest mode by
# brain size/taxon, a rule declared a priori and shared with bet4animal (not chosen from outcomes):
# mouse -> -rat (rodent), rabbit (~10 mL) -> -marmoset (~8 mL), pig/dog (~70-110 mL) -> -monkey,
# human -> default.
# Mask = AFNI-documented brain envelope: -mask_vol values >= 4 (help: "step(b-3.01)" =
# voxels whose centre lies inside the final surface).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"
IN="$1"; OUT="$2"
AFNI_BIN="$BEXM/bin/afni_rocky8/linux_rocky_8"
AFNI_LIB="$BEXM/bin/afni_libs/usr/lib/x86_64-linux-gnu"
bex_need "$AFNI_BIN/3dSkullStrip" "$AFNI_LIB/libGLw.so.1" "$AFNI_LIB/libXm.so.4"
export PATH="$AFNI_BIN:$PATH" LD_LIBRARY_PATH="$AFNI_LIB:${LD_LIBRARY_PATH:-}"
export AFNI_NIFTI_TYPE_WARN=NO AFNI_ENVIRON_WARNINGS=NO AFNI_DONT_LOGFILE=YES OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
case "$BEX_SPECIES" in
  rat|mouse)       MODE="-rat" ;;
  macaque|pig|dog) MODE="-monkey" ;;
  marmoset|rabbit) MODE="-marmoset" ;;
  human)           MODE="" ;;
  *)               bex_infra "unknown BEX_SPECIES=$BEX_SPECIES" ;;
esac
bex_prov afni_3dskullstrip cpu "afni=$(cat "$AFNI_BIN/AFNI_version.txt" | head -1)" "mode=${MODE:-default}"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
cd "$TMP"
# 3dSkullStrip hard input limit: its normalization refuses volumes with < 16 slices in any axis
# ("ERROR: Too few slices (< 16) in at least one dimension"), e.g. thin-slab rat RARE (12 slices).
read -r NX NY NZ _ < <(3dinfo -n4 "$IN")
for n in "$NX" "$NY" "$NZ"; do
  [ "$n" -ge 16 ] || bex_skip "3dSkullStrip requires >= 16 slices per axis; input is ${NX}x${NY}x${NZ}"
done
3dSkullStrip -input "$IN" -prefix "$TMP/ss_mask.nii.gz" -mask_vol $MODE
bex_finalize "$TMP/ss_mask.nii.gz" "$IN" "$OUT" --thr 3.01
