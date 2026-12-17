#!/bin/bash
# AFNI @animal_warper (AW): affine + nonlinear (3dQwarp) alignment of the subject to a species
# template; the template brainmask is warped back to native space -> binary mask (input grid). CPU only.
# Usage: run_animalwarper.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]   (--gpu ignored)
# Template per species from $BEXM/weights/templates/<species>/ (see SOURCE.txt there):
#   -base brain.nii.gz (skull-stripped template) -skullstrip brainmask.nii.gz, as in the AW -help
#   example ("-base NMT_*_SS.nii.gz ... -skullstrip NMT_*_brainmask.nii.gz"); AW therefore also runs
#   on pig, whose only template is a brain-only average.
#   -feature_size per AW -help: "Use about 0.1 for mouse, 0.5 for macaque or rat. (def: 0.5)".
# Binaries: AFNI linux_rocky_8 build + libGLw/libXm from Ubuntu 22.04 debs (grg1 glibc 2.35;
# the linux_ubuntu_24_64 build needs glibc 2.38).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"
IN="$1"; OUT="$2"
AFNI_BIN="$BEXM/bin/afni_rocky8/linux_rocky_8"
AFNI_LIB="$BEXM/bin/afni_libs/usr/lib/x86_64-linux-gnu"
TD="$BEXM/weights/templates/$BEX_SPECIES"
bex_need "$AFNI_BIN/@animal_warper" "$AFNI_LIB/libGLw.so.1" "$TD/brain.nii.gz" "$TD/brainmask.nii.gz"
export PATH="$AFNI_BIN:$PATH" LD_LIBRARY_PATH="$AFNI_LIB:${LD_LIBRARY_PATH:-}"
export AFNI_NIFTI_TYPE_WARN=NO AFNI_ENVIRON_WARNINGS=NO AFNI_DONT_LOGFILE=YES OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONNOUSERSITE=1
case "$BEX_SPECIES" in mouse) FS=0.1 ;; *) FS=0.5 ;; esac
bex_prov animalwarper cpu "afni=$(head -1 "$AFNI_BIN/AFNI_version.txt")" "base=$TD/brain.nii.gz" "feature_size=$FS"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
cp "$IN" "$TMP/subj.nii.gz"; cp "$TD/brain.nii.gz" "$TMP/base.nii.gz"; cp "$TD/brainmask.nii.gz" "$TMP/base_mask.nii.gz"
cd "$TMP"
@animal_warper -input subj.nii.gz -input_abbrev subj -base base.nii.gz -base_abbrev base \
  -skullstrip base_mask.nii.gz -feature_size "$FS" -outdir aw -no_surfaces -ok_to_exist >aw.log 2>&1 \
  || { tail -n 40 aw.log >&2; exit 1; }
# native-space brainmask written by AW: <input_abbrev>_mask.nii.gz
[ -f aw/subj_mask.nii.gz ] || { tail -n 40 aw.log >&2; ls aw >&2; echo "AW produced no native mask" >&2; exit 1; }
bex_finalize aw/subj_mask.nii.gz "$IN" "$OUT"
