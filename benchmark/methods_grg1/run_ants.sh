#!/bin/bash
# ANTs antsBrainExtraction.sh (TA) -> binary brain mask (input grid). CPU (--gpu ignored).
# human (or BEX_SPECIES unset): OASIS/MICCAI2012 template, code path below the animal block (unchanged).
# animals: species whole-head template pair from $BEXM/weights/templates/<species>/ (see SOURCE.txt):
#   -e head.nii.gz (skull-on, intensities 0..1000) -m brainmask.nii.gz; no registration mask (-f) exists.
#   -c tissue classes per template contrast, from antsBrainExtraction.sh -help:
#      "-c 3x1x2x3 for T1" (default; macaque NMT, dog Datta, rabbit RBT) / "-c 3x3x2x1 for T2" (marmoset MBM, rat SIGMA, mouse ANTsXNet).
#   No whole-head template (pig: only brain-only averages exist) -> exit 3 (-e must contain the head).
# Seeding (PROTOCOL §10, 2026-12-10): -u 0 = fixed seed (antsBrainExtraction exports ANTS_RANDOM_SEED=19650218 for
# antsRegistration/Atropos when unset); with the fixed ITK thread count results are reproducible. The tool's
# default -u 1 (clock seed) was used by v1 and gave repeat-to-repeat Dice 0.63-0.68 on one macaque cell.
# BEX_ANTS_U=1 restores clock seeding; it is set ONLY by the stochasticity experiment
# (benchmark/slurm/ants_stochasticity.py), never by the sweep.
U="${BEX_ANTS_U:-0}"
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"; bex_ants
IN="$1"; OUT="$2"; PY="$(bex_pyenv bex-harness)"
if [ "$BEX_SPECIES" != human ]; then
  TD="$BEXM/weights/templates/$BEX_SPECIES"
  [ -f "$TD/brainmask.nii.gz" ] || bex_infra "no template dir for species '$BEX_SPECIES' ($TD)"
  [ -f "$TD/head.nii.gz" ] || bex_skip "antsBrainExtraction needs a whole-head (skull-on) species template; none exists for $BEX_SPECIES (only brain-only averages, see $TD/SOURCE.txt)"
  case "$BEX_SPECIES" in marmoset|rat|mouse) C="3x3x2x1" ;; *) C="3x1x2x3" ;; esac
  export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="${BEX_ANTS_THREADS:-4}"
  bex_prov ants cpu "ants=$(antsRegistration --version | head -1 | awk '{print $3}')" "template=$TD/head.nii.gz" "c=$C"
  TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
  antsBrainExtraction.sh -d 3 -a "$IN" -e "$TD/head.nii.gz" -m "$TD/brainmask.nii.gz" -c "$C" -u "$U" -o "$TMP/ants_" >"$TMP/log" 2>&1 \
    || { tail -n 30 "$TMP/log" >&2; exit 1; }
  BM="$TMP/ants_BrainExtractionMask.nii.gz"; [ -f "$BM" ] || { tail -n 30 "$TMP/log" >&2; echo "no ANTs mask" >&2; exit 1; }
  bex_finalize "$BM" "$IN" "$OUT"
  exit 0
fi
T="$BEXM/weights/ants_template/MICCAI2012-Multi-Atlas-Challenge-Data"
E="$T/T_template0.nii.gz"; M="$T/T_template0_BrainCerebellumProbabilityMask.nii.gz"; F="$T/T_template0_BrainCerebellumRegistrationMask.nii.gz"
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="${BEX_ANTS_THREADS:-4}"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
antsBrainExtraction.sh -d 3 -a "$IN" -e "$E" -m "$M" -f "$F" -u "$U" -o "$TMP/ants_" >/dev/null 2>&1
BM="$TMP/ants_BrainExtractionMask.nii.gz"; [ -f "$BM" ] || { echo "no ANTs mask" >&2; exit 1; }
"$PY" - "$BM" "$IN" "$OUT" <<'PY'
import sys, numpy as np, nibabel as nb
m,ref,out=sys.argv[1:4]; d=(np.asanyarray(nb.load(m).dataobj)>0.5).astype("uint8"); r=nb.load(ref)
h=r.header.copy(); h.set_data_dtype("uint8"); nb.Nifti1Image(d,r.affine,h).to_filename(out)
assert d.sum()>0,"empty"; print("ants vox",int(d.sum()))
PY
