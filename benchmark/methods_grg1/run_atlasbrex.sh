#!/bin/bash
# atlasBREX (Lohmeier et al. 2019): FLIRT + FNIRT registration of a whole-head species template (-nb) and
# its brain-extracted counterpart (-b) to the target; the warped template brain mask is the result. CPU only.
# Usage: run_atlasbrex.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]   (--gpu ignored)
# Templates: $BEXM/weights/templates/<species>/{head,brain}.nii.gz (see SOURCE.txt). atlasBREX requires a
# whole-head -nb template: species without one (pig) -> exit 3.
# Parameters (README "Step 2" example): -reg 1 (FNIRT, membrane energy; the default) -w 10,10,10 -f 0.2;
# -msk b,0.5,0,0 (default binarisation); animals add -vox 1 ("provisional voxel-size adjustment", the
# tool's scaling of sub-mm voxels to ~1 mm for FSL); -f is numeric so the interactive fsleyes pilot is skipped.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"
IN="$1"; OUT="$2"
ENV="$BEXM/envs/bex-atlasbrex"; ABREX="$BEXM/repos/atlasBREX/atlasBREX.sh"
TD="$BEXM/weights/templates/$BEX_SPECIES"
bex_need "$ENV/bin/fnirt" "$ENV/bin/applywarp" "$ABREX" "$TD/brainmask.nii.gz"
[ -f "$TD/head.nii.gz" ] || bex_skip "atlasBREX needs a whole-head (-nb) species template; none exists for $BEX_SPECIES (only brain-only averages, see $TD/SOURCE.txt)"
export FSLDIR="$ENV" FSLOUTPUTTYPE=NIFTI_GZ PATH="$ENV/bin:$PATH"
VOX=1; [ "$BEX_SPECIES" = human ] && VOX=0
bex_prov atlasbrex cpu "atlasbrex=$(git -C "$BEXM/repos/atlasBREX" rev-parse --short HEAD)" "nb=$TD/head.nii.gz" "vox=$VOX"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
cp "$TD/head.nii.gz" "$TMP/nb.nii.gz"; cp "$TD/brain.nii.gz" "$TMP/b.nii.gz"; cp "$IN" "$TMP/target.nii.gz"
cp "$ABREX" "$TMP/atlasBREX.sh"   # atlasBREX requires script, templates and target in one folder
cd "$TMP"
bash atlasBREX.sh -b b.nii.gz -nb nb.nii.gz -h target.nii.gz -f 0.2 -reg 1 -w 10,10,10 -msk b,0.5,0,0 -vox "$VOX" -t 1 \
  </dev/null >abrex.log 2>&1 || { tail -n 40 abrex.log >&2; exit 1; }
# atlasBREX's final product is target_brain.nii.gz = target_orig x warped template mask (binary_mask():
# fslmaths orig -nan -mul b_high_msk). Its binarised b_high_msk_ copy is deleted unconditionally by the
# same function (`rm *msk*`, independent of -t), so the mask is the support of that product (|x| > 0).
[ -f target_brain.nii.gz ] || { tail -n 40 abrex.log >&2; ls >&2; echo "atlasBREX produced no target_brain" >&2; exit 1; }
fslmaths target_brain.nii.gz -abs -bin abrex_mask.nii.gz
bex_finalize abrex_mask.nii.gz "$IN" "$OUT"
