#!/bin/bash
# AIDAmri (aswendtlab/AIDAmri) T2 preprocessing brain extraction -> binary mask on the input grid.
# Usage: run_aidamri.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]   (CPU only; --gpu ignored)
# Reproduces bin/2.1_T2PreProcessing/preProcessing_T2.py with its defaults, calling the repo code:
#   input reoriented (exact voxel permutation/flip) to LIP, the orientation header_check() demands;
#   default bias correction "-b mico" (applyMICO.run_MICO, seed AIDAMRI_MICO_SEED=0);
#   default "--bet bet": common.bet.applyBET(frac=0.15, radius=45, horizontal_gradient=0.0,
#   center=None -> robust -R) = affine x10 -> header LIP->LPI swap -> FSL BET -> swap back -> x0.1.
# AIDAmri has a single (mouse/rat) parameter set and no species presets: the same defaults run on
# every species. bex_finalize maps the LIP mask back to the input voxel order exactly.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"; bex_fsl
IN="$1"; OUT="$2"
AIDA="$BEXM/repos/AIDAmri"
PY="$BEXM/envs/aidamri/bin/python"
bex_need "$PY" "$AIDA/bin/common/bet.py" "$AIDA/bin/2.1_T2PreProcessing/applyMICO.py" "$FSLDIR/bin/bet"
export PYTHONNOUSERSITE=1 AIDAMRI_MICO_SEED="${AIDAMRI_MICO_SEED:-0}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
bex_prov aidamri cpu "aidamri_commit=$(git -C "$AIDA" rev-parse --short HEAD 2>/dev/null)" frac=0.15 radius=45 bias=mico
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
"$PY" - "$IN" "$TMP" "$AIDA" <<'PYEOF'
import os, sys
import nibabel as nib
import numpy as np

in_path, work, aida = sys.argv[1:4]
sys.path.insert(0, os.path.join(aida, "bin"))
sys.path.insert(0, os.path.join(aida, "bin", "2.1_T2PreProcessing"))
from common.bet import applyBET  # noqa: E402
import applyMICO  # noqa: E402

# creat_brkraw_backup + header_check: float32 working copy in LIP with qform/sform code 1
img = nib.load(in_path)
ornt = nib.orientations.ornt_transform(nib.io_orientation(img.affine),
                                       nib.orientations.axcodes2ornt(("L", "I", "P")))
lip = img.as_reoriented(ornt)
data = lip.get_fdata(dtype=np.float32)
hdr = lip.header.copy()
hdr.set_data_dtype(np.float32)
hdr.set_xyzt_units("mm", "sec")
staged = os.path.join(work, "T2w.nii.gz")
out = nib.Nifti1Image(data, lip.affine, header=hdr)
out.set_qform(lip.affine, code=1)
out.set_sform(lip.affine, code=1)
nib.save(out, staged)
assert nib.aff2axcodes(nib.load(staged).affine) == ("L", "I", "P")

bias = applyMICO.run_MICO(staged, work)
b = nib.load(bias)
b.set_qform(b.affine, code=1)
b.set_sform(b.affine, code=1)
nib.save(b, bias)

_, mask = applyBET(input_file=bias, frac=0.15, radius=45, horizontal_gradient=0.0,
                   use_bet4animal=False, center=None, return_mask=True, output_path=work,
                   verbose=True)
os.replace(mask, os.path.join(work, "aidamri_mask.nii.gz"))
PYEOF
bex_finalize "$TMP/aidamri_mask.nii.gz" "$IN" "$OUT"
