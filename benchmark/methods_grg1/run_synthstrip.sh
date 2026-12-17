#!/bin/bash
# SynthStrip (nipreps reimpl, GPU) -> binary brain mask (input grid).
# Usage: run_synthstrip.sh <in> <out> [--gpu]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"
IN="$1"; OUT="$2"; PY="$(bex_pyenv bex-synthstrip)"
MODEL="$FREESURFER_HOME/models/synthstrip.1.pt"
G=""; [ "${3:-}" = "--gpu" ] && G="-g" || export CUDA_VISIBLE_DEVICES=""
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
if [ "$BEX_SPECIES" != human ]; then
  # Cross-species only (human path below is unchanged). Small-FOV fix from mbe_ref
  # run_synthstrip.sh / METHOD_CONFIG_AUDIT.md S2: SynthStrip conforms to 1 mm, so a brain in a
  # <150 mm FOV spans too few voxels; inflate the voxel SPACING (header only, direction cosines
  # kept, centred origin) so max FOV = 180 mm, then re-stamp the original geometry on the mask
  # (voxel grid 1:1). FOV >= 150 mm passes through untouched. Empty masks are written (exit 0).
  SRC="$TMP/ss_in.nii.gz"
  RS="$("$(bex_pyenv bex-harness)" - "$IN" "$SRC" <<'PY'
import sys, numpy as np, nibabel as nb
src, dst = sys.argv[1:3]; im = nb.load(src)
z = np.array(im.header.get_zooms()[:3], float); s = np.array(im.shape[:3], float); fov = float((s * z).max())
if fov >= 150.0:
    print("0"); sys.exit()
sc = 180.0 / fov; R = im.affine[:3, :3]; nR = R / np.linalg.norm(R, axis=0, keepdims=True) * (z * sc)
A = np.eye(4); A[:3, :3] = nR; A[:3, 3] = -nR.dot((s - 1) / 2.0)
o = nb.Nifti1Image(np.asanyarray(im.dataobj), A); o.header.set_zooms(tuple(z * sc)); nb.save(o, dst)
print(f"{sc:.4f}")
PY
)"
  [ "$RS" = 0 ] && SRC="$IN"
  bex_prov synthstrip "$([ -n "$G" ] && echo cuda || echo cpu)" fov_rescale="$RS"
  "$PY" -m nipreps.synthstrip -i "$SRC" -m "$TMP/mask.nii.gz" --model "$MODEL" $G >&2
  bex_finalize "$TMP/mask.nii.gz" "$IN" "$OUT"
  exit 0
fi
"$PY" -m nipreps.synthstrip -i "$IN" -m "$TMP/mask.nii.gz" --model "$MODEL" $G >/dev/null 2>&1
"$PY" - "$TMP/mask.nii.gz" "$IN" "$OUT" <<'PY'
import sys, numpy as np, nibabel as nb
m,ref,out=sys.argv[1:4]; d=(np.asanyarray(nb.load(m).dataobj)>0.5).astype("uint8"); r=nb.load(ref)
h=r.header.copy(); h.set_data_dtype("uint8"); nb.Nifti1Image(d,r.affine,h).to_filename(out)
assert d.sum()>0,"empty"; print("synthstrip vox",int(d.sum()))
PY
