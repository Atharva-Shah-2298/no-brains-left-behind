#!/bin/bash
# ROBEX (HY, human atlas + RF) -> binary brain mask (input grid). CPU-only binary.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"
IN="$1"; OUT="$2"; ROBEX_DIR="$BEXM/bin/ROBEX"; PY="$(bex_pyenv bex-harness)"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
if [ "$BEX_SPECIES" != human ]; then
  # Cross-species only (human path below is unchanged). Human-scale-FOV fallback from mbe_ref
  # run_robex.sh: ROBEX registers to a human atlas in world mm and diverges on small FOVs. Run it
  # directly first; if that fails, rerun on a copy whose voxel SPACING is inflated (header only,
  # direction cosines kept, centred origin, scale = max(180/maxFOV, 1)) and re-stamp the original
  # geometry on the mask (voxel grid 1:1). Empty masks are written (exit 0).
  bex_prov robex cpu
  set +e
  bash "$ROBEX_DIR/runROBEX.sh" "$IN" "$TMP/stripped.nii.gz" "$TMP/mask.nii.gz" 1 >&2
  RC=$?
  set -e
  if [ "$RC" -ne 0 ] || [ ! -f "$TMP/mask.nii.gz" ]; then
    echo "robex: direct run failed (rc=$RC); retrying with human-scaled FOV" >&2
    rm -f "$TMP/mask.nii.gz" "$TMP/stripped.nii.gz"
    "$PY" - "$IN" "$TMP/scaled_in.nii.gz" <<'PY' >&2
import sys, numpy as np, nibabel as nb
src, dst = sys.argv[1:3]; im = nb.load(src)
z = np.array(im.header.get_zooms()[:3], float); s = np.array(im.shape[:3], float); fov = float((s * z).max())
sc = max(180.0 / fov, 1.0); R = im.affine[:3, :3]; nR = R / np.linalg.norm(R, axis=0, keepdims=True) * (z * sc)
A = np.eye(4); A[:3, :3] = nR; A[:3, 3] = -nR.dot((s - 1) / 2.0)
o = nb.Nifti1Image(np.asanyarray(im.dataobj), A); o.header.set_zooms(tuple(z * sc)); nb.save(o, dst)
print(f"robex: human-scaled FOV maxfov={fov:.1f}mm scale={sc:.4f}")
PY
    bash "$ROBEX_DIR/runROBEX.sh" "$TMP/scaled_in.nii.gz" "$TMP/stripped.nii.gz" "$TMP/mask.nii.gz" 1 >&2
  fi
  [ -f "$TMP/mask.nii.gz" ] || { echo "robex: no mask produced" >&2; exit 1; }
  bex_finalize "$TMP/mask.nii.gz" "$IN" "$OUT"
  exit 0
fi
bash "$ROBEX_DIR/runROBEX.sh" "$IN" "$TMP/stripped.nii.gz" "$TMP/mask.nii.gz" 1 >/dev/null 2>&1
"$PY" - "$TMP/mask.nii.gz" "$IN" "$OUT" <<'PY'
import sys, numpy as np, nibabel as nb
m,ref,out=sys.argv[1:4]; d=(np.asanyarray(nb.load(m).dataobj)>0.5).astype("uint8"); r=nb.load(ref)
h=r.header.copy(); h.set_data_dtype("uint8"); nb.Nifti1Image(d,r.affine,h).to_filename(out)
assert d.sum()>0,"empty"; print("robex vox",int(d.sum()))
PY
