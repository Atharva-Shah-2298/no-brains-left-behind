#!/bin/bash
# brainchop MindGrab (--skull-strip) -> binary brain mask (input grid).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"
IN="$1"; OUT="$2"; BCBIN=/home/athshah/miniconda3/envs/bex-brainchop/bin
export PATH="$BCBIN:$PATH"; PY="$BCBIN/python"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
if [ "$BEX_SPECIES" != human ]; then
  # Cross-species only (human path below is unchanged). FOV-rescale preset from mbe_ref
  # run_brainchop.sh (same fix as SynthStrip, METHOD_CONFIG_AUDIT.md S2): MindGrab conforms to a
  # 256^3 @ 1 mm cube, so a brain in a <150 mm FOV spans too few voxels. Inflate the voxel SPACING
  # (header only, direction cosines kept, centred origin) to max FOV 180 mm; the CLI reslices its
  # --mask back onto that image's voxel grid (= input grid 1:1), and the original geometry is
  # re-stamped. FOV >= 150 mm (pig) passes through untouched. --border stays at its default 0.
  # Device: tinygrad's default backend here is NV (direct driver; ignores CUDA_VISIBLE_DEVICES), which
  # the human path uses regardless of --gpu. Cross-species: --gpu -> same default (NV); absent ->
  # DEV=CPU (tinygrad CPU JIT needs clang: conda-forge clang in $BEXM/envs/clang; CPU:LLVM fails on the
  # system libLLVM-15, CPU:X86 > 40 min). CPU mask verified identical to NV on the human smoke.
  BCDEV=nv
  if [ "${3:-}" != "--gpu" ]; then
    BCDEV=cpu; bex_need "$BEXM/envs/clang/bin/clang"
    export CUDA_VISIBLE_DEVICES="" DEV=CPU PATH="$BEXM/envs/clang/bin:$PATH"
  fi
  SRC="$TMP/bc_in.nii.gz"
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
  bex_prov brainchop "$BCDEV" model=mindgrab fov_rescale="$RS"
  "$BCBIN/brainchop" "$SRC" --skull-strip --no-optimize -o "$TMP/strip.nii.gz" --mask "$TMP/mask.nii.gz" >&2
  bex_finalize "$TMP/mask.nii.gz" "$IN" "$OUT"
  exit 0
fi
"$BCBIN/brainchop" "$IN" --skull-strip --no-optimize -o "$TMP/strip.nii.gz" --mask "$TMP/mask.nii.gz" >/dev/null 2>&1
M="$TMP/mask.nii.gz"; [ -f "$M" ] || M="$TMP/strip.nii.gz"
"$PY" - "$M" "$IN" "$OUT" <<'PY'
import sys, numpy as np, nibabel as nb
m,ref,out=sys.argv[1:4]; d=(np.asanyarray(nb.load(m).dataobj)>0.5).astype("uint8"); r=nb.load(ref)
h=r.header.copy(); h.set_data_dtype("uint8"); nb.Nifti1Image(d,r.affine,h).to_filename(out)
assert d.sum()>0,"empty"; print("brainchop vox",int(d.sum()))
PY
