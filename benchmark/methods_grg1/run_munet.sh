#!/bin/bash
# MU-Net (De Feo et al. 2021, NeuroImage; github.com/Hierakonpolis/MU-Net @ab949d2): multi-task U-Net,
# mouse T2w, weights bundled in the repo (weights/Fold1-5 + AuxW bounding-box net), run with the
# README defaults: --multinet True (5-fold majority vote), --boundingbox True (auxiliary net crops
# the brain), --N3 False, --probmap False (LargestComponent + FillHoles are part of the tool).
# Preset: one model, no species switch. The network was "trained on coronal T2 mouse brain MRI"
# with slices on the 3rd array axis; the input is reoriented (header only) to the rodent RIA
# convention (coronal slices on axis 3) and bex_finalize maps the mask back.
# If the auxiliary net finds no brain, MU-Net ignores the volume ("failed to build bounding box")
# and writes nothing; the wrapper then reruns with the README's documented "--boundingbox False"
# (whole slices, no crop) and logs "BEX_PROV munet_bbox=False_fallback" on stderr. If that also
# writes nothing the result is an empty mask (a result, not a crash).
# Usage: run_munet.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
set -euo pipefail; HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"
IN="$1"; OUT="$2"
DEV=cpu; if [ "${3:-}" = "--gpu" ]; then DEV=cuda; else export CUDA_VISIBLE_DEVICES=""; fi
PY="$BEXM/envs/bex-rodent-torch/bin/python"
REPO="$BEXM/repos/MU-Net"
bex_need "$PY" "$REPO/funcs.py" "$REPO/weights/Fold1/bestbyloss.tar" "$REPO/AuxW/Fold1/bestbyloss.tar"
export PYTHONNOUSERSITE=1
TMP="$(mktemp -d /tmp/bex_munet.XXXXXX)"; trap 'rm -rf "$TMP"' EXIT
bex_prov munet "$DEV" weights=repo-bundled multinet=True boundingbox=True N3=False orient=RIA
"$PY" - "$IN" "$TMP" "$REPO" "$DEV" <<'PY' >&2
import sys, os, glob
import numpy as np, nibabel as nib, torch
from nibabel.orientations import io_orientation, axcodes2ornt, ornt_transform, apply_orientation, inv_ornt_aff
src, tmp, repo, dev = sys.argv[1:5]
img = nib.load(src)
d = np.asanyarray(img.dataobj).astype(np.float32)
if d.ndim > 3:
    d = d.reshape(d.shape[:3] + (-1,))[..., 0]
t = ornt_transform(io_orientation(img.affine), axcodes2ornt(("R", "I", "A")))
vol = os.path.join(tmp, "vol.nii.gz")
aff = img.affine @ inv_ornt_aff(t, d.shape)
nib.save(nib.Nifti1Image(apply_orientation(d, t), aff), vol)
_load = torch.load  # bundled .tar checkpoints pickle numpy scalars
torch.load = lambda *a, **k: _load(*a, **{**k, "weights_only": False})
os.chdir(repo)  # MU-Net resolves its weight folders relative to the repo
sys.path.insert(0, repo)
import funcs
import MUNet
# MU-Net is slice-wise (kernels (5,5,1), pooling (2,2,1), eval-mode BatchNorm), so running it over
# chunks of slices on the 3rd axis gives the same output and avoids a 48 GB GPU OOM on large grids.
def _chunked(cls, n=8):
    f = cls.forward
    def fw(self, x):
        if x.shape[-1] <= n:
            return f(self, x)
        outs = [f(self, x[..., i:i + n]) for i in range(0, x.shape[-1], n)]
        if isinstance(outs[0], tuple):
            return tuple(torch.cat([o[j] for o in outs], -1) for j in range(len(outs[0])))
        return torch.cat(outs, -1)
    cls.forward = fw
_chunked(MUNet.MUnet); _chunked(MUNet.SkullNet)
def run(bbox):
    for f in glob.glob(os.path.join(tmp, "vol_*.nii.gz")):
        os.remove(f)
    vols, opt = funcs.GetFilesOptions(["--overwrite", "True", "--useGPU", str(dev == "cuda"),
                                       "--multinet", "True", "--boundingbox", str(bbox), vol])
    funcs.Segment(vols, opt)
    return glob.glob(os.path.join(tmp, "*_Mask.nii.gz"))
# With --boundingbox False MU-Net pads with the flat torch-style tuple (0,)*6, which numpy>=1.20
# rejects; map a flat 2*ndim pad to per-axis pairs (last axis first, torch order).
_pad = np.pad
def _compat_pad(a, pw, *r, **k):
    f = np.asarray(pw, dtype=object).reshape(-1) if not np.isscalar(pw) else None
    if f is not None and f.size == 2 * np.ndim(a) and np.ndim(a) > 1 and np.ndim(np.asarray(pw, dtype=object)) == 1:
        pw = [(int(b), int(e)) for b, e in np.asarray(f, int).reshape(-1, 2)[::-1]]
    return _pad(a, pw, *r, **k)
np.pad = _compat_pad
hits = run(True)
if not hits:
    print("BEX_PROV munet_bbox=False_fallback (auxiliary bounding-box net found no brain)", flush=True)
    hits = run(False)
pred = os.path.join(tmp, "pred.nii.gz")
if hits:
    m = np.asanyarray(nib.load(hits[0]).dataobj) > 0.5
else:
    print("munet: tool wrote no mask -> empty mask", flush=True)
    m = np.zeros(apply_orientation(d, t).shape, bool)
nib.save(nib.Nifti1Image(m.astype(np.uint8), aff), pred)
print("munet: mask vox", int(m.sum()), "device", dev)
PY
bex_finalize "$TMP/pred.nii.gz" "$IN" "$OUT"
