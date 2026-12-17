#!/bin/bash
# SPMMouse (Sawiak et al.; neurospin/spmmouse mirror) brain extraction under GNU Octave 10.3 + SPM8 r6313.
# Usage: run_spmmouse.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]   (CPU only; --gpu ignored)
# Pipeline = SPMMouse "animal" unified segmentation (spmmouse/replaced spm_preproc/spm_maff/spm_affreg
# override SPM8) with the shipped C57 mouse preset (mouse-C57.mat: scale, mu, isig; tpm/{grey,white,csf}r62),
# options as in the BR200 reference driver (spmmouse_seg.m): ngaus [3 2 2 4], warpreg 1,
# warpco 25*scale, biasreg 1e-4, biasfwhm >= 60*scale, samp 3*scale, fudge 5; native c1+c2+c3 written,
# brain mask = c1+c2+c3 > 0.5. No largest-component step (not part of SPMMouse; the reference added one).
# SPMMouse ships only the mouse preset: every species runs it (non-mouse cells are out-of-domain).
# Input handling: closest-canonical (RAS) voxel order, origin moved to the volume centre (the SPMMouse
# manual's initial manual registration step; the TPMs are centred on the origin); the mask is mapped back
# to the input voxel grid exactly by bex_finalize.
# SPM8 mex were rebuilt for Octave with an int->mwSize(int64) shim (src/octave64_compat.h).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"
IN="$1"; OUT="$2"
SPM8="$BEXM/repos/spm8"; SMDIR="$BEXM/repos/spmmouse"; OCT="$BEXM/envs/octave"
PY="$(bex_pyenv bex-harness)"
bex_need "$OCT/bin/octave-cli" "$SPM8/spm_slice_vol.mex" "$SPM8/@file_array/private/file2mat.mex" \
  "$SMDIR/mouse-C57.mat" "$SMDIR/tpm/greyr62.nii" "$SMDIR/replaced/spm_preproc.m"
export OCTAVE_HOME="$OCT" PATH="$OCT/bin:$PATH" OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
bex_prov spmmouse cpu octave=10.3.0 spm=SPM8_r6313 "spmmouse=$(git -C "$SMDIR" rev-parse --short HEAD 2>/dev/null)" preset=mouse-C57
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
"$PY" - "$IN" "$TMP" <<'PYEOF'
import sys, numpy as np, nibabel as nib
src, work = sys.argv[1:3]
can = nib.as_closest_canonical(nib.load(src))
d = np.asanyarray(can.dataobj, dtype=np.float32)
if d.ndim > 3:
    d = d.reshape(d.shape[:3] + (-1,))[..., 0]
z = np.asarray(can.header.get_zooms()[:3], float)
a = np.diag(list(z) + [1.0])
a[:3, 3] = -z * (np.asarray(d.shape[:3], float) - 1) / 2.0
nib.save(nib.Nifti1Image(d, a), f"{work}/in.nii")
np.save(f"{work}/can_affine.npy", can.affine)
PYEOF
cat > "$TMP/bex_spmmouse.m" <<'MEOF'
function bex_spmmouse(in_img, out_prob, spm8dir, sm_dir)
addpath(spm8dir); addpath(sm_dir);
addpath(fullfile(sm_dir,'replaced'), '-begin');
addpath(fullfile(sm_dir,'tpm'));
global defaults
spm('defaults','PET'); spm_defaults;
if isempty(defaults), defaults = spm_get_defaults(); end
preset = load(fullfile(sm_dir,'mouse-C57.mat'));
tpm = char(fullfile(sm_dir,'tpm','greyr62.nii'), fullfile(sm_dir,'tpm','whiter62.nii'), fullfile(sm_dir,'tpm','csfr62.nii'));
scale = preset.scale; fs = 0.01*round(scale*100);
allowed = [1,2,5,10,20,30,40,50,60,70,80,90,100,110,120,130,140,150,Inf];
V = spm_vol(in_img); V = V(1);
o = struct('tpm',tpm,'ngaus',[3 2 2 4],'regtype','animal','warpreg',1,'warpco',25*fs, ...
  'biasreg',1e-4,'biasfwhm',allowed(find(allowed>=60*fs,1,'first')),'samp',3*fs,'fudge',5,'msk','');
o.mu = preset.mu(:); o.isig = preset.isig;
f = {'tpm','ngaus','regtype','warpreg','warpco','biasreg','biasfwhm','samp','mu','isig'};
for i = 1:numel(f), defaults.preproc.(f{i}) = o.(f{i}); end
defaults.animal.mu = o.mu; defaults.animal.isig = o.isig; defaults.animal.scale = scale; defaults.animal.tpm = tpm;
fprintf('SPMMouse: scale=%g samp=%g biasfwhm=%g\n', scale, o.samp, o.biasfwhm);
res = spm_preproc(V, o);
po = spm_prep2sn(res);
w = struct('biascor',0,'cleanup',0,'GM',[0 0 1 0],'WM',[0 0 1 0],'CSF',[0 0 1 0]);
spm_preproc_write(po, w);
[p,n] = fileparts(V.fname);
Vc = spm_vol(fullfile(p,['c1' n '.nii'])); prob = spm_read_vols(Vc);
for c = {'c2','c3'}
  fn = fullfile(p,[c{1} n '.nii']);
  if exist(fn,'file'), prob = prob + spm_read_vols(spm_vol(fn)); end
end
Vo = Vc; Vo.fname = out_prob; Vo.dt = [spm_type('float32') 0]; Vo.pinfo = [1;0;0];
spm_write_vol(Vo, prob);
fprintf('SPMMouse: wrote %s, voxels>0.5 = %d\n', out_prob, nnz(prob > 0.5));
MEOF
( cd "$TMP" && octave-cli --no-init-file --no-gui --eval \
  "try, bex_spmmouse('$TMP/in.nii','$TMP/prob.nii','$SPM8','$SMDIR'); catch e, fprintf(2,'OCTAVE_ERROR: %s\n',e.message); for k=1:numel(e.stack), fprintf(2,'  at %s:%d\n',e.stack(k).name,e.stack(k).line); end; exit(4); end; exit(0)" ) \
  2> >(grep -v -E '^warning: |^warning: called from|at line [0-9]+ column [0-9]+$' >&2)
"$PY" - "$TMP" <<'PYEOF'
import sys, numpy as np, nibabel as nib
work = sys.argv[1]
p = nib.load(f"{work}/prob.nii")
nib.save(nib.Nifti1Image(np.asanyarray(p.dataobj, dtype=np.float32), np.load(f"{work}/can_affine.npy")),
         f"{work}/prob_can.nii.gz")
PYEOF
bex_finalize "$TMP/prob_can.nii.gz" "$IN" "$OUT" --thr 0.5
