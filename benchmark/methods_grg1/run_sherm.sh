#!/bin/bash
# SHERM (Liu et al. 2020, NeuroImage; github.com/liu-yikang/SHERM-rodentSkullStrip @c44afe8) under GNU Octave 10.3.
# Usage: run_sherm.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]   (CPU only; --gpu ignored)
# Upstream sherm.m / sherm_parallel_{2d,3d}.m run unmodified (published 0.85 convexity gate; the BR200
# relaxed-gate fallback is NOT used). Dependencies: NIfTI_tools (FEX 8797 v28), VLFeat @1b9075f
# vl_mser/vl_erfill built as Octave mex, Octave-Forge image 2.20.2. MATLAB-only functions are provided
# by shims generated below: imresize3 (MATLAB imresize contribution algorithm: cubic kernel,
# antialiasing when shrinking, symmetric padding), pca (SVD, MATLAB sign convention),
# affine3d/imref3d/imwarp (linear, fill 0, MATLAB world/intrinsic conventions),
# graph/addnode/addedge/conncomp (undirected components, bins ordered by first node). parfor runs serially.
# Species preset (upstream sherm.m defines only 'rat' [1500,1900] mm3 and 'mouse' [300,550] mm3 shape
# descriptors/volume bands): rat->rat, mouse->mouse; every other species runs the rat preset (closest
# available; out-of-domain). isotropic flag as in the reference driver (all pixdims equal within 1e-3).
# Preprocessing: the upstream test data are "intensity-normalized by N3 (nu_correct)" (data/data_description.md),
# so the input first goes through FreeSurfer 8.1 mri_nu_correct.mni (MNI N3 nu_correct, default settings,
# --n 4); its voxels are re-stamped on the input geometry.
# Input: closest-canonical voxel order with the coarsest axis moved last (sherm_parallel_2d treats dim 3 as
# the slice axis, like the upstream demo data); bex_finalize maps the mask back exactly.
# If no MSER passes SHERM's gates, upstream sherm.m crashes on min([]) -> we write an empty mask (a result).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"
IN="$1"; OUT="$2"
REPO="$BEXM/repos/SHERM"; NIFTI="$BEXM/repos/NIfTI_tools"; VLROOT="$BEXM/repos/vlfeat"
OCT="$BEXM/envs/octave"; OPKG="$BEXM/octave_pkg"
PY="$(bex_pyenv bex-harness)"
bex_need "$OCT/bin/octave-cli" "$REPO/sherm.m" "$REPO/rodent_brain_polar_descriptor.mat" "$NIFTI/load_untouch_nii.m" \
  "$VLROOT/toolbox/mex/octave/mexa64/vl_mser.mex" "$VLROOT/toolbox/mex/octave/mexa64/vl_erfill.mex" "$OPKG/octave_packages"
case "$BEX_SPECIES" in
  mouse) ANIMAL=mouse ;;
  *)     ANIMAL=rat ;;
esac
export OCTAVE_HOME="$OCT" PATH="$OCT/bin:$PATH" OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
bex_prov sherm cpu octave=10.3.0 "sherm=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null)" "animal=$ANIMAL"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/shim"
( set +u; export FREESURFER_HOME; source "$FREESURFER_HOME/SetUpFreeSurfer.sh" >/dev/null 2>&1 || true
  cd "$TMP" && mri_nu_correct.mni --i "$IN" --o "$TMP/nu.nii.gz" --n 4 >"$TMP/nu.log" 2>&1 ) \
  || { tail -20 "$TMP/nu.log" >&2; exit 1; }
"$PY" - "$IN" "$TMP/nu.nii.gz" "$TMP/in.nii" <<'PYEOF'
import sys, numpy as np, nibabel as nib
src, nu, dst = sys.argv[1:4]
ref = nib.load(src)
nd = np.asanyarray(nib.load(nu).dataobj, dtype=np.float32)
assert nd.shape[:3] == ref.shape[:3], (nd.shape, ref.shape)
can = nib.as_closest_canonical(nib.Nifti1Image(nd, ref.affine))
z = np.asarray(can.header.get_zooms()[:3], float)
order = sorted(range(3), key=lambda i: (z[i], i))          # coarsest axis last (stable)
ornt = np.array([[order.index(i), 1] for i in range(3)])  # input axis i -> output axis
img = can.as_reoriented(ornt) if order != [0, 1, 2] else can
d = np.asanyarray(img.dataobj, dtype=np.float32)
if d.ndim > 3:
    d = d.reshape(d.shape[:3] + (-1,))[..., 0]
out = nib.Nifti1Image(d, img.affine)
out.set_qform(img.affine, code=1); out.set_sform(img.affine, code=1)
nib.save(out, dst)
print("SHERM staged", d.shape, np.asarray(out.header.get_zooms()[:3]).round(4).tolist(), file=sys.stderr)
PYEOF

cat > "$TMP/shim/imresize3.m" <<'MEOF'
function B = imresize3(A, sz)
% MATLAB-compatible imresize3(A,[m n p]) default: cubic, antialiasing when shrinking.
cls = class(A); B = double(A); sz = round(sz(:)');
sc = sz ./ [size(B,1) size(B,2) size(B,3)];
[~, ord] = sort(sc);
for d = ord
  if size(B,d) ~= sz(d), B = resize_dim(B, d, sz(d)); end
end
if isinteger(A), B = cast(round(B), cls); elseif islogical(A), B = B > 0.5; else B = cast(B, cls); end
end
function B = resize_dim(A, d, out)
in = size(A,d); s = out/in;
if s < 1, kw = 4/s; h = @(x) s*cubic(s*x); else, kw = 4; h = @cubic; end
u = (1:out)'/s + 0.5*(1-1/s);
left = floor(u - kw/2); P = ceil(kw) + 2;
ind = bsxfun(@plus, left, 0:P-1);
W = h(bsxfun(@minus, u, ind)); W = bsxfun(@rdivide, W, sum(W,2));
aux = [1:in, in:-1:1]; ind = aux(mod(ind-1, numel(aux)) + 1);
rows = repmat((1:out)', 1, P);
M = sparse(rows(:), ind(:), W(:), out, in);
perm = [d, setdiff(1:3, d)];
Ap = permute(A, perm); s0 = size(Ap); s0(end+1:3) = 1;
Bp = reshape(full(M * reshape(Ap, in, [])), [out, s0(2:3)]);
B = ipermute(Bp, perm);
end
function f = cubic(x)
ax = abs(x); ax2 = ax.^2; ax3 = ax.^3;
f = (1.5*ax3 - 2.5*ax2 + 1).*(ax <= 1) + (-0.5*ax3 + 2.5*ax2 - 4*ax + 2).*((1 < ax) & (ax <= 2));
end
MEOF
cat > "$TMP/shim/pca.m" <<'MEOF'
function coeff = pca(X)
% MATLAB pca coefficients: SVD of centred data, largest-|.| element of each column positive.
X = bsxfun(@minus, X, mean(X, 1));
[~, ~, V] = svd(X, 0);
for j = 1:size(V, 2)
  [~, i] = max(abs(V(:, j)));
  if V(i, j) < 0, V(:, j) = -V(:, j); end
end
coeff = V;
end
MEOF
cat > "$TMP/shim/affine3d.m" <<'MEOF'
function t = affine3d(T)
t = struct('T', T);
end
MEOF
cat > "$TMP/shim/imref3d.m" <<'MEOF'
function r = imref3d(sz, xl, yl, zl)
r = struct('ImageSize', sz(1:3), 'XWorldLimits', xl, 'YWorldLimits', yl, 'ZWorldLimits', zl);
end
MEOF
cat > "$TMP/shim/imwarp.m" <<'MEOF'
function B = imwarp(A, rin, tform, varargin)
% imwarp(A, RA, affine3d, 'OutputView', Rout): linear interpolation, fill 0, row-vector convention.
rout = varargin{find(strcmpi(varargin, 'OutputView')) + 1};
so = rout.ImageSize; si = rin.ImageSize;
ex = diff(rout.XWorldLimits)/so(2); ey = diff(rout.YWorldLimits)/so(1); ez = diff(rout.ZWorldLimits)/so(3);
[C, R, P] = meshgrid(1:so(2), 1:so(1), 1:so(3));
W = [rout.XWorldLimits(1) + (C(:)-0.5)*ex, rout.YWorldLimits(1) + (R(:)-0.5)*ey, ...
     rout.ZWorldLimits(1) + (P(:)-0.5)*ez, ones(numel(C), 1)];
clear C R P
S = W / tform.T; clear W
exi = diff(rin.XWorldLimits)/si(2); eyi = diff(rin.YWorldLimits)/si(1); ezi = diff(rin.ZWorldLimits)/si(3);
ci = (S(:,1) - rin.XWorldLimits(1))/exi + 0.5;
ri = (S(:,2) - rin.YWorldLimits(1))/eyi + 0.5;
pi_ = (S(:,3) - rin.ZWorldLimits(1))/ezi + 0.5;
clear S
B = reshape(interp3(double(A), ci, ri, pi_, 'linear', 0), so);
end
MEOF
cat > "$TMP/shim/graph.m" <<'MEOF'
function G = graph()
G = struct('n', 0, 'e', zeros(0, 2));
end
MEOF
cat > "$TMP/shim/addnode.m" <<'MEOF'
function G = addnode(G, k)
G.n = G.n + k;
end
MEOF
cat > "$TMP/shim/addedge.m" <<'MEOF'
function G = addedge(G, s, t)
G.e(end+1, :) = [s t];
end
MEOF
cat > "$TMP/shim/conncomp.m" <<'MEOF'
function bins = conncomp(G)
% connected components of an undirected graph; bins numbered in order of their smallest node
p = 1:G.n;
for k = 1:size(G.e, 1)
  a = G.e(k,1); while p(a) ~= a, a = p(a); end
  b = G.e(k,2); while p(b) ~= b, b = p(b); end
  if a ~= b, p(max(a,b)) = min(a,b); end
end
root = zeros(1, G.n);
for i = 1:G.n, a = i; while p(a) ~= a, a = p(a); end, root(i) = a; end
[~, ~, bins] = unique(root, 'stable'); bins = bins(:)';
end
MEOF
cat > "$TMP/bex_sherm.m" <<'MEOF'
function bex_sherm(in_file, out_file, repo, nifti_dir, vlroot, animal, shimdir, opkg)
pkg('local_list', fullfile(opkg, 'octave_packages')); pkg load image
addpath(repo); addpath(nifti_dir); addpath(fullfile(vlroot, 'toolbox')); addpath(shimdir, '-begin');
warning('off', 'all');
nii = load_untouch_nii(in_file);
pd = double(nii.hdr.dime.pixdim(2:4));
isotropic = double(abs(pd(1)-pd(2)) < 1e-3 && abs(pd(1)-pd(3)) < 1e-3);
fprintf('SHERM: animal=%s isotropic=%d pixdim=[%.4f %.4f %.4f] dim=[%d %d %d]\n', animal, isotropic, pd, size(nii.img));
descriptor = fullfile(repo, 'rodent_brain_polar_descriptor.mat');
try
  sherm(in_file, out_file, descriptor, animal, isotropic);
catch e
  if ~isempty(strfind(e.message, 'out of bound')) && ~isempty(e.stack) && strcmp(e.stack(1).name, 'sherm')
    fprintf('SHERM: no MSER candidate passed the volume/convexity gates (upstream min([]) crash) -> empty mask\n');
    nii.img = zeros(size(nii.img));
    save_untouch_nii(nii, out_file);
  else
    rethrow(e);
  end
end
end
MEOF
( cd "$TMP" && octave-cli --no-init-file --no-gui --eval \
  "try, bex_sherm('$TMP/in.nii','$TMP/mask.nii','$REPO','$NIFTI','$VLROOT','$ANIMAL','$TMP/shim','$OPKG'); catch e, fprintf(2,'OCTAVE_ERROR: %s\n',e.message); for k=1:numel(e.stack), fprintf(2,'  at %s:%d\n',e.stack(k).name,e.stack(k).line); end; exit(4); end; exit(0)" )
bex_finalize "$TMP/mask.nii" "$IN" "$OUT"
