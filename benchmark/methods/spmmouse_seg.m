function spmmouse_seg(in_img, out_mask, spm8dir, sm_dir)
% Headless SPMMouse (SPM8 unified segmentation, animal regtype) brain mask.
% in_img   : input NIfTI (.nii, uncompressed) in native grid
% out_mask : output binary mask NIfTI (same grid as in_img)
% spm8dir  : path to SPM8 install (spm/spm8 clone)
% sm_dir   : path to spmmouse toolbox (neurospin/spmmouse clone)

fprintf('SPMMouse headless: in=%s\n', in_img);

% --- Path setup: SPM8 first, then spmmouse replaced overrides at the very front ---
addpath(spm8dir);
addpath(sm_dir);
addpath(fullfile(sm_dir,'replaced'), '-begin');   % override SPM8 preproc/maff/affreg
addpath(fullfile(sm_dir,'tpm'));

global defaults %#ok<GVMIS>
spm('defaults','PET');
spm_defaults;
if isempty(defaults), defaults = spm_get_defaults(); end

% --- Load mouse preset ---
preset = load(fullfile(sm_dir,'mouse-C57.mat'));
tpmfiles = char(...
    fullfile(sm_dir,'tpm','greyr62.nii'),...
    fullfile(sm_dir,'tpm','whiter62.nii'),...
    fullfile(sm_dir,'tpm','csfr62.nii'));
scale = preset.scale;
fixedscale = 0.01 * round(scale*100);
fprintf('preset scale=%g fixedscale=%g\n', scale, fixedscale);

% --- Build opts for spm_preproc (replaced/animal version) ---
V = spm_vol(in_img);
V = V(1);

allowedvals = [1,2,5,10,20,30,40,50,60,70,80,90,100,110,120,130,140,150,Inf];

opts = struct();
opts.tpm     = tpmfiles;
opts.ngaus   = [3 2 2 4];
opts.regtype = 'animal';
opts.warpreg = 1;
opts.warpco  = 25*fixedscale;
opts.biasreg = 0.0001;
opts.biasfwhm= allowedvals(find(allowedvals>=(60*fixedscale),1,'first'));
opts.samp    = 3*fixedscale;
opts.fudge   = 5;
opts.msk     = '';
opts.mu      = preset.mu(:);
opts.isig    = preset.isig;

% mirror into defaults.preproc for replaced code that reads globals
defaults.preproc.tpm      = tpmfiles;
defaults.preproc.ngaus    = opts.ngaus;
defaults.preproc.regtype  = 'animal';
defaults.preproc.warpreg  = opts.warpreg;
defaults.preproc.warpco   = opts.warpco;
defaults.preproc.biasreg  = opts.biasreg;
defaults.preproc.biasfwhm = opts.biasfwhm;
defaults.preproc.samp     = opts.samp;
defaults.preproc.mu       = opts.mu;
defaults.preproc.isig     = opts.isig;
defaults.animal.mu        = opts.mu;
defaults.animal.isig      = opts.isig;
defaults.animal.scale     = scale;
defaults.animal.tpm       = tpmfiles;

fprintf('Running spm_preproc (animal unified segmentation)...\n');
results = spm_preproc(V, opts);

fprintf('spm_prep2sn...\n');
po = spm_prep2sn(results);

% --- Write native-space class images c1/c2/c3 ---
wopts = struct();
wopts.biascor = 0;
wopts.cleanup = 0;
wopts.GM  = [0 0 1 0];   % [modulated warped native dartel]
wopts.WM  = [0 0 1 0];
wopts.CSF = [0 0 1 0];
fprintf('spm_preproc_write (native c1/c2/c3)...\n');
spm_preproc_write(po, wopts);

[pth,nam,~] = fileparts(V.fname);
c1 = fullfile(pth,['c1' nam '.nii']);
c2 = fullfile(pth,['c2' nam '.nii']);
c3 = fullfile(pth,['c3' nam '.nii']);
fprintf('reading %s\n', c1);

Vc1 = spm_vol(c1); d1 = spm_read_vols(Vc1);
d2 = zeros(size(d1)); d3 = zeros(size(d1));
if exist(c2,'file'), d2 = spm_read_vols(spm_vol(c2)); end
if exist(c3,'file'), d3 = spm_read_vols(spm_vol(c3)); end

prob = d1 + d2 + d3;
mask = double(prob > 0.5);

% largest connected component to drop stray voxels
try
    cc = bwconncomp(mask>0, 6);
    if cc.NumObjects > 1
        sz = cellfun(@numel, cc.PixelIdxList);
        [~,mi] = max(sz);
        keep = false(size(mask));
        keep(cc.PixelIdxList{mi}) = true;
        mask = double(keep);
    end
catch e
    fprintf('bwconncomp skipped: %s\n', e.message);
end

Vo = Vc1;
Vo.fname = out_mask;
Vo.dt = [spm_type('uint8') 0];
Vo.pinfo = [1;0;0];
spm_write_vol(Vo, mask);
fprintf('WROTE mask %s  voxels=%d\n', out_mask, nnz(mask));
