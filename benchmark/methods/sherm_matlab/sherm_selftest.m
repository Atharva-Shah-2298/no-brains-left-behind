function sherm_selftest()
% Self-test: run unmodified upstream SHERM on the repo's own shipped
% rat_t1_1_norm.nii (guaranteed in-domain T1w rat). Proves the MATLAB env,
% VLFeat MEX, NIfTI tools, and driver are all healthy independent of our
% out-of-domain EPI sample. Also probes convexity band on this input.

M = '/N/scratch/atsubhas/brain-extraction-methods';
repo = fullfile(M, 'envs', 'repos', 'SHERM');
tb = fullfile(M, 'envs', 'matlab_toolboxes');
addpath(repo);
addpath(fullfile(tb, 'NIfTI_tools'));
addpath(fullfile(tb, 'vlfeat-0.9.21', 'toolbox'));
try, ps = parallel.Settings; ps.Pool.AutoCreate = false; catch, end
try, maxNumCompThreads(4); catch, end

in_file = fullfile(repo, 'data', 'img_N3_intensity_normalized', 'rat_t1_1_norm.nii');
gt_file = fullfile(repo, 'data', 'brain_mask_ground_truth', 'rat_t1_1_mask.nii');
out_file = getenv('SELFTEST_OUT');
descriptor = fullfile(repo, 'rodent_brain_polar_descriptor.mat');

nii = load_untouch_nii(in_file);
pd = double(nii.hdr.dime.pixdim(2:4));
isotropic = double(abs(pd(1)-pd(2))<1e-3 && abs(pd(1)-pd(3))<1e-3);
fprintf('SELFTEST: in=%s pixdim=[%.3f %.3f %.3f] isotropic=%d\n', ...
    in_file, pd(1), pd(2), pd(3), isotropic);

try
    sherm(in_file, out_file, descriptor, 'rat', isotropic);
    fprintf('SELFTEST_SHERM_RC=0 wrote %s\n', out_file);
catch ME
    fprintf('SELFTEST_SHERM_RC=1 ERROR: %s\n', ME.message);
    return;
end

% Score against upstream ground truth.
try
    pred = load_untouch_nii(out_file);
    gt = load_untouch_nii(gt_file);
    a = double(pred.img(:) > 0.5);
    b = double(gt.img(:) > 0.5);
    inter = sum(a & b);
    dice = 2*inter / (sum(a) + sum(b));
    fprintf('SELFTEST_DICE=%.4f pred_vox=%d gt_vox=%d\n', dice, sum(a), sum(b));
catch ME
    fprintf('SELFTEST_SCORE_ERR: %s\n', ME.message);
end
end
