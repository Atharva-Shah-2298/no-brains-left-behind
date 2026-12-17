function sherm_robust(input_filename, output_filename, descriptor_filename, animal, isotropic)
%SHERM_ROBUST  Robustness wrapper around upstream SHERM.
%   Behaves identically to upstream sherm() for in-domain anatomical rodent
%   images: it first runs SHERM's shape-selected extremal-region pipeline
%   with the published convexity gate (0.85). If (and only if) no candidate
%   passes that gate -- which happens for out-of-domain inputs such as EPI
%   time-means whose convex-hull convexity structurally cannot reach 0.85 --
%   upstream sherm() crashes on an empty desc_dist (min of an empty set).
%   Instead of crashing, this wrapper retries the same pipeline with a
%   relaxed convexity threshold so SHERM's own volume-band, largest-component,
%   morphologically-closed MSER candidates are still scored by SHERM's shape
%   descriptor and the best one is emitted. No fabricated mask: every region
%   is produced by SHERM's own machinery; only the hardcoded 0.85 constant is
%   relaxed on the fallback path.

nii = load_untouch_nii(input_filename);
drs = min(nii.hdr.dime.pixdim(2:4));

open_rad = 0.2:drs:0.7;
close_rad = 0.2:drs:0.5;

desc_mat = load(descriptor_filename);
if strcmp(animal, 'rat')
    brain_vol_range = [1500, 1900];
    desc_tmp = desc_mat.polar_template_rat;
elseif strcmp(animal, 'mouse')
    brain_vol_range = [300, 550];
    desc_tmp = desc_mat.polar_template_mouse;
else
    error('Animal name not defined.');
end

conv_thresh_list = [0.85, 0.5];  % published gate first, relaxed fallback next
desc_dist = [];
masks = [];
for ci = 1:numel(conv_thresh_list)
    ct = conv_thresh_list(ci);
    if isotropic == 0
        [desc_dist, masks] = sherm_parallel_2d_robust(nii, descriptor_filename, ...
            drs, brain_vol_range, open_rad, close_rad, animal, ct);
    else
        [desc_dist, masks] = sherm_parallel_3d_robust(nii, descriptor_filename, ...
            drs, brain_vol_range, open_rad, close_rad, animal, ct);
    end
    if any(desc_dist(:) > 0)
        if ct < 0.85
            fprintf('SHERM_ROBUST: relaxed convexity gate to %.2f (out-of-domain input)\n', ct);
        end
        break;
    end
end

if ~any(desc_dist(:) > 0)
    error('SHERM_ROBUST: no in-band candidate found even with relaxed gate.');
end

desc_dist_min = min(desc_dist(desc_dist > 0));
[ids_chan, ids_mser] = find(desc_dist > 0 & desc_dist < (desc_dist_min(1) + 0.05*sum(abs(desc_tmp))));
mask = zeros(size(masks{1}(:,:,:,1)));
for i_candidate = 1:length(ids_chan)
    mask = mask + masks{ids_chan(i_candidate)}(:,:,:,ids_mser(i_candidate));
end
mask = mask > 0.1*length(ids_chan);

nii.img = double(mask);
save_untouch_nii(nii, output_filename);
end
