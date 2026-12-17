function sherm_bestcand()
% Honest probe: on OUR EPI sample, replicate SHERM's candidate pipeline but
% DROP only the convexity>0.85 gate (keep volume-band + largest-component +
% morphological close/fill). For each in-band candidate, score Dice against
% the harness GT. This measures whether SHERM's shape-selected regions, if
% forced to emit, would give any usable brain mask on this out-of-domain EPI.
% Nothing here changes SHERM's method for in-domain data; it only quantifies
% the near-miss so we can classify the failure honestly.

M = '/N/scratch/atsubhas/brain-extraction-methods';
repo = fullfile(M, 'envs', 'repos', 'SHERM');
tb = fullfile(M, 'envs', 'matlab_toolboxes');
addpath(repo);
addpath(fullfile(tb, 'NIfTI_tools'));
addpath(fullfile(tb, 'vlfeat-0.9.21', 'toolbox'));
try, ps = parallel.Settings; ps.Pool.AutoCreate = false; catch, end
try, maxNumCompThreads(4); catch, end

in_file = getenv('SHERM_IN');
gt_file = getenv('SHERM_GT');
out_file = getenv('SHERM_OUT');
descriptor = fullfile(repo, 'rodent_brain_polar_descriptor.mat');

nii = load_untouch_nii(in_file);
gt = load_untouch_nii(gt_file);
gtmask = double(gt.img(:) > 0.5);

pd = double(nii.hdr.dime.pixdim(2:4));
dx = pd(1); dy = pd(2); dz = pd(3);
drs = min(pd);
brain_vol_range = [1500, 1900];
open_rad = 0.2:drs:0.7;
close_rad = 0.2:drs:0.5;

param.maxarea=1; param.minarea=0.05; param.bod=1; param.dob=0;
param.mind=0.05; param.maxv=0.5; param.delta=1;
run('vl_setup.m');

img = double(nii.img);
dim = size(img);
dim_iso = round(size(img).*[dx,dy,dz]./drs);
if sum(dim_iso == dim) ~= 3
    img = double(imresize3(img, dim_iso));
end

n_layer_open = length(open_rad);
n_layer_close = length(close_rad);
img_pyr_open = zeros(size(img,1),size(img,2),size(img,3),n_layer_open);
for i = 1:n_layer_open
    r = round(open_rad(i)/drs);
    se = return3dStrel(r,1,1,1);
    img_pyr_open(:,:,:,i) = imopen(img,se);
end
n_layer = zeros(n_layer_open*n_layer_close,2); idx=1;
for i=1:n_layer_open, for j=1:n_layer_close, n_layer(idx,:)=[i,j]; idx=idx+1; end, end
img_pyr2 = zeros(size(img,1),size(img,2),size(img,3),n_layer_open*n_layer_close);
for n=1:n_layer_open*n_layer_close
    r = round(close_rad(n_layer(n,2))/drs);
    se = return3dStrel(r,1,1,1);
    img_pyr2(:,:,:,n) = imclose(img_pyr_open(:,:,:,n_layer(n,1)),se);
end
img_pyr = cat(4,img_pyr_open,img_pyr2);
n_channel = size(img_pyr,4);
for i_channel=1:n_channel
    mx = max(max(max(img_pyr(:,:,:,i_channel))));
    if mx>0, img_pyr(:,:,:,i_channel)=img_pyr(:,:,:,i_channel)/mx; end
end
img_pyr = uint8(img_pyr*255);

max_vol=brain_vol_range(2); min_vol=brain_vol_range(1);
lo = min_vol/(dx*dy*dz); hi = max_vol/(dx*dy*dz);
se = return3dStrel(2*dx,dx,dy,dz);

best_dice = -1; best_mask = [];
for i_channel=1:n_channel
    r = vl_mser(img_pyr(:,:,:,i_channel),'MaxArea',param.maxarea,...
        'MinArea',param.minarea,'BrightOnDark',param.bod,...
        'DarkOnBright',param.dob,'MinDiversity',param.mind,...
        'MaxVariation',param.maxv,'Delta',param.delta);
    nshow = min(length(r),50);
    for ll=1:nshow
        mask = false(size(img_pyr(:,:,:,i_channel)));
        s = vl_erfill(img_pyr(:,:,:,i_channel), r(ll));
        mask(s)=1;
        mask = imresize3(double(mask),dim)>0.5;
        mask = imopen(mask,se);
        labels = bwlabeln(mask,6);
        if max(labels(:))==0, continue; end
        vols=zeros(1,max(labels(:)));
        for k=1:max(labels(:)), vols(k)=sum(labels(:)==k); end
        mask = labels==find(vols==max(vols),1);
        v = sum(mask(:));
        if v<hi && v>lo
            mask2 = imfill(imclose(mask,se),'holes');
            mfull = imresize3(double(mask2), size(nii.img))>0.5;
            a = double(mfull(:));
            inter = sum(a & gtmask);
            dice = 2*inter/(sum(a)+sum(gtmask));
            if dice > best_dice
                best_dice = dice;
                best_mask = mfull;
            end
        end
    end
end

fprintf('BESTCAND_DICE=%.4f\n', best_dice);
if ~isempty(best_mask)
    nii.img = double(best_mask);
    save_untouch_nii(nii, out_file);
    fprintf('BESTCAND_WROTE=%s vox=%d\n', out_file, sum(best_mask(:)));
else
    fprintf('BESTCAND_NONE\n');
end
end
