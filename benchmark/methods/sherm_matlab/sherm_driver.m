function sherm_driver()
% Driver for SHERM brain extraction. Reads paths from environment variables
% set by run_sherm.sh, auto-detects isotropy, and runs SHERM.

M = '/N/scratch/atsubhas/brain-extraction-methods';
repo = fullfile(M, 'envs', 'repos', 'SHERM');
tb = fullfile(M, 'envs', 'matlab_toolboxes');

addpath(repo);
addpath(fullfile(tb, 'NIfTI_tools'));
addpath(fullfile(tb, 'vlfeat-0.9.21', 'toolbox'));
addpath(fullfile(M, 'methods', 'sherm_matlab'));

% Force parfor to run serially in the client (no parpool on login node,
% and this avoids any Parallel Computing Toolbox pool overhead).
try
    ps = parallel.Settings;
    ps.Pool.AutoCreate = false;
catch
end
try
    maxNumCompThreads(4);
catch
end

in_file = getenv('SHERM_IN');
out_file = getenv('SHERM_OUT');
animal = getenv('SHERM_ANIMAL');
if isempty(animal)
    animal = 'rat';
end

descriptor = fullfile(repo, 'rodent_brain_polar_descriptor.mat');

nii = load_untouch_nii(in_file);
pd = double(nii.hdr.dime.pixdim(2:4));
isotropic = double(abs(pd(1) - pd(2)) < 1e-3 && abs(pd(1) - pd(3)) < 1e-3);

fprintf('SHERM: animal=%s isotropic=%d pixdim=[%.3f %.3f %.3f]\n', ...
    animal, isotropic, pd(1), pd(2), pd(3));

sherm_robust(in_file, out_file, descriptor, animal, isotropic);

fprintf('SHERM: wrote %s\n', out_file);
end
