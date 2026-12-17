#!/bin/bash
# Shared grg1 host config sourced by every grg1 wrapper.
# grg1 = local RTX A6000 workstation (no SLURM, no `module`). Neuroimaging tools:
#   FreeSurfer 8.1.0 native, conda-forge ANTs/AFNI, FSL install, per-model conda envs,
#   Singularity 4.0.1 for containerized methods (Docker is permission-denied here).
export BEXM="${BEXM:-/home/athshah/bex-grg1}"
export CONDA_ROOT="${CONDA_ROOT:-/home/athshah/miniconda3}"
export FREESURFER_HOME="${FREESURFER_HOME:-/usr/local/freesurfer/8.1.0}"
# FSL / ANTs / AFNI paths appended by their installers (see setup_grg1.md)
[ -d "$FREESURFER_HOME/bin" ] && export PATH="$FREESURFER_HOME/bin:$PATH"
# helper: activate a conda env by name without needing `conda` on PATH
bex_pyenv() { echo "$CONDA_ROOT/envs/$1/bin/python"; }

# ---- per-tool activation helpers (call inside the wrapper that needs the tool) ----
bex_fsl(){  export FSLDIR="$CONDA_ROOT/envs/bex-fsl" FSLOUTPUTTYPE=NIFTI_GZ; export PATH="$FSLDIR/bin:$PATH"; }
bex_ants(){ export ANTSPATH="$CONDA_ROOT/envs/bex-ants/bin"; export PATH="$ANTSPATH:$PATH"; }
bex_afni(){ local d; d=$(ls -d "$BEXM"/bin/linux_ubuntu_*_64 2>/dev/null | head -1); [ -n "$d" ] && export PATH="$d:$PATH"; }

# ---- animal/cross-species additions (registry_grg1.py contract) ----
# Exit codes understood by smoke_grg1.py / the grg1 animal sweep:
#   0 ok (mask written, possibly empty -> scored failed_empty downstream)
#   3 skipped_by_design (physically impossible for this input/species; reason on stderr)
#   5 infra_missing (env/weights/container/template absent; reason on stderr)
export BEX_SPECIES="${BEX_SPECIES:-human}"
export BEXREPO="${BEXREPO:-/home/athshah/mammalian-brain-extraction-review}"
export SINGULARITY_CACHEDIR="${SINGULARITY_CACHEDIR:-$BEXM/containers/cache}"
export APPTAINER_CACHEDIR="$SINGULARITY_CACHEDIR"
bex_skip(){  echo "skipped_by_design: $*" >&2; exit 3; }
bex_infra(){ echo "infra_missing: $*" >&2; exit 5; }
bex_need(){ local p; for p in "$@"; do [ -e "$p" ] || bex_infra "missing $p"; done; }
# bex_finalize <pred> <ref_input> <out> [extra args to _finalize_mask.py]
# Binarize (>0.5 unless --thr), check/restore the input voxel grid, write uint8 with the input header.
bex_finalize(){ "$CONDA_ROOT/envs/bex-harness/bin/python" "$BEXREPO/benchmark/methods_grg1/_finalize_mask.py" "$@"; }
# one provenance line on stderr per run (device + species); static provenance in provenance_grg1.json
bex_prov(){ echo "BEX_PROV method=$1 device=$2 species=$BEX_SPECIES ${*:3}" >&2; }
# singularity exec with GPU passthrough when requested: bex_sing <gpu yes|no> <sif> <args...>
bex_sing(){ local g="$1" sif="$2"; shift 2; local nv=""; [ "$g" = yes ] && nv="--nv";
  singularity exec $nv --cleanenv --containall --no-home -B /tmp -B "$BEXM" "$sif" "$@"; }
