#!/bin/bash
# MASS (Multi-Atlas Skull Stripping, CBICA) wrapper.
# Runs the genuine MASS pipeline: DRAMMS deformable registration of a bundled
# template library to the input, warp each template brain mask, Jacobian-rank
# and majority-fuse into a final brain mask. Human atlas library (15 templates).
# Usage: run_mass.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# Writes a BINARY (0/1) brain mask in the SAME grid/orientation as input.
# No em dashes anywhere.
set -euo pipefail
IN="$1"; OUT="$2"

M=/N/scratch/atsubhas/brain-extraction-methods
MASS_HOME="$M/envs/repos/MASS_install"
DRAMMS_HOME="$M/envs/repos/dramms-1.5.1-build"

# DRAMMS was built with gcc-native/14.2; load it so its libstdc++ resolves.
module load gcc-native/14.2 >/dev/null 2>&1 || true
# AFNI (installed) and FSL (module) provide 3d* and fsl* tools MASS needs.
export PATH="$HOME/abin:/N/u/atsubhas/BigRed200/abin:$PATH"
# AFNI binaries need libXp.so.6, libgsl.so.0 etc absent from the system; the
# afni-deps conda env supplies them (same fix as run_afni_3dskullstrip.sh).
AFNI_DEPS="${BEX_AFNI_DEPS:-$M/envs/conda/afni-deps}"
if [ -d "$AFNI_DEPS/lib" ]; then
  export LD_LIBRARY_PATH="$AFNI_DEPS/lib:${LD_LIBRARY_PATH:-}"
fi
module load fsl/6.0.7.18 >/dev/null 2>&1 || true
export FSLOUTPUTTYPE=NIFTI_GZ
# FSL (fslmerge/fslsplit) is REQUIRED by the mass-skullstripping fusion step.
# The compute-node environment does not put FSL on PATH, and "module load fsl"
# is unreliable in a bare srun context, so wire FSLDIR/bin in directly.
export FSLDIR="${FSLDIR:-/N/soft/sles15sp6/fsl/6.0.7.18}"
if [ -x "$FSLDIR/bin/fslmerge" ]; then
  export PATH="$FSLDIR/bin:$PATH"
else
  echo "ERROR: FSL not found at $FSLDIR (need fslmerge/fslsplit for fusion)" >&2
  exit 1
fi
# DRAMMS binaries + MASS libexec (mass-registrations, nifti1_test shim, etc.)
export PATH="$DRAMMS_HOME/bin:$MASS_HOME/libexec:$MASS_HOME/bin:$PATH"

if ! command -v dramms >/dev/null 2>&1; then
  echo "ERROR: dramms not on PATH (DRAMMS build missing at $DRAMMS_HOME/bin)" >&2
  exit 1
fi
if [ ! -x "$MASS_HOME/bin/mass" ]; then
  echo "ERROR: mass driver not found at $MASS_HOME/bin/mass" >&2
  exit 1
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/mass_XXXXXX")"
# Keep intermediates for debugging when BEX_MASS_KEEP=1.
if [ "${BEX_MASS_KEEP:-0}" != "1" ]; then
  trap 'rm -rf "$WORK"' EXIT
fi

# MASS keys results off the input basename and writes into -dest. It requires an
# uncompressed-basename input in a writable dir. Copy input in as subj.nii.gz.
cp "$IN" "$WORK/subj.nii.gz"

# Run genuine MASS: no scheduler (-NOQ), keep cerebellum, log to WORK.
# BEX_MASS_REGS (default 6) picks how many of the 15 templates to register.
# BEX_MASS_MT (default 1 = serial) runs that many registrations in parallel to
# cut wall time; the DRAMMS registrations are independent.
REGS="${BEX_MASS_REGS:-6}"
MT="${BEX_MASS_MT:-1}"
"$MASS_HOME/bin/mass" \
  -in "$WORK/subj.nii.gz" \
  -dest "$WORK/" \
  -regs "$REGS" \
  -NOQ -MT "$MT" \
  -mask subj_brainmask \
  -cbq subj_brain \
  -log "$WORK/log/" \
  -v 1 || { echo "ERROR: mass pipeline returned nonzero" >&2; }

# MASS final brain mask: <basename>_brainmask.nii.gz in dest.
MASS_MASK="$WORK/subj_brainmask.nii.gz"
if [ ! -f "$MASS_MASK" ]; then
  # Fallback names MASS may use.
  MASS_MASK=$(ls "$WORK"/subj_brainmask*.nii.gz 2>/dev/null | head -1 || true)
fi
if [ -z "${MASS_MASK:-}" ] || [ ! -f "$MASS_MASK" ]; then
  echo "ERROR: MASS produced no brain mask in $WORK" >&2
  echo "--- dest listing ---" >&2
  ls -la "$WORK" >&2 || true
  echo "--- skullstripping log (why fusion made no mask) ---" >&2
  cat "$WORK"/log/mass-skullstripping-*.log >&2 2>/dev/null || true
  echo "--- registration output files present ---" >&2
  ls -la "$WORK"/subj-Template*_mask_InSpace.nii.gz "$WORK"/subj-Template*_affine_warp_jacobian.nii.gz 2>/dev/null >&2 || true
  exit 1
fi

# Binarize (0/1) into the requested output, native grid preserved. Use AFNI
# 3dcalc which keeps the input geometry; resample to input grid if needed.
3dcalc -a "$MASS_MASK" -expr 'step(a)' -prefix "$WORK/binmask.nii.gz" -byte -overwrite
# Ensure output sits on the exact input grid/orientation.
3dresample -master "$IN" -prefix "$WORK/final.nii.gz" -inset "$WORK/binmask.nii.gz" -rmode NN -overwrite
cp "$WORK/final.nii.gz" "$OUT"
exit 0
