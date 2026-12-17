#!/bin/bash
# SPECTRE 2010 (Simple Paradigm for Extra-Cerebral Tissue REmoval, Carass et al.
# NeuroImage 2011) -> binary brain mask.
# Usage: run_spectre.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
#
# SPECTRE is distributed ONLY as the TOADS-CRUISE JIST plugin for MIPAV. It is
# invoked (per nipype.interfaces.mipav.developer.MedicAlgorithmSPECTRE2010) as:
#   java edu.jhu.ece.iacl.jist.cli.run \
#        edu.jhu.ece.iacl.plugins.segmentation.skull_strip.MedicAlgorithmSPECTRE2010
# The JIST CLI runner (edu.jhu.ece.iacl.jist.cli.run) and MIPAV core classes
# (gov.nih.mipav.*) must be on the classpath, plus the SPECTRE atlases.
set -euo pipefail
IN="$1"; OUT="$2"

BEXM="${BEXM:-/N/scratch/atsubhas/brain-extraction-methods}"
JAR="$BEXM/envs/repos/SPECTRE/toadscruise.jar"
MIPAV_HOME="${MIPAV_HOME:-$BEXM/envs/bin/mipav}"
ATLAS_DIR="$BEXM/envs/repos/SPECTRE/atlas"
PY="$BEXM/envs/conda/bex-dl/bin/python"

TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT

# Build classpath: SPECTRE/JIST plugin jar + full MIPAV runtime jars.
CP="$JAR"
if [ -d "$MIPAV_HOME" ]; then
  for j in "$MIPAV_HOME"/*.jar "$MIPAV_HOME"/lib/*.jar; do
    [ -f "$j" ] && CP="$CP:$j"
  done
fi

# The SPECTRE atlas file (t1atlas) is required by the plugin.
ATLAS_T1="$ATLAS_DIR/SPECTRE_ATLAS.nii"

WORK="$TMP/work"; mkdir -p "$WORK"

java -Djava.awt.headless=true -Xmx8g -cp "$CP" \
  edu.jhu.ece.iacl.jist.cli.run \
  edu.jhu.ece.iacl.plugins.segmentation.skull_strip.MedicAlgorithmSPECTRE2010 \
  --inInput "$IN" \
  --inAtlas "$ATLAS_T1" \
  --outStripped "$WORK/stripped.nii" \
  --outMask "$WORK/outMask.nii" \
  --xDefaultMem 8000

# Binarize the SPECTRE mask onto the original grid.
"$PY" - "$WORK/outMask.nii" "$IN" "$OUT" <<'PYEOF'
import sys, numpy as np, nibabel as nib
mask_path, ref_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
m = nib.load(mask_path)
ref = nib.load(ref_path)
data = (np.asarray(m.dataobj) > 0).astype(np.uint8)
out = nib.Nifti1Image(data, ref.affine, ref.header)
out.set_data_dtype(np.uint8)
nib.save(out, out_path)
PYEOF

echo "SPECTRE mask written to $OUT"
