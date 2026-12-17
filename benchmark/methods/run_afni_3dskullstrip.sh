#!/bin/bash
# AFNI 3dSkullStrip -> binary mask. Set BEX_AFNI_MONKEY=1 for macaque/marmoset.
# Usage: run_afni_3dskullstrip.sh <in> <out> [--gpu]
# Classical method, no weights, CPU only.
set -euo pipefail
IN="$1"; OUT="$2"; EXTRA=""
# 3dSkullStrip ships species modes: -monkey, -marmoset, -rat (nothing for pig/rabbit/dog,
# where the human default is the only/closest option). Pick by BEX_SPECIES.
case "${BEX_SPECIES:-}" in
  rat)      EXTRA="-rat" ;;
  macaque)  EXTRA="-monkey" ;;
  marmoset) EXTRA="-marmoset" ;;
  *)        EXTRA="" ;;   # human default: pig/rabbit/dog have no AFNI mode
esac
[ "${BEX_AFNI_MONKEY:-0}" = "1" ] && EXTRA="-monkey"   # legacy override still wins
export PATH="$HOME/abin:$PATH"
# AFNI binaries need libXp.so.6, libgsl.so.0, libgslcblas.so.0 which are absent
# from the system. A conda deps env supplies them; prepend its lib dir.
AFNI_DEPS="${BEX_AFNI_DEPS:-${BEXM:-/N/scratch/atsubhas/brain-extraction-methods}/envs/conda/afni-deps}"
if [ -d "$AFNI_DEPS/lib" ]; then
  export LD_LIBRARY_PATH="$AFNI_DEPS/lib:${LD_LIBRARY_PATH:-}"
fi
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
3dSkullStrip -input "$IN" -prefix "$TMP/brain.nii.gz" $EXTRA -overwrite
3dcalc -a "$TMP/brain.nii.gz" -expr 'step(a)' -prefix "$OUT" -overwrite
