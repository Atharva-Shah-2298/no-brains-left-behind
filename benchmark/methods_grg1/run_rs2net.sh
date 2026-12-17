#!/bin/bash
# RS2-Net / RSS-Net (Lin et al., NeuroImage 2024; github.com/VitoLin21/Rodent-Skull-Stripping @937e778).
# Single rodent nnU-Net-style model (RS2_pretrained_model.pt, GitHub release "main-tag"), one model for
# every species (the tool has no species/config switch). Native input orientation (the RS2 predictor
# reads with SimpleITK and exports on the input geometry; its docs specify no reorientation).
# Usage: run_rs2net.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
set -euo pipefail; HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"
IN="$1"; OUT="$2"
DEV=cpu; if [ "${3:-}" = "--gpu" ]; then DEV=cuda; else export CUDA_VISIBLE_DEVICES=""; fi
PY="$BEXM/envs/bex-rodent-torch/bin/python"
REPO="$BEXM/repos/Rodent-Skull-Stripping"
MODEL="$BEXM/weights/rs2net/RS2_pretrained_model.pt"
bex_need "$PY" "$REPO/RS2/inference/predict.py" "$MODEL"
export PYTHONNOUSERSITE=1 PYTHONPATH="$REPO"
TMP="$(mktemp -d /tmp/bex_rs2net.XXXXXX)"; trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/in" "$TMP/out"
cp "$IN" "$TMP/in/case_0000.nii.gz"   # RS2 (nnU-Net v2 naming) needs <case>_0000.nii.gz
# Driver lives in a real file: the predictor's spawn export pool re-imports __main__.
cat > "$TMP/rs2_drv.py" <<'PY'
import sys, torch
if __name__ == "__main__":
    in_dir, out_dir, model, dev = sys.argv[1:5]
    # Checkpoint was saved from a torch.compile'd net (keys "_orig_mod.*"); the predictor wraps the
    # net with torch.compile before load_state_dict. Keep the wrapper but use the eager backend.
    _c = torch.compile
    torch.compile = lambda m, *a, **k: _c(m, backend="eager")
    _l = torch.load  # trusted checkpoint pickles numpy scalars (weights_only=True would reject it)
    torch.load = lambda *a, **k: _l(*a, **{**k, "weights_only": False})
    import RS2.inference.predict as P
    from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter
    # Upstream bug: predict_from_raw_data does print(data.shape) before handling the case where the
    # adapter spilled a large (>425M voxel) preprocessed case to .npy and passed its path (str) ->
    # AttributeError on large-FOV inputs. Keep the case in memory and preprocess in-process (the
    # SingleThreadedAugmenter path is the upstream commented-out alternative); results are identical.
    def _gtb(self):
        idx = self.get_indices()[0]
        files, seg_prev, ofile = self._data[idx]
        data, _seg, props = self.preprocessor.run_case(files, seg_prev, self.plans_manager,
                                                       self.configuration_manager, self.dataset_json)
        return {"data": data, "data_properites": props, "ofile": ofile}
    P.PreprocessAdapter.generate_train_batch = _gtb
    P.MultiThreadedAugmenter = lambda loader, transform, *a, **k: SingleThreadedAugmenter(loader, transform)
    predict_from_raw_data = P.predict_from_raw_data
    predict_from_raw_data(in_dir, out_dir, tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
                          perform_everything_on_gpu=(dev == "cuda"), verbose=False,
                          save_probabilities=False, overwrite=True, checkpoint_name=model,
                          num_processes_preprocessing=1, num_processes_segmentation_export=1,
                          device=torch.device(dev))
PY
bex_prov rs2net "$DEV" model=RS2_pretrained_model.pt repo=937e778
"$PY" "$TMP/rs2_drv.py" "$TMP/in" "$TMP/out" "$MODEL" "$DEV" >&2
PRED="$(ls "$TMP"/out/*.nii.gz 2>/dev/null | head -1)"
[ -n "$PRED" ] || { echo "rs2net: no prediction written" >&2; exit 1; }
bex_finalize "$PRED" "$IN" "$OUT"
