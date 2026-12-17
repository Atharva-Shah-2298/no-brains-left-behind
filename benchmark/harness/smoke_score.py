"""Print '<mask_voxels> <dice>' for a predicted mask vs a ground-truth mask.

Used by the compute-node smoke-test job to score a wrapper's output. Dice is 'na' if no GT.
"""
from __future__ import annotations

# pyright: reportMissingImports=false, reportAttributeAccessIssue=false
import sys

import nibabel as nib

sys.path.insert(0, "/N/scratch/atsubhas/brain-extraction-methods/harness")
import metrics  # noqa: E402


def main() -> None:
    pred = nib.load(sys.argv[1]).get_fdata() > 0.5
    voxels = int(pred.sum())
    dice: object = "na"
    if len(sys.argv) > 2:
        try:
            gt = nib.load(sys.argv[2]).get_fdata() > 0.5
            dice = round(metrics.dice(pred, gt), 4)
        except Exception:  # noqa: BLE001
            dice = "na"
    print(f"{voxels} {dice}")


if __name__ == "__main__":
    main()
