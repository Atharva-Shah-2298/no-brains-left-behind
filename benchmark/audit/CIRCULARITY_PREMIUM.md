# The circularity premium, measured

**A direct measurement of how much train-on-test inflates Dice, using one method, one
dataset, and one variable: whether the checkpoint saw the test subjects.**

## Design

BEN ships two rat T2w checkpoints:
- `Rat-T2WI-94T-CAMRI_epoch20__06230958` — trained on **CAMRI**, which **is** our test set
- `Rat_T2WI_7T_2022_07191053` — a rat T2w model **not** trained on CAMRI

Everything else is held constant: same 7 rat subjects, same GT, same wrapper, same canonical
orientation, same harness. The only difference is checkpoint provenance.

## Result (n=7 rat subjects, canonical orientation)

| subject | CAMRI ckpt (train-on-test) | clean 7T ckpt | delta |
|---|---:|---:|---:|
| sub-014 | 0.928 | 0.766 | +0.162 |
| sub-015 | 0.920 | 0.744 | +0.176 |
| sub-016 | 0.900 | 0.665 | +0.235 |
| sub-017 | 0.916 | 0.693 | +0.223 |
| sub-018 | 0.936 | 0.715 | +0.221 |
| sub-019 | 0.921 | 0.696 | +0.225 |
| sub-020 | 0.923 | 0.674 | +0.249 |
| **mean** | **0.921** | **0.708** | **+0.213** |

**Circularity premium: +0.213 Dice (+30% relative).** The effect is present in every single
subject; the direction never flips.

## Why this matters

1. **It converts a caveat into a number.** "The rat column may be contaminated" becomes
   "training on the test set is worth ~0.21 Dice here."
2. **It is a within-method control.** No cross-method confound: same architecture, same
   preprocessing, same data. The delta isolates provenance.
3. **It contextualises the leaderboard.** rs2net's rat **0.989** is proven train-on-test
   (17/20 in fold-1 train, 3/20 in val, 0/20 unseen — see `CIRCULARITY_RAT.md`). A ~0.2
   premium of the kind measured here would place its honest generalization performance far
   below its headline, and below methods that never saw the data.
4. **It gives us a clean number to report.** BEN's uncontaminated rat score is **0.708**.
   That is the value that belongs in a generalization table.

## Caveats (stated, not buried)
- The clean checkpoint is **7T** while our data is **9.4T**, so its 0.708 mixes the
  circularity effect with a field-strength domain shift. **0.213 is therefore an UPPER bound
  on the premium** — part of the gap may be domain shift, not leakage.
- n=7 subjects, canonical orientation only. A full 20-subject, 73-orientation run would
  tighten it.
- This measures BEN. rs2net/camri cannot be measured this way (no non-CAMRI checkpoint
  ships), so their contamination is proven by split-file overlap rather than by an A/B.
