#!/bin/bash
# MindGrab (brainchop `--skull-strip` = `--model mindgrab`). Registered as `mindgrab` in
# registry_grg1.py; `brainchop` is the historical name (alias) used by the human raw CSVs.
exec bash "$(cd "$(dirname "$0")" && pwd)/run_brainchop.sh" "$@"
