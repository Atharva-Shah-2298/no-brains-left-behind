"""Static provenance for every grg1 method in registry_grg1.REGISTRY (PROTOCOL.md §4).

For each method: wrapper SHA-256, SHA-256 of every weight/template file (directories are
walked; a combined digest over the sorted per-file hashes is recorded too), container .sif
SHA-256, env lockfile path + SHA-256, and the declared version string. Writes
benchmark/methods_grg1/provenance_grg1.json. Per-run device/runtime come from the harness
(seconds) and each wrapper's `BEX_PROV` stderr line.

Usage: python provenance_grg1.py [--methods a,b]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import registry_grg1 as R

METHODS_DIR = Path(__file__).resolve().parent.parent / "methods_grg1"
_cache: dict[str, str] = {}


def sha256(path: Path) -> str:
    key = str(path.resolve())
    if key not in _cache:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        _cache[key] = h.hexdigest()
    return _cache[key]


def hash_entry(p: str) -> dict:
    path = Path(p).expanduser()
    if not path.exists():
        return {"path": p, "missing": True}
    if path.is_file():
        return {"path": p, "sha256": sha256(path), "bytes": path.stat().st_size}
    files = sorted(f for f in path.rglob("*") if f.is_file())
    per = {str(f.relative_to(path)): sha256(f) for f in files}
    combined = hashlib.sha256("".join(f"{k}:{v}\n" for k, v in per.items()).encode()).hexdigest()
    return {"path": p, "combined_sha256": combined, "n_files": len(per), "files": per}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="")
    a = ap.parse_args()
    names = [m for m in a.methods.split(",") if m] or list(R.REGISTRY)
    out_path = METHODS_DIR / "provenance_grg1.json"
    prov = json.loads(out_path.read_text()) if out_path.exists() else {}
    for m in names:
        e = R.REGISTRY[m]
        wrapper = METHODS_DIR / f"run_{m}.sh"
        rec = {
            "generated": time.strftime("%Y-%m-%d %H:%M"),
            "version": e.get("version", ""),
            "env": e.get("env", ""),
            "wrapper_sha256": sha256(wrapper) if wrapper.exists() else None,
            "weights": [hash_entry(w) for w in e.get("weights", [])],
            "container": hash_entry(e["container"]) if e.get("container") else None,
            "container_source": e.get("container_source", ""),
        }
        lock = e.get("lockfile")
        if lock:
            lp = METHODS_DIR / lock
            rec["lockfile"] = {"path": lock, "sha256": sha256(lp) if lp.exists() else None}
        prov[m] = rec
        print(m, "ok")
    out_path.write_text(json.dumps(prov, indent=1, sort_keys=True))
    print("wrote", out_path)


if __name__ == "__main__":
    main()
