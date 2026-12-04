"""Automated SHA-256 Pre-Registration Integrity Verifier (v8).

Verifies ALL 9 pre-registered files (frozen model, frozen parameters, Tier 3 case table,
both wedge Stage 1 & Stage 2 input scripts, prospective predictor, nominal prediction CSV,
and the `run_all_v8.sh` launcher) against `pre_registered_blind_manifest_v8.json`.

Run:
    python3 verify_preregistration_v8.py
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_manifest(here: pathlib.Path | None = None, verbose: bool = True) -> tuple[bool, dict]:
    base = (here or pathlib.Path(__file__).resolve().parent).resolve()
    man_path = base / "pre_registered_blind_manifest_v8.json"
    if not man_path.is_file():
        if verbose:
            print(f"FAIL: Manifest not found: {man_path}", file=sys.stderr)
        return False, {"error": f"Manifest not found: {man_path}"}

    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    hashes: dict[str, str] = manifest["sha256_hashes"]
    if verbose:
        print(f"=== Pre-Registration Hash Verification v8 (manifest UTC: {manifest['created_utc']}) ===")
    all_ok = True
    results: dict[str, dict] = {}
    for rel_path, expected in hashes.items():
        p = (base / rel_path).resolve()
        if not p.is_file():
            if verbose:
                print(f"  [FAIL] MISSING : {rel_path}")
            results[rel_path] = {"status": "MISSING", "expected": expected, "actual": None}
            all_ok = False
            continue
        actual = sha256_file(p)
        if actual == expected:
            if verbose:
                print(f"  [PASS] MATCH   : {rel_path} ({actual[:16]}...)")
            results[rel_path] = {"status": "MATCH", "expected": expected, "actual": actual}
        else:
            if verbose:
                print(f"  [FAIL] MISMATCH: {rel_path}\n         expected={expected}\n         actual  ={actual}")
            results[rel_path] = {"status": "MISMATCH", "expected": expected, "actual": actual}
            all_ok = False

    summary = {
        "all_ok": all_ok,
        "manifest_path": str(man_path),
        "manifest_sha256": sha256_file(man_path),
        "manifest_created_utc": manifest["created_utc"],
        "n_checked": len(hashes),
        "files": results,
    }
    if verbose:
        if all_ok:
            print(f"\nALL {len(hashes)}/{len(hashes)} PRE-REGISTERED FILES VERIFIED INTACT.")
        else:
            print("\nVERIFICATION FAILED: one or more pre-registered files are missing or modified.", file=sys.stderr)
    return all_ok, summary


def main() -> int:
    ok, _ = verify_manifest(verbose=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
