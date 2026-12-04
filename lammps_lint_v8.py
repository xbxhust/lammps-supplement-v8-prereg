"""Automated LAMMPS Static (-skiprun) & Two-Stage Short-Run Linter (v8).

Run on any machine/HPC node with LAMMPS installed BEFORE committing compute budget:
  python3 lammps_lint_v8.py --lmp-cmd "lmp"
  python3 lammps_lint_v8.py --lmp-cmd "mpirun -np 4 lmp_mpi" --short-wedge-test

Checks enforced:
  1. Runs `-skiprun` on all 7 *_v8.lmp scripts (standard + finite-size + negative shear rate + Stage 2 NVE restart).
  2. Verifies exit code == 0, ZERO `ERROR:` lines, and ZERO unexpected `WARNING:` lines.
  3. Asserts EXACT expected geometry counts & ranges for every case:
     - surface nx14: created == [3136]
     - GK n13: [2197]; GK n16: [4096]; NEMD (+0.005 & -0.005): [2197]
     - flat contact angle nx46: created == [21160, 3165] AND n_top_cu == 4232
     - flat friction nx18: created == [3240, 2197] AND 4.0 <= gap_init_A <= 5.5
     - flat friction nx24: created == [5760, 3888] AND 4.0 <= gap_init_A <= 6.5
     - default wedge: remaining atoms after overlap deletion == 196089
  4. Optional `--short-wedge-test`: runs the FULL two-stage Tier 3 workflow on a real short run:
     - Stage 1 (`in.wedge_param_v8.lmp -v stop_after_release 1 -v nvt_steps 20`):
       verifies `com.txt` does NOT exist yet, `release_state.txt` + `release_t0_water.lammpstrj` +
       `release_state.restart` exist, `N0 > 0`, `0 < y0_A < ybound`, all CLI args match, and
       dump atom count == `N0`.
     - Prospective Predictor BEFORE Stage 2:
       (a) verifies strict official mode rejects `short_test` (not in `tier3_cases_v8.csv`);
       (b) runs `--allow-unverified` in an isolated directory on real `release_state.txt` + binds
           `release_state.restart` and `release_t0_water.lammpstrj` hashes, asserting 251 rows +
           `manifest_verified == True` + `official_tier3_preregistered == False` + bound restart SHA-256.
     - Stage 2 (`in.wedge_nve_restart_v8.lmp -v alpha 1.2 -v nve_steps 10`):
       reads `release_state.restart`, runs 10 real NVE steps, verifies exit code 0, zero ERRORs,
       and clean creation of `com.txt` and `nve_energy_wedge.dat`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import pathlib
import re
import shlex
import subprocess
import sys
import tempfile

ALLOWED_SKIPRUN_WARNINGS = {
    "in.wedge_param_v8.lmp": ["write_dump", "write_restart"],
    "in.wedge_nve_restart_v8.lmp": ["Restart file used different", "pair_coeff"],
}


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_kv(text: str) -> dict[str, str]:
    kv = {}
    for tok in text.strip().split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            kv[k] = v
    return kv


def parse_dump_natoms(dump_path: pathlib.Path) -> int:
    lines = dump_path.read_text(encoding="utf-8").splitlines()
    for i, ln in enumerate(lines):
        if ln.strip() == "ITEM: NUMBER OF ATOMS" and i + 1 < len(lines):
            return int(lines[i + 1].strip())
    raise ValueError(f"Could not find ITEM: NUMBER OF ATOMS in {dump_path}")


def run_skiprun_case(
    lmp_cmd: list[str],
    script: pathlib.Path,
    extra_args: list[str],
    label: str,
    expect_created: list[int] | None = None,
    expect_top_cu: int | None = None,
    expect_gap_range: tuple[float, float] | None = None,
    expect_final_atoms: int | None = None,
    work_dir: pathlib.Path | None = None,
) -> bool:
    tmp_ctx = tempfile.TemporaryDirectory() if work_dir is None else None
    td = pathlib.Path(tmp_ctx.name) if tmp_ctx is not None else work_dir
    assert td is not None
    try:
        cmd = lmp_cmd + ["-skiprun", "-in", str(script), "-log", str(td / f"log_{script.stem}.lammps")] + extra_args
        proc = subprocess.run(cmd, cwd=td, capture_output=True, text=True)
        out = proc.stdout + "\n" + proc.stderr
        errors = [ln for ln in out.splitlines() if "ERROR:" in ln]
        warnings = [ln for ln in out.splitlines() if "WARNING:" in ln]
        allowed = ALLOWED_SKIPRUN_WARNINGS.get(script.name, [])
        unexpected_warns = [w for w in warnings if not any(tok in w for tok in allowed)]

        created = [int(x) for x in re.findall(r"Created\s+(\d+)\s+atoms", out)]
        deleted = [int(x) for x in re.findall(r"Deleted\s+(\d+)\s+atoms", out)]
        final_atoms = sum(created) - sum(deleted) if created else None

        geom_failures: list[str] = []
        if expect_created is not None and created != expect_created:
            geom_failures.append(f"created={created} != expected {expect_created}")

        if expect_final_atoms is not None and final_atoms != expect_final_atoms:
            geom_failures.append(f"final_atoms={final_atoms} != expected {expect_final_atoms}")

        if expect_top_cu is not None:
            m_cu = re.search(r"TOP_CU_CHECK.*n_top_cu=(\d+)", out)
            if not m_cu:
                geom_failures.append("missing TOP_CU_CHECK output")
            elif int(m_cu.group(1)) != expect_top_cu:
                geom_failures.append(f"n_top_cu={m_cu.group(1)} != expected {expect_top_cu}")

        if expect_gap_range is not None:
            m_gap = re.search(r"gap_init_A=([0-9.+-eE]+)", out)
            if not m_gap:
                geom_failures.append("missing gap_init_A output")
            else:
                gval = float(m_gap.group(1))
                lo, hi = expect_gap_range
                if not (lo <= gval <= hi):
                    geom_failures.append(f"gap_init_A={gval:.4f} outside [{lo}, {hi}]")

        ok = (proc.returncode == 0) and (not errors) and (not unexpected_warns) and (not geom_failures)
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {label:42s} | rc={proc.returncode} | created={created} | final={final_atoms}")
        for ln in out.splitlines():
            if any(k in ln for k in ("TOP_CU_CHECK", "gap_init_A=", "Deleted")):
                print(f"       info: {ln.strip()}")
        for g in geom_failures:
            print(f"       GEOM ASSERT FAILED: {g}")
        for e in errors:
            print(f"       ERROR: {e.strip()}")
        for w in unexpected_warns:
            print(f"       UNEXPECTED WARNING: {w.strip()}")
        return ok
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def run_short_wedge_test(lmp_cmd: list[str], root: pathlib.Path) -> bool:
    print("\n=== Running Real Two-Stage Short-Step Wedge Test (Stage 1 nvt=20 -> Predict -> Stage 2 nve=10) ===")
    wedge_dir = root / "03_wedge_validation"
    stage1_script = wedge_dir / "in.wedge_param_v8.lmp"
    stage2_script = wedge_dir / "in.wedge_nve_restart_v8.lmp"
    pred_script = wedge_dir / "predict_from_release_state_v8.py"
    manifest_json = wedge_dir / "pre_registered_blind_manifest_v8.json"

    with tempfile.TemporaryDirectory() as td:
        tdir = pathlib.Path(td)
        cmd1 = lmp_cmd + [
            "-in", str(stage1_script), "-log", str(tdir / "log.stage1.lammps"),
            "-v", "casename", "short_test", "-v", "deg", "20.0", "-v", "nz2", "5",
            "-v", "rad_A", "45.0", "-v", "alpha", "1.2", "-v", "yfrac", "0.5",
            "-v", "seed", "13145", "-v", "nvt_steps", "20", "-v", "stop_after_release", "1",
        ]
        p1 = subprocess.run(cmd1, cwd=tdir, capture_output=True, text=True)
        rel_file = tdir / "release_state.txt"
        t0_dump = tdir / "release_t0_water.lammpstrj"
        restart_file = tdir / "release_state.restart"
        if p1.returncode != 0 or not (rel_file.is_file() and t0_dump.is_file() and restart_file.is_file()):
            print(f"[FAIL] Stage 1 failed (rc={p1.returncode}, rel={rel_file.is_file()}, dump={t0_dump.is_file()}, rst={restart_file.is_file()})")
            print((p1.stdout + "\n" + p1.stderr)[-1500:])
            return False
        if (tdir / "com.txt").exists() or (tdir / "NVE").exists():
            print("[FAIL] Stage 1 created com.txt or NVE/ despite stop_after_release=1!")
            return False

        rel_txt = rel_file.read_text(encoding="utf-8").strip()
        kv = parse_kv(rel_txt)
        n0 = int(float(kv["N0"]))
        y0_A = float(kv["y0_A"])
        ybound_est = math.ceil(3.615 * 149.5) + 3.615 / 4.0
        dump_n = parse_dump_natoms(t0_dump)
        assert n0 > 0, f"Invalid N0={n0}"
        assert 0.0 < y0_A < ybound_est, f"y0_A={y0_A} out of (0, {ybound_est})"
        assert math.isclose(float(kv["deg"]), 20.0), f"deg mismatch: {kv['deg']}"
        assert int(float(kv["nz2"])) == 5, f"nz2 mismatch: {kv['nz2']}"
        assert math.isclose(float(kv["rad_A"]), 45.0), f"rad_A mismatch: {kv['rad_A']}"
        assert math.isclose(float(kv["alpha"]), 1.2), f"alpha mismatch: {kv['alpha']}"
        assert math.isclose(float(kv["yfrac"]), 0.5), f"yfrac mismatch: {kv['yfrac']}"
        assert int(float(kv["seed"])) == 13145, f"seed mismatch: {kv['seed']}"
        assert dump_n == n0, f"release_t0_water.lammpstrj natoms={dump_n} != N0={n0}"
        print(f"[PASS] Stage 1 stopped cleanly BEFORE NVE | N0={n0} (dump={dump_n}), y0_A={y0_A:.2f} A, no com.txt exists.")

        iso_dir = tdir / "isolated_pred"
        iso_dir.mkdir()
        iso_rel = iso_dir / "release_state.txt"
        iso_rel.write_text(rel_txt + "\n", encoding="utf-8")
        p_rej = subprocess.run(
            [sys.executable, str(pred_script), "--release-state", str(iso_rel), "--output", str(iso_dir / "should_fail.csv")],
            capture_output=True, text=True,
        )
        if p_rej.returncode == 0:
            print("[FAIL] Predictor did NOT reject non-Tier-3 case 'short_test' in default strict mode!")
            return False
        print("[PASS] Predictor strict mode correctly rejected non-Tier-3 case 'short_test'.")

        out_csv = iso_dir / "prospective_prediction.csv"
        p_pred = subprocess.run(
            [
                sys.executable, str(pred_script),
                "--release-state", str(iso_rel),
                "--release-restart", str(restart_file),
                "--release-dump", str(t0_dump),
                "--output", str(out_csv),
                "--allow-unverified",
            ],
            capture_output=True, text=True,
        )
        if p_pred.returncode != 0 or not out_csv.is_file():
            print(f"[FAIL] Predictor (--allow-unverified) failed:\n{p_pred.stderr}")
            return False
        with out_csv.open(encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.reader(fh))
        assert len(rows) == 252, f"Expected 1 header + 251 rows, got {len(rows)}"
        audit = json.loads(out_csv.with_suffix(".audit.json").read_text(encoding="utf-8"))
        assert audit["manifest_verified"] is True, "Manifest self-verification failed!"
        assert audit["official_tier3_preregistered"] is False, "Unverified short_test should be marked non-official!"
        assert audit["sha256_audit"]["release_state_restart_bound"] == sha256_file(restart_file)
        assert audit["sha256_audit"]["release_t0_dump_bound"] == sha256_file(t0_dump)
        manifest = json.loads(manifest_json.read_text(encoding="utf-8"))
        assert audit["sha256_audit"]["strict_split_parameters.csv"] == manifest["sha256_hashes"]["frozen_model/strict_split_parameters.csv"]
        assert audit["sha256_audit"]["closed_capillary_model.py"] == manifest["sha256_hashes"]["frozen_model/closed_capillary_model.py"]
        assert audit["sha256_audit"]["tier3_cases_v8.csv"] == manifest["sha256_hashes"]["tier3_cases_v8.csv"]
        print("[PASS] Predictor generated 251-pt CSV BEFORE Stage 2 NVE (manifest + restart + dump hashes bound).")

        cmd2 = lmp_cmd + [
            "-in", str(stage2_script), "-log", str(tdir / "log.stage2.lammps"),
            "-v", "alpha", "1.2", "-v", "nve_steps", "10",
        ]
        p2 = subprocess.run(cmd2, cwd=tdir, capture_output=True, text=True)
        out2 = p2.stdout + "\n" + p2.stderr
        errs2 = [ln for ln in out2.splitlines() if "ERROR:" in ln]
        if p2.returncode != 0 or errs2 or not (tdir / "com.txt").is_file() or not (tdir / "nve_energy_wedge.dat").is_file():
            print(f"[FAIL] Stage 2 NVE restart failed (rc={p2.returncode}, errs={errs2})")
            print(out2[-1500:])
            return False
        print("[PASS] Stage 2 NVE restarted cleanly from release_state.restart and wrote com.txt + nve_energy_wedge.dat.")
        return True


def main() -> int:
    ap = argparse.ArgumentParser(description="LAMMPS -skiprun (with geometric assertions) and two-stage short-run linter v8.")
    ap.add_argument("--lmp-cmd", default=os.environ.get("LMP_CMD", "lmp"), help="LAMMPS command string (e.g. 'lmp' or 'mpirun -np 4 lmp_mpi').")
    ap.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent)
    ap.add_argument("--short-wedge-test", action="store_true", help="Execute full two-stage real short wedge test (nvt=20 -> predict -> nve=10).")
    args = ap.parse_args()

    lmp_cmd = shlex.split(args.lmp_cmd)
    root = args.root
    cases = [
        ("1A surface_tension (nx14)",        root / "01_bulk_properties/in.surface_tension_v8.lmp",
         ["-v", "seed", "13145"], {"expect_created": [3136]}),
        ("1B bulk_viscosity_gk (n13)",       root / "01_bulk_properties/in.bulk_viscosity_gk_v8.lmp",
         ["-v", "seed", "13145", "-v", "n_sc", "13"], {"expect_created": [2197]}),
        ("1B bulk_viscosity_gk (n16 FS)",    root / "01_bulk_properties/in.bulk_viscosity_gk_v8.lmp",
         ["-v", "seed", "13145", "-v", "n_sc", "16"], {"expect_created": [4096]}),
        ("1C bulk_viscosity_nemd (sr0.005)", root / "01_bulk_properties/in.bulk_viscosity_nemd_v8.lmp",
         ["-v", "srate", "0.005", "-v", "seed", "13145"], {"expect_created": [2197]}),
        ("1C bulk_viscosity_nemd (sr-0.005)", root / "01_bulk_properties/in.bulk_viscosity_nemd_v8.lmp",
         ["-v", "srate", "-0.005", "-v", "seed", "13145"], {"expect_created": [2197]}),
        ("2A flat_contact_angle (nx46)",     root / "02_flat_wetting_friction/in.flat_contact_angle_v8.lmp",
         ["-v", "alpha", "1.2", "-v", "seed", "13145"], {"expect_created": [21160, 3165], "expect_top_cu": 4232}),
        ("2B flat_gk_friction (nx18)",       root / "02_flat_wetting_friction/in.flat_gk_friction_v8.lmp",
         ["-v", "alpha", "1.2", "-v", "seed", "13145", "-v", "nx_cu", "18", "-v", "nz_w", "13"],
         {"expect_created": [3240, 2197], "expect_gap_range": (4.0, 5.5)}),
        ("2B flat_gk_friction (nx24 FS)",    root / "02_flat_wetting_friction/in.flat_gk_friction_v8.lmp",
         ["-v", "alpha", "1.2", "-v", "seed", "13145", "-v", "nx_cu", "24", "-v", "nz_w", "12"],
         {"expect_created": [5760, 3888], "expect_gap_range": (4.0, 6.5)}),
    ]

    print(f"=== LAMMPS Static (-skiprun) Linter v8 (with Geometry Assertions) using: {lmp_cmd} ===")
    all_ok = True
    for label, script, extra, checks in cases:
        ok = run_skiprun_case(lmp_cmd, script, extra, label, **checks)
        all_ok = all_ok and ok

    with tempfile.TemporaryDirectory() as wtd:
        wdir = pathlib.Path(wtd)
        ok_w1 = run_skiprun_case(
            lmp_cmd,
            root / "03_wedge_validation/in.wedge_param_v8.lmp",
            ["-v", "casename", "lint_w", "-v", "seed", "13145"],
            "3  wedge_param (default)",
            expect_final_atoms=196089,
            work_dir=wdir,
        )
        all_ok = all_ok and ok_w1
        if (wdir / "release_state.restart").is_file():
            ok_w2 = run_skiprun_case(
                lmp_cmd,
                root / "03_wedge_validation/in.wedge_nve_restart_v8.lmp",
                ["-v", "alpha", "1.2"],
                "3B wedge_nve_restart (from Stage 1 rst)",
                work_dir=wdir,
            )
            all_ok = all_ok and ok_w2
        else:
            print("[INFO] Skipping -skiprun on in.wedge_nve_restart_v8.lmp (no restart emitted under -skiprun); use --short-wedge-test for full Stage 2 test.")

    if args.short_wedge_test:
        all_ok = run_short_wedge_test(lmp_cmd, root) and all_ok

    print("\n" + ("ALL LAMMPS LINT CHECKS PASSED." if all_ok else "ONE OR MORE LAMMPS LINT CHECKS FAILED."))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
