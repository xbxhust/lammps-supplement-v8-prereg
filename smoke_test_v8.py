"""Python Post-Processing, DONE-Guard, Batch Isolation, Self-Verifying Predictor & Bash Audit Smoke Test (v8).

Tests:
  1. 9/9 pre-registration SHA-256 verification (`verify_preregistration_v8.py`);
  2. Self-verifying prospective predictor (`predict_from_release_state_v8.py`) including
     restart/dump SHA-256 binding, tamper rejection, `--allow-unverified` flagging, and `com.txt` guard;
  3. REAL Bash execution of `run_all_v8.sh` across 10 scenarios:
     - `all` mode runs ALL 4 stages (`tier1` + `tier1_finitesize` + `tier2` + `tier3`), including
       `gk_n16_s13145`, all 3 `-0.005` parity seeds, and `fric_a1.2_nx24_s13145`;
     - `all --force` and `all` without `EXTERNAL_PROOF` fail fast BEFORE creating any Tier 1 job;
     - Tier 3 `PAUSE_BEFORE_NVE=1` pause -> clean resume;
     - Tampering `release_state.restart` or `prospective_prediction.csv` aborts BEFORE Stage 2;
     - Pre-prediction `com.txt` taint and partial `NVE/` without `DONE` refuse auto-resume;
     - Tier 3 `--force` forbidden; Tier 1 `--force` cleanly archives stale files into `_archived_runs/`.
  4. Full synthetic post-processing (`analyze_supplement_v8.py`):
     - Strict `DONE` completion marker enforcement (refuses incomplete Tier 1 & crashed Tier 3;
       gracefully skips cleanly paused Stage-1 Tier 3; warns under `--allow-incomplete`);
     - Multi-batch `RUN_TAG` isolation (`runs/` vs `runs_B/` -> zero mixing & non-overlapping outputs);
     - Strict duplicate `(quantity, parameters, seed)` refusal (`ValueError`);
     - 5-alpha Model A/B AICc, 3-seed symmetric signed NEMD parity, even-function `srate^2` fit,
       `_archived_runs` exclusion, and missing-COM guard.

NOTE: This does NOT execute real LAMMPS physics — run `lammps_lint_v8.py --lmp-cmd "lmp" --short-wedge-test`
on a machine with LAMMPS 10Sep2025 installed for real LAMMPS verification!

Run:
    python3 smoke_test_v8.py
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import shutil
import stat
import subprocess
import sys
import tempfile
import numpy as np

SIGMA_CUW_A = 3.586


def ar1(rng: np.random.Generator, n: int, phi: float, sig: float) -> np.ndarray:
    out = np.zeros(n)
    for i in range(1, n):
        out[i] = phi * out[i - 1] + sig * rng.standard_normal()
    return out


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mark_done(job_dir: pathlib.Path) -> None:
    (job_dir / "DONE").write_text("2026-11-28T00:00:00Z\n", encoding="utf-8")


def test_run_all_bash_audit_chain(root: pathlib.Path):
    """Exercise the real `run_all_v8.sh` `all` mode, Tier 3 state machine & tamper guards using a mock lmp stub."""
    if shutil.which("bash") is None or shutil.which("sha256sum") is None:
        print("\n[SKIP] Bash / sha256sum not found on this OS; run `smoke_test_v8.py` on Linux/HPC to exercise run_all_v8.sh.")
        return

    with tempfile.TemporaryDirectory() as td:
        troot = pathlib.Path(td) / "pkg"
        shutil.copytree(root, troot, ignore=shutil.ignore_patterns("__pycache__", "runs*", "_archived_runs"))
        mock_lmp = pathlib.Path(td) / "mock_lmp.sh"
        mock_lmp.write_text(
            """#!/usr/bin/env bash
set -euo pipefail
SCRIPT=""
declare -A VARS
while [[ $# -gt 0 ]]; do
  case "$1" in
    -in) SCRIPT="$2"; shift 2 ;;
    -log) shift 2 ;;
    -v) VARS["$2"]="$3"; shift 3 ;;
    *) shift ;;
  esac
done
BASE="$(basename "${SCRIPT}")"
if [[ "${BASE}" == "in.wedge_param_v8.lmp" ]]; then
  echo "casename=${VARS[casename]} seed=${VARS[seed]} deg=${VARS[deg]} nz2=${VARS[nz2]} rad_A=${VARS[rad_A]} alpha=${VARS[alpha]} yfrac=${VARS[yfrac]} N0=5140 x0_A=121.0 y0_A=316.1 z0_A=64.2" > release_state.txt
  printf "ITEM: TIMESTEP\\n0\\nITEM: NUMBER OF ATOMS\\n5140\\n" > release_t0_water.lammpstrj
  printf "MOCK_BINARY_RESTART_%s_%s\\n" "${VARS[casename]}" "${VARS[seed]}" > release_state.restart
  if [[ "${VARS[stop_after_release]:-0}" != "1" ]]; then
    mkdir -p NVE
    printf "0 121.0 316.1 64.2 350.0 280.0 5140\\n" > com.txt
    printf "0 300.0 -800.0 10000\\n" > nve_energy_wedge.dat
  fi
  exit 0
elif [[ "${BASE}" == "in.wedge_nve_restart_v8.lmp" ]]; then
  [[ -f "release_state.restart" ]] || { echo "Missing restart" >&2; exit 2; }
  mkdir -p NVE
  printf "0 121.0 316.1 64.2 350.0 280.0 5140\\n2000 121.0 315.0 64.2 349.0 279.0 5140\\n" > com.txt
  printf "0 300.0 -800.0 10000\\n2000 300.1 -800.0 10000\\n" > nve_energy_wedge.dat
  exit 0
else
  printf "0 0 0 0 0.072\\n" > "mock_out_s${VARS[seed]:-13145}.dat"
  exit 0
fi
""",
            encoding="utf-8",
        )
        mock_lmp.chmod(mock_lmp.stat().st_mode | stat.S_IXUSR)

        def run_sh(args: list[str], extra_env: dict[str, str] | None = None, check: bool = True):
            env = os.environ.copy()
            env.pop("EXTERNAL_PROOF", None)
            env["LMP_CMD_STR"] = f"bash {mock_lmp}"
            env["PYTHON_CMD_STR"] = sys.executable
            if extra_env:
                env.update(extra_env)
            return subprocess.run(
                ["bash", str(troot / "run_all_v8.sh")] + args,
                cwd=troot, env=env, capture_output=True, text=True, check=check,
            )

        # 1. Fail-fast checks on `all` mode BEFORE creating any Tier 1 job
        r_all_noproof = run_sh(["all"], {"RUN_TAG": "ff1"}, check=False)
        assert r_all_noproof.returncode != 0 and "EXTERNAL_PROOF is not set" in r_all_noproof.stderr
        assert not (troot / "01_bulk_properties/runs_ff1").exists(), "all without EXTERNAL_PROOF should fail BEFORE Tier 1!"

        r_all_force = run_sh(["all", "--force", "--allow-local-proof"], {"RUN_TAG": "ff2"}, check=False)
        assert r_all_force.returncode != 0 and "FORBIDDEN" in r_all_force.stderr
        assert not (troot / "01_bulk_properties/runs_ff2").exists(), "all --force should fail BEFORE Tier 1!"

        # 2. `all` mode executes ALL 4 stages INCLUDING `tier1_finitesize`!
        run_sh(["all", "--allow-local-proof"], {"RUN_TAG": "fullall"})
        for must_exist in [
            "01_bulk_properties/runs_fullall/st_nx14_s13145/DONE",
            "01_bulk_properties/runs_fullall/gk_n16_s13145/DONE",
            "01_bulk_properties/runs_fullall/nemd_sr-0.005_s13145/DONE",
            "01_bulk_properties/runs_fullall/nemd_sr-0.005_s24681/DONE",
            "01_bulk_properties/runs_fullall/nemd_sr-0.005_s35791/DONE",
            "02_flat_wetting_friction/runs_fullall/fric_a1.2_nx24_s13145/DONE",
            "03_wedge_validation/runs_fullall/h5_s24681/DONE",
            "03_wedge_validation/runs_fullall/ext_combo1/DONE",
            "03_wedge_validation/runs_fullall/ext_combo1/results_audit.txt",
        ]:
            assert (troot / must_exist).is_file(), f"`all` mode missed expected completed job: {must_exist}"

        # 3. Tier 3 PAUSE_BEFORE_NVE=1 -> clean pause BEFORE Stage 2, then clean resume -> Stage 2 DONE
        run_sh(["tier3", "--allow-local-proof"], {"PAUSE_BEFORE_NVE": "1", "RUN_TAG": "ok"})
        j_ok = troot / "03_wedge_validation/runs_ok/ext_combo1"
        for req in ("prereg_audit.txt", "release_locked_audit.txt", "DONE_RELEASE",
                    "prospective_prediction.csv", "prospective_prediction.audit.json", "prediction_locked_audit.txt"):
            assert (j_ok / req).is_file(), f"Missing {req} after Stage 1 pause!"
        assert not (j_ok / "com.txt").exists() and not (j_ok / "NVE").exists() and not (j_ok / "DONE").exists()

        r_res = run_sh(["tier3", "--allow-local-proof"], {"PAUSE_BEFORE_NVE": "0", "RUN_TAG": "ok"})
        assert "--run-tag \"ok\"" in r_res.stdout
        assert (j_ok / "DONE").is_file() and (j_ok / "results_audit.txt").is_file() and (j_ok / "com.txt").is_file()

        # 4. Tamper release_state.restart during pause -> MUST abort BEFORE Stage 2 launches!
        run_sh(["tier3", "--allow-local-proof"], {"PAUSE_BEFORE_NVE": "1", "RUN_TAG": "tamper_rst"})
        j_rst = troot / "03_wedge_validation/runs_tamper_rst/ext_combo1"
        (j_rst / "release_state.restart").write_bytes((j_rst / "release_state.restart").read_bytes() + b"X")
        r_rst = run_sh(["tier3", "--allow-local-proof"], {"PAUSE_BEFORE_NVE": "0", "RUN_TAG": "tamper_rst"}, check=False)
        assert r_rst.returncode != 0 and "SHA-256 MISMATCH" in r_rst.stderr
        assert not (j_rst / "log.stage2_nve.lammps").exists() and not (j_rst / "com.txt").exists()

        # 5. Tamper prospective_prediction.csv during pause -> MUST abort BEFORE Stage 2 launches!
        run_sh(["tier3", "--allow-local-proof"], {"PAUSE_BEFORE_NVE": "1", "RUN_TAG": "tamper_pred"})
        j_pred = troot / "03_wedge_validation/runs_tamper_pred/ext_combo1"
        (j_pred / "prospective_prediction.csv").write_text(
            (j_pred / "prospective_prediction.csv").read_text(encoding="utf-8-sig") + "\n", encoding="utf-8-sig"
        )
        r_pred = run_sh(["tier3", "--allow-local-proof"], {"PAUSE_BEFORE_NVE": "0", "RUN_TAG": "tamper_pred"}, check=False)
        assert r_pred.returncode != 0 and "SHA-256 MISMATCH" in r_pred.stderr
        assert not (j_pred / "log.stage2_nve.lammps").exists() and not (j_pred / "com.txt").exists()

        # 6. Plant com.txt when DONE_RELEASE exists before prediction -> MUST refuse!
        run_sh(["tier3", "--allow-local-proof"], {"PAUSE_BEFORE_NVE": "1", "RUN_TAG": "taint_pre"})
        j_tpre = troot / "03_wedge_validation/runs_taint_pre/ext_combo1"
        for f in ("prediction_locked_audit.txt", "prospective_prediction.csv", "prospective_prediction.audit.json"):
            (j_tpre / f).unlink()
        (j_tpre / "com.txt").write_text("0 0 0 0 0 0 0\n", encoding="utf-8")
        r_tpre = run_sh(["tier3", "--allow-local-proof"], {"PAUSE_BEFORE_NVE": "0", "RUN_TAG": "taint_pre"}, check=False)
        assert r_tpre.returncode != 0 and "Observation/Stage-2 artifacts already exist" in r_tpre.stderr

        # 7. Plant partial NVE/ without DONE after prediction locked -> MUST refuse auto-resume!
        run_sh(["tier3", "--allow-local-proof"], {"PAUSE_BEFORE_NVE": "1", "RUN_TAG": "taint_nve"})
        j_tnve = troot / "03_wedge_validation/runs_taint_nve/ext_combo1"
        (j_tnve / "NVE").mkdir()
        r_tnve = run_sh(["tier3", "--allow-local-proof"], {"PAUSE_BEFORE_NVE": "0", "RUN_TAG": "taint_nve"}, check=False)
        assert r_tnve.returncode != 0 and "Observation/Stage-2 artifacts already exist" in r_tnve.stderr

        # 8. --force MUST be forbidden on Tier 3
        r_force3 = run_sh(["tier3", "--force", "--allow-local-proof"], {"RUN_TAG": "ok"}, check=False)
        assert r_force3.returncode != 0 and "FORBIDDEN" in r_force3.stderr

        # 9. Tier 1 --force cleanly archives stale files OUT of 01_bulk_properties/ into _archived_runs/
        run_sh(["tier1_finitesize"], {"RUN_TAG": "arch"})
        j_t1 = troot / "01_bulk_properties/runs_arch/gk_n16_s13145"
        (j_t1 / "stale_leftover.dat").write_text("old\n", encoding="utf-8")
        run_sh(["tier1_finitesize", "--force"], {"RUN_TAG": "arch"})
        assert not (j_t1 / "stale_leftover.dat").exists(), "Stale file survived --force!"
        archived = list((troot / "_archived_runs").rglob("stale_leftover.dat"))
        assert len(archived) == 1, f"Expected stale file moved to _archived_runs/, found {archived}"

    print("\n[PASS] Real Bash `run_all_v8.sh` tests (10/10 scenarios passed: all-mode+FS, fail-fast, pause/resume, tamper guards, archival).")


def main():
    root = pathlib.Path(__file__).resolve().parent

    # 1. Verify pre-registration SHA-256 manifest (all 9 files)
    r_pre = subprocess.run(
        [sys.executable, str(root / "03_wedge_validation/verify_preregistration_v8.py")],
        capture_output=True, text=True, check=True,
    )
    print(r_pre.stdout.strip())

    # 2. Verify self-verifying prospective predictor in isolated directory (with restart + dump binding)
    with tempfile.TemporaryDirectory() as td_pred:
        pdir = pathlib.Path(td_pred)
        pred_script = str(root / "03_wedge_validation/predict_from_release_state_v8.py")

        rel_f = pdir / "release_state.txt"
        rel_f.write_text(
            "casename=ext_combo1 seed=13145 deg=24.0 nz2=6 rad_A=55.00000000 alpha=1.60 yfrac=0.583333 "
            "N0=5140 x0_A=121.0 y0_A=316.1 z0_A=64.2\n",
            encoding="utf-8",
        )
        rst_f = pdir / "release_state.restart"
        rst_f.write_bytes(b"SYNTHETIC_RESTART_PAYLOAD_V8")
        dmp_f = pdir / "release_t0_water.lammpstrj"
        dmp_f.write_text("ITEM: TIMESTEP\n0\n", encoding="utf-8")

        out_csv1 = pdir / "pred1.csv"
        out_csv2 = pdir / "pred2.csv"
        rp1 = subprocess.run(
            [sys.executable, pred_script, "--release-state", str(rel_f),
             "--release-restart", str(rst_f), "--release-dump", str(dmp_f), "--output", str(out_csv1)],
            capture_output=True, text=True, check=True,
        )
        subprocess.run(
            [sys.executable, pred_script, "--release-state", str(rel_f),
             "--release-restart", str(rst_f), "--release-dump", str(dmp_f), "--output", str(out_csv2)],
            capture_output=True, text=True, check=True,
        )
        assert out_csv1.read_bytes() == out_csv2.read_bytes(), "Non-deterministic prospective prediction!"
        lines = out_csv1.read_text(encoding="utf-8-sig").strip().splitlines()
        assert len(lines) == 252 and lines[0] == "t_ns,q_pred_nm,v_pred_m_s,F_cap_nN,F_drag_nN,F_net_nN"
        audit = json.loads(out_csv1.with_suffix(".audit.json").read_text(encoding="utf-8"))
        assert audit["official_tier3_preregistered"] is True and audit["manifest_verified"] is True
        assert audit["sha256_audit"]["release_state_restart_bound"] == sha256_file(rst_f)
        assert audit["sha256_audit"]["release_t0_dump_bound"] == sha256_file(dmp_f)

        rel_bad = pdir / "release_state_tampered.txt"
        rel_bad.write_text(
            "casename=ext_combo1 seed=13145 deg=24.0 nz2=6 rad_A=56.0 alpha=1.60 yfrac=0.583333 "
            "N0=5140 x0_A=121.0 y0_A=316.1 z0_A=64.2\n",
            encoding="utf-8",
        )
        r_tamper = subprocess.run([sys.executable, pred_script, "--release-state", str(rel_bad), "--output", str(pdir / "tamp.csv")],
                                  capture_output=True, text=True)
        assert r_tamper.returncode != 0 and "tier3_cases_v8.csv" in r_tamper.stderr

        out_dbg = pdir / "dbg.csv"
        subprocess.run([sys.executable, pred_script, "--release-state", str(rel_bad), "--output", str(out_dbg), "--allow-unverified"],
                       capture_output=True, text=True, check=True)
        dbg_audit = json.loads(out_dbg.with_suffix(".audit.json").read_text(encoding="utf-8"))
        assert dbg_audit["official_tier3_preregistered"] is False and dbg_audit["unverified_debug_mode"] is True

        fake_com = pdir / "com.txt"
        fake_com.write_text("0 0 0 0 0 0 0\n", encoding="utf-8")
        r_forbid = subprocess.run([sys.executable, pred_script, "--release-state", str(fake_com), "--output", str(pdir / "bad.csv")],
                                  capture_output=True, text=True)
        assert r_forbid.returncode != 0 and "Forbidden trajectory file" in r_forbid.stderr

        print("\n[PASS] Self-verifying prospective predictor (official match, restart/dump binding, tamper rejection, com.txt guard):")
        print("       " + rp1.stdout.strip().replace("\n", "\n       "))

    # 3. Real Bash `all` mode & Tier 3 audit-chain tests
    test_run_all_bash_audit_chain(root)

    # 4. Verify empty-tree post-processing exits cleanly
    r_empty = subprocess.run(
        [sys.executable, str(root / "analyze_supplement_v8.py"), "--root", str(root)],
        capture_output=True, text=True, check=True,
    )
    assert "Supplementary LAMMPS Physical Property Extraction (v8 | batch=runs)" in r_empty.stdout

    # 5. Synthetic full post-processing test WITH DONE markers, paused Tier 3, sibling `runs_B/`, and guards!
    rng = np.random.default_rng(2026)
    with tempfile.TemporaryDirectory() as td:
        troot = pathlib.Path(td)
        b_runs = troot / "01_bulk_properties/runs"
        f_runs = troot / "02_flat_wetting_friction/runs"
        w_runs = troot / "03_wedge_validation/runs"
        b_runs_B = troot / "01_bulk_properties/runs_B"

        # Cleanly paused Tier 3 Stage-1 folder (has DONE_RELEASE + prediction_locked_audit.txt, NO NVE artifacts)
        paused_t3 = w_runs / "ext_combo1"
        paused_t3.mkdir(parents=True)
        (paused_t3 / "DONE_RELEASE").write_text("2026-11-28T00:00:00Z\n", encoding="utf-8")
        (paused_t3 / "prediction_locked_audit.txt").write_text("ok=1\n", encoding="utf-8")

        # Plant archived file AND active sibling batch `runs_B/` with extreme values & same seeds!
        arch_bad = troot / "_archived_runs/old/01_bulk_properties/runs/st_nx14_s99999"
        arch_bad.mkdir(parents=True)
        np.savetxt(arch_bad / "surface_tension_s99999.dat", np.column_stack([np.arange(10), np.zeros((10, 3)), np.full(10, 9.999)]))
        mark_done(arch_bad)

        tsteps = np.arange(0, 100) * 2000
        for s in (13145, 24681):
            d = b_runs / f"st_nx14_s{s}"
            d.mkdir(parents=True)
            np.savetxt(d / f"surface_tension_s{s}.dat",
                       np.column_stack([tsteps, np.zeros(100), np.zeros(100), np.zeros(100),
                                        0.072 + 0.0015 * rng.standard_normal(100)]))
            mark_done(d)

            dB = b_runs_B / f"st_nx14_s{s}"
            dB.mkdir(parents=True)
            np.savetxt(dB / f"surface_tension_s{s}.dat",
                       np.column_stack([tsteps, np.zeros(100), np.zeros(100), np.zeros(100),
                                        0.500 + 0.001 * rng.standard_normal(100)]))
            mark_done(dB)

        n_s = 8000
        steps_gk = np.arange(n_s) * 2
        for n_sc, n_atoms, seeds, vol in [(13, 2197, (13145, 24681), 263682.0), (16, 4096, (13145,), 491601.0)]:
            for s in seeds:
                d = b_runs / f"gk_n{n_sc}_s{s}"
                d.mkdir(parents=True)
                np.savetxt(d / f"stress_raw_n{n_sc}_s{s}.dat",
                           np.column_stack([steps_gk, ar1(rng, n_s, 0.90, 35.0), ar1(rng, n_s, 0.90, 35.0),
                                            ar1(rng, n_s, 0.90, 35.0), np.full(n_s, 300.0), np.full(n_s, vol)]))
                e_steps = np.arange(0, 50) * 2000
                np.savetxt(d / f"nve_energy_gk_n{n_sc}_s{s}.dat",
                           np.column_stack([e_steps, 300.0 + 0.5 * rng.standard_normal(50),
                                            -800.0 + 0.002 * (e_steps * 1e-5) + 0.01 * rng.standard_normal(50),
                                            np.full(50, float(n_atoms))]))
                mark_done(d)

        dB_gk = b_runs_B / "gk_n13_s13145"
        dB_gk.mkdir(parents=True)
        np.savetxt(dB_gk / "stress_raw_n13_s13145.dat",
                   np.column_stack([steps_gk, ar1(rng, n_s, 0.90, 35.0), ar1(rng, n_s, 0.90, 35.0),
                                    ar1(rng, n_s, 0.90, 35.0), np.full(n_s, 300.0), np.full(n_s, 263682.0)]))
        mark_done(dB_gk)

        for sr_str, mu0 in [("0.002", 0.496), ("0.005", 0.495), ("-0.005", 0.495), ("0.010", 0.492)]:
            for s in (13145, 24681, 35791):
                d = b_runs / f"nemd_sr{sr_str}_s{s}"
                d.mkdir(parents=True)
                np.savetxt(d / f"nemd_visc_sr{sr_str}_s{s}.dat",
                           np.column_stack([tsteps[:50], np.full(50, 300.0), np.full(50, -20.0),
                                            mu0 + 0.012 * rng.standard_normal(50)]))
                mark_done(d)

        z_ref = 7.23
        z_plane = z_ref + 0.5 * SIGMA_CUW_A
        Lx, Ly = 166.29, 166.29
        for alpha, true_deg in [(1.0, 140.0), (1.2, 131.0), (1.5, 118.0), (1.75, 109.0), (2.0, 102.0)]:
            for s in (13145, 24681):
                d = f_runs / f"ca_a{alpha}_s{s}"
                d.mkdir(parents=True)
                R = 45.0
                zc = z_plane - R * math.cos(math.radians(true_deg))
                np.savetxt(d / f"flat_ca_com_a{alpha}_s{s}.dat",
                           np.column_stack([np.arange(12) * 2000, np.zeros(12), np.zeros(12),
                                            np.full(12, zc), z_ref + 0.01 * rng.standard_normal(12),
                                            z_ref + 0.35 + 0.05 * rng.standard_normal(12)]))
                with (d / f"dump.flat_ca_water_a{alpha}_s{s}.lammpstrj").open("w") as fh:
                    for fr in range(12):
                        pts = []
                        while len(pts) < 2200:
                            u = rng.uniform(-R, R, size=(4500, 3))
                            mask = (u[:, 0]**2 + u[:, 1]**2 + u[:, 2]**2 <= R**2) & (u[:, 2] + zc >= z_ref + 2.0)
                            cand = u[mask]
                            cand[:, 2] += zc
                            cand[:, 0] = (cand[:, 0] + 2.5) % Lx
                            cand[:, 1] = (cand[:, 1] + 80.0) % Ly
                            pts.extend(cand.tolist())
                        pts = pts[:2200]
                        fh.write(f"ITEM: TIMESTEP\n{fr*2000}\nITEM: NUMBER OF ATOMS\n{len(pts)}\n")
                        fh.write(f"ITEM: BOX BOUNDS pp pp ff\n0.0 {Lx}\n0.0 {Ly}\n0.0 160.0\n")
                        fh.write("ITEM: ATOMS id x y z\n")
                        for idx, (x, y, z) in enumerate(pts, 1):
                            fh.write(f"{idx} {x:.3f} {y:.3f} {z:.3f}\n")
                mark_done(d)

        for nx_cu, gap_i, alphas_run, seeds_run in [(18, 4.746, (1.0, 1.2, 1.5, 1.75, 2.0), (13145, 24681, 35791)),
                                                    (24, 5.685, (1.2,), (13145,))]:
            area = (nx_cu * 3.615) ** 2
            for alpha in alphas_run:
                for s in seeds_run:
                    d = f_runs / f"fric_a{alpha}_nx{nx_cu}_s{s}"
                    d.mkdir(parents=True)
                    (d / f"gk_meta_a{alpha}_nx{nx_cu}_s{s}.txt").write_text(
                        f"alpha={alpha} seed={s} nx_cu={nx_cu} Area_A2={area:.4f} gap_init_A={gap_i:.4f}\n",
                        encoding="utf-8",
                    )
                    sig_f = 0.08 * alpha * math.sqrt(area / ((18 * 3.615) ** 2))
                    np.savetxt(d / f"gk_force_a{alpha}_nx{nx_cu}_s{s}.dat",
                               np.column_stack([steps_gk, ar1(rng, n_s, 0.88, sig_f), ar1(rng, n_s, 0.88, sig_f),
                                                np.zeros(n_s), np.zeros(n_s), np.full(n_s, 300.0)]))
                    mark_done(d)

        # 5a. Analyze default batch `runs/` -> succeeds, skips cleanly paused Tier 3, excludes `runs_B/`!
        r_full = subprocess.run(
            [sys.executable, str(root / "analyze_supplement_v8.py"), "--root", str(troot)],
            capture_output=True, text=True, check=True,
        )
        print("\n=== Synthetic Post-Processing Pipeline Output (v8, default batch=runs) ===")
        print(r_full.stdout.strip())

        assert "Skipping cleanly paused Tier 3 Stage-1 directory" in r_full.stdout
        assert "EXCLUDED from this analysis: ['runs_B']" in r_full.stdout
        assert "500." not in r_full.stdout and "s99999" not in r_full.stdout
        assert "Across-2-seed mean: gamma_CG = 72." in r_full.stdout
        assert "Sign-parity check (+0.0050 [n=3] vs -0.0050 [n=3] ps^-1)" in r_full.stdout
        assert "Model comparison A — Unknown residual scale sigma^2 (K = k_mean + 1, n=5)" in r_full.stdout
        assert "Model comparison B — Known seed-SE variance (K = k_mean, n=5)" in r_full.stdout
        assert "nan" not in r_full.stdout.lower().split("model comparison a")[1].split("seed-bootstrap")[0]

        # 5b. Analyze `--run-tag B` -> ONLY `runs_B/` + distinct `_B_v8.png`
        r_B = subprocess.run(
            [sys.executable, str(root / "analyze_supplement_v8.py"), "--root", str(troot), "--run-tag", "B"],
            capture_output=True, text=True, check=True,
        )
        assert "batch=runs_B" in r_B.stdout and "Across-2-seed mean: gamma_CG = 500." in r_B.stdout
        assert (troot / "01_bulk_properties/gk_viscosity_plateau_n13_v8.png").is_file()
        assert (troot / "01_bulk_properties/gk_viscosity_plateau_n13_B_v8.png").is_file()
        print("\n[PASS] Multi-batch RUN_TAG isolation (`runs/` vs `runs_B/`): zero cross-batch mixing & non-overlapping outputs.")

        # 5c. Strict DONE guard: remove DONE from one Tier 1 job -> MUST fail with explicit RuntimeError!
        st_done = b_runs / "st_nx14_s13145/DONE"
        st_done.unlink()
        r_inc = subprocess.run(
            [sys.executable, str(root / "analyze_supplement_v8.py"), "--root", str(troot)],
            capture_output=True, text=True,
        )
        assert r_inc.returncode != 0 and "missing DONE marker" in r_inc.stderr and "st_nx14_s13145" in r_inc.stderr
        # Explicit --allow-incomplete debug mode warns and succeeds
        r_inc_ok = subprocess.run(
            [sys.executable, str(root / "analyze_supplement_v8.py"), "--root", str(troot), "--allow-incomplete"],
            capture_output=True, text=True, check=True,
        )
        assert "--allow-incomplete enabled" in r_inc_ok.stdout
        mark_done(b_runs / "st_nx14_s13145")

        # 5d. Crashed Tier 3 job (partial nve_energy_wedge.dat without DONE) -> MUST fail!
        crashed_t3 = w_runs / "ext_combo2"
        crashed_t3.mkdir(parents=True)
        np.savetxt(crashed_t3 / "nve_energy_wedge.dat", np.array([[0, 300.0, -800.0, 1000], [2000, 300.0, -800.0, 1000]]))
        r_crash = subprocess.run(
            [sys.executable, str(root / "analyze_supplement_v8.py"), "--root", str(troot)],
            capture_output=True, text=True,
        )
        assert r_crash.returncode != 0 and "ext_combo2" in r_crash.stderr
        shutil.rmtree(crashed_t3)
        print("[PASS] Strict DONE completion guard (blocks incomplete Tier 1 & crashed Tier 3; skips cleanly paused Stage 1; warns under --allow-incomplete).")

        # 5e. Duplicate (quantity, parameters, seed) guard
        dup_dir = b_runs / "st_nx14_s13145_copy"
        dup_dir.mkdir(parents=True)
        shutil.copy2(b_runs / "st_nx14_s13145/surface_tension_s13145.dat", dup_dir / "surface_tension_s13145.dat")
        mark_done(dup_dir)
        r_dup = subprocess.run(
            [sys.executable, str(root / "analyze_supplement_v8.py"), "--root", str(troot)],
            capture_output=True, text=True,
        )
        assert r_dup.returncode != 0 and "Duplicate 1A Surface Tension files detected" in r_dup.stderr
        shutil.rmtree(dup_dir)
        print("[PASS] Duplicate (quantity, parameters, seed) guard raised explicit ValueError.")

        # 5f. Missing-COM guard
        (f_runs / "ca_a1.0_s13145/flat_ca_com_a1.0_s13145.dat").unlink()
        r_err = subprocess.run(
            [sys.executable, str(root / "analyze_supplement_v8.py"), "--root", str(troot)],
            capture_output=True, text=True,
        )
        assert r_err.returncode != 0 and "FileNotFoundError" in r_err.stderr
        print("[PASS] Missing-COM guard raised explicit FileNotFoundError.")

    print("\nALL v8 PYTHON, DONE-GUARD, MULTI-BATCH ISOLATION, DUPLICATE-KEY & BASH AUDIT SMOKE TESTS PASSED.")


if __name__ == "__main__":
    main()
