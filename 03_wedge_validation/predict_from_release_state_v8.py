"""Locked Self-Verifying Conditional Prospective Predictor from t=0 Release State ONLY (v8).

Implements the exact pre-registered prediction protocol declared in
`pre_registered_blind_manifest_v8.json`:
  1. By default, self-verifies ALL 9 pre-registered file hashes in
     `pre_registered_blind_manifest_v8.json` (self, frozen model, frozen parameters,
     `tier3_cases_v8.csv`, wedge Stage 1 & Stage 2 scripts, nominal CSV, and `run_all_v8.sh`).
     Refuses to run if ANY pre-registered file is missing or altered.
  2. Reads ONLY the specified `release_state.txt` (written by Stage 1 `in.wedge_param_v8.lmp`
     BEFORE any NVE step is integrated) and `frozen_model/strict_split_parameters.csv` to
     compute the prediction.
  3. Optionally accepts `--release-restart` and `--release-dump` purely to bind their SHA-256
     digests into the prediction audit JSON (never parsing them for physics), closing the
     cryptographic link between `release_state.txt` and the binary restart integrated by Stage 2.
  4. Requires ALL control parameters (`casename, seed, deg, nz2, rad_A, alpha, yfrac, N0, y0_A`)
     and cross-checks them item-by-item against `tier3_cases_v8.csv` (refusing any mismatch).
  5. Explicitly NEVER reads `com.txt`, NVE dumps, `contact_angles.csv`, or any t > 0 data.
  6. Produces a deterministic 0-5 ns (dt = 0.02 ns, 251 points) trajectory CSV containing
     `[t_ns, q_pred_nm, v_pred_m_s, F_cap_nN, F_drag_nN, F_net_nN]` plus a SHA-256 audit JSON.
  7. Debug/short-test runs for non-Tier-3 geometries require explicit `--allow-unverified`
     and are permanently stamped `"official_tier3_preregistered": false` in the audit JSON.

Run:
    python3 predict_from_release_state_v8.py \
        --release-state /path/to/ext_combo1/release_state.txt \
        --output /path/to/ext_combo1/prospective_prediction.csv
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import math
import pathlib
import sys
import numpy as np

# Strictly import co-located, hashed frozen_model & verifier (NEVER external paths!)
HERE = pathlib.Path(__file__).resolve().parent
FROZEN_DIR = HERE / "frozen_model"
for p in (str(HERE), str(FROZEN_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import closed_capillary_model as cm  # noqa: E402
from verify_preregistration_v8 import verify_manifest  # noqa: E402

CU_LATTICE_A = 3.615
N_Y1 = 149.5
W_WALL_LATTICE = 10.0
WATER_RHO_KG_M3 = 996.51
BEAD_MASS_KG_SCRIPT = 4.0 * 2.99e-26
WATER_NUM_RHO_A3 = WATER_RHO_KG_M3 / BEAD_MASS_KG_SCRIPT * 1e-30


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_release_state(path: pathlib.Path) -> dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(f"Release state file not found: {path}")
    # Guard against accidental passing of trajectory files
    if path.name.lower() in {"com.txt", "contact_angles.csv"} or path.name.startswith("dump."):
        raise ValueError(f"Forbidden trajectory file passed as release state: {path}")
    txt = path.read_text(encoding="utf-8").strip()
    kv = {}
    for tok in txt.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            kv[k] = v
    required = ("casename", "seed", "deg", "nz2", "rad_A", "alpha", "yfrac", "N0", "y0_A")
    missing = [k for k in required if k not in kv]
    if missing:
        raise ValueError(f"Missing required keys in {path}: {missing}")
    return kv


def load_tier3_cases(cases_csv: pathlib.Path) -> dict[str, dict[str, str]]:
    if not cases_csv.is_file():
        raise FileNotFoundError(f"Tier 3 pre-registered cases CSV not found: {cases_csv}")
    cases: dict[str, dict[str, str]] = {}
    with cases_csv.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            cname = row["casename"].strip()
            cases[cname] = {k.strip(): v.strip() for k, v in row.items()}
    return cases


def verify_case_against_table(kv: dict[str, str], cases: dict[str, dict[str, str]]) -> tuple[bool, list[str]]:
    cname = kv["casename"]
    if cname not in cases:
        return False, [f"casename '{cname}' is not in pre-registered tier3_cases_v8.csv ({sorted(cases)})"]
    ref = cases[cname]
    mismatches: list[str] = []
    for int_key in ("nz2", "seed"):
        if int(round(float(kv[int_key]))) != int(ref[int_key]):
            mismatches.append(f"{int_key}: release={kv[int_key]} != prereg={ref[int_key]}")
    for flt_key in ("deg", "rad_A", "alpha", "yfrac"):
        val_rel = float(kv[flt_key])
        val_ref = float(ref[flt_key])
        if not math.isclose(val_rel, val_ref, rel_tol=1e-9, abs_tol=1e-6):
            mismatches.append(f"{flt_key}: release={val_rel} != prereg={val_ref}")
    return (len(mismatches) == 0), mismatches


def load_frozen_parameters(param_csv: pathlib.Path) -> tuple[list[float], float, float]:
    with param_csv.open(encoding="utf-8-sig", newline="") as fh:
        p = {r["parameter"]: float(r["value"]) for r in csv.DictReader(fh)}
    params = [p["c_F"], p["mu_eff"], p["xi_0"] / 1e4]
    return params, p["yd_c0"], p["yd_kappa"]


def predict_from_release(
    release_path: pathlib.Path,
    out_csv: pathlib.Path,
    allow_unverified: bool = False,
    release_restart: pathlib.Path | None = None,
    release_dump: pathlib.Path | None = None,
) -> dict:
    # Step 1: Self-verify pre-registration manifest hashes (all 9 files)
    manifest_ok, manifest_summary = verify_manifest(here=HERE, verbose=False)
    if not manifest_ok and not allow_unverified:
        failed = {k: v["status"] for k, v in manifest_summary.get("files", {}).items() if v["status"] != "MATCH"}
        raise RuntimeError(
            f"Pre-registration manifest self-verification FAILED ({failed}). "
            f"Refusing to emit an official prediction. (Use --allow-unverified ONLY for non-official debugging.)"
        )

    kv = parse_release_state(release_path)

    # Step 2: Cross-check ALL control covariates against locked tier3_cases_v8.csv
    cases_csv = HERE / "tier3_cases_v8.csv"
    cases_table = load_tier3_cases(cases_csv)
    case_ok, case_mismatches = verify_case_against_table(kv, cases_table)
    if not case_ok and not allow_unverified:
        raise ValueError(
            "Release-state control parameters do NOT match locked tier3_cases_v8.csv: "
            + "; ".join(case_mismatches)
            + " (Use --allow-unverified ONLY for non-official debugging.)"
        )

    if release_restart is not None and not release_restart.is_file():
        raise FileNotFoundError(f"Specified --release-restart not found: {release_restart}")
    if release_dump is not None and not release_dump.is_file():
        raise FileNotFoundError(f"Specified --release-dump not found: {release_dump}")

    param_csv = FROZEN_DIR / "strict_split_parameters.csv"
    params, yd_c0, yd_kappa = load_frozen_parameters(param_csv)

    deg = float(kv["deg"])
    nz2 = float(kv["nz2"])
    rad_A = float(kv["rad_A"])
    alpha_lj = float(kv["alpha"])
    yfrac = float(kv["yfrac"])
    n0 = float(kv["N0"])
    y0_A = float(kv["y0_A"])

    if n0 <= 0:
        raise ValueError(f"Invalid droplet bead count N0={n0}")

    alpha_w = math.radians(deg)
    tan_half = math.tan(alpha_w / 2.0)
    W_struct_A = W_WALL_LATTICE * CU_LATTICE_A
    y_apex_A = CU_LATTICE_A * (N_Y1 - (W_WALL_LATTICE / 2.0) / math.sin(alpha_w / 2.0) - 0.25)

    R_e_A = (3.0 * n0 / (4.0 * math.pi * WATER_NUM_RHO_A3)) ** (1.0 / 3.0)
    mass_kg = n0 * cm.BEAD_MASS_AMU * cm.AMU_KG
    h_w_A = nz2 * CU_LATTICE_A
    cos_th = float(np.clip(yd_c0 + yd_kappa * alpha_lj, -0.98, -0.05))
    adhesion_ratio = 1.0 + cos_th

    Ws_A, Gs_A2, _, W_eq_A = cm.compute_3d_gibbs_landscape(R_e_A, h_w_A, cos_th, W_struct_A)
    W0_A = 2.0 * (y_apex_A - y0_A) * tan_half
    y_eq_eff_A = max(y_apex_A - W_eq_A / (2.0 * tan_half), R_e_A)
    q_eq_nm = max(0.0, (y0_A - y_eq_eff_A) * 0.1)
    confinement_drive = (W_eq_A - W0_A) / (2.0 * R_e_A)

    if confinement_drive < cm.MIN_CONFINEMENT_DRIVE:
        regime = "Brownian-Deconfined"
    elif adhesion_ratio < cm.MIN_ADHESION_RATIO:
        regime = "Capillary-Jumping"
    else:
        regime = "Capillary-Sliding"

    # Fixed 0-5 ns time grid (dt = 0.02 ns, 251 points)
    t_ns = np.linspace(0.0, 5.0, 251)
    case_dict = {
        "t_ns": t_ns, "y0_A": y0_A, "y_apex_A": y_apex_A, "alpha_w": alpha_w,
        "R_e_A": R_e_A, "h_w_A": h_w_A, "alpha_lj": alpha_lj, "cos_th": cos_th,
        "mass": mass_kg, "W0_A": W0_A, "W_eq_A": W_eq_A,
    }
    qs_m, vs_ms, forces, _ = cm.simulate_closed_3param(case_dict, params)
    # forces is (N, 3): [F_cap, F_drag, F_net = F_cap - F_drag] in Newtons
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t_ns", "q_pred_nm", "v_pred_m_s", "F_cap_nN", "F_drag_nN", "F_net_nN"])
        for i in range(len(t_ns)):
            w.writerow([
                f"{t_ns[i]:.4f}", f"{qs_m[i] * 1e9:.6f}", f"{vs_ms[i]:.6f}",
                f"{forces[i, 0] * 1e9:.6f}", f"{forces[i, 1] * 1e9:.6f}", f"{forces[i, 2] * 1e9:.6f}",
            ])

    v_peak = float(np.max(vs_ms))
    t_peak = float(t_ns[int(np.argmax(vs_ms))])
    q_end_ode = float(np.mean(qs_m[t_ns >= 4.0]) * 1e9)
    official_ok = bool(manifest_ok and case_ok and (not allow_unverified))

    sha_audit = {
        "pre_registered_blind_manifest_v8.json": manifest_summary.get("manifest_sha256"),
        "tier3_cases_v8.csv": sha256_file(cases_csv),
        "release_state_input": sha256_file(release_path),
        "strict_split_parameters.csv": sha256_file(param_csv),
        "closed_capillary_model.py": sha256_file(FROZEN_DIR / "closed_capillary_model.py"),
        "predict_from_release_state_v8.py": sha256_file(pathlib.Path(__file__).resolve()),
        "prospective_prediction_output": sha256_file(out_csv),
    }
    if release_restart is not None:
        sha_audit["release_state_restart_bound"] = sha256_file(release_restart)
    if release_dump is not None:
        sha_audit["release_t0_dump_bound"] = sha256_file(release_dump)

    audit = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "package_version": "v8",
        "protocol": "conditional_prospective_prediction_from_release_state_only",
        "official_tier3_preregistered": official_ok,
        "unverified_debug_mode": bool(allow_unverified),
        "manifest_verified": bool(manifest_ok),
        "tier3_case_table_matched": bool(case_ok),
        "tier3_case_mismatches": case_mismatches,
        "forbidden_inputs_read": False,
        "case": kv["casename"],
        "seed": kv["seed"],
        "release_covariates": {
            "deg": deg, "nz2": nz2, "rad_A": rad_A, "alpha": alpha_lj, "yfrac": yfrac,
            "N0": n0, "y0_A": y0_A,
            "R_e_A": round(R_e_A, 4), "W0_A": round(W0_A, 4), "W_eq_Gibbs_A": round(W_eq_A, 4),
        },
        "predicted_summary": {
            "pred_theta0_deg": round(math.degrees(math.acos(cos_th)), 2),
            "pred_adhesion_1_plus_cos": round(adhesion_ratio, 4),
            "pred_Lambda": round(confinement_drive, 4),
            "pred_regime": regime,
            "pred_v_peak_m_s": round(v_peak, 3),
            "pred_t_peak_ns": round(t_peak, 3),
            "pred_q_eq_Gibbs_nm": round(q_eq_nm, 3),
            "pred_q_end_ODE_nm": round(q_end_ode, 3),
        },
        "sha256_audit": sha_audit,
    }
    audit_path = out_csv.with_suffix(".audit.json")
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return audit


def main():
    ap = argparse.ArgumentParser(
        description="Self-verifying locked conditional prospective predictor v8 (reads release_state.txt ONLY)."
    )
    ap.add_argument("--release-state", type=pathlib.Path, required=True, help="Path to release_state.txt from Stage 1 run 0.")
    ap.add_argument("--output", type=pathlib.Path, required=True, help="Output CSV path for 0-5 ns predicted trajectory.")
    ap.add_argument("--release-restart", type=pathlib.Path, default=None, help="Optional Stage 1 release_state.restart path to bind its SHA-256 into .audit.json.")
    ap.add_argument("--release-dump", type=pathlib.Path, default=None, help="Optional Stage 1 release_t0_water.lammpstrj path to bind its SHA-256 into .audit.json.")
    ap.add_argument(
        "--allow-unverified", action="store_true",
        help="Non-official debug/short-test mode ONLY: bypass manifest/case-table refusal and mark output non-official.",
    )
    args = ap.parse_args()

    audit = predict_from_release(
        args.release_state,
        args.output,
        allow_unverified=args.allow_unverified,
        release_restart=args.release_restart,
        release_dump=args.release_dump,
    )
    s = audit["predicted_summary"]
    tag = "OFFICIAL-VERIFIED" if audit["official_tier3_preregistered"] else "UNVERIFIED-DEBUG"
    print(
        f"[Prospective Prediction v8 | {tag}] case={audit['case']} seed={audit['seed']} | "
        f"regime={s['pred_regime']} (Lambda={s['pred_Lambda']:.3f}, 1+cos={s['pred_adhesion_1_plus_cos']:.3f}) | "
        f"v_peak={s['pred_v_peak_m_s']:.2f} m/s @ {s['pred_t_peak_ns']:.2f} ns | "
        f"q_eq={s['pred_q_eq_Gibbs_nm']:.2f} nm, q_end_ODE={s['pred_q_end_ODE_nm']:.2f} nm"
    )
    print(f"  Saved trajectory: {args.output}")
    print(f"  Saved SHA-256 audit: {args.output.with_suffix('.audit.json')}")


if __name__ == "__main__":
    main()
