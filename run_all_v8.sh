#!/usr/bin/env bash
# ==============================================================================
# Turnkey Batch Launcher for Lightweight Supplementary LAMMPS Suite (v8)
#
# Key Hardening Upgrades in v8:
#   - [HASH-SAFE CLUSTER CONFIG]: Override MPI/LAMMPS/Python via environment variables
#     (`LMP_CMD_STR="mpirun -np 32 lmp_mpi"`) WITHOUT editing this SHA-256-locked file!
#   - [P1 CLOSED-LOOP TIER 3 AUDIT CHAIN]:
#       * `--force` is STRICTLY FORBIDDEN for Tier 3 (prevents overwriting blind-test history).
#       * Stage 1 writes immutable `release_locked_audit.txt` binding SHA-256 of ALL THREE
#         Stage 1 artifacts: `release_state.txt`, `release_t0_water.lammpstrj`, `release_state.restart`.
#       * Before prediction (fresh OR resumed): verifies ZERO NVE/observation artifacts exist
#         (`com.txt`, `NVE/`, `nve_energy_wedge.dat`, `log.stage2_nve.lammps`, `results_audit.txt`)
#         AND re-verifies all 3 Stage 1 hashes against `release_locked_audit.txt`.
#       * `predict_from_release_state_v8.py` binds `--release-restart` and `--release-dump` hashes
#         into `prospective_prediction.audit.json` while reading ONLY `release_state.txt` for physics,
#         and `prediction_locked_audit.txt` locks all 5 hashes BEFORE Stage 2 starts.
#       * Before Stage 2 NVE launches (fresh OR resumed after `PAUSE_BEFORE_NVE=1`):
#         verifies ZERO partial Stage 2 artifacts exist (refuses automatic resume of interrupted NVE!)
#         AND re-verifies ALL 5 live file hashes against BOTH `release_locked_audit.txt`,
#         `prediction_locked_audit.txt`, and `prospective_prediction.audit.json`!
#       * After Stage 2 finishes: re-verifies ALL 5 locked hashes stayed unchanged during NVE and
#         writes a separate immutable `results_audit.txt`.
#   - [P2 SAFE ARCHIVAL ON --force & RUN_TAG]:
#       * Supports `RUN_TAG` (e.g. `RUN_TAG=batch2`) to write into `runs_batch2/` cleanly.
#       * For Tier 1/Tier 2, `--force` archives the entire old job directory out of the module tree
#         into `${ROOT_DIR}/_archived_runs/<UTC>/...` and creates a brand-new empty directory.
#   - [P2 SYMMETRIC 3-SEED PARITY CONTROL]:
#       * `tier1_finitesize` runs `-0.005 ps^-1` across 3 independent seeds (13145, 24681, 35791)
#         matching `+0.005 ps^-1` (n=3 vs n=3).
#
# Usage:
#   LMP_CMD_STR="mpirun -np 16 lmp" bash run_all_v8.sh tier1
#   LMP_CMD_STR="mpirun -np 16 lmp" bash run_all_v8.sh tier1_finitesize
#   LMP_CMD_STR="mpirun -np 16 lmp" bash run_all_v8.sh tier2
#   LMP_CMD_STR="mpirun -np 16 lmp" EXTERNAL_PROOF="git-tag:v6-prereg / doi:..." bash run_all_v8.sh tier3
#   LMP_CMD_STR="mpirun -np 16 lmp" PAUSE_BEFORE_NVE=1 EXTERNAL_PROOF="..." bash run_all_v8.sh tier3
# ==============================================================================
set -euo pipefail

# Default commands (override via LMP_CMD_STR / PYTHON_CMD_STR without modifying this hashed script!)
LMP_CMD_STR="${LMP_CMD_STR:-mpirun -np 16 lmp}"
PYTHON_CMD_STR="${PYTHON_CMD_STR:-python3}"
read -r -a LMP_CMD <<< "${LMP_CMD_STR}"
read -r -a PYTHON_CMD <<< "${PYTHON_CMD_STR}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="${1:-tier1}"
FORCE_OVERWRITE=0
ALLOW_LOCAL_PROOF=0
PAUSE_BEFORE_NVE="${PAUSE_BEFORE_NVE:-0}"
RUN_TAG="${RUN_TAG:-}"
RUNS_SUBDIR="runs"
if [[ -n "${RUN_TAG}" ]]; then
  if [[ ! "${RUN_TAG}" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "ERROR: Invalid RUN_TAG '${RUN_TAG}' (allowed: letters, digits, '.', '_', '-')." >&2
    exit 1
  fi
  RUNS_SUBDIR="runs_${RUN_TAG}"
fi

for arg in "${@:2}"; do
  case "${arg}" in
    --force) FORCE_OVERWRITE=1 ;;
    --allow-local-proof) ALLOW_LOCAL_PROOF=1 ;;
    *) echo "Unknown flag: ${arg}" >&2; exit 1 ;;
  esac
done

for sub in "01_bulk_properties" "02_flat_wetting_friction" "03_wedge_validation"; do
  if [[ ! -d "${ROOT_DIR}/${sub}" ]]; then
    echo "ERROR: Missing subdirectory '${ROOT_DIR}/${sub}'." >&2
    echo "Please unpack lammps_supplement_v8.zip preserving directory paths (unzip lammps_supplement_v8.zip)." >&2
    exit 1
  fi
done

file_sha256() {
  sha256sum "$1" | awk '{print $1}'
}

get_kv() {
  local file="$1"
  local key="$2"
  awk -F'=' -v k="${key}" '$1 == k { sub(/^[^=]*=/, ""); print; found=1; exit } END { if (!found) exit 1 }' "${file}"
}

verify_hash_kv() {
  local audit_file="$1"
  local key="$2"
  local target_file="$3"
  if [[ ! -f "${audit_file}" ]]; then
    echo "ERROR: Missing required audit file: ${audit_file}" >&2
    exit 1
  fi
  if [[ ! -f "${target_file}" ]]; then
    echo "ERROR: Missing locked file '${target_file}' referenced by ${audit_file} (${key})." >&2
    exit 1
  fi
  local expected actual
  expected="$(get_kv "${audit_file}" "${key}")" || {
    echo "ERROR: Key '${key}' missing in ${audit_file}." >&2
    exit 1
  }
  actual="$(file_sha256 "${target_file}")"
  if [[ "${actual}" != "${expected}" ]]; then
    echo "ERROR: SHA-256 MISMATCH for '${target_file}' (audit=${audit_file}, key=${key})!" >&2
    echo "       expected=${expected}" >&2
    echo "       actual  =${actual}" >&2
    exit 1
  fi
}

assert_no_nve_artifacts() {
  local jdir="$1"
  local context="$2"
  local found=()
  for p in "com.txt" "NVE" "nve_energy_wedge.dat" "log.stage2_nve.lammps" "results_audit.txt"; do
    if [[ -e "${jdir}/${p}" ]]; then
      found+=("${p}")
    fi
  done
  if [[ "${#found[@]}" -gt 0 ]]; then
    echo "ERROR: Observation/Stage-2 artifacts already exist during ${context} in '${jdir}': ${found[*]}" >&2
    echo "       Refusing to generate prediction or auto-resume a partially executed/tainted Tier 3 blind run." >&2
    echo "       Archive this directory for manual audit and launch a clean run in a fresh directory (or set a new RUN_TAG)." >&2
    exit 1
  fi
}

verify_prediction_json_binding() {
  local jdir="$1"
  local manifest_hash="$2"
  local cases_hash="$3"
  "${PYTHON_CMD[@]}" - "${jdir}" "${manifest_hash}" "${cases_hash}" <<'PY'
import hashlib, json, pathlib, sys

jdir = pathlib.Path(sys.argv[1])
exp_manifest = sys.argv[2]
exp_cases = sys.argv[3]

def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

audit_p = jdir / "prospective_prediction.audit.json"
if not audit_p.is_file():
    raise SystemExit(f"ERROR: Missing {audit_p}")
a = json.loads(audit_p.read_text(encoding="utf-8"))
for flag, exp in [
    ("official_tier3_preregistered", True),
    ("manifest_verified", True),
    ("tier3_case_table_matched", True),
    ("forbidden_inputs_read", False),
]:
    if a.get(flag) is not exp:
        raise SystemExit(f"ERROR: Audit JSON flag {flag}={a.get(flag)!r} != {exp!r} in {audit_p}")

s = a.get("sha256_audit", {})
checks = [
    ("pre_registered_blind_manifest_v8.json", exp_manifest),
    ("tier3_cases_v8.csv", exp_cases),
    ("release_state_input", sha(jdir / "release_state.txt")),
    ("release_state_restart_bound", sha(jdir / "release_state.restart")),
    ("release_t0_dump_bound", sha(jdir / "release_t0_water.lammpstrj")),
    ("prospective_prediction_output", sha(jdir / "prospective_prediction.csv")),
]
for k, exp in checks:
    got = s.get(k)
    if got != exp:
        raise SystemExit(f"ERROR: Audit JSON sha256 mismatch for {k}: got={got}, expected={exp}")
PY
}

run_job() {
  local job_dir="$1"
  local script_path="$2"
  shift 2

  if [[ -f "${job_dir}/DONE" && "${FORCE_OVERWRITE}" -eq 0 ]]; then
    echo "[SKIP] Completed job (DONE exists): ${job_dir}"
    return 0
  fi
  if [[ -d "${job_dir}" && "${FORCE_OVERWRITE}" -eq 0 ]]; then
    echo "ERROR: Incomplete directory exists without DONE marker: ${job_dir}" >&2
    echo "Inspect/remove it manually, set a fresh RUN_TAG, or re-run Tier 1/2 with '--force' (archives old directory cleanly)." >&2
    exit 1
  fi
  if [[ -d "${job_dir}" && "${FORCE_OVERWRITE}" -eq 1 ]]; then
    local arch_stamp rel_path arch_dst
    arch_stamp="$(date -u +"%Y%m%dT%H%M%SZ")_$$"
    rel_path="${job_dir#"${ROOT_DIR}"/}"
    arch_dst="${ROOT_DIR}/_archived_runs/${arch_stamp}/${rel_path}"
    mkdir -p "$(dirname "${arch_dst}")"
    mv "${job_dir}" "${arch_dst}"
    echo "[ARCH] Archived previous directory cleanly to: ${arch_dst}"
  fi

  mkdir -p "${job_dir}"
  echo "[RUN ] ${job_dir}"
  (cd "${job_dir}" && "${LMP_CMD[@]}" -in "${script_path}" -log "${job_dir}/log.lammps" "$@")
  date -u +"%Y-%m-%dT%H:%M:%SZ" > "${job_dir}/DONE"
  echo "[DONE] ${job_dir}"
}

run_tier1() {
  echo "=== TIER 1 (v8): Independent Bulk & Flat Cu(100) Properties ==="

  # 1A. Bulk Surface Tension gamma_CG (3 seeds, 3,136 beads each)
  for s in 13145 24681 35791; do
    run_job "${ROOT_DIR}/01_bulk_properties/${RUNS_SUBDIR}/st_nx14_s${s}" \
            "${ROOT_DIR}/01_bulk_properties/in.surface_tension_v8.lmp" \
            -v seed "${s}" -v nx_w 14 -v nz_w 16
  done

  # 1B. Bulk Shear Viscosity mu_bulk via Green-Kubo NVE (3 seeds, 2,197 beads each)
  for s in 13145 24681 35791; do
    run_job "${ROOT_DIR}/01_bulk_properties/${RUNS_SUBDIR}/gk_n13_s${s}" \
            "${ROOT_DIR}/01_bulk_properties/in.bulk_viscosity_gk_v8.lmp" \
            -v seed "${s}" -v n_sc 13
  done

  # 1C. Bulk Shear Viscosity via SLLOD NEMD (3 positive shear rates x 3 seeds = 9 runs, 2,197 beads each)
  for sr in 0.002 0.005 0.010; do
    for s in 13145 24681 35791; do
      run_job "${ROOT_DIR}/01_bulk_properties/${RUNS_SUBDIR}/nemd_sr${sr}_s${s}" \
              "${ROOT_DIR}/01_bulk_properties/in.bulk_viscosity_nemd_v8.lmp" \
              -v srate "${sr}" -v seed "${s}" -v n_sc 13
    done
  done

  # 2A. Flat Cu(100) Contact Angle theta_0(alpha) (5 alpha x 3 seeds = 15 runs, 24,325 atoms each)
  for a in 1.0 1.2 1.5 1.75 2.0; do
    for s in 13145 24681 35791; do
      run_job "${ROOT_DIR}/02_flat_wetting_friction/${RUNS_SUBDIR}/ca_a${a}_s${s}" \
              "${ROOT_DIR}/02_flat_wetting_friction/in.flat_contact_angle_v8.lmp" \
              -v alpha "${a}" -v seed "${s}" -v nx 46
    done
  done

  # 2B. Flat Cu(100) Bocquet-Barrat GK Friction xi_GK(alpha) (5 alpha x 3 seeds = 15 runs, 5,437 atoms each)
  for a in 1.0 1.2 1.5 1.75 2.0; do
    for s in 13145 24681 35791; do
      run_job "${ROOT_DIR}/02_flat_wetting_friction/${RUNS_SUBDIR}/fric_a${a}_nx18_s${s}" \
              "${ROOT_DIR}/02_flat_wetting_friction/in.flat_gk_friction_v8.lmp" \
              -v alpha "${a}" -v seed "${s}" -v nx_cu 18 -v nz_w 13
    done
  done
}

run_tier1_finitesize() {
  echo "=== TIER 1 FINITE-SIZE & SYMMETRIC PARITY CONTROLS (v8): Larger Boxes + 3-Seed -0.005 ps^-1 (5 runs) ==="
  run_job "${ROOT_DIR}/01_bulk_properties/${RUNS_SUBDIR}/gk_n16_s13145" \
          "${ROOT_DIR}/01_bulk_properties/in.bulk_viscosity_gk_v8.lmp" \
          -v seed 13145 -v n_sc 16

  # [P2 FIXED (v8)]: 3 independent seeds for negative shear rate matching +0.005 ps^-1 (n=3 vs n=3)
  for s in 13145 24681 35791; do
    run_job "${ROOT_DIR}/01_bulk_properties/${RUNS_SUBDIR}/nemd_sr-0.005_s${s}" \
            "${ROOT_DIR}/01_bulk_properties/in.bulk_viscosity_nemd_v8.lmp" \
            -v srate -0.005 -v seed "${s}" -v n_sc 13
  done

  run_job "${ROOT_DIR}/02_flat_wetting_friction/${RUNS_SUBDIR}/fric_a1.2_nx24_s13145" \
          "${ROOT_DIR}/02_flat_wetting_friction/in.flat_gk_friction_v8.lmp" \
          -v alpha 1.2 -v seed 13145 -v nx_cu 24 -v nz_w 12
}

run_tier2() {
  echo "=== TIER 2 (v8): Multi-Seed Ensemble Validation (3 cases x 2 new seeds = 6 runs) ==="
  for s in 24681 35791; do
    run_job "${ROOT_DIR}/03_wedge_validation/${RUNS_SUBDIR}/h5_s${s}" \
            "${ROOT_DIR}/03_wedge_validation/in.wedge_param_v8.lmp" \
            -v casename "h5_s${s}" -v deg 20.0 -v nz2 5 -v rad_A 66.20989583 -v alpha 1.2 -v yfrac 0.500000 -v seed "${s}"
    run_job "${ROOT_DIR}/03_wedge_validation/${RUNS_SUBDIR}/R4_s${s}" \
            "${ROOT_DIR}/03_wedge_validation/in.wedge_param_v8.lmp" \
            -v casename "R4_s${s}" -v deg 20.0 -v nz2 10 -v rad_A 52.96791667 -v alpha 1.2 -v yfrac 0.500000 -v seed "${s}"
    run_job "${ROOT_DIR}/03_wedge_validation/${RUNS_SUBDIR}/22.5_s${s}" \
            "${ROOT_DIR}/03_wedge_validation/in.wedge_param_v8.lmp" \
            -v casename "22.5_s${s}" -v deg 22.5 -v nz2 10 -v rad_A 66.20989583 -v alpha 1.2 -v yfrac 0.583333 -v seed "${s}"
  done
}

preflight_tier3_check() {
  if [[ "${FORCE_OVERWRITE}" -eq 1 ]]; then
    echo "ERROR: --force is FORBIDDEN for Tier 3 (and 'all') official blind runs to preserve immutable audit trails." >&2
    echo "       Archive/move previous directories manually or run in a fresh batch using RUN_TAG=<tag>." >&2
    exit 1
  fi
  local wedge_dir="${ROOT_DIR}/03_wedge_validation"
  "${PYTHON_CMD[@]}" "${wedge_dir}/verify_preregistration_v8.py"
  if [[ -z "${EXTERNAL_PROOF:-}" && "${ALLOW_LOCAL_PROOF}" -ne 1 ]]; then
    echo "ERROR: EXTERNAL_PROOF is not set." >&2
    echo "Before launching formal Tier 3 blind runs, commit/tag lammps_supplement_v8/ to Git or OSF/Zenodo and pass:" >&2
    echo "  EXTERNAL_PROOF=\"git-tag:<tag> / doi:<doi>\" bash run_all_v8.sh ${MODE}" >&2
    echo "(For non-publication dry testing only, pass --allow-local-proof.)" >&2
    exit 1
  fi
}

run_tier3() {
  echo "=== TIER 3 (v8): Closed-Loop Two-Stage Pre-Registered Prospective Blind Validation ==="

  preflight_tier3_check

  local wedge_dir="${ROOT_DIR}/03_wedge_validation"
  local cases_csv="${wedge_dir}/tier3_cases_v8.csv"
  local manifest_json="${wedge_dir}/pre_registered_blind_manifest_v8.json"

  local proof="${EXTERNAL_PROOF:-LOCAL_DRY_TEST_ONLY (not third-party timestamped)}"

  local man_hash cases_hash launcher_hash
  man_hash="$(file_sha256 "${manifest_json}")"
  cases_hash="$(file_sha256 "${cases_csv}")"
  launcher_hash="$(file_sha256 "${ROOT_DIR}/run_all_v8.sh")"

  while IFS=',' read -r cname deg nz2 rad alpha yfrac seed; do
    [[ -z "${cname}" ]] && continue
    local jdir="${wedge_dir}/${RUNS_SUBDIR}/${cname}"
    local expected_spec="${cname},${deg},${nz2},${rad},${alpha},${yfrac},${seed}"

    if [[ -f "${jdir}/DONE" ]]; then
      echo "[SKIP] Completed Tier 3 job (DONE exists): ${jdir}"
      continue
    fi

    local audit_launch="${jdir}/prereg_audit.txt"
    local audit_rel="${jdir}/release_locked_audit.txt"
    local pred_csv="${jdir}/prospective_prediction.csv"
    local pred_json="${jdir}/prospective_prediction.audit.json"
    local pred_audit="${jdir}/prediction_locked_audit.txt"
    local results_audit="${jdir}/results_audit.txt"

    # ------------------------------------------------------------------
    # STEP 1: Immutable launch audit written BEFORE Stage 1 LAMMPS starts
    # ------------------------------------------------------------------
    if [[ -f "${audit_launch}" ]]; then
      if [[ ! -f "${jdir}/DONE_RELEASE" ]]; then
        echo "ERROR: Existing prereg_audit.txt found without DONE_RELEASE in '${jdir}' (interrupted Stage 1)." >&2
        echo "       Refusing to overwrite original launch audit or auto-resume incomplete Stage 1." >&2
        exit 1
      fi
      # On resume, verify pre-launch audit still matches the current locked manifest, cases CSV, launcher, and spec
      if [[ "$(get_kv "${audit_launch}" "manifest_sha256")" != "${man_hash}" ]] || \
         [[ "$(get_kv "${audit_launch}" "tier3_cases_csv_sha256")" != "${cases_hash}" ]] || \
         [[ "$(get_kv "${audit_launch}" "run_all_v8_sh_sha256")" != "${launcher_hash}" ]] || \
         [[ "$(get_kv "${audit_launch}" "case_spec")" != "${expected_spec}" ]]; then
        echo "ERROR: Existing prereg_audit.txt in '${jdir}' does NOT match current locked v8 files/spec!" >&2
        exit 1
      fi
      echo "[KEEP] Verified original immutable prereg_audit.txt in ${jdir}"
    else
      if [[ -d "${jdir}" ]] && [[ -n "$(ls -A "${jdir}")" ]]; then
        echo "ERROR: Non-empty Tier 3 directory exists without prereg_audit.txt: ${jdir}" >&2
        exit 1
      fi
      mkdir -p "${jdir}"
      local launch_utc
      launch_utc="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
      (
        set -C
        {
          echo "launch_utc=${launch_utc}"
          echo "external_proof=${proof}"
          echo "manifest_sha256=${man_hash}"
          echo "tier3_cases_csv_sha256=${cases_hash}"
          echo "run_all_v8_sh_sha256=${launcher_hash}"
          echo "lmp_cmd=${LMP_CMD[*]}"
          echo "case_spec=${expected_spec}"
        } > "${audit_launch}"
      )
      echo "[AUDIT] Wrote immutable pre-launch audit: ${audit_launch}"
    fi

    # ------------------------------------------------------------------
    # STEP 2: Stage 1 (NVT equilibration ONLY; exits BEFORE NVE via stop_after_release=1)
    # ------------------------------------------------------------------
    if [[ ! -f "${jdir}/DONE_RELEASE" ]]; then
      assert_no_nve_artifacts "${jdir}" "pre-Stage-1"
      echo "[RUN  Stage 1 RELEASE] ${jdir}"
      (cd "${jdir}" && "${LMP_CMD[@]}" -in "${wedge_dir}/in.wedge_param_v8.lmp" \
        -log "${jdir}/log.stage1_release.lammps" \
        -v casename "${cname}" -v deg "${deg}" -v nz2 "${nz2}" -v rad_A "${rad}" \
        -v alpha "${alpha}" -v yfrac "${yfrac}" -v seed "${seed}" \
        -v stop_after_release 1)
      if [[ ! -f "${jdir}/release_state.txt" || ! -f "${jdir}/release_t0_water.lammpstrj" || ! -f "${jdir}/release_state.restart" ]]; then
        echo "ERROR: Stage 1 failed to produce release_state.txt, release_t0_water.lammpstrj, and release_state.restart in ${jdir}" >&2
        exit 1
      fi
      assert_no_nve_artifacts "${jdir}" "post-Stage-1"
      local rel_utc rel_txt_hash rel_dump_hash rel_rst_hash
      rel_utc="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
      rel_txt_hash="$(file_sha256 "${jdir}/release_state.txt")"
      rel_dump_hash="$(file_sha256 "${jdir}/release_t0_water.lammpstrj")"
      rel_rst_hash="$(file_sha256 "${jdir}/release_state.restart")"
      (
        set -C
        {
          echo "release_locked_utc=${rel_utc}"
          echo "nve_artifacts_existed_after_stage1=false"
          echo "release_state_txt_sha256=${rel_txt_hash}"
          echo "release_t0_dump_sha256=${rel_dump_hash}"
          echo "release_state_restart_sha256=${rel_rst_hash}"
        } > "${audit_rel}"
      )
      echo "${rel_utc}" > "${jdir}/DONE_RELEASE"
      echo "[DONE Stage 1 RELEASE] Locked 3 release-state hashes in ${audit_rel}"
    else
      echo "[SKIP Stage 1 RELEASE] DONE_RELEASE exists: ${jdir}"
    fi

    # ------------------------------------------------------------------
    # STEP 3: Pre-Prediction Guard + Locked Prospective Prediction (BEFORE NVE!)
    # ------------------------------------------------------------------
    # Always verify ZERO NVE/observation artifacts exist AND all 3 Stage 1 hashes match release_locked_audit.txt!
    assert_no_nve_artifacts "${jdir}" "pre-prediction"
    verify_hash_kv "${audit_rel}" "release_state_txt_sha256"     "${jdir}/release_state.txt"
    verify_hash_kv "${audit_rel}" "release_t0_dump_sha256"       "${jdir}/release_t0_water.lammpstrj"
    verify_hash_kv "${audit_rel}" "release_state_restart_sha256" "${jdir}/release_state.restart"

    if [[ ! -f "${pred_audit}" ]]; then
      if [[ -e "${pred_csv}" || -e "${pred_json}" ]]; then
        echo "ERROR: Partial prediction files exist without prediction_locked_audit.txt in '${jdir}'." >&2
        exit 1
      fi
      echo "[PRED ] Generating locked prospective prediction BEFORE NVE: ${jdir}"
      "${PYTHON_CMD[@]}" "${wedge_dir}/predict_from_release_state_v8.py" \
        --release-state "${jdir}/release_state.txt" \
        --release-restart "${jdir}/release_state.restart" \
        --release-dump "${jdir}/release_t0_water.lammpstrj" \
        --output "${pred_csv}"
      local pred_utc p_rel_txt p_rel_dump p_rel_rst p_csv_hash p_json_hash
      pred_utc="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
      p_rel_txt="$(file_sha256 "${jdir}/release_state.txt")"
      p_rel_dump="$(file_sha256 "${jdir}/release_t0_water.lammpstrj")"
      p_rel_rst="$(file_sha256 "${jdir}/release_state.restart")"
      p_csv_hash="$(file_sha256 "${pred_csv}")"
      p_json_hash="$(file_sha256 "${pred_json}")"
      (
        set -C
        {
          echo "prediction_locked_utc=${pred_utc}"
          echo "nve_started_before_prediction=false"
          echo "nve_artifacts_existed_before_prediction=false"
          echo "release_state_txt_sha256=${p_rel_txt}"
          echo "release_t0_dump_sha256=${p_rel_dump}"
          echo "release_state_restart_sha256=${p_rel_rst}"
          echo "prospective_prediction_csv_sha256=${p_csv_hash}"
          echo "prospective_prediction_audit_json_sha256=${p_json_hash}"
        } > "${pred_audit}"
      )
      echo "[LOCK ] All 5 release+prediction hashes locked prior to NVE: ${pred_audit}"
    else
      echo "[VERIFY] Re-verifying existing locked prediction & release artifacts in ${jdir}..."
    fi

    # ------------------------------------------------------------------
    # STEP 4: Full Pre-Stage-2 Cryptographic Re-Verification (fresh OR resumed!)
    # ------------------------------------------------------------------
    assert_no_nve_artifacts "${jdir}" "pre-Stage-2-NVE"
    verify_hash_kv "${audit_rel}"  "release_state_txt_sha256"                 "${jdir}/release_state.txt"
    verify_hash_kv "${audit_rel}"  "release_t0_dump_sha256"                   "${jdir}/release_t0_water.lammpstrj"
    verify_hash_kv "${audit_rel}"  "release_state_restart_sha256"             "${jdir}/release_state.restart"
    verify_hash_kv "${pred_audit}" "release_state_txt_sha256"                 "${jdir}/release_state.txt"
    verify_hash_kv "${pred_audit}" "release_t0_dump_sha256"                   "${jdir}/release_t0_water.lammpstrj"
    verify_hash_kv "${pred_audit}" "release_state_restart_sha256"             "${jdir}/release_state.restart"
    verify_hash_kv "${pred_audit}" "prospective_prediction_csv_sha256"        "${pred_csv}"
    verify_hash_kv "${pred_audit}" "prospective_prediction_audit_json_sha256" "${pred_json}"
    verify_prediction_json_binding "${jdir}" "${man_hash}" "${cases_hash}"
    echo "[PASS ] Pre-Stage-2 verification passed (all 5 release+prediction hashes intact, zero NVE artifacts)."

    if [[ "${PAUSE_BEFORE_NVE}" -eq 1 ]]; then
      echo "[PAUSE] PAUSE_BEFORE_NVE=1: commit/timestamp ${pred_csv} & ${pred_audit} externally, then re-run with PAUSE_BEFORE_NVE=0 for Stage 2 NVE."
      continue
    fi

    # Stage 2: NVE observation run from verified release_state.restart
    echo "[RUN  Stage 2 NVE] ${jdir}"
    (cd "${jdir}" && "${LMP_CMD[@]}" -in "${wedge_dir}/in.wedge_nve_restart_v8.lmp" \
      -log "${jdir}/log.stage2_nve.lammps" \
      -v alpha "${alpha}")

    if [[ ! -f "${jdir}/com.txt" || ! -f "${jdir}/nve_energy_wedge.dat" ]]; then
      echo "ERROR: Stage 2 NVE did not produce com.txt and nve_energy_wedge.dat in ${jdir}" >&2
      exit 1
    fi

    # ------------------------------------------------------------------
    # STEP 5: Post-NVE Integrity Re-Verification + Immutable Results Audit
    # ------------------------------------------------------------------
    verify_hash_kv "${pred_audit}" "release_state_txt_sha256"                 "${jdir}/release_state.txt"
    verify_hash_kv "${pred_audit}" "release_t0_dump_sha256"                   "${jdir}/release_t0_water.lammpstrj"
    verify_hash_kv "${pred_audit}" "release_state_restart_sha256"             "${jdir}/release_state.restart"
    verify_hash_kv "${pred_audit}" "prospective_prediction_csv_sha256"        "${pred_csv}"
    verify_hash_kv "${pred_audit}" "prospective_prediction_audit_json_sha256" "${pred_json}"

    local finish_utc com_hash nve_e_hash
    finish_utc="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
    com_hash="$(file_sha256 "${jdir}/com.txt")"
    nve_e_hash="$(file_sha256 "${jdir}/nve_energy_wedge.dat")"
    (
      set -C
      {
        echo "nve_finish_utc=${finish_utc}"
        echo "com_txt_sha256=${com_hash}"
        echo "nve_energy_wedge_sha256=${nve_e_hash}"
        echo "release_state_restart_sha256_verified_unchanged=$(file_sha256 "${jdir}/release_state.restart")"
        echo "prospective_prediction_csv_sha256_verified_unchanged=$(file_sha256 "${pred_csv}")"
        echo "prospective_prediction_audit_json_sha256_verified_unchanged=$(file_sha256 "${pred_json}")"
      } > "${results_audit}"
    )
    echo "${finish_utc}" > "${jdir}/DONE"
    echo "[DONE Stage 2 NVE] ${jdir}"
  done < <(tail -n +2 "${cases_csv}" | tr -d '\r')
}

case "${MODE}" in
  tier1)            run_tier1 ;;
  tier1_finitesize) run_tier1_finitesize ;;
  tier2)            run_tier2 ;;
  tier3)            run_tier3 ;;
  all)              preflight_tier3_check; run_tier1; run_tier1_finitesize; run_tier2; run_tier3 ;;
  *)
    echo "Usage: bash run_all_v8.sh [tier1|tier1_finitesize|tier2|tier3|all] [--force] [--allow-local-proof]" >&2
    exit 1
    ;;
esac

if [[ -n "${RUN_TAG}" ]]; then
  echo "=== Finished '${MODE}' (RUN_TAG=${RUN_TAG}). Post-process with: python3 \"${ROOT_DIR}/analyze_supplement_v8.py\" --root \"${ROOT_DIR}\" --run-tag \"${RUN_TAG}\" ==="
else
  echo "=== Finished '${MODE}'. Post-process with: python3 \"${ROOT_DIR}/analyze_supplement_v8.py\" --root \"${ROOT_DIR}\" ==="
fi
