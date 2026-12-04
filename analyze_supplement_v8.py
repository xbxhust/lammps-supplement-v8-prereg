"""Publication-Grade Post-Processing for Lightweight Supplementary LAMMPS Suite (v8).

Upgrades in v8 (cumulative final release):
  - [P2 FIXED (v8)] Strict `DONE` completion marker enforcement:
    Refuses to analyze any batch containing an incomplete/crashed job directory lacking `DONE`
    (gracefully skipping ONLY cleanly paused Tier 3 Stage-1 directories awaiting Stage 2 NVE),
    preventing truncated trajectories from biasing averages, SEs, or correlation functions.
    (Explicit `--allow-incomplete` flag is available ONLY for non-publication live debugging.)
  - Strict single-batch isolation (`--run-tag <TAG>` / `--runs-subdir <DIR>`):
    Scans ONLY `<module>/<runs_subdir>/` (default `runs/`, or `runs_<TAG>/`), NEVER mixing
    multiple active `RUN_TAG` batches, with tag-suffixed PNG/CSV outputs.
  - Strict duplicate `(quantity, parameters, seed)` guard across ALL 6 data categories:
    raises explicit `ValueError` instead of silently merging or overwriting.
  - GK friction (2B) AIC/AICc/BIC: reports BOTH unknown residual scale (K = k_mean + 1) and
    known independent-seed variance (K = k_mean) Gaussian likelihood models.
  - NEMD (1C): signed shear-rate parity check with explicit (n+, n-) counts, Newtonian
    constant-plateau chi2/dof, even-function mu_0 + a*srate^2 fit, and empirical linear trend.
  - NVE energy drift: author-defined preliminary engineering screening rule (< 0.10 %/ns).
  - File discovery explicitly ignores `_archived_runs/` created by `--force`.

Run:
    python3 analyze_supplement_v8.py --root /path/to/lammps_supplement_v8
    python3 analyze_supplement_v8.py --root /path/to/lammps_supplement_v8 --run-tag batchA
"""

from __future__ import annotations

import argparse
import csv
import math
import pathlib
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.stats import t as student_t

KB_J_K = 1.380649e-23
EV_PER_A_TO_N = 1.602176634e-19 / 1e-10
SIGMA_CUW_A = 3.586
DT_PS = 0.01
NVE_DRIFT_PASS_PCT_PER_NS = 0.10


def block_stats(arr: np.ndarray, n_blocks: int = 5) -> tuple[float, float]:
    chunks = [c for c in np.array_split(arr, n_blocks) if len(c) > 0]
    means = np.array([float(np.mean(c)) for c in chunks])
    if len(means) < 2:
        return float(means[0]), math.nan
    return float(np.mean(means)), float(np.std(means, ddof=1) / math.sqrt(len(means)))


def fft_autocorr(x: np.ndarray, max_lag: int) -> np.ndarray:
    x = np.asarray(x, dtype=float) - np.mean(x)
    n = len(x)
    if max_lag >= n:
        raise ValueError(f"max_lag ({max_lag}) must be smaller than series length ({n}).")
    nfft = 1 << (2 * n - 1).bit_length()
    fx = np.fft.rfft(x, n=nfft)
    acf = np.fft.irfft(fx * np.conj(fx), n=nfft)[:max_lag]
    acf /= np.arange(n, n - max_lag, -1)
    return acf


def weighted_linear_fit(x: np.ndarray, y: np.ndarray, se: np.ndarray) -> dict:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    se = np.asarray(se, dtype=float)
    valid_se = np.isfinite(se) & (se > 0)
    w = 1.0 / (se ** 2) if np.all(valid_se) else np.ones_like(x)
    X = np.column_stack([np.ones_like(x), x])
    W = np.diag(w)
    XtWX = X.T @ W @ X
    beta = np.linalg.solve(XtWX, X.T @ W @ y)
    yhat = X @ beta
    resid = y - yhat
    rss_w = float(resid.T @ W @ resid)
    dof = len(x) - 2
    if dof >= 1:
        s2 = rss_w / dof
        cov = np.linalg.inv(XtWX) * max(s2, 1e-18)
        b_se = np.sqrt(np.diag(cov))
        tcrit = float(student_t.ppf(0.975, dof))
        ci95 = tcrit * b_se
    else:
        b_se = np.array([math.nan, math.nan])
        ci95 = np.array([math.nan, math.nan])
    return {
        "a": float(beta[0]), "b": float(beta[1]),
        "a_se": float(b_se[0]), "b_se": float(b_se[1]),
        "a_ci95": float(ci95[0]), "b_ci95": float(ci95[1]),
        "yhat": yhat, "resid": resid, "rss_w": rss_w, "w": w, "dof": dof,
    }


def parse_kv_file(path: pathlib.Path) -> dict[str, str]:
    txt = path.read_text(encoding="utf-8").strip()
    out = {}
    for tok in txt.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def compute_aicc_unknown_scale(n: int, k_mean: int, rss_w: float) -> tuple[int, float, float, float]:
    """Weighted-Gaussian AIC/AICc/BIC with UNKNOWN common scale sigma^2 estimated from data.

    Total estimated parameters: K = k_mean + 1 (mean parameters + estimated residual scale sigma^2).
    For free power-law (intercept + slope + sigma^2): K = 3 (requires n >= 5 for finite AICc).
    For fixed p=2 (intercept + sigma^2): K = 2 (requires n >= 4 for finite AICc).
    """
    K = k_mean + 1
    sigma2 = max(rss_w / n, 1e-18)
    aic = n * math.log(sigma2) + 2 * K
    bic = n * math.log(sigma2) + K * math.log(n)
    denom = n - K - 1
    aicc = aic + (2 * K * (K + 1) / denom) if denom > 0 else math.nan
    return K, aic, aicc, bic


def compute_aicc_known_variance(n: int, k_mean: int, rss_w: float, se_arr: np.ndarray) -> tuple[int, float, float, float]:
    """Exact Gaussian AIC/AICc/BIC treating independent-seed SE (se_arr) as KNOWN observational variance.

    -2 * log L = sum_i [((y_i - yhat_i) / se_i)^2 + log(2*pi*se_i^2)] = rss_w + const.
    Total estimated parameters: K = k_mean (no common residual scale parameter estimated).
    """
    K = k_mean
    neg2_logL = rss_w + float(np.sum(np.log(2.0 * math.pi * (se_arr ** 2))))
    aic = neg2_logL + 2 * K
    bic = neg2_logL + K * math.log(n)
    denom = n - K - 1
    aicc = aic + (2 * K * (K + 1) / denom) if denom > 0 else math.nan
    return K, aic, aicc, bic


def is_cleanly_paused_tier3_dir(case_dir: pathlib.Path) -> bool:
    """True iff `case_dir` is a Tier 3 directory cleanly paused between Stage 1 and Stage 2 (`PAUSE_BEFORE_NVE=1`)."""
    has_stage1_locks = (case_dir / "DONE_RELEASE").is_file() and (case_dir / "prediction_locked_audit.txt").is_file()
    nve_obs = ("com.txt", "NVE", "nve_energy_wedge.dat", "log.stage2_nve.lammps", "results_audit.txt")
    has_no_nve = not any((case_dir / name).exists() for name in nve_obs)
    return has_stage1_locks and has_no_nve


def assert_batch_jobs_complete(root: pathlib.Path, runs_subdir: str, allow_incomplete: bool = False) -> None:
    """Verify every active job directory in `<module>/<runs_subdir>/*` has a `DONE` marker before analysis."""
    incomplete: list[pathlib.Path] = []
    paused_tier3: list[pathlib.Path] = []
    for mod in ("01_bulk_properties", "02_flat_wetting_friction", "03_wedge_validation"):
        batch_dir = root / mod / runs_subdir
        if not batch_dir.is_dir():
            continue
        for child in sorted(batch_dir.iterdir()):
            if not child.is_dir() or child.name == "_archived_runs":
                continue
            if (child / "DONE").is_file():
                continue
            if mod == "03_wedge_validation" and is_cleanly_paused_tier3_dir(child):
                paused_tier3.append(child.relative_to(root))
                continue
            incomplete.append(child.relative_to(root))

    for p in paused_tier3:
        print(f"[INFO] Skipping cleanly paused Tier 3 Stage-1 directory (awaiting Stage 2 NVE): {p}")

    if incomplete:
        listing = "\n".join(f"  - {p}" for p in incomplete)
        msg = (
            f"Incomplete job directories (missing DONE marker) detected under batch '{runs_subdir}':\n{listing}\n"
            f"Refusing to analyze potentially truncated trajectories. Wait for/fix these jobs first "
            f"(or pass --allow-incomplete ONLY for non-publication live debugging)."
        )
        if allow_incomplete:
            print(f"[WARN] --allow-incomplete enabled (NOT publication-grade!):\n{msg}")
        else:
            raise RuntimeError(msg)


def batch_rglob(
    module_dir: pathlib.Path,
    runs_subdir: str,
    pattern: str,
    require_done: bool = True,
) -> list[pathlib.Path]:
    """Scan ONLY `<module_dir>/<runs_subdir>/` for matching files and enforce `(p.parent / 'DONE').is_file()`."""
    target = module_dir / runs_subdir
    if not target.is_dir():
        return []
    matches = sorted(p for p in target.rglob(pattern) if "_archived_runs" not in p.parts)
    if require_done:
        missing_done = [p for p in matches if not (p.parent / "DONE").is_file()]
        if missing_done:
            listing = "\n".join(f"  - {p} (missing {p.parent / 'DONE'})" for p in missing_done)
            raise RuntimeError(
                f"Data files found in directories without DONE marker:\n{listing}\n"
                f"Refusing to read potentially incomplete LAMMPS outputs."
            )
    return matches


def assert_unique_key(seen: dict[tuple, pathlib.Path], key: tuple, path: pathlib.Path, category: str) -> None:
    """Reject duplicate files for the same logical (quantity, parameters, seed) instead of silently merging/overwriting."""
    if key in seen:
        raise ValueError(
            f"Duplicate {category} files detected for identical key {key}:\n"
            f"  first : {seen[key]}\n"
            f"  second: {path}\n"
            f"Clean up duplicate files or isolate batches with distinct RUN_TAG / --run-tag."
        )
    seen[key] = path


def analyze_nve_energy_drift(root: pathlib.Path, runs_subdir: str, require_done: bool = True):
    files: list[pathlib.Path] = []
    for mod in ("01_bulk_properties", "02_flat_wetting_friction", "03_wedge_validation"):
        mod_dir = root / mod
        if mod_dir.is_dir():
            files.extend(batch_rglob(mod_dir, runs_subdir, "nve_energy_*.dat", require_done=require_done))
    if not files:
        print(f"[NVE Drift] No nve_energy_*.dat found under */{runs_subdir}/ yet.")
        return
    print(
        f"\n=== NVE Total Energy Conservation Diagnostics (batch={runs_subdir}) ===\n"
        f"  (Author-defined preliminary engineering screening rule: |rel drift| < {NVE_DRIFT_PASS_PCT_PER_NS:.2f} %/ns;\n"
        f"   publication-grade validation additionally requires dt-sensitivity, std(E), per-atom drift, and transport invariance.)"
    )
    seen_nve: dict[tuple, pathlib.Path] = {}
    drifts_pct = []
    for f in files:
        # Uniqueness by (module, filename) — e.g., duplicate nve_energy_gk_n13_s13145.dat inside same batch is an error
        rel = f.relative_to(root)
        mod_name = rel.parts[0]
        # For wedge runs, filename is `nve_energy_wedge.dat`, so include case folder name
        key = (mod_name, f.parent.name, f.name) if f.name == "nve_energy_wedge.dat" else (mod_name, f.name)
        assert_unique_key(seen_nve, key, f, "NVE energy drift")
        data = np.loadtxt(f, comments="#", ndmin=2)
        if data.shape[0] < 3:
            continue
        t_ns = data[:, 0] * DT_PS * 1e-3
        T_arr = data[:, 1]
        E_arr = data[:, 2]
        N_tot = float(np.mean(data[:, 3])) if data.shape[1] >= 4 else math.nan
        slope_eV_ns, _ = np.polyfit(t_ns, E_arr, 1)
        E0 = float(E_arr[0])
        rel_pct_ns = 100.0 * slope_eV_ns / max(abs(E0), 1e-12)
        e_sd = float(np.std(E_arr, ddof=1))
        per_atom_txt = f", dE/(N dt)={slope_eV_ns/N_tot:+.3e} eV/(atom*ns)" if math.isfinite(N_tot) and N_tot > 0 else ""
        flag = "SCREEN-OK" if abs(rel_pct_ns) < NVE_DRIFT_PASS_PCT_PER_NS else "SCREEN-CHECK"
        drifts_pct.append(abs(rel_pct_ns))
        print(
            f"  [{flag}] {rel}: <T>={np.mean(T_arr):.2f}+/-{np.std(T_arr):.2f} K | "
            f"dE/dt={slope_eV_ns:+.3e} eV/ns{per_atom_txt} | rel_to_|E0|={rel_pct_ns:+.4f} %/ns | std(E)={e_sd:.3e} eV"
        )
    if drifts_pct:
        print(f"  -> Max |relative NVE energy drift| across {len(drifts_pct)} runs: {max(drifts_pct):.4f} %/ns")


def analyze_surface_tension(bulk_dir: pathlib.Path, runs_subdir: str, require_done: bool = True):
    files = batch_rglob(bulk_dir, runs_subdir, "surface_tension_*.dat", require_done=require_done)
    if not files:
        print(f"[1A Surface Tension] No surface_tension_*.dat found under 01_bulk_properties/{runs_subdir}/ yet.")
        return
    seen_st: dict[tuple, pathlib.Path] = {}
    seed_means = []
    for f in files:
        m_s = re.search(r"_s([0-9]+)\.dat$", f.name)
        seed_id = m_s.group(1) if m_s else f.name
        assert_unique_key(seen_st, ("surface_tension", seed_id), f, "1A Surface Tension")
        data = np.loadtxt(f, comments="#", ndmin=2)
        gamma_mNm = data[:, 4] * 1000.0
        m, se = block_stats(gamma_mNm, n_blocks=5)
        seed_means.append(m)
        print(f"[1A Surface Tension] {f.name}: gamma_CG = {m:.2f} +/- {se:.2f} mN/m (5-block SE)")
    if len(seed_means) >= 2:
        arr = np.array(seed_means)
        print(f"  -> Across-{len(arr)}-seed mean: gamma_CG = {np.mean(arr):.2f} +/- {np.std(arr, ddof=1)/math.sqrt(len(arr)):.2f} mN/m")


def analyze_bulk_viscosity(
    bulk_dir: pathlib.Path,
    runs_subdir: str,
    out_tag: str = "",
    dt_sample_ps: float = 0.02,
    T_K: float = 300.0,
    require_done: bool = True,
):
    gk_files = batch_rglob(bulk_dir, runs_subdir, "stress_raw_*.dat", require_done=require_done)
    if gk_files:
        max_lag_ps = 5.0
        max_lag = int(round(max_lag_ps / dt_sample_ps)) + 1
        lags_ps = np.arange(max_lag) * dt_sample_ps
        windows = [(1.0, 2.5), (1.5, 3.5), (2.5, 4.5)]
        nom_w = (1.5, 3.5)

        seen_gk: dict[tuple, pathlib.Path] = {}
        grouped: dict[str, dict[str, np.ndarray]] = {}
        win_by_size: dict[str, dict[tuple[float, float], list[float]]] = {}
        for f in gk_files:
            m_n = re.search(r"_n(\d+)_", f.name)
            m_s = re.search(r"_s([0-9]+)\.dat$", f.name)
            size_tag = f"n{m_n.group(1)}" if m_n else "n13"
            seed_id = m_s.group(1) if m_s else f.stem
            assert_unique_key(seen_gk, ("gk_viscosity", size_tag, seed_id), f, "1B GK Viscosity")
            data = np.loadtxt(f, comments="#", ndmin=2)
            T_meas = float(np.mean(data[:, 4])) if data.shape[1] >= 5 else T_K
            if data.shape[1] < 6:
                raise ValueError(f"Expected volume column (col 6) in {f.name}.")
            V_A3 = float(np.mean(data[:, 5]))
            prefac_mPas = (V_A3 / (KB_J_K * T_meas)) * 1e-32 * 1000.0
            acfs = [fft_autocorr(data[:, col], max_lag) for col in (1, 2, 3)]
            acf_mean = np.mean(acfs, axis=0)
            running_mu = cumulative_trapezoid(acf_mean, x=lags_ps, initial=0.0) * prefac_mPas

            grouped.setdefault(size_tag, {})[f.stem] = running_mu
            win_by_size.setdefault(size_tag, {w: [] for w in windows})
            w_strs = []
            for w in windows:
                mask = (lags_ps >= w[0]) & (lags_ps <= w[1])
                val = float(np.mean(running_mu[mask]))
                win_by_size[size_tag][w].append(val)
                w_strs.append(f"[{w[0]:.1f}-{w[1]:.1f}ps]={val:.4f}")
            nom_mask = (lags_ps >= nom_w[0]) & (lags_ps <= nom_w[1])
            slope_plat = float(np.polyfit(lags_ps[nom_mask], running_mu[nom_mask], 1)[0])
            print(
                f"[1B GK Viscosity ({size_tag})] {f.name} (T={T_meas:.1f}K, V={V_A3:.0f}A^3): "
                + ", ".join(w_strs) + f" mPa*s | slope[1.5-3.5]={slope_plat:+.4f} mPa*s/ps"
            )

        for size_tag, curves in sorted(grouped.items()):
            keys = list(curves.keys())
            mean_curve = np.mean([curves[k] for k in keys], axis=0)
            csv_out = bulk_dir / f"gk_viscosity_running_curves_{size_tag}{out_tag}_v8.csv"
            with csv_out.open("w", newline="") as fh:
                wcsv = csv.writer(fh)
                wcsv.writerow(["lag_ps"] + keys + ["mean_mPas"])
                for i in range(len(lags_ps)):
                    wcsv.writerow([f"{lags_ps[i]:.4f}"] + [f"{curves[k][i]:.6f}" for k in keys] + [f"{mean_curve[i]:.6f}"])

            fig, ax = plt.subplots(figsize=(5.6, 3.6), dpi=200)
            for k in keys:
                ax.plot(lags_ps, curves[k], lw=1.0, alpha=0.75, label=k)
            ax.plot(lags_ps, mean_curve, color="#1B365D", lw=2.0, label="Ensemble mean")
            ax.axvspan(nom_w[0], nom_w[1], color="#D6EAF8", alpha=0.45, label="Nominal plateau [1.5, 3.5] ps")
            ax.set_xlabel("Correlation lag time t (ps)")
            ax.set_ylabel("Running GK viscosity mu(t) (mPa*s)")
            ax.set_title(f"Bulk CG Morse Water GK Viscosity ({size_tag})")
            ax.legend(fontsize=7.5)
            ax.grid(alpha=0.25)
            fig.tight_layout()
            fig.savefig(bulk_dir / f"gk_viscosity_plateau_{size_tag}{out_tag}_v8.png")
            plt.close(fig)

            print(f"  -> Multi-window ensemble GK viscosity ({size_tag}, n={len(keys)}):")
            for w in windows:
                arr = np.array(win_by_size[size_tag][w])
                se_str = f"+/- {np.std(arr, ddof=1)/math.sqrt(len(arr)):.4f}" if len(arr) >= 2 else "(1 seed)"
                print(f"     Window [{w[0]:.1f}, {w[1]:.1f}] ps: mu_bulk = {np.mean(arr):.4f} {se_str} mPa*s")
    else:
        print(f"[1B GK Viscosity] No stress_raw_*.dat found under 01_bulk_properties/{runs_subdir}/ yet.")

    nemd_files = batch_rglob(bulk_dir, runs_subdir, "nemd_visc_*.dat", require_done=require_done)
    if not nemd_files:
        print(f"[1C SLLOD NEMD] No nemd_visc_*.dat found under 01_bulk_properties/{runs_subdir}/ yet.")
        return

    seen_nemd: dict[tuple, pathlib.Path] = {}
    by_sr: dict[float, list[tuple[float, float]]] = {}
    for f in nemd_files:
        m_sr = re.search(r"_sr([-+]?[0-9.]+)_", f.name)
        m_s = re.search(r"_s([0-9]+)\.dat$", f.name)
        sr = float(m_sr.group(1)) if m_sr else math.nan
        seed_id = m_s.group(1) if m_s else f.stem
        assert_unique_key(seen_nemd, ("nemd_viscosity", round(sr, 8), seed_id), f, "1C SLLOD NEMD")
        data = np.loadtxt(f, comments="#", ndmin=2)
        m, se = block_stats(data[:, 3], n_blocks=5)
        t_m = float(np.mean(data[:, 1]))
        by_sr.setdefault(sr, []).append((m, se))
        print(f"[1C SLLOD NEMD (Psllod)] {f.name}: srate={sr:+.4f} ps^-1, T={t_m:.1f}K, mu={m:.4f} +/- {se:.4f} mPa*s")

    # Group by signed shear rate for parity check, and by |srate| for even-function plateau analysis
    signed_stats: dict[float, tuple[float, float, int]] = {}
    by_abs_sr: dict[float, list[tuple[float, float]]] = {}
    print("  -> SLLOD shear-rate summary across independent seeds:")
    for sr in sorted(by_sr):
        vals = np.array([v[0] for v in by_sr[sr]])
        se_v = float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) >= 2 else by_sr[sr][0][1]
        signed_stats[sr] = (float(np.mean(vals)), se_v, len(vals))
        by_abs_sr.setdefault(abs(sr), []).extend(by_sr[sr])
        print(f"     srate={sr:+.4f} ps^-1 (n={len(vals)}): mu_bulk = {np.mean(vals):.4f} +/- {se_v:.4f} mPa*s")

    for sr in sorted(signed_stats):
        if sr > 0 and (-sr) in signed_stats:
            mp, sep, n_pos = signed_stats[sr]
            mn, sen, n_neg = signed_stats[-sr]
            diff = mp - mn
            comb_se = math.hypot(sep, sen)
            z_par = abs(diff) / max(comb_se, 1e-12)
            note = "" if min(n_pos, n_neg) >= 3 else " [diagnostic only: run >=3 seeds per sign for statistical parity verification]"
            print(
                f"  -> Sign-parity check (+{sr:.4f} [n={n_pos}] vs -{sr:.4f} [n={n_neg}] ps^-1): "
                f"Delta_mu = {diff:+.4f} +/- {comb_se:.4f} mPa*s (|z| = {z_par:.2f}; consistent at 2-SE: {z_par <= 2.0}){note}"
            )

    abs_srs, abs_mus, abs_ses = [], [], []
    for asr in sorted(by_abs_sr):
        vals = np.array([v[0] for v in by_abs_sr[asr]])
        se_v = float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) >= 2 else by_abs_sr[asr][0][1]
        abs_srs.append(asr); abs_mus.append(float(np.mean(vals))); abs_ses.append(se_v)

    sr_arr, mu_arr, se_arr = np.array(abs_srs), np.array(abs_mus), np.array(abs_ses)
    if len(sr_arr) >= 2:
        w_const = 1.0 / np.maximum(se_arr ** 2, 1e-18)
        mu_const = float(np.sum(w_const * mu_arr) / np.sum(w_const))
        se_const = float(math.sqrt(1.0 / np.sum(w_const)))
        chi2_const = float(np.sum(w_const * (mu_arr - mu_const) ** 2))
        max_z_pair = 0.0
        for i in range(len(sr_arr)):
            for j in range(i + 1, len(sr_arr)):
                z_ij = abs(mu_arr[i] - mu_arr[j]) / max(math.hypot(se_arr[i], se_arr[j]), 1e-12)
                max_z_pair = max(max_z_pair, z_ij)
        print(
            f"  -> Newtonian constant-plateau consistency ({len(sr_arr)} |srate| levels): "
            f"mu_const = {mu_const:.4f} +/- {se_const:.4f} mPa*s, chi2/dof = {chi2_const/(len(sr_arr)-1):.2f}, "
            f"max pairwise |z| = {max_z_pair:.2f} (all within 2-SE: {max_z_pair <= 2.0})"
        )

    even_fit = None
    if len(sr_arr) >= 3:
        # Physically even low-shear constitutive form for isotropic Newtonian fluid: mu = mu_0 + a * srate^2
        even_fit = weighted_linear_fit(sr_arr ** 2, mu_arr, se_arr)
        lin_fit = weighted_linear_fit(sr_arr, mu_arr, se_arr)
        print(
            f"  -> Even-function low-shear fit mu(|srate|) = mu_0 + a*srate^2 (df={even_fit['dof']}): "
            f"mu_0 = {even_fit['a']:.4f} +/- {even_fit['a_ci95']:.4f} mPa*s, "
            f"a = {even_fit['b']:+.1f} +/- {even_fit['b_ci95']:.1f} mPa*s*ps^2"
        )
        print(
            f"  -> Empirical linear trend check mu(|srate|) = mu_0 + s*|srate| (non-constitutive, df={lin_fit['dof']}): "
            f"mu_0 = {lin_fit['a']:.4f} +/- {lin_fit['a_ci95']:.4f} mPa*s, "
            f"s = {lin_fit['b']:+.3f} +/- {lin_fit['b_ci95']:.3f} mPa*s*ps"
        )

    if len(sr_arr) >= 2:
        fig, ax = plt.subplots(figsize=(5.4, 3.5), dpi=200)
        ax.errorbar(sr_arr, mu_arr, yerr=se_arr, fmt="o", color="#1B365D", capsize=4, lw=1.4, label="NEMD mean +/- SE")
        xs = np.linspace(0.0, max(sr_arr) * 1.05, 80)
        ax.axhline(mu_const, color="#1F7A8C", ls=":", lw=1.3, label=f"Const. plateau {mu_const:.3f} mPa*s")
        if even_fit is not None:
            ax.plot(xs, even_fit["a"] + even_fit["b"] * (xs ** 2), "--", color="#C0392B", lw=1.3,
                    label=f"Even fit mu_0 + a*srate^2 (mu_0={even_fit['a']:.3f})")
        ax.set_xlabel("|Shear rate| (ps^-1)")
        ax.set_ylabel("SLLOD shear viscosity (mPa*s)")
        ax.set_title("SLLOD NEMD Low-Shear Even-Function & Plateau Check")
        ax.legend(fontsize=7.2)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(bulk_dir / f"nemd_shear_plateau{out_tag}_v8.png")
        plt.close(fig)


def periodic_com_1d(coords: np.ndarray, lo: float, hi: float) -> float:
    L = hi - lo
    theta = 2.0 * math.pi * ((coords - lo) / L)
    ang = math.atan2(-float(np.mean(np.sin(theta))), -float(np.mean(np.cos(theta)))) + math.pi
    return lo + (L / (2.0 * math.pi)) * ang


def fit_circle_contact_angle(r_pts: np.ndarray, z_pts: np.ndarray, z_plane: float) -> tuple[float, float]:
    if len(r_pts) < 8:
        raise ValueError(f"Insufficient contour points ({len(r_pts)} < 8) for reliable circle fit.")
    A = np.column_stack([2.0 * z_pts, np.ones_like(z_pts)])
    b = r_pts**2 + z_pts**2
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    zc = float(sol[0])
    rad2 = float(sol[1] + zc**2)
    if rad2 <= 100.0:
        raise ValueError(f"Unphysical fitted droplet radius R^2 = {rad2:.2f} A^2.")
    R = math.sqrt(rad2)
    cos_th = float(np.clip((z_plane - zc) / R, -1.0, 1.0))
    return math.degrees(math.acos(cos_th)), R


def extract_contact_angle_from_frames(frames: list[tuple[np.ndarray, float, float, float, float]],
                                      z_ref: float, plane_offsets: tuple[float, ...] = (0.0, 0.5, 1.0)) -> dict[float, float]:
    r_all, z_all = [], []
    Lxy_min = math.inf
    for pts, xlo, xhi, ylo, yhi in frames:
        Lx, Ly = xhi - xlo, yhi - ylo
        Lxy_min = min(Lxy_min, Lx, Ly)
        xcm = periodic_com_1d(pts[:, 0], xlo, xhi)
        ycm = periodic_com_1d(pts[:, 1], ylo, yhi)
        dx = pts[:, 0] - xcm
        dy = pts[:, 1] - ycm
        dx -= Lx * np.round(dx / Lx)
        dy -= Ly * np.round(dy / Ly)
        r_all.append(np.hypot(dx, dy))
        z_all.append(pts[:, 2])

    r_all = np.concatenate(r_all)
    z_all = np.concatenate(z_all)
    n_frames = len(frames)
    dr, dz = 2.0, 2.0
    r_max = min(0.49 * Lxy_min, 84.0)
    r_edges = np.arange(0.0, r_max + dr, dr)
    z_max = min(float(np.max(z_all)) + 6.0, 150.0)
    z_edges = np.arange(z_ref, z_max + dz, dz)

    H, _, _ = np.histogram2d(r_all, z_all, bins=[r_edges, z_edges])
    r_mid = 0.5 * (r_edges[:-1] + r_edges[1:])
    z_mid = 0.5 * (z_edges[:-1] + z_edges[1:])
    vol_ring = 2.0 * math.pi * r_mid[:, None] * dr * dz
    rho = H / (n_frames * np.maximum(vol_ring, 1e-6))

    z_top_est = float(np.percentile(z_all, 98))
    core_r = (r_mid >= 4.0) & (r_mid <= 22.0)
    core_z = (z_mid >= z_ref + 14.0) & (z_mid <= z_top_est - 14.0)
    core_vals = rho[np.ix_(core_r, core_z)]
    if core_vals.size == 0 or np.max(core_vals) <= 0:
        raise ValueError("Cannot locate droplet liquid core to measure bulk density.")
    rho_liq = float(np.median(core_vals[core_vals > 0.5 * np.max(core_vals)]))
    outer_r = r_mid >= max(r_max - 12.0, 62.0)
    rho_vap = float(np.mean(rho[outer_r, :])) if np.any(outer_r) else 0.0
    rho_mid = 0.5 * (rho_liq + rho_vap)

    z_cut = z_ref + 2.5 * SIGMA_CUW_A
    cr, cz = [], []
    for j, zj in enumerate(z_mid):
        if zj < z_cut:
            continue
        col = rho[:, j]
        idx = np.where(col >= rho_mid)[0]
        if len(idx) >= 2 and idx[-1] < len(r_mid) - 1:
            i1 = idx[-1]
            denom = col[i1 + 1] - col[i1]
            if denom < -1e-9:
                frac = (rho_mid - col[i1]) / denom
                cr.append(r_mid[i1] + frac * dr)
                cz.append(zj)

    cr_arr, cz_arr = np.array(cr), np.array(cz)
    return {off: fit_circle_contact_angle(cr_arr, cz_arr, z_ref + off * SIGMA_CUW_A)[0] for off in plane_offsets}


def load_dump_frames(dump_path: pathlib.Path) -> list[tuple[np.ndarray, float, float, float, float]]:
    frames = []
    with dump_path.open() as fh:
        while True:
            line = fh.readline()
            if not line:
                break
            if line.startswith("ITEM: NUMBER OF ATOMS"):
                nat = int(fh.readline().strip())
            elif line.startswith("ITEM: BOX BOUNDS"):
                xlo, xhi = map(float, fh.readline().split()[:2])
                ylo, yhi = map(float, fh.readline().split()[:2])
                fh.readline()
            elif line.startswith("ITEM: ATOMS"):
                pts = np.array([list(map(float, fh.readline().split()[1:4])) for _ in range(nat)], dtype=float)
                frames.append((pts, xlo, xhi, ylo, yhi))
    return frames


def analyze_flat_contact_angles(flat_dir: pathlib.Path, runs_subdir: str, require_done: bool = True):
    dumps = batch_rglob(flat_dir, runs_subdir, "dump.flat_ca_water_a*.lammpstrj", require_done=require_done)
    if not dumps:
        print(f"[2A Flat Contact Angle] No dump.flat_ca_water_a*.lammpstrj found under 02_flat_wetting_friction/{runs_subdir}/ yet.")
        return

    seen_ca: dict[tuple, pathlib.Path] = {}
    by_alpha: dict[float, list[dict]] = {}
    for f in dumps:
        m_a = re.search(r"_a([0-9.]+)_s?([0-9]+)\.lammpstrj$", f.name)
        if not m_a:
            raise ValueError(f"Unexpected dump filename format: {f.name}")
        alpha_str, seed = m_a.group(1), m_a.group(2)
        alpha = float(alpha_str)
        assert_unique_key(seen_ca, ("flat_contact_angle", round(alpha, 6), seed), f, "2A Flat Contact Angle")

        com_f = f.parent / f"flat_ca_com_a{alpha_str}_s{seed}.dat"
        if not com_f.is_file():
            raise FileNotFoundError(
                f"Required top-Cu reference plane file missing: {com_f}. Refusing hardcoded z_ref fallback."
            )
        com_data = np.loadtxt(com_f, comments="#", ndmin=2)
        z_ref_series = com_data[:, 4]
        z_ref = float(np.mean(z_ref_series))
        z_ref_sd = float(np.std(z_ref_series, ddof=1)) if len(z_ref_series) > 1 else 0.0
        z_max_bias = float(np.mean(com_data[:, 5]) - z_ref) if com_data.shape[1] >= 6 else math.nan

        frames = load_dump_frames(f)
        if len(frames) < 4:
            raise ValueError(f"Too few frames ({len(frames)}) in {f.name} for 4-block uncertainty.")

        n_blocks = 4
        block_size = len(frames) // n_blocks
        blk_angles = {0.0: [], 0.5: [], 1.0: []}
        for b in range(n_blocks):
            sub = frames[b * block_size:(b + 1) * block_size]
            try:
                res = extract_contact_angle_from_frames(sub, z_ref, (0.0, 0.5, 1.0))
                for k, v in res.items():
                    blk_angles[k].append(v)
            except ValueError as exc:
                print(f"  [WARN] {f.name} block {b+1} skipped: {exc}")

        if len(blk_angles[0.5]) < 2:
            raise RuntimeError(f"Insufficient valid blocks in {f.name} for contact-angle uncertainty.")

        th_nom = float(np.mean(blk_angles[0.5]))
        th_blk_se = float(np.std(blk_angles[0.5], ddof=1) / math.sqrt(len(blk_angles[0.5])))
        th_lo = float(np.mean(blk_angles[0.0]))
        th_hi = float(np.mean(blk_angles[1.0]))
        plane_sens = 0.5 * abs(th_hi - th_lo)

        by_alpha.setdefault(alpha, []).append({
            "seed": seed, "theta_nom": th_nom, "theta_blk_se": th_blk_se,
            "theta_z0": th_lo, "theta_z1": th_hi, "plane_sens": plane_sens,
        })
        bias_txt = f" (zmax - ztop_mean = +{z_max_bias:.2f} A)" if math.isfinite(z_max_bias) else ""
        print(
            f"[2A Flat CA] alpha={alpha:.2f} s={seed} (z_ref={z_ref:.3f}+/-{z_ref_sd:.3f} A{bias_txt}): "
            f"theta_0 = {th_nom:.2f} +/- {th_blk_se:.2f} deg (4-block SE) | plane [0..1 sig]: [{th_lo:.2f}, {th_hi:.2f}] deg"
        )

    alphas, cos_means, cos_ses = [], [], []
    print("\n  -> Per-alpha contact-angle summary across independent seeds:")
    for alpha in sorted(by_alpha):
        recs = by_alpha[alpha]
        thetas = np.array([r["theta_nom"] for r in recs])
        cos_vals = np.cos(np.radians(thetas))
        mean_th = float(np.mean(thetas))
        mean_cos = float(np.mean(cos_vals))
        if len(recs) >= 2:
            se_th = float(np.std(thetas, ddof=1) / math.sqrt(len(recs)))
            se_cos = float(np.std(cos_vals, ddof=1) / math.sqrt(len(recs)))
            err_src = f"{len(recs)}-seed SE"
        else:
            se_th = recs[0]["theta_blk_se"]
            se_cos = abs(math.sin(math.radians(mean_th))) * math.radians(se_th)
            err_src = "1-seed 4-block SE (run >=3 seeds!)"
        mean_psens = float(np.mean([r["plane_sens"] for r in recs]))
        alphas.append(alpha); cos_means.append(mean_cos); cos_ses.append(se_cos)
        print(
            f"     alpha={alpha:.2f} (n_seeds={len(recs)}): theta_0 = {mean_th:.2f} +/- {se_th:.2f} deg ({err_src}), "
            f"cos(theta_0) = {mean_cos:.4f} +/- {se_cos:.4f}, plane_sens = +/-{mean_psens:.2f} deg"
        )

    if len(alphas) >= 3:
        fit = weighted_linear_fit(np.array(alphas), np.array(cos_means), np.array(cos_ses))
        print(
            f"  -> Weighted Young-Dupre linear fit (df={fit['dof']}): "
            f"cos(theta_0) = ({fit['a']:.4f} +/- {fit['a_ci95']:.4f}) + ({fit['b']:.4f} +/- {fit['b_ci95']:.4f}) * alpha"
        )
        print("     Residuals (obs - fit): " + ", ".join(f"a={a:.2f}: {r:+.4f}" for a, r in zip(alphas, fit["resid"])))


def analyze_flat_gk_friction(
    flat_dir: pathlib.Path,
    runs_subdir: str,
    out_tag: str = "",
    dt_sample_ps: float = 0.02,
    T_K: float = 300.0,
    require_done: bool = True,
):
    files = batch_rglob(flat_dir, runs_subdir, "gk_force_a*.dat", require_done=require_done)
    if not files:
        print(f"[2B GK Friction] No gk_force_a*.dat found under 02_flat_wetting_friction/{runs_subdir}/ yet.")
        return

    max_lag_ps = 10.0
    max_lag = int(round(max_lag_ps / dt_sample_ps)) + 1
    lags_ps = np.arange(max_lag) * dt_sample_ps
    windows = [(1.5, 3.5), (2.0, 5.0), (4.0, 8.0)]
    nominal_win = (2.0, 5.0)

    seen_fric: dict[tuple, pathlib.Path] = {}
    by_size_alpha: dict[str, dict[float, list[tuple[float, float]]]] = {}
    curves_by_size: dict[str, dict[str, np.ndarray]] = {}

    for f in files:
        m_a = re.search(r"_a([0-9.]+)_nx(\d+)_s([0-9]+)\.dat$", f.name)
        if not m_a:
            raise ValueError(f"Unexpected gk_force filename: {f.name}")
        alpha_str, nx_str, seed = m_a.group(1), m_a.group(2), m_a.group(3)
        alpha = float(alpha_str)
        size_tag = f"nx{nx_str}"
        assert_unique_key(seen_fric, ("flat_gk_friction", size_tag, round(alpha, 6), seed), f, "2B GK Friction")

        meta_f = f.parent / f"gk_meta_a{alpha_str}_nx{nx_str}_s{seed}.txt"
        if not meta_f.is_file():
            raise FileNotFoundError(f"Required friction metadata file missing: {meta_f}.")
        meta = parse_kv_file(meta_f)
        Area_m2 = float(meta["Area_A2"]) * 1e-20
        gap_txt = f", gap_init={float(meta['gap_init_A']):.2f}A" if "gap_init_A" in meta else ""

        data = np.loadtxt(f, comments="#", ndmin=2)
        T_meas = float(np.mean(data[:, 5])) if data.shape[1] >= 6 else T_K
        prefac = (EV_PER_A_TO_N ** 2) * 1e-12 / (2.0 * Area_m2 * KB_J_K * T_meas)

        blocks = np.array_split(data, 4)
        blk_curves = []
        win_vals = {w: [] for w in windows}
        for blk in blocks:
            acf_sum = fft_autocorr(blk[:, 1], max_lag) + fft_autocorr(blk[:, 2], max_lag)
            running = cumulative_trapezoid(acf_sum, x=lags_ps, initial=0.0) * prefac
            blk_curves.append(running)
            for w in windows:
                mask = (lags_ps >= w[0]) & (lags_ps <= w[1])
                win_vals[w].append(float(np.mean(running[mask])))

        mean_curve = np.mean(blk_curves, axis=0)
        curves_by_size.setdefault(size_tag, {})[f"a{alpha:.2f}_s{seed}"] = mean_curve

        nom_arr = np.array(win_vals[nominal_win])
        xi_m = float(np.mean(nom_arr))
        xi_blk_se = float(np.std(nom_arr, ddof=1) / math.sqrt(len(nom_arr)))
        nom_mask = (lags_ps >= nominal_win[0]) & (lags_ps <= nominal_win[1])
        plat_slope = float(np.polyfit(lags_ps[nom_mask], mean_curve[nom_mask], 1)[0])

        by_size_alpha.setdefault(size_tag, {}).setdefault(alpha, []).append((xi_m, xi_blk_se))
        w_summary = ", ".join(f"[{w[0]:.1f}-{w[1]:.1f}ps]={np.mean(win_vals[w]):.0f}" for w in windows)
        print(
            f"[2B GK Friction ({size_tag})] {f.name} (A={Area_m2*1e20:.1f}A^2{gap_txt}, T={T_meas:.1f}K): "
            f"xi(2-5ps)={xi_m:.1f}+/-{xi_blk_se:.1f} Pa*s/m (4-blk diag) | slope={plat_slope:+.1f} Pa*s/(m*ps) | {w_summary}"
        )

    for size_tag, curves_map in sorted(curves_by_size.items()):
        labels = list(curves_map.keys())
        csv_out = flat_dir / f"gk_friction_running_curves_{size_tag}{out_tag}_v8.csv"
        with csv_out.open("w", newline="") as fh:
            wcsv = csv.writer(fh)
            wcsv.writerow(["lag_ps"] + labels)
            for i in range(len(lags_ps)):
                wcsv.writerow([f"{lags_ps[i]:.4f}"] + [f"{curves_map[k][i]:.4f}" for k in labels])

        fig, ax = plt.subplots(figsize=(6.0, 3.9), dpi=200)
        for k in labels:
            ax.plot(lags_ps, curves_map[k], lw=1.1, alpha=0.85, label=k)
        ax.axvspan(nominal_win[0], nominal_win[1], color="#D6EAF8", alpha=0.45, label="Nominal plateau [2.0, 5.0] ps")
        ax.set_xlabel("Correlation lag time t (ps)")
        ax.set_ylabel("Running GK friction xi(t) (Pa*s/m)")
        ax.set_title(f"Flat Cu(100) Bocquet-Barrat GK Friction ({size_tag})")
        ax.legend(fontsize=6.8, ncol=2)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(flat_dir / f"gk_friction_plateau_{size_tag}{out_tag}_v8.png")
        plt.close(fig)

        alpha_map = by_size_alpha[size_tag]
        a_pos, x_pos, se_pos, seed_arrays = [], [], [], {}
        print(f"\n  -> Per-alpha GK friction summary ({size_tag}):")
        for alpha in sorted(alpha_map):
            vals = np.array([v[0] for v in alpha_map[alpha]])
            blk_ses = np.array([v[1] for v in alpha_map[alpha]])
            m_val = float(np.mean(vals))
            if len(vals) >= 2:
                se_val = float(np.std(vals, ddof=1) / math.sqrt(len(vals)))
                src = f"{len(vals)}-seed SE"
            else:
                se_val = float(blk_ses[0])
                src = "1-seed 4-block diag SE (run >=3 seeds!)"
            print(f"     alpha={alpha:.2f} (n_seeds={len(vals)}): xi_GK = {m_val:.1f} +/- {se_val:.1f} Pa*s/m ({src})")
            if m_val > 0 and math.isfinite(m_val) and se_val > 0 and math.isfinite(se_val):
                a_pos.append(alpha); x_pos.append(m_val); se_pos.append(se_val)
                seed_arrays[alpha] = vals
            else:
                print(f"     [WARN] alpha={alpha:.2f} excluded from log power-law fit (non-positive mean or zero SE).")

        if len(a_pos) < 3:
            print(f"  [INFO] {size_tag}: fewer than 3 valid alpha levels ({len(a_pos)}); skipping power-law fit.")
            continue

        a_arr, x_arr, se_arr = np.array(a_pos), np.array(x_pos), np.array(se_pos)
        log_a = np.log(a_arr)
        log_x = np.log(x_arr)
        log_se = se_arr / x_arr

        fit_free = weighted_linear_fit(log_a, log_x, log_se)
        xi0_free = math.exp(fit_free["a"])
        xi0_lo = math.exp(fit_free["a"] - fit_free["a_ci95"]) if math.isfinite(fit_free["a_ci95"]) else math.nan
        xi0_hi = math.exp(fit_free["a"] + fit_free["a_ci95"]) if math.isfinite(fit_free["a_ci95"]) else math.nan

        w = fit_free["w"]
        a_fix2 = float(np.sum(w * (log_x - 2.0 * log_a)) / np.sum(w))
        resid_fix2 = log_x - (a_fix2 + 2.0 * log_a)
        rss_fix2 = float(resid_fix2.T @ np.diag(w) @ resid_fix2)
        n_pts = len(a_arr)

        # Model A: Unknown residual scale sigma^2 estimated from data -> K = k_mean + 1 (K=3 free-p, K=2 fixed p=2)
        K_uf, aic_uf, aicc_uf, bic_uf = compute_aicc_unknown_scale(n_pts, 2, fit_free["rss_w"])
        K_u2, aic_u2, aicc_u2, bic_u2 = compute_aicc_unknown_scale(n_pts, 1, rss_fix2)
        # Model B: Known observational variance from independent-seed log-SE -> K = k_mean (K=2 free-p, K=1 fixed p=2)
        K_kf, aic_kf, aicc_kf, bic_kf = compute_aicc_known_variance(n_pts, 2, fit_free["rss_w"], log_se)
        K_k2, aic_k2, aicc_k2, bic_k2 = compute_aicc_known_variance(n_pts, 1, rss_fix2, log_se)

        print(
            f"  -> Free-exponent WLS ({size_tag}, n={n_pts}, df={fit_free['dof']}): "
            f"xi_GK = {xi0_free:.1f} [95% CI: {xi0_lo:.1f}, {xi0_hi:.1f}] * alpha^({fit_free['b']:.2f} +/- {fit_free['b_ci95']:.2f}) Pa*s/m"
        )
        print(
            f"  -> Model comparison A — Unknown residual scale sigma^2 (K = k_mean + 1, n={n_pts}):\n"
            f"     Free-p    (K={K_uf}): RSS_w={fit_free['rss_w']:.3f}, AIC={aic_uf:.2f}, AICc={aicc_uf:.2f}, BIC={bic_uf:.2f}\n"
            f"     Fixed p=2 (K={K_u2}, xi_0={math.exp(a_fix2):.1f}): RSS_w={rss_fix2:.3f}, AIC={aic_u2:.2f}, AICc={aicc_u2:.2f}, BIC={bic_u2:.2f}"
        )
        print(
            f"  -> Model comparison B — Known seed-SE variance (K = k_mean, n={n_pts}):\n"
            f"     Free-p    (K={K_kf}, chi2/df={fit_free['rss_w']/max(n_pts-2,1):.2f}): AIC={aic_kf:.2f}, AICc={aicc_kf:.2f}, BIC={bic_kf:.2f}\n"
            f"     Fixed p=2 (K={K_k2}, chi2/df={rss_fix2/max(n_pts-1,1):.2f}): AIC={aic_k2:.2f}, AICc={aicc_k2:.2f}, BIC={bic_k2:.2f}"
        )

        if all(len(seed_arrays[a]) >= 2 for a in a_pos):
            rng = np.random.default_rng(2026)
            boot_p, boot_xi0 = [], []
            for _ in range(2000):
                bm = np.array([float(np.mean(rng.choice(seed_arrays[a], size=len(seed_arrays[a]), replace=True))) for a in a_pos])
                if np.all(bm > 0):
                    bp, ba = np.polyfit(log_a, np.log(bm), 1)
                    boot_p.append(bp); boot_xi0.append(math.exp(ba))
            if len(boot_p) >= 100:
                p_lo, p_hi = np.percentile(boot_p, [2.5, 97.5])
                x_lo, x_hi = np.percentile(boot_xi0, [2.5, 97.5])
                print(
                    f"  -> Seed-bootstrap 95% CI ({len(boot_p)} reps): "
                    f"p in [{p_lo:.2f}, {p_hi:.2f}], xi_0 in [{x_lo:.1f}, {x_hi:.1f}] Pa*s/m"
                )


def resolve_runs_subdir(run_tag: str | None, runs_subdir: str | None) -> tuple[str, str]:
    if run_tag and runs_subdir:
        raise ValueError("Pass either --run-tag OR --runs-subdir, not both.")
    if runs_subdir:
        if not re.fullmatch(r"[A-Za-z0-9._-]+", runs_subdir):
            raise ValueError(f"Invalid --runs-subdir '{runs_subdir}' (single directory name only).")
        out_tag = "" if runs_subdir == "runs" else f"_{runs_subdir.removeprefix('runs_')}"
        return runs_subdir, out_tag
    if run_tag:
        if not re.fullmatch(r"[A-Za-z0-9._-]+", run_tag):
            raise ValueError(f"Invalid --run-tag '{run_tag}' (allowed: letters, digits, '.', '_', '-').")
        return f"runs_{run_tag}", f"_{run_tag}"
    return "runs", ""


def discover_batch_dirs(root: pathlib.Path) -> list[str]:
    found: set[str] = set()
    for mod in ("01_bulk_properties", "02_flat_wetting_friction", "03_wedge_validation"):
        mdir = root / mod
        if not mdir.is_dir():
            continue
        for child in mdir.iterdir():
            if child.is_dir() and (child.name == "runs" or child.name.startswith("runs_")):
                found.add(child.name)
    return sorted(found)


def main():
    ap = argparse.ArgumentParser(description="Analyze supplementary LAMMPS physical properties for ONE isolated completed run batch (v8).")
    ap.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent)
    ap.add_argument("--run-tag", default=None, help="Analyze ONLY `runs_<TAG>/` matching `RUN_TAG=<TAG>` in run_all_v8.sh (default: `runs/`).")
    ap.add_argument("--runs-subdir", default=None, help="Explicit batch subdirectory name (e.g. `runs` or `runs_batch2`); mutually exclusive with --run-tag.")
    ap.add_argument(
        "--allow-incomplete", action="store_true",
        help="Non-publication debug mode ONLY: allow reading directories lacking a DONE completion marker.",
    )
    args = ap.parse_args()

    bulk_dir = args.root / "01_bulk_properties"
    flat_dir = args.root / "02_flat_wetting_friction"
    if not (bulk_dir.is_dir() and flat_dir.is_dir()):
        raise FileNotFoundError(
            f"Expected subdirectories '01_bulk_properties/' and '02_flat_wetting_friction/' inside {args.root}. "
            f"Please extract lammps_supplement_v8.zip preserving folder paths (`unzip lammps_supplement_v8.zip`)."
        )

    runs_subdir, out_tag = resolve_runs_subdir(args.run_tag, args.runs_subdir)
    all_batches = discover_batch_dirs(args.root)
    other_batches = [b for b in all_batches if b != runs_subdir]
    require_done = not args.allow_incomplete

    print(f"=== Supplementary LAMMPS Physical Property Extraction (v8 | batch={runs_subdir}) ===")
    if other_batches:
        print(
            f"[INFO] Other active run batches detected and EXCLUDED from this analysis: {other_batches} "
            f"(pass `--run-tag <TAG>` or `--runs-subdir <DIR>` to analyze them separately)."
        )
    assert_batch_jobs_complete(args.root, runs_subdir, allow_incomplete=args.allow_incomplete)

    analyze_surface_tension(bulk_dir, runs_subdir, require_done=require_done)
    analyze_bulk_viscosity(bulk_dir, runs_subdir, out_tag=out_tag, require_done=require_done)
    analyze_flat_contact_angles(flat_dir, runs_subdir, require_done=require_done)
    analyze_flat_gk_friction(flat_dir, runs_subdir, out_tag=out_tag, require_done=require_done)
    analyze_nve_energy_drift(args.root, runs_subdir, require_done=require_done)


if __name__ == "__main__":
    main()
