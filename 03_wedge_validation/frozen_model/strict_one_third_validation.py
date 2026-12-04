"""Strict <= 1/3 Training (5 cases) vs. >= 2/3 Blind Test (12 cases) Validation Pipeline.

Rules strictly enforced:
1. Both static Young-Dupre wetting calibration (c_0, kappa) AND dynamic ODE empirical
   parameters (c_F, mu_eff, xi_0) are fitted EXCLUSIVELY on 5 training cases
   (29.4% of all 17 cases; 33.3% of the 15 capillary-sliding cases).
2. Optimization starts from neutral O(1) guesses [1.0, 1.0, 1.0], NEVER reusing any
   previously fitted full-dataset parameters.
3. All remaining 12 cases (10 unseen capillary-sliding cases including extreme
   extrapolations + 2 regime-boundary cases) are evaluated strictly BLIND with
   zero posterior trajectory leakage (no late q_ref, no per-frame C_MD(t)).
4. Five independent <= 1/3 splits are tested to verify parameter & blind-test robustness.
"""

from __future__ import annotations

import csv
import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import t as student_t

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import closed_capillary_model as cm

PRIMARY_TRAIN = ["17.5", "22.5", "h5", "R4", "a1.5"]
ALT_SPLITS = [
    ["17.5", "22.5", "h5", "R4", "a1.5"],
    ["15.2", "25", "h8", "R6", "a2.0"],
    ["21.3", "h9", "h16", "R4", "a1.5"],
    ["17.5", "h11", "R6", "a1.5", "a2.0"],
    ["22.5", "h5", "h12", "R4", "a2.0"],
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.3,
    "axes.linewidth": 0.8,
    "savefig.dpi": 300,
    "svg.fonttype": "none",
})

COLORS = {
    "md": "#1B365D",
    "train": "#1F7A8C",
    "blind": "#C0392B",
    "jump": "#8E44AD",
    "brown": "#5D6D7E",
    "band": "#D6EAF8",
    "gibbs": "#D48806",
}


def fit_from_scratch(train_cases: list[dict]):
    """Freshly fit [c_F, mu_eff_mPas, xi_0_e4] from neutral initial guess [1, 1, 1]."""
    def residual(p):
        return np.concatenate([
            (cm.simulate_closed_3param(c, p)[1] - c["v_ms"]) / np.std(c["v_ms"])
            for c in train_cases
        ])
    return least_squares(
        residual,
        [1.0, 1.0, 1.0],
        bounds=([0.1, 0.0, 0.0], [20.0, 10.0, 50.0]),
        max_nfev=3000,
    )


def draw_physical_schematic(ax):
    """Draw a clean top-view & cross-section diagram of the copper wedge droplet model."""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.6)
    ax.axis("off")

    # Title banner inside panel
    ax.text(5.0, 7.25, "(a) Physical geometry & force balance (top view)",
            ha="center", va="center", fontsize=8.8, fontweight="bold")

    # Copper wedge walls (top view: narrow apex on right y=y_apex, opening toward left -y)
    # Left-moving droplet (q > 0 toward -y)
    upper_wall = patches.Polygon([[1.0, 5.95], [8.8, 4.15], [8.8, 4.75], [1.0, 6.55]],
                                 closed=True, facecolor="#D98850", edgecolor="#7E4A25", lw=1.0, alpha=0.88)
    lower_wall = patches.Polygon([[1.0, 1.45], [8.8, 3.25], [8.8, 2.65], [1.0, 0.85]],
                                 closed=True, facecolor="#D98850", edgecolor="#7E4A25", lw=1.0, alpha=0.88)
    ax.add_patch(upper_wall)
    ax.add_patch(lower_wall)
    ax.text(8.4, 5.2, "Cu wall\n(height h_w)", fontsize=7.0, color="#6E3B16", ha="center", fontweight="bold")

    # Apex dashed extension lines
    ax.plot([8.8, 9.6], [4.15, 3.96], "--", color="#7E4A25", lw=0.8)
    ax.plot([8.8, 9.6], [3.25, 3.44], "--", color="#7E4A25", lw=0.8)
    ax.plot([9.45], [3.70], "o", color="#7E4A25", ms=4)
    ax.text(9.45, 3.15, "y_apex", fontsize=7.3, ha="center", color="#7E4A25", fontweight="bold")
    ax.text(8.15, 3.70, "α_w", fontsize=8.0, ha="center", va="center", color="#7E4A25", fontweight="bold")

    # Initial droplet position (dashed outline, squeezed in narrow end)
    drop0 = patches.Ellipse((6.8, 3.70), width=1.65, height=1.25,
                            facecolor="#AED6F1", edgecolor="#2E86C1", ls="--", lw=1.1, alpha=0.55)
    ax.add_patch(drop0)
    ax.text(6.8, 3.70, "t = 0\n(W₀)", fontsize=6.9, ha="center", va="center", color="#1B4F72")

    # Moving droplet (solid blue, mid-groove)
    drop1 = patches.Ellipse((4.3, 3.70), width=2.0, height=2.15,
                            facecolor="#5DADE2", edgecolor="#1B4F72", lw=1.3, alpha=0.82)
    ax.add_patch(drop1)
    ax.text(4.3, 3.70, "Droplet\n(R_e, m)", fontsize=7.4, ha="center", va="center", color="white", fontweight="bold")

    # Equilibrium position ghost (green dashed circle at W = W_eq)
    drop_eq = patches.Circle((2.05, 3.70), radius=1.18,
                             facecolor="none", edgecolor="#1E8449", ls="-.", lw=1.2)
    ax.add_patch(drop_eq)
    ax.text(2.05, 3.70, "Stop\nW_eq", fontsize=7.0, ha="center", va="center", color="#1E8449", fontweight="bold")

    # Force arrows on moving droplet
    ax.annotate("", xy=(2.55, 4.15), xytext=(3.65, 4.15),
                arrowprops=dict(arrowstyle="-|>", color="#C0392B", lw=1.8))
    ax.text(3.05, 4.48, "F_cap (push)", fontsize=7.3, color="#C0392B", ha="center", fontweight="bold")

    ax.annotate("", xy=(5.95, 3.25), xytext=(4.95, 3.25),
                arrowprops=dict(arrowstyle="-|>", color="#1B365D", lw=1.6))
    ax.text(5.45, 2.86, "F_drag (μ_eff, ξ₀)", fontsize=7.0, color="#1B365D", ha="center", fontweight="bold")

    # Groove width W(q) vertical indicator
    ax.annotate("", xy=(4.3, 5.18), xytext=(4.3, 2.22),
                arrowprops=dict(arrowstyle="<->", color="#1F7A8C", lw=1.0))
    ax.text(4.65, 5.05, "W(q)", fontsize=7.4, color="#1F7A8C", fontweight="bold")

    # Motion coordinate arrow (-y = +q)
    ax.annotate("", xy=(1.3, 0.38), xytext=(7.2, 0.38),
                arrowprops=dict(arrowstyle="-|>", color="0.2", lw=1.2))
    ax.text(4.25, 0.08, "Motion direction: q(t) = y₀ − y(t) > 0 (along −y)",
            fontsize=7.2, ha="center", color="0.2")

    # Periodic solid boundary note at y = 0
    ax.plot([0.85, 0.85], [0.85, 6.55], ":", color="#8E44AD", lw=1.3)
    ax.text(0.45, 3.70, "y=0\nperiodic\nCu wall", fontsize=6.5, color="#8E44AD",
            ha="center", va="center", rotation=90)


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Strict <=1/3 training vs >=2/3 blind validation.")
    ap.add_argument("--input", type=pathlib.Path, required=True, help="Directory containing the 17 LAMMPS case folders.")
    ap.add_argument("--output", type=pathlib.Path, required=True, help="Output directory for CSVs and figures.")
    args = ap.parse_args()
    root = args.input
    out = args.output
    out.mkdir(parents=True, exist_ok=True)

    folders, dupes = cm.unique_case_folders(root)
    folder_map = {f.name: f for f in folders}

    # 1) STRICT <= 1/3 CALIBRATION (5 training cases ONLY: 29.4% of 17, 33.3% of 15 sliding)
    train_folders = [folder_map[n] for n in PRIMARY_TRAIN]
    yd_c0, yd_kappa, yd_train_recs = cm.calibrate_young_dupre(train_folders)

    # Load ALL 17 cases using ONLY the 5-case Young-Dupre relation
    cases = sorted([cm.load_case(f, yd_c0, yd_kappa) for f in folders], key=cm.case_sort_key)
    train_cases = [c for c in cases if c["name"] in PRIMARY_TRAIN]

    sol = fit_from_scratch(train_cases)
    params = sol.x
    dof = len(sol.fun) - len(params)
    s2 = float(np.sum(sol.fun ** 2) / dof)
    cov = np.linalg.inv(sol.jac.T @ sol.jac) * s2
    se = np.sqrt(np.diag(cov))
    ci95 = student_t.ppf(0.975, dof) * se
    corr = cov / np.outer(se, se)

    # Save parameter table
    param_rows = [
        {"parameter": "c_F", "value": params[0], "ci95": ci95[0], "units": "1",
         "fit_source": "5 training cases ONLY (from neutral [1,1,1])",
         "meaning": "Dimensionless wedge capillary propulsion geometric factor"},
        {"parameter": "mu_eff", "value": params[1], "ci95": ci95[1], "units": "mPa*s",
         "fit_source": "5 training cases ONLY (from neutral [1,1,1])",
         "meaning": "Effective CG Morse water shear viscosity in groove"},
        {"parameter": "xi_0", "value": params[2] * 1e4, "ci95": ci95[2] * 1e4, "units": "Pa*s/m",
         "fit_source": "5 training cases ONLY (from neutral [1,1,1])",
         "meaning": "Bocquet-Barrat solid-liquid friction baseline in xi = xi_0 * alpha^2"},
        {"parameter": "yd_c0", "value": yd_c0, "ci95": math.nan, "units": "1",
         "fit_source": "5 training cases static frames (t >= 3 ns)",
         "meaning": "Young-Dupre intercept in cos(theta_0) = c0 + kappa * alpha"},
        {"parameter": "yd_kappa", "value": yd_kappa, "ci95": math.nan, "units": "1",
         "fit_source": "5 training cases static frames (t >= 3 ns)",
         "meaning": "Young-Dupre slope in cos(theta_0) = c0 + kappa * alpha"},
    ]
    with (out / "strict_split_parameters.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(param_rows[0].keys()))
        w.writeheader()
        w.writerows(param_rows)

    # 2) Evaluate frozen 5-case model on all 17 cases (5 Train + 10 Blind Sliding + 2 Blind Boundary)
    summary_rows = []
    results_map = {}
    for c in cases:
        qs, vs, forces, F_scale = cm.simulate_closed_3param(c, params)
        rmse_v, r2_v = cm.calc_metrics(c["v_ms"], vs)
        rmse_q, r2_q = cm.calc_metrics(c["q_m"] * 1e9, qs * 1e9)
        q_end_ode_nm = float(np.mean(qs[c["t_ns"] >= 4.0]) * 1e9)
        q_end_md_nm = c["q_end_md_m"] * 1e9

        if c["name"] in PRIMARY_TRAIN:
            role = "Train (5)"
        elif c["regime"] == "Capillary-Sliding":
            role = "Blind Test (10)"
        else:
            role = "Blind Boundary (2)"

        results_map[c["name"]] = {"qs": qs, "vs": vs, "forces": forces, "role": role}
        summary_rows.append({
            "case": c["name"],
            "role": role,
            "regime": c["regime"],
            "deg": round(c["deg"], 1),
            "n_z2": int(c["n_z2"]),
            "R_e_nm": round(c["R_e_A"] * 0.1, 2),
            "alpha_lj": c["alpha_lj"],
            "theta_0_deg": round(math.degrees(math.acos(c["cos_th"])), 1),
            "R2_v": r2_v,
            "R2_v_ceiling": c["r2_ceil"],
            "pct_of_ceiling": r2_v / c["r2_ceil"] * 100.0 if c["r2_ceil"] > 0 else math.nan,
            "RMSE_v_m_s": rmse_v,
            "R2_q": r2_q,
            "q_end_MD_nm": q_end_md_nm,
            "q_eq_Gibbs_nm": c["q_eq_prior_m"] * 1e9,
            "q_end_ODE_nm": q_end_ode_nm,
            "confinement_drive": c["confinement_drive"],
            "adhesion_ratio": c["adhesion_ratio"],
            "dz_jump_nm": c["dz_jump_A"] * 0.1,
        })

    with (out / "strict_split_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    # 3) Robustness check across 5 DIFFERENT <= 1/3 (5-case) splits
    rob_rows = []
    for s_idx, sp in enumerate(ALT_SPLITS, 1):
        c0_s, k_s, _ = cm.calibrate_young_dupre([folder_map[n] for n in sp])
        cs_s = [cm.load_case(f, c0_s, k_s) for f in folders]
        tr_s = [c for c in cs_s if c["name"] in sp]
        te_s = [c for c in cs_s if c["name"] not in sp and c["regime"] == "Capillary-Sliding"]
        ps = fit_from_scratch(tr_s).x
        tr_r2v = float(np.mean([cm.calc_metrics(c["v_ms"], cm.simulate_closed_3param(c, ps)[1])[1] for c in tr_s]))
        te_r2v = float(np.mean([cm.calc_metrics(c["v_ms"], cm.simulate_closed_3param(c, ps)[1])[1] for c in te_s]))
        tr_r2q = float(np.mean([cm.calc_metrics(c["q_m"] * 1e9, cm.simulate_closed_3param(c, ps)[0] * 1e9)[1] for c in tr_s]))
        te_r2q = float(np.mean([cm.calc_metrics(c["q_m"] * 1e9, cm.simulate_closed_3param(c, ps)[0] * 1e9)[1] for c in te_s]))
        rob_rows.append({
            "split_id": f"Split {s_idx}",
            "train_5_cases": ", ".join(sp),
            "c_F": ps[0], "mu_eff_mPas": ps[1], "xi_0_Pa_s_m": ps[2] * 1e4,
            "train_R2_v": tr_r2v, "blind10_R2_v": te_r2v,
            "train_R2_q": tr_r2q, "blind10_R2_q": te_r2q,
        })
    with (out / "robustness_5splits.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rob_rows[0].keys()))
        w.writeheader()
        w.writerows(rob_rows)

    # ================= FIGURE 1: Physical Schematic + 3D Gibbs Valley + Blind Stop Parity =================
    fig1, (ax1a, ax1b, ax1c) = plt.subplots(1, 3, figsize=(13.4, 4.1), constrained_layout=True)
    draw_physical_schematic(ax1a)

    # (b) 3D Gibbs Energy Valley ("Rolling down a valley into a bowl")
    for nm, col_c in [("21.3", "#1B365D"), ("h5", "#C0392B"), ("R4", "#1F7A8C"),
                      ("R6", "#B9770E"), ("a2.0", "#7D3C98"), ("R3", "#27AE60")]:
        c = next(x for x in cases if x["name"] == nm)
        dG = (c["Gs_A2"] - np.min(c["Gs_A2"])) * cm.GAMMA_CG * 1e-20 * 1e18
        ax1b.plot(c["Ws_A"] * 0.1, dG, lw=1.45, color=col_c, label=nm)
        ax1b.scatter([c["W0_A"] * 0.1], [float(np.interp(c["W0_A"], c["Ws_A"], dG))], color=col_c, s=22, zorder=5)
        ax1b.scatter([c["W_eq_A"] * 0.1], [0.0], color=col_c, marker="v", s=28, zorder=5)
    ax1b.annotate("Start W₀\n(high energy)", xy=(5.9, 2.9), xytext=(7.2, 3.35),
                  arrowprops=dict(arrowstyle="->", color="0.3", lw=0.8), fontsize=7.2)
    ax1b.annotate("Equilibrium W_eq\n(energy minimum)", xy=(11.5, 0.08), xytext=(12.2, 1.35),
                  arrowprops=dict(arrowstyle="->", color="0.3", lw=0.8), fontsize=7.2)
    ax1b.set_xlabel("Groove width W (nm)")
    ax1b.set_ylabel("3D Gibbs free energy ΔG (aJ)")
    ax1b.set_title("(b) Why it moves & stops: Gibbs energy valley", fontsize=8.8, fontweight="bold")
    ax1b.set_ylim(-0.15, 4.15)
    ax1b.legend(frameon=False, fontsize=7.0, ncol=2, loc="upper right")
    ax1b.tick_params(direction="in", length=3)

    # (c) 0-Parameter Blind Stopping Parity Plot (Train 5 vs Blind Test 12)
    md_q = np.array([r["q_end_MD_nm"] for r in summary_rows])
    th_q = np.array([r["q_eq_Gibbs_nm"] for r in summary_rows])
    _, r2_stop_all = cm.calc_metrics(md_q, th_q)
    lim = max(md_q.max(), th_q.max()) * 1.12
    ax1c.plot([0, lim], [0, lim], "k--", lw=0.9, label="1:1 ideal")
    for role_lbl, col_r, mk_r in [
        ("Train (5)", COLORS["train"], "s"),
        ("Blind Test (10)", COLORS["blind"], "o"),
        ("Blind Boundary (2)", COLORS["jump"], "^"),
    ]:
        sub = [r for r in summary_rows if r["role"] == role_lbl]
        ax1c.scatter([r["q_end_MD_nm"] for r in sub], [r["q_eq_Gibbs_nm"] for r in sub],
                     s=46, marker=mk_r, color=col_r, label=role_lbl, zorder=5)
    for r in summary_rows:
        if r["case"] in ("R3", "R4", "15.2", "a2.0", "21.3", "R6", "17.5", "a1.0"):
            dx, dy = (-25, 4) if r["case"] in ("a2.0", "a1.0", "R6") else (4, -7 if r["case"] in ("15.2", "21.3") else 3)
            ax1c.annotate(r["case"], (r["q_end_MD_nm"], r["q_eq_Gibbs_nm"]),
                          xytext=(dx, dy), textcoords="offset points", fontsize=7.2)
    ax1c.set_xlim(0, lim)
    ax1c.set_ylim(0, lim)
    ax1c.set_xlabel("MD simulated travel q_end (nm)")
    ax1c.set_ylabel("0-param Gibbs predicted q_eq (nm)")
    ax1c.set_title(f"(c) Stopping travel (all 17 cases, R²={r2_stop_all:.3f})", fontsize=8.8, fontweight="bold")
    ax1c.legend(frameon=False, fontsize=7.2, loc="upper left")
    ax1c.tick_params(direction="in", length=3)

    fig1.savefig(out / "fig1_schematic_and_gibbs.png", dpi=300)
    fig1.savefig(out / "fig1_schematic_and_gibbs.svg")
    plt.close(fig1)

    # ================= FIGURE 2: All 17 Velocity Curves (Train 5 vs Blind Test 12) =================
    fig2, axes2 = plt.subplots(5, 4, figsize=(13.6, 11.4), constrained_layout=True)
    for idx, c in enumerate(cases):
        ax = axes2.flat[idx]
        res = results_map[c["name"]]
        srow = next(r for r in summary_rows if r["case"] == c["name"])
        role = res["role"]
        col_c = COLORS["train"] if role == "Train (5)" else (
            COLORS["blind"] if role == "Blind Test (10)" else (
                COLORS["jump"] if c["regime"] == "Capillary-Jumping" else COLORS["brown"]
            )
        )
        tag = "[TRAIN]" if role == "Train (5)" else (
            "[BLIND]" if role == "Blind Test (10)" else (
                "[BLIND: Jump]" if c["regime"] == "Capillary-Jumping" else "[BLIND: Brownian]"
            )
        )
        ax.fill_between(c["t_ns"], -c["sig_th"], c["sig_th"], color=COLORS["band"], alpha=0.55)
        ax.plot(c["t_ns"], c["v_ms"], color=COLORS["md"], lw=0.95, alpha=0.88, label="MD simulation")
        ax.plot(c["t_ns"], res["vs"], color=col_c, lw=1.6, label=f"Model {tag}")
        ax.axhline(0, color="0.5", lw=0.6)
        ax.set_title(f"{c['name']} {tag} | R²_v={srow['R2_v']:.3f} (ceil {c['r2_ceil']:.2f})",
                     fontsize=7.7, fontweight="bold", color=col_c)
        if idx % 4 == 0:
            ax.set_ylabel("Speed v (m/s)")
        if idx >= 13:
            ax.set_xlabel("Time (ns)")
        ax.tick_params(direction="in", length=3)
    for ax in axes2.flat[len(cases):]:
        ax.set_visible(False)
    # Custom global legend in empty bottom-right subplot area
    leg_ax = axes2.flat[17]
    leg_ax.set_visible(True)
    leg_ax.axis("off")
    handles = [
        plt.Line2D([0], [0], color=COLORS["md"], lw=1.2, label="MD Simulation (LAMMPS)"),
        plt.Line2D([0], [0], color=COLORS["train"], lw=1.8, label="Train Set (5 cases, 29.4%)"),
        plt.Line2D([0], [0], color=COLORS["blind"], lw=1.8, label="Blind Test (10 sliding cases)"),
        plt.Line2D([0], [0], color=COLORS["jump"], lw=1.8, label="Blind Boundary: Jumping (a1.0)"),
        plt.Line2D([0], [0], color=COLORS["brown"], lw=1.8, label="Blind Boundary: Brownian (R3)"),
        patches.Patch(facecolor=COLORS["band"], alpha=0.7, label="±1σ Thermal Noise Floor"),
    ]
    leg_ax.legend(handles=handles, loc="center", frameon=True, fontsize=8.0, title="Strict ≤1/3 Train vs ≥2/3 Blind Test",
                  title_fontsize=8.3)
    fig2.savefig(out / "fig2_train5_vs_blind12_velocity.png", dpi=300)
    fig2.savefig(out / "fig2_train5_vs_blind12_velocity.svg")
    plt.close(fig2)

    # ================= FIGURE 3: All 17 Displacement Curves (Train 5 vs Blind Test 12) =================
    fig3, axes3 = plt.subplots(5, 4, figsize=(13.6, 11.4), constrained_layout=True)
    for idx, c in enumerate(cases):
        ax = axes3.flat[idx]
        res = results_map[c["name"]]
        srow = next(r for r in summary_rows if r["case"] == c["name"])
        role = res["role"]
        col_c = COLORS["train"] if role == "Train (5)" else (
            COLORS["blind"] if role == "Blind Test (10)" else (
                COLORS["jump"] if c["regime"] == "Capillary-Jumping" else COLORS["brown"]
            )
        )
        tag = "[TRAIN]" if role == "Train (5)" else (
            "[BLIND]" if role == "Blind Test (10)" else "[BLIND-BND]"
        )
        ax.plot(c["t_ns"], c["q_m"] * 1e9, color=COLORS["md"], lw=1.25)
        ax.plot(c["t_ns"], res["qs"] * 1e9, color=col_c, lw=1.6)
        ax.axhline(c["q_eq_prior_m"] * 1e9, color=COLORS["gibbs"], lw=0.95, ls="-.")
        ax.set_title(f"{c['name']} {tag} | R²_q={srow['R2_q']:.3f}",
                     fontsize=7.9, fontweight="bold", color=col_c)
        if idx % 4 == 0:
            ax.set_ylabel("Displacement q (nm)")
        if idx >= 13:
            ax.set_xlabel("Time (ns)")
        ax.tick_params(direction="in", length=3)
    for ax in axes3.flat[len(cases):]:
        ax.set_visible(False)
    leg_ax3 = axes3.flat[17]
    leg_ax3.set_visible(True)
    leg_ax3.axis("off")
    handles3 = [
        plt.Line2D([0], [0], color=COLORS["md"], lw=1.3, label="MD Trajectory q(t)"),
        plt.Line2D([0], [0], color=COLORS["train"], lw=1.8, label="Train Set (5 cases)"),
        plt.Line2D([0], [0], color=COLORS["blind"], lw=1.8, label="Blind Test (10 sliding cases)"),
        plt.Line2D([0], [0], color=COLORS["gibbs"], lw=1.1, ls="-.", label="0-Param Prior Gibbs q_eq"),
    ]
    leg_ax3.legend(handles=handles3, loc="center", frameon=True, fontsize=8.0, title="Displacement Validation",
                   title_fontsize=8.3)
    fig3.savefig(out / "fig3_train5_vs_blind12_displacement.png", dpi=300)
    fig3.savefig(out / "fig3_train5_vs_blind12_displacement.svg")
    plt.close(fig3)

    # ================= FIGURE 4: 5-Split Robustness, 2D Regime Map & Thermal Ceiling =================
    fig4, (ax4a, ax4b, ax4c) = plt.subplots(1, 3, figsize=(13.5, 4.1), constrained_layout=True)

    # (a) 5 different <= 1/3 splits robustness bar chart
    sx = np.arange(len(rob_rows))
    ax4a.bar(sx - 0.25, [r["train_R2_v"] for r in rob_rows], width=0.24, color=COLORS["train"], label="Train-5 R²_v")
    ax4a.bar(sx, [r["blind10_R2_v"] for r in rob_rows], width=0.24, color=COLORS["blind"], label="Blind-10 R²_v")
    ax4a.bar(sx + 0.25, [r["blind10_R2_q"] for r in rob_rows], width=0.24, color=COLORS["gibbs"], label="Blind-10 R²_q")
    for i, r in enumerate(rob_rows):
        ax4a.text(i, r["blind10_R2_v"] + 0.015, f"{r['blind10_R2_v']:.2f}", ha="center", fontsize=6.9, color=COLORS["blind"], fontweight="bold")
    ax4a.set_xticks(sx)
    ax4a.set_xticklabels([r["split_id"] for r in rob_rows], fontsize=8)
    ax4a.set_ylim(0.55, 1.14)
    ax4a.set_ylabel("Mean R² (strict ≤1/3 training)")
    ax4a.set_title("(a) Robustness across 5 different 1/3 splits", fontsize=8.8, fontweight="bold")
    ax4a.legend(frameon=False, fontsize=7.0, ncol=3, loc="upper center")
    ax4a.tick_params(direction="in", length=3)

    # (b) 2D Prior Regime Map (Train vs Blind)
    ax4b.axvspan(0.0, cm.MIN_CONFINEMENT_DRIVE, color="#EAECEE", alpha=0.65, label="Brownian-deconfined")
    ax4b.fill_between([cm.MIN_CONFINEMENT_DRIVE, 0.65], 0.0, cm.MIN_ADHESION_RATIO,
                      color="#EBDEF0", alpha=0.55, label="Superhydrophobic jumping")
    ax4b.axvline(cm.MIN_CONFINEMENT_DRIVE, color="0.35", ls="--", lw=0.9)
    ax4b.axhline(cm.MIN_ADHESION_RATIO, color=COLORS["jump"], ls="-.", lw=0.9)
    lbl_off = {"17.5": (4, 4), "a1.5": (-24, 3), "h16": (-20, 5), "25": (-6, -12),
               "R4": (-14, 5), "a2.0": (5, -3), "a1.0": (6, 2), "R3": (5, 3)}
    for r in summary_rows:
        role = r["role"]
        mk = "s" if role == "Train (5)" else ("o" if role == "Blind Test (10)" else ("^" if r["regime"] == "Capillary-Jumping" else "X"))
        cc = COLORS["train"] if role == "Train (5)" else (COLORS["blind"] if role == "Blind Test (10)" else (COLORS["jump"] if r["regime"] == "Capillary-Jumping" else COLORS["brown"]))
        ax4b.scatter(r["confinement_drive"], r["adhesion_ratio"], s=52, marker=mk, color=cc, zorder=5)
        if r["case"] in lbl_off:
            dx, dy = lbl_off[r["case"]]
            ax4b.annotate(r["case"], (r["confinement_drive"], r["adhesion_ratio"]),
                          xytext=(dx, dy), textcoords="offset points", fontsize=7.5, fontweight="bold")
    ax4b.set_xlim(0.0, 0.63)
    ax4b.set_ylim(0.10, 0.85)
    ax4b.set_xlabel("Prior confinement ratio (W_eq − W₀)/(2R_e)")
    ax4b.set_ylabel("Dimensionless adhesion 1 + cos θ₀(α)")
    ax4b.set_title("(b) Prior 2D regime map (■ Train, ● Blind)", fontsize=8.8, fontweight="bold")
    ax4b.legend(frameon=False, fontsize=7.0, loc="upper left")
    ax4b.tick_params(direction="in", length=3)

    # (c) Train-5 vs Blind-10 vs Thermal Ceiling bar comparison
    plot_rows = [r for r in summary_rows if r["regime"] != "Capillary-Jumping"]
    xp = np.arange(len(plot_rows))
    ax4c.bar(xp - 0.2, [r["R2_v_ceiling"] for r in plot_rows], width=0.36,
             color="#AED6F1", edgecolor="#1B4F72", lw=0.5)
    bar_cols = [COLORS["train"] if r["role"] == "Train (5)" else (COLORS["blind"] if r["role"] == "Blind Test (10)" else COLORS["brown"])
                for r in plot_rows]
    ax4c.bar(xp + 0.2, [r["R2_v"] for r in plot_rows], width=0.36, color=bar_cols, alpha=0.92)
    h4c = [
        patches.Patch(facecolor="#AED6F1", edgecolor="#1B4F72", lw=0.5, label="Thermal ceiling R²_max"),
        patches.Patch(facecolor=COLORS["train"], alpha=0.92, label="Train (5 cases)"),
        patches.Patch(facecolor=COLORS["blind"], alpha=0.92, label="Blind Test (10 sliding)"),
    ]
    ax4c.set_xticks(xp)
    ax4c.set_xticklabels([r["case"] for r in plot_rows], rotation=45, ha="right", fontsize=7.2)
    ax4c.set_ylim(0, 1.15)
    ax4c.set_ylabel("Velocity R² (0–5 ns)")
    ax4c.set_title("(c) Blind test vs thermal noise ceiling", fontsize=8.8, fontweight="bold")
    ax4c.legend(handles=h4c, frameon=False, fontsize=6.9, ncol=2, loc="upper center")
    ax4c.tick_params(direction="in", length=3)

    fig4.savefig(out / "fig4_robustness_and_regime.png", dpi=300)
    fig4.savefig(out / "fig4_robustness_and_regime.svg")
    plt.close(fig4)

    # Print verified summary
    tr_s = [r for r in summary_rows if r["role"] == "Train (5)"]
    te_s = [r for r in summary_rows if r["role"] == "Blind Test (10)"]
    print(f"STRICT <=1/3 SPLIT: Train = {len(tr_s)}/17 ({len(tr_s)/17*100:.1f}%), Blind Test = {len(summary_rows)-len(tr_s)}/17")
    print(f"5-Case Young-Dupre: cos(theta_0) = {yd_c0:.4f} + {yd_kappa:.4f} * alpha")
    print(f"5-Case Fitted Params: c_F={params[0]:.4f}±{ci95[0]:.4f}, mu_eff={params[1]:.4f}±{ci95[1]:.4f} mPa*s, xi_0={params[2]*1e4:.1f}±{ci95[2]*1e4:.1f} Pa*s/m")
    print(f"Train-5 Mean   : R2_v = {np.mean([r['R2_v'] for r in tr_s]):.4f}, R2_q = {np.mean([r['R2_q'] for r in tr_s]):.4f}")
    print(f"Blind-10 Mean  : R2_v = {np.mean([r['R2_v'] for r in te_s]):.4f} ({np.mean([r['pct_of_ceiling'] for r in te_s]):.2f}% of ceiling), R2_q = {np.mean([r['R2_q'] for r in te_s]):.4f}")
    print(f"All-17 0-Param Gibbs q_eq R2: {r2_stop_all:.4f}")


if __name__ == "__main__":
    main()
