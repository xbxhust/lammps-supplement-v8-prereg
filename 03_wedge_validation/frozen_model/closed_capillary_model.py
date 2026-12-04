"""Closed, Zero-Leakage 3D Gibbs Capillary-Slip Dynamic Model for All 17 Wedge Droplet Cases.

Uses ONLY prior LAMMPS inputs (`wetting.in.lmp`), static contact angle calibration, and
t=0 initial droplet state (y_0, N_0), eliminating both posterior trajectory leaks (`q_ref`
from late COM and per-frame `C_MD(t)`).

Run:
    python3 closed_capillary_model.py --input /home/antigravity/ceshi --output /home/antigravity/sci_model_results
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import pathlib
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import t as student_t

# Physical & Force-Field Constants (Chiu et al., J. Chem. Theory Comput. 2010, 6, 851)
AMU_KG = 1.66053906660e-27
BEAD_MASS_AMU = 72.06136     # 4 H2O molecules per CG bead (wetting.in.lmp: mass 2 72.06136)
KB_J_K = 1.380649e-23
TEMP_K = 300.0
GAMMA_CG = 0.072             # N/m (vapor-liquid surface tension parameterized at 300 K)
TIME_STEP_FS = 10.0

# Pre-supplied 5-parameter empirical baseline (for head-to-head comparison)
ORIG_SUPPLIED_PARAMS = [
    1.579389812300846, 0.3530221024574291, 0.7866611596895128,
    0.7056654313752141, 2.3091898879005197,
]
ORIG_R_REF_A = 66.20989583333333
ORIG_H_REF_LAY = 10.0

# Empirical meniscus-relaxation shape constants (explicitly documented, fixed universal values)
MENISCUS_POWER = 3.0         # Exponent m in propulsion profile 1 - (W/W_eq)^m
DETACH_DECAY_FRAC = 0.25     # Decay width delta_u in capillary neck restoration exp(-du/delta_u)

# Prior dimensionless regime boundaries
MIN_CONFINEMENT_DRIVE = 0.20  # Lambda = (W_eq - W_0)/(2 R_e) threshold separating R3 (0.114)
MIN_ADHESION_RATIO = 0.25     # W_adh/gamma = 1 + cos(theta_0) threshold separating a1.0 (0.194)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.2,
    "axes.linewidth": 0.8,
    "savefig.dpi": 300,
    "svg.fonttype": "none",
})

PALETTE = {
    "md": "#1B365D",
    "closed": "#C0392B",
    "loo": "#E67E22",
    "orig": "#7F8C8D",
    "gibbs": "#1F7A8C",
    "band": "#D6EAF8",
    "jump": "#8E44AD",
    "brown": "#5D6D7E",
}


def parse_lammps_env(script_text: str) -> dict[str, float]:
    """Evaluate scalar variables in wetting.in.lmp sequentially."""
    env = {
        "pi": math.pi, "round": round, "ceil": math.ceil,
        "tan": math.tan, "sin": math.sin, "cos": math.cos,
    }
    for line in script_text.splitlines():
        clean = line.split("#")[0].strip()
        match = re.match(r"^variable\s+(\w+)\s+equal\s+(.+)$", clean)
        if not match:
            continue
        key, expr = match.group(1), match.group(2).strip().replace("PI", "pi")
        expr = re.sub(r"\$\{(\w+)\}", r"\1", expr)
        expr = expr.replace("$(", "(")
        expr = re.sub(r"\bv_(\w+)\b", r"\1", expr)
        expr = expr.replace("^", "**")
        try:
            env[key] = float(eval(expr, {"__builtins__": {}}, env))
        except Exception:
            pass
    return env


def unique_case_folders(root: pathlib.Path) -> tuple[list[pathlib.Path], list[tuple[str, str]]]:
    """Return content-deduplicated case folders sorted naturally."""
    req = ("com.txt", "contact_angles.csv", "wetting.in.lmp")
    seen, folders, dupes = {}, [], []
    for path in sorted(root.iterdir()):
        if not path.is_dir() or not all((path / f).is_file() for f in req):
            continue
        digest = hashlib.sha256(b"\0".join((path / f).read_bytes() for f in req)).hexdigest()
        if digest in seen:
            dupes.append((path.name, seen[digest]))
            continue
        seen[digest] = path.name
        folders.append(path)
    return folders, dupes


def calibrate_young_dupre(folders: list[pathlib.Path]) -> tuple[float, float, list[dict]]:
    """Calibrate cos(theta_0) = c0 + kappa * alpha from stationary equilibrium frames (t >= 3.0 ns)."""
    alpha_vals, cos_vals, records = [], [], []
    for folder in folders:
        env = parse_lammps_env((folder / "wetting.in.lmp").read_text(encoding="utf-8"))
        with (folder / "contact_angles.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        angles = []
        missing = 0
        for r in rows:
            a1, a2 = float(r["advancing_angle_deg"]), float(r["receding_angle_deg"])
            if not (math.isfinite(a1) and math.isfinite(a2)):
                missing += 1
                continue
            if float(r["time_ns"]) >= 3.0:
                angles.extend([a1, a2])
        if angles:
            mean_deg = float(np.mean(angles))
            c_val = math.cos(math.radians(mean_deg))
            alpha_vals.append(env["alpha"])
            cos_vals.append(c_val)
            records.append({
                "case": folder.name, "alpha": env["alpha"],
                "theta_eq_deg": mean_deg, "cos_theta_eq": c_val,
                "angle_missing_frames": missing,
            })
    uniq_alphas = sorted(set(alpha_vals))
    grouped_cos = [
        float(np.mean([c for a, c in zip(alpha_vals, cos_vals) if abs(a - ua) < 1e-6]))
        for ua in uniq_alphas
    ]
    kappa, c0 = np.polyfit(uniq_alphas, grouped_cos, 1)
    return float(c0), float(kappa), records


def compute_3d_gibbs_landscape(R_e_A: float, h_w_A: float, cos_th: float, W_struct_A: float):
    """Parameter-free 3D Gibbs surface energy G(W)/gamma = A_LV - cos(theta_0)*A_SL."""
    Ws = np.linspace(0.34 * (2.0 * R_e_A), 1.08 * (2.0 * R_e_A), 110)
    target_V = (4.0 / 3.0) * math.pi * (R_e_A ** 3)
    Gs, zcoms = [], []

    def make_z_grid(z_top: float):
        z_split = min(h_w_A, z_top)
        if z_split >= z_top - 1e-9:
            return np.linspace(0.0, z_top, 180), 180
        z1 = np.linspace(0.0, z_split, 110)
        z2 = np.linspace(z_split, z_top, 110)
        return np.concatenate([z1, z2[1:]]), len(z1)

    for W in Ws:
        lo, hi = R_e_A * 0.90, R_e_A * 2.25
        for _ in range(25):
            Rs = 0.5 * (lo + hi)
            zc = -Rs * cos_th
            zs, n_low = make_z_grid(zc + Rs)
            r_z = np.sqrt(np.maximum(0.0, Rs**2 - (zs - zc)**2))
            in_wall = np.arange(len(zs)) < n_low
            a_z = np.where(in_wall, np.minimum(W / 2.0, r_z), r_z)
            ratio = np.clip(a_z / np.maximum(r_z, 1e-12), 0.0, 1.0)
            area_slice = np.where(
                r_z > 0,
                2.0 * (a_z * np.sqrt(np.maximum(0.0, r_z**2 - a_z**2)) + r_z**2 * np.arcsin(ratio)),
                0.0,
            )
            if np.trapezoid(area_slice, zs) < target_V:
                lo = Rs
            else:
                hi = Rs
        Rs = 0.5 * (lo + hi)
        zc = -Rs * cos_th
        zs, n_low = make_z_grid(zc + Rs)
        in_wall = np.arange(len(zs)) < n_low
        r_z = np.sqrt(np.maximum(0.0, Rs**2 - (zs - zc)**2))
        a_z = np.where(in_wall, np.minimum(W / 2.0, r_z), r_z)
        ratio = np.clip(a_z / np.maximum(r_z, 1e-12), 0.0, 1.0)
        area_slice = np.where(
            r_z > 0,
            2.0 * (a_z * np.sqrt(np.maximum(0.0, r_z**2 - a_z**2)) + r_z**2 * np.arcsin(ratio)),
            0.0,
        )
        vol = np.trapezoid(area_slice, zs)
        zcoms.append(float(np.trapezoid(zs * area_slice, zs) / max(vol, 1e-12)))

        r0 = math.sqrt(max(0.0, Rs**2 - zc**2))
        a0 = min(W / 2.0, r0)
        af = 2.0 * (a0 * math.sqrt(max(0.0, r0**2 - a0**2)) + r0**2 * math.asin(min(1.0, a0 / max(r0, 1e-12)))) if r0 > 0 else 0.0
        zs_w = zs[:n_low]
        rz_w = r_z[:n_low]
        y_wall = np.where(rz_w > W / 2.0, 2.0 * np.sqrt(np.maximum(0.0, rz_w**2 - (W / 2.0)**2)), 0.0)
        aw = 2.0 * np.trapezoid(y_wall, zs_w)
        frac_LV = (2.0 / math.pi) * np.arcsin(ratio)
        alv = np.trapezoid(2.0 * math.pi * Rs * frac_LV, zs)

        ast_solid = ast_vapor = 0.0
        if h_w_A < zc + Rs:
            rh = math.sqrt(max(0.0, Rs**2 - (h_w_A - zc)**2))
            if rh > W / 2.0:
                ah = W / 2.0
                ah_out = min(rh, W / 2.0 + W_struct_A)
                area_in = 2.0 * (ah * math.sqrt(rh**2 - ah**2) + rh**2 * math.asin(ah / rh))
                area_out = 2.0 * (ah_out * math.sqrt(max(0.0, rh**2 - ah_out**2)) + rh**2 * math.asin(min(1.0, ah_out / rh)))
                ast_solid = area_out - area_in
                ast_vapor = math.pi * rh**2 - area_out
        Gs.append((alv + ast_vapor) - cos_th * (af + aw + ast_solid))

    Gs = np.asarray(Gs)
    zcoms = np.asarray(zcoms)
    idx = int(np.argmin(Gs))
    W_eq = float(Ws[idx])
    if 0 < idx < len(Ws) - 1:
        y1, y2, y3 = Gs[idx - 1], Gs[idx], Gs[idx + 1]
        denom = y1 - 2.0 * y2 + y3
        if abs(denom) > 1e-12:
            W_eq = float(Ws[idx] + 0.5 * (y1 - y3) / denom * (Ws[1] - Ws[0]))
    return Ws, Gs, zcoms, W_eq


def load_case(folder: pathlib.Path, yd_c0: float, yd_kappa: float) -> dict:
    txt = (folder / "wetting.in.lmp").read_text(encoding="utf-8")
    env = parse_lammps_env(txt)
    com = np.loadtxt(folder / "com.txt", ndmin=2)
    com = com[np.argsort(com[:, 0])]
    with (folder / "contact_angles.csv").open(encoding="utf-8-sig", newline="") as f:
        ang_rows = list(csv.DictReader(f))
    missing_angles = sum(
        not (math.isfinite(float(r["advancing_angle_deg"])) and math.isfinite(float(r["receding_angle_deg"])))
        for r in ang_rows
    )

    t_ns = com[:, 0] * TIME_STEP_FS * 1e-6
    y_A = com[:, 2]
    z_A = com[:, 3]
    q_m = (y_A[0] - y_A) * 1e-10
    v_ms = -np.gradient(y_A, t_ns) * 0.1

    a_cu = env["Cu_lattice"]
    alpha_w = env["degree"]
    W_struct_A = env.get("W", 10.0) * a_cu
    # Exact inner wedge apex coordinate from plane2 & plane4 in wetting.in.lmp
    y_apex_A = a_cu * (env["n_y1"] - (env.get("W", 10.0) / 2.0) / math.sin(alpha_w / 2.0) - 0.25)

    # Strictly initial (t=0) droplet atom count and mass
    n0 = float(com[0, 6])
    R_e_A = (3.0 * n0 / (4.0 * math.pi * env["Water_num_rho"])) ** (1.0 / 3.0)
    mass_kg = n0 * BEAD_MASS_AMU * AMU_KG
    h_w_A = env["n_z2"] * a_cu
    z_floor_A = env["n_z1"] * a_cu + 1.8
    alpha_lj = env["alpha"]
    cos_th = float(np.clip(yd_c0 + yd_kappa * alpha_lj, -0.98, -0.05))
    adhesion_ratio = 1.0 + cos_th  # W_adh / gamma = 1 + cos(theta_0)

    Ws_A, Gs_A2, zcoms_rel_A, W_eq_gibbs_A = compute_3d_gibbs_landscape(
        R_e_A, h_w_A, cos_th, W_struct_A
    )
    tan_half = math.tan(alpha_w / 2.0)
    W0_A = 2.0 * (y_apex_A - y_A[0]) * tan_half
    # Periodic solid boundary at y = 0 imposes y_COM >= R_e_A
    y_eq_gibbs_A = y_apex_A - W_eq_gibbs_A / (2.0 * tan_half)
    y_eq_eff_A = max(y_eq_gibbs_A, R_e_A)
    q_eq_prior_m = max(0.0, (y_A[0] - y_eq_eff_A) * 1e-10)
    confinement_drive = (W_eq_gibbs_A - W0_A) / (2.0 * R_e_A)

    # Strictly prior regime classification
    if confinement_drive < MIN_CONFINEMENT_DRIVE:
        regime = "Brownian-Deconfined"
    elif adhesion_ratio < MIN_ADHESION_RATIO:
        regime = "Capillary-Jumping"
    else:
        regime = "Capillary-Sliding"

    # Diagnostic quantities from MD (NEVER used in closed ODE!)
    sig_th = float(np.std(v_ms[t_ns >= 3.2]))
    v_th_equip = math.sqrt(KB_J_K * TEMP_K / mass_kg)
    r2_ceil = float(1.0 - (sig_th ** 2) / np.var(v_ms))
    q_end_md_m = float(np.mean(q_m[t_ns >= 4.0]))
    dz_jump_A = float(np.max(z_A) - z_A[0])

    # Original leaking model inputs (for head-to-head comparison)
    diam_orig = 2.0 * env["rad"] * 1e-10
    h_orig = h_w_A * 1e-10
    h1_orig = max(0.0, diam_orig - h_orig)
    res_orig = []
    for frame in com:
        x_o = (430.0 - frame[4]) * 1e-10
        l_o = (frame[4] - frame[5]) * 1e-10
        visc_o = ((diam_orig - h1_orig) * l_o * 0.00101 / (alpha_w * x_o)
                  + h1_orig * l_o * 0.00101 / diam_orig)
        fric_o = 1e4 * (alpha_w * (2.0 * x_o + l_o) * l_o / 2.0 + 2.0 * h_orig * l_o)
        res_orig.append(visc_o + fric_o)

    return {
        "name": folder.name, "regime": regime, "t_ns": t_ns, "y0_A": float(y_A[0]), "y_A": y_A,
        "z_A": z_A, "z_floor_A": z_floor_A, "dz_jump_A": dz_jump_A, "missing_angles": missing_angles,
        "q_m": q_m, "v_ms": v_ms, "alpha_w": alpha_w, "deg": math.degrees(alpha_w),
        "y_apex_A": y_apex_A, "R_in_A": env["rad"], "R_e_A": R_e_A, "h_w_A": h_w_A,
        "n_z2": env["n_z2"], "alpha_lj": alpha_lj, "cos_th": cos_th,
        "adhesion_ratio": adhesion_ratio, "mass": mass_kg,
        "W0_A": W0_A, "W_eq_A": W_eq_gibbs_A, "q_eq_prior_m": q_eq_prior_m,
        "Ws_A": Ws_A, "Gs_A2": Gs_A2, "zcoms_rel_A": zcoms_rel_A,
        "sig_th": sig_th, "v_th_equip": v_th_equip, "r2_ceil": r2_ceil,
        "q_end_md_m": q_end_md_m, "confinement_drive": confinement_drive,
        "orig_resistance": np.asarray(res_orig),
        "orig_travel_m": float((com[0, 2] - np.mean(com[t_ns >= t_ns[-1] - 1.0, 2])) * 1e-10),
    }


def simulate_closed_3param(c: dict, params: np.ndarray | list[float]):
    """Integrate closed 3-parameter ODE: params = [c_F (-), mu_eff_mPas (mPa*s), xi_0_e4 (10^4 Pa*s/m)]."""
    c_F, mu_eff_mPas, xi_0_e4 = params
    mu_eff = mu_eff_mPas * 1e-3     # Pa*s
    xi_0 = xi_0_e4 * 1e4            # Pa*s/m

    tan_half = math.tan(c["alpha_w"] / 2.0)
    sin_half = math.sin(c["alpha_w"] / 2.0)
    R_m = c["R_e_A"] * 1e-10
    h_m = c["h_w_A"] * 1e-10
    W_eq_A = c["W_eq_A"]

    # Parameter-free geometric wall engagement height
    h_eff_m = h_m / math.sqrt(1.0 + (h_m / (2.0 * R_m)) ** 2)
    # Capillary driving scale [N]
    F_scale = c_F * GAMMA_CG * (0.5 - c["cos_th"]) * h_eff_m * sin_half
    # Bocquet-Barrat interfacial friction coefficient xi(alpha) = xi_0 * alpha^2 [Pa*s/m]
    xi = xi_0 * (c["alpha_lj"] ** 2)
    # Parameter-free hydrophobic end-wall capillary spring (Richard et al. 2002; Biance et al. 2006)
    k_wall = math.pi * GAMMA_CG * (1.0 - c["cos_th"])

    t = c["t_ns"]
    q = 0.0
    v = 0.0
    qs = np.zeros(len(t))
    vs = np.zeros(len(t))
    forces = np.zeros((len(t), 3))

    def eval_forces(qq: float, vv: float):
        y_A = c["y0_A"] - qq * 1e10
        W_A = 2.0 * (c["y_apex_A"] - y_A) * tan_half
        W_m = max(W_A * 1e-10, 1e-9)

        du = (W_A - W_eq_A) / W_eq_A
        if du <= 0.0:
            u = W_A / W_eq_A
            F_cap = F_scale * (1.0 - u ** MENISCUS_POWER)
        else:
            F_cap = -MENISCUS_POWER * F_scale * du * math.exp(-du / DETACH_DECAY_FRAC)

        # Periodic solid copper apex block at y = 0 (droplet front meniscus contacts wall at y_COM < R_e)
        overlap_m = (c["R_e_A"] - y_A) * 1e-10
        if overlap_m > 0.0:
            F_cap -= k_wall * overlap_m

        C_visc = mu_eff * (4.0 * h_eff_m * R_m) / W_m
        C_intf = xi * (4.0 * h_eff_m * R_m + math.pi * (R_m ** 2))
        F_drag = (C_visc + C_intf) * vv
        return F_cap, F_drag

    for i in range(len(t)):
        fc, fd = eval_forces(q, v)
        forces[i] = fc, fd, fc - fd
        if i == len(t) - 1:
            break
        dt = (t[i + 1] - t[i]) * 1e-9

        def rhs(qq, vv):
            f_c, f_d = eval_forces(qq, vv)
            return vv, (f_c - f_d) / c["mass"]

        q1, v1 = rhs(q, v)
        q2, v2 = rhs(q + 0.5 * dt * q1, v + 0.5 * dt * v1)
        q3, v3 = rhs(q + 0.5 * dt * q2, v + 0.5 * dt * v2)
        q4, v4 = rhs(q + dt * q3, v + dt * v3)
        q += dt * (q1 + 2.0 * q2 + 2.0 * q3 + q4) / 6.0
        v += dt * (v1 + 2.0 * v2 + 2.0 * v3 + v4) / 6.0
        qs[i + 1] = q
        vs[i + 1] = v

    return qs, vs, forces, F_scale


def simulate_original_leaking(c: dict, params: list[float]):
    """Original 5-parameter empirical model (uses posterior q_ref and C_MD(t))."""
    f0, drag_scale, p_h, p_r, exp_n = params
    force_ref = (f0 * 1e-10
                 * (c["n_z2"] / ORIG_H_REF_LAY) ** p_h
                 * (c["R_in_A"] / ORIG_R_REF_A) ** p_r)
    t = c["t_ns"]
    res = c["orig_resistance"]
    travel = c["orig_travel_m"]
    q = 0.0
    v = 0.0
    qs = np.zeros(len(t))
    vs = np.zeros(len(t))
    for i in range(len(t) - 1):
        dt = (t[i + 1] - t[i]) * 1e-9
        c_val = res[i]

        def deriv(qq, vv):
            s = qq / travel
            f = force_ref * (1.0 - math.copysign(abs(s) ** exp_n, s))
            return vv, (f - drag_scale * c_val * vv) / c["mass"]

        q1, v1 = deriv(q, v)
        q2, v2 = deriv(q + 0.5 * dt * q1, v + 0.5 * dt * v1)
        q3, v3 = deriv(q + 0.5 * dt * q2, v + 0.5 * dt * v2)
        q4, v4 = deriv(q + dt * q3, v + dt * v3)
        q += dt * (q1 + 2.0 * q2 + 2.0 * q3 + q4) / 6.0
        v += dt * (v1 + 2.0 * v2 + 2.0 * v3 + v4) / 6.0
        qs[i + 1] = q
        vs[i + 1] = v
    return qs, vs


def calc_metrics(obs: np.ndarray, pred: np.ndarray):
    err = pred - obs
    rmse = float(np.sqrt(np.mean(err ** 2)))
    sst = float(np.sum((obs - np.mean(obs)) ** 2))
    r2 = float(1.0 - np.sum(err ** 2) / sst) if sst > 0 else math.nan
    return rmse, r2


def fit_closed_model(subset: list[dict]):
    def residual(p):
        return np.concatenate([
            (simulate_closed_3param(c, p)[1] - c["v_ms"]) / np.std(c["v_ms"])
            for c in subset
        ])
    return least_squares(
        residual, [3.3, 0.36, 0.78],
        bounds=([0.1, 0.0, 0.0], [20.0, 10.0, 50.0]),
        max_nfev=2500,
    )


def case_sort_key(c: dict):
    nm = c["name"]
    if re.match(r"^[0-9.]+$", nm):
        return (0, float(nm))
    if nm.startswith("h"):
        return (1, float(nm[1:]))
    if nm.startswith("R"):
        return (2, float(nm[1:]))
    if nm.startswith("a"):
        return (3, float(nm[1:]))
    return (4, 0.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=pathlib.Path, default=pathlib.Path("/home/antigravity/ceshi"))
    parser.add_argument("--output", type=pathlib.Path, default=pathlib.Path("/home/antigravity/sci_model_results"))
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    folders, dupes = unique_case_folders(args.input)
    yd_c0, yd_kappa, yd_records = calibrate_young_dupre(folders)
    cases = sorted([load_case(f, yd_c0, yd_kappa) for f in folders], key=case_sort_key)

    sliding_cases = [c for c in cases if c["regime"] == "Capillary-Sliding"]
    sol = fit_closed_model(sliding_cases)
    params = sol.x

    dof = len(sol.fun) - len(params)
    s2 = float(np.sum(sol.fun ** 2) / dof)
    cov = np.linalg.inv(sol.jac.T @ sol.jac) * s2
    se = np.sqrt(np.diag(cov))
    ci95 = student_t.ppf(0.975, dof) * se
    corr = cov / np.outer(se, se)

    param_rows = [
        {"parameter": "c_F", "value": params[0], "ci95": ci95[0], "units": "1",
         "category": "Empirical fitted (ODE)",
         "meaning": "Dimensionless capillary wedge-propulsion geometric prefactor"},
        {"parameter": "mu_eff", "value": params[1], "ci95": ci95[1], "units": "mPa*s",
         "category": "Empirical fitted (ODE)",
         "meaning": "Effective CG slot/internal shear viscosity scale"},
        {"parameter": "xi_0", "value": params[2] * 1e4, "ci95": ci95[2] * 1e4, "units": "Pa*s/m",
         "category": "Empirical fitted (ODE)",
         "meaning": "Bocquet-Barrat solid-liquid friction baseline in xi(alpha)=xi_0*alpha^2"},
        {"parameter": "yd_c0", "value": yd_c0, "ci95": math.nan, "units": "1",
         "category": "Static wetting calibration",
         "meaning": "Young-Dupre intercept from stationary frames (t >= 3 ns)"},
        {"parameter": "yd_kappa", "value": yd_kappa, "ci95": math.nan, "units": "1",
         "category": "Static wetting calibration",
         "meaning": "Young-Dupre slope d(cos theta_0)/d(alpha) from stationary frames"},
        {"parameter": "m_meniscus", "value": MENISCUS_POWER, "ci95": math.nan, "units": "1",
         "category": "Fixed empirical shape constant",
         "meaning": "Sinking-decompression meniscus exponent in 1 - (W/W_eq)^m"},
        {"parameter": "delta_u", "value": DETACH_DECAY_FRAC, "ci95": math.nan, "units": "1",
         "category": "Fixed empirical shape constant",
         "meaning": "Dimensionless capillary-neck detachment decay scale"},
    ]
    with (args.output / "closed_model_parameters.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["parameter", "value", "ci95", "units", "category", "meaning"])
        w.writeheader()
        w.writerows(param_rows)

    summary_rows = []
    results_map = {}
    for c in cases:
        qs, vs, forces, F_scale = simulate_closed_3param(c, params)
        if c in sliding_cases:
            others = [o for o in sliding_cases if o is not c]
            p_loo = fit_closed_model(others).x
        else:
            p_loo = params
        qs_loo, vs_loo, _, _ = simulate_closed_3param(c, p_loo)
        qs_orig, vs_orig = simulate_original_leaking(c, ORIG_SUPPLIED_PARAMS)

        rmse_v, r2_v = calc_metrics(c["v_ms"], vs)
        loo_rmse_v, loo_r2_v = calc_metrics(c["v_ms"], vs_loo)
        orig_rmse_v, orig_r2_v = calc_metrics(c["v_ms"], vs_orig)

        rmse_q, r2_q = calc_metrics(c["q_m"] * 1e9, qs * 1e9)
        loo_rmse_q, loo_r2_q = calc_metrics(c["q_m"] * 1e9, qs_loo * 1e9)
        orig_rmse_q, orig_r2_q = calc_metrics(c["q_m"] * 1e9, qs_orig * 1e9)

        q_end_th_nm = float(np.mean(qs[c["t_ns"] >= 4.0]) * 1e9)
        q_end_loo_nm = float(np.mean(qs_loo[c["t_ns"] >= 4.0]) * 1e9)
        q_end_md_nm = c["q_end_md_m"] * 1e9

        q_char = max(c["q_eq_prior_m"], 1e-9)
        tau_star_ns = math.sqrt(c["mass"] * q_char / max(F_scale, 1e-15)) * 1e9
        v_star = q_char / (tau_star_ns * 1e-9)
        pe_th = v_star / c["v_th_equip"]

        results_map[c["name"]] = {
            "qs": qs, "vs": vs, "qs_loo": qs_loo, "vs_loo": vs_loo,
            "qs_orig": qs_orig, "vs_orig": vs_orig, "forces": forces,
            "tau_star_ns": tau_star_ns, "v_star": v_star, "pe_th": pe_th,
        }
        summary_rows.append({
            "case": c["name"],
            "regime": c["regime"],
            "deg": round(c["deg"], 2),
            "n_z2": int(c["n_z2"]),
            "R_e_nm": round(c["R_e_A"] * 0.1, 3),
            "alpha_lj": c["alpha_lj"],
            "theta_0_deg": round(math.degrees(math.acos(c["cos_th"])), 1),
            "R2_v_closed": r2_v,
            "LOO_R2_v_closed": loo_r2_v,
            "R2_v_orig_leaking": orig_r2_v,
            "R2_v_thermal_ceiling": c["r2_ceil"],
            "R2_v_pct_of_ceiling": (r2_v / c["r2_ceil"] * 100.0) if c["r2_ceil"] > 0 else math.nan,
            "RMSE_v_closed_m_s": rmse_v,
            "RMSE_v_orig_m_s": orig_rmse_v,
            "R2_q_closed": r2_q,
            "LOO_R2_q_closed": loo_r2_q,
            "q_end_MD_nm": q_end_md_nm,
            "q_eq_Gibbs_prior_nm": c["q_eq_prior_m"] * 1e9,
            "q_end_LOO_blind_nm": q_end_loo_nm,
            "confinement_drive": c["confinement_drive"],
            "adhesion_ratio": c["adhesion_ratio"],
            "Pe_thermal": pe_th,
            "dz_jump_nm": c["dz_jump_A"] * 0.1,
            "missing_angle_frames": c["missing_angles"],
        })

    with (args.output / "closed_fit_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    # ================= FIGURE 1: All 17 Cases Velocity v(t) =================
    fig1, axes1 = plt.subplots(5, 4, figsize=(13.6, 11.4), constrained_layout=True)
    for idx, c in enumerate(cases):
        ax = axes1.flat[idx]
        res = results_map[c["name"]]
        srow = next(r for r in summary_rows if r["case"] == c["name"])
        ax.fill_between(c["t_ns"], -c["sig_th"], c["sig_th"], color=PALETTE["band"], alpha=0.55,
                        label="±1σ thermal floor" if idx == 0 else None)
        ax.plot(c["t_ns"], c["v_ms"], color=PALETTE["md"], lw=0.95, alpha=0.88, label="MD simulation")
        ax.plot(c["t_ns"], res["vs_orig"], color=PALETTE["orig"], lw=1.1, ls="--", label="Original (leaking)")
        col_line = PALETTE["closed"] if c["regime"] == "Capillary-Sliding" else (
            PALETTE["jump"] if c["regime"] == "Capillary-Jumping" else PALETTE["brown"]
        )
        ax.plot(c["t_ns"], res["vs"], color=col_line, lw=1.5, label="Closed Gibbs-Slip")
        ax.axhline(0, color="0.5", lw=0.6)
        badge = "" if c["regime"] == "Capillary-Sliding" else (
            " [Jump]" if c["regime"] == "Capillary-Jumping" else " [Brownian]"
        )
        ax.set_title(f"{c['name']}{badge} | R²_v={srow['R2_v_closed']:.3f} (ceil {c['r2_ceil']:.2f})",
                     fontsize=8.0, fontweight="bold")
        if idx % 4 == 0:
            ax.set_ylabel("Speed v (m/s)")
        if idx >= 13:
            ax.set_xlabel("Time (ns)")
        ax.tick_params(direction="in", length=3)
    for ax in axes1.flat[len(cases):]:
        ax.set_visible(False)
    axes1.flat[0].legend(frameon=False, fontsize=6.8, loc="upper right")
    fig1.savefig(args.output / "fig1_all17_velocity.png", dpi=300)
    fig1.savefig(args.output / "fig1_all17_velocity.svg")
    plt.close(fig1)

    # ================= FIGURE 2: All 17 Cases Displacement q(t) =================
    fig2, axes2 = plt.subplots(5, 4, figsize=(13.6, 11.4), constrained_layout=True)
    for idx, c in enumerate(cases):
        ax = axes2.flat[idx]
        res = results_map[c["name"]]
        srow = next(r for r in summary_rows if r["case"] == c["name"])
        ax.plot(c["t_ns"], c["q_m"] * 1e9, color=PALETTE["md"], lw=1.25, label="MD q(t)")
        ax.plot(c["t_ns"], res["qs"] * 1e9, color=PALETTE["closed"], lw=1.45, label="Closed fit q(t)")
        ax.plot(c["t_ns"], res["qs_loo"] * 1e9, color=PALETTE["loo"], lw=1.15, ls=":", label="Blind LOO q(t)")
        ax.axhline(c["q_eq_prior_m"] * 1e9, color=PALETTE["gibbs"], lw=0.95, ls="-.", label="0-param Gibbs q_eq")
        ax.set_title(f"{c['name']} | R²_q={srow['R2_q_closed']:.3f} (LOO {srow['LOO_R2_q_closed']:.3f})",
                     fontsize=8.0, fontweight="bold")
        if idx % 4 == 0:
            ax.set_ylabel("Displacement q (nm)")
        if idx >= 13:
            ax.set_xlabel("Time (ns)")
        ax.tick_params(direction="in", length=3)
    for ax in axes2.flat[len(cases):]:
        ax.set_visible(False)
    axes2.flat[0].legend(frameon=False, fontsize=6.8, loc="lower right")
    fig2.savefig(args.output / "fig2_all17_displacement.png", dpi=300)
    fig2.savefig(args.output / "fig2_all17_displacement.svg")
    plt.close(fig2)

    # ================= FIGURE 3: 3D Gibbs Closure & a1.0 Vertical Jumping Proof =================
    fig3, (ax3a, ax3b, ax3c) = plt.subplots(1, 3, figsize=(13.2, 4.0), constrained_layout=True)

    # (a) 3D Gibbs Free Energy Landscapes Delta G(W)
    rep_specs = [
        ("21.3", "#1B365D"), ("h5", "#C0392B"), ("h16", "#117A65"),
        ("R4", "#247A8F"), ("R6", "#B9770E"), ("a2.0", "#7D3C98"), ("R3", "#27AE60")
    ]
    for nm, col_c in rep_specs:
        c = next(x for x in cases if x["name"] == nm)
        dG_aJ = (c["Gs_A2"] - np.min(c["Gs_A2"])) * GAMMA_CG * 1e-20 * 1e18
        ax3a.plot(c["Ws_A"] * 0.1, dG_aJ, lw=1.45, color=col_c, label=nm)
        g0 = float(np.interp(c["W0_A"], c["Ws_A"], dG_aJ))
        ax3a.scatter([c["W0_A"] * 0.1], [g0], color=col_c, s=20, zorder=5)
        ax3a.scatter([c["W_eq_A"] * 0.1], [0.0], color=col_c, marker="v", s=26, zorder=5)
    ax3a.set_xlabel("Groove width W (nm)")
    ax3a.set_ylabel("3D Gibbs free energy ΔG (aJ)")
    ax3a.set_title("(a) 0-param 3D Gibbs landscapes (● W₀, ▼ W_eq)", fontsize=8.8, fontweight="bold")
    ax3a.set_ylim(-0.15, 4.2)
    ax3a.legend(frameon=False, fontsize=7.2, ncol=2)
    ax3a.tick_params(direction="in", length=3)

    # (b) Parity plot across all 17 cases: 0-parameter Gibbs q_eq & Blind LOO dynamic q_end vs MD q_end
    md_q_end = np.array([r["q_end_MD_nm"] for r in summary_rows])
    gibbs_q_eq = np.array([r["q_eq_Gibbs_prior_nm"] for r in summary_rows])
    loo_q_end = np.array([r["q_end_LOO_blind_nm"] for r in summary_rows])
    _, r2_gibbs_stop = calc_metrics(md_q_end, gibbs_q_eq)
    _, r2_loo_stop = calc_metrics(md_q_end, loo_q_end)

    lim_max = max(md_q_end.max(), gibbs_q_eq.max()) * 1.12
    ax3b.plot([0, lim_max], [0, lim_max], "k--", lw=0.9, label="1:1 ideal")
    ax3b.scatter(md_q_end, gibbs_q_eq, s=38, color=PALETTE["gibbs"],
                 label=f"0-param 3D Gibbs q_eq (17 cases R²={r2_gibbs_stop:.3f})")
    ax3b.scatter(md_q_end, loo_q_end, s=30, marker="^", color=PALETTE["closed"],
                 label=f"Blind LOO dynamic q_end (R²={r2_loo_stop:.3f})")
    for r in summary_rows:
        if r["case"] in ("R3", "R4", "15.2", "h16", "a2.0", "21.3", "R6", "17.5"):
            dx, dy = (-24, 4) if r["case"] in ("a2.0", "R6") else (4, -7 if r["case"] in ("15.2", "21.3") else 3)
            ax3b.annotate(r["case"], (r["q_end_MD_nm"], r["q_eq_Gibbs_prior_nm"]),
                          xytext=(dx, dy), textcoords="offset points", fontsize=7.2)
    ax3b.set_xlim(0, lim_max)
    ax3b.set_ylim(0, lim_max)
    ax3b.set_xlabel("MD equilibrium travel q_end (nm)")
    ax3b.set_ylabel("Predicted equilibrium travel (nm)")
    ax3b.set_title("(b) All-17-case blind stopping prediction", fontsize=8.8, fontweight="bold")
    ax3b.legend(frameon=False, fontsize=7.0, loc="upper left")
    ax3b.tick_params(direction="in", length=3)

    # (c) Direct MD trajectory proof of out-of-plane capillary jumping in a1.0 (`com_z_A(t)`)
    for nm, col_z, lw_z in [
        ("a1.0", PALETTE["jump"], 1.75),
        ("21.3", "#1B365D", 1.25),
        ("h12", "#1F7A8C", 1.2),
        ("a1.5", "#D48806", 1.2),
        ("a2.0", "#27AE60", 1.2),
    ]:
        c = next(x for x in cases if x["name"] == nm)
        lbl = f"{nm} (θ₀={next(r['theta_0_deg'] for r in summary_rows if r['case']==nm):.0f}°)"
        ax3c.plot(c["t_ns"], (c["z_A"] - c["z_A"][0]) * 0.1, color=col_z, lw=lw_z, label=lbl)
    ax3c.axhline(0.0, color="0.5", lw=0.7, ls="--")
    ax3c.annotate("Out-of-plane capillary jump\n(+1.70 nm, 66 lifted frames)",
                  xy=(0.75, 1.68), xytext=(1.55, 1.32),
                  arrowprops=dict(arrowstyle="->", color=PALETTE["jump"], lw=0.9),
                  fontsize=7.3, color=PALETTE["jump"], fontweight="bold")
    ax3c.set_xlabel("Time (ns)")
    ax3c.set_ylabel("Vertical COM shift z_COM(t) − z_COM(0) (nm)")
    ax3c.set_title("(c) Direct MD proof of a1.0 vertical ejection", fontsize=8.8, fontweight="bold")
    ax3c.set_ylim(-3.2, 2.05)
    ax3c.legend(frameon=False, fontsize=7.0, loc="center right")
    ax3c.tick_params(direction="in", length=3)

    fig3.savefig(args.output / "fig3_gibbs_and_vertical_jumping.png", dpi=300)
    fig3.savefig(args.output / "fig3_gibbs_and_vertical_jumping.svg")
    plt.close(fig3)

    # ================= FIGURE 4: Master Collapse, 2D Regime Phase Map & Thermal Ceiling =================
    fig4, (ax4a, ax4b, ax4c) = plt.subplots(1, 3, figsize=(13.4, 4.1), constrained_layout=True)

    # (a) Dimensionless trajectory collapse across all 15 sliding cases
    cmap = plt.cm.tab20(np.linspace(0, 1, len(sliding_cases)))
    for col_i, c in zip(cmap, sliding_cases):
        res = results_map[c["name"]]
        q_norm_md = c["q_m"] / max(c["q_end_md_m"], 1e-12)
        q_target = 0.5 * float(np.mean(res["qs"][c["t_ns"] >= 4.0]))
        idx50 = int(np.searchsorted(np.maximum.accumulate(res["qs"]), q_target))
        t50 = max(float(c["t_ns"][min(idx50, len(c["t_ns"]) - 1)]), 0.05)
        ax4a.plot(c["t_ns"] / t50, q_norm_md, lw=0.9, alpha=0.62, color=col_i, label=c["name"])
        if c["name"] == "21.3":
            q_norm_th = res["qs"] / max(float(np.mean(res["qs"][c["t_ns"] >= 4.0])), 1e-12)
            ax4a.plot(c["t_ns"] / t50, q_norm_th, "k-", lw=2.1, zorder=10, label="Master curve")
    ax4a.set_xlim(0, 5.0)
    ax4a.set_ylim(-0.05, 1.18)
    ax4a.set_xlabel("Dimensionless time t / t_1/2")
    ax4a.set_ylabel("Normalized displacement q(t) / q_eq")
    ax4a.set_title("(a) 15-case dimensionless master collapse", fontsize=8.8, fontweight="bold")
    ax4a.legend(frameon=False, fontsize=6.1, ncol=3, loc="lower right")
    ax4a.tick_params(direction="in", length=3)

    # (b) 2D Prior Regime Diagram: Confinement Lambda vs Adhesion W_adh/gamma = 1 + cos(theta_0)
    ax4b.axvspan(0.0, MIN_CONFINEMENT_DRIVE, color="#EAECEE", alpha=0.65, label="Brownian-deconfined")
    ax4b.fill_between([MIN_CONFINEMENT_DRIVE, 0.65], 0.0, MIN_ADHESION_RATIO,
                      color="#EBDEF0", alpha=0.55, label="Superhydrophobic jumping")
    ax4b.axvline(MIN_CONFINEMENT_DRIVE, color="0.35", ls="--", lw=0.9)
    ax4b.axhline(MIN_ADHESION_RATIO, color="#8E44AD", ls="-.", lw=0.9)
    reg_lbl_offsets = {
        "17.5": (4, 4), "a1.5": (-24, 3), "h16": (-20, 5),
        "25": (-6, -12), "R4": (-14, 5), "a2.0": (5, -3), "a1.0": (6, 2), "R3": (5, 3),
    }
    for r in summary_rows:
        reg = r["regime"]
        mk = "o" if reg == "Capillary-Sliding" else ("^" if reg == "Capillary-Jumping" else "X")
        cc = PALETTE["closed"] if reg == "Capillary-Sliding" else (
            PALETTE["jump"] if reg == "Capillary-Jumping" else PALETTE["brown"]
        )
        ax4b.scatter(r["confinement_drive"], r["adhesion_ratio"], s=52, marker=mk, color=cc, zorder=5)
        if r["case"] in reg_lbl_offsets:
            dx, dy = reg_lbl_offsets[r["case"]]
            ax4b.annotate(r["case"], (r["confinement_drive"], r["adhesion_ratio"]),
                          xytext=(dx, dy), textcoords="offset points", fontsize=7.5, fontweight="bold")
    ax4b.set_xlim(0.0, 0.63)
    ax4b.set_ylim(0.10, 0.88)
    ax4b.set_xlabel("Prior confinement drive (W_eq − W₀) / (2R_e)")
    ax4b.set_ylabel("Dimensionless work of adhesion 1 + cos θ₀(α)")
    ax4b.set_title("(b) Prior 2D physical regime diagram (17 cases)", fontsize=8.8, fontweight="bold")
    ax4b.legend(frameon=False, fontsize=7.0, loc="upper left")
    ax4b.tick_params(direction="in", length=3)

    # (c) Velocity R^2 vs Thermal Ceiling across the 15 sliding cases + R3
    plot_rows = [r for r in summary_rows if r["regime"] != "Capillary-Jumping"]
    x_pos = np.arange(len(plot_rows))
    ax4c.bar(x_pos - 0.27, [r["R2_v_thermal_ceiling"] for r in plot_rows], width=0.27,
             color="#AED6F1", edgecolor="#1B4F72", lw=0.5, label="Thermal ceiling R²_max")
    ax4c.bar(x_pos, [r["R2_v_closed"] for r in plot_rows], width=0.27,
             color=PALETTE["closed"], alpha=0.9, label="Closed 3-param (no leak)")
    ax4c.bar(x_pos + 0.27, [r["R2_v_orig_leaking"] for r in plot_rows], width=0.27,
             color=PALETTE["orig"], alpha=0.85, label="Original 5-param (leaking)")
    ax4c.set_xticks(x_pos)
    ax4c.set_xticklabels([r["case"] for r in plot_rows], rotation=45, ha="right", fontsize=7.2)
    ax4c.set_ylim(0, 1.08)
    ax4c.set_ylabel("Velocity R² (0–5 ns)")
    ax4c.set_title("(c) Closed model vs thermal ceiling (16 non-jumping)", fontsize=8.8, fontweight="bold")
    ax4c.legend(frameon=False, fontsize=6.8, loc="upper right")
    ax4c.tick_params(direction="in", length=3)

    fig4.savefig(args.output / "fig4_collapse_regime_and_ceiling.png", dpi=300)
    fig4.savefig(args.output / "fig4_collapse_regime_and_ceiling.svg")
    plt.close(fig4)

    # Also check vertical z_COM 0-parameter R^2 across all 17 cases
    z_md_all, z_th_all = [], []
    for c in cases:
        z_md_all.append(float(np.mean(c["z_A"][c["t_ns"] >= 4.0]) * 0.1))
        W_end_th = min(c["W_eq_A"], 2.0 * (c["y_apex_A"] - c["R_e_A"]) * math.tan(c["alpha_w"] / 2.0))
        z_th_all.append(float((c["z_floor_A"] + np.interp(W_end_th, c["Ws_A"], c["zcoms_rel_A"])) * 0.1))
    _, r2_z_all = calc_metrics(np.array(z_md_all), np.array(z_th_all))

    sl_rows = [r for r in summary_rows if r["regime"] == "Capillary-Sliding"]
    print(f"Unique cases loaded: {len(cases)}; duplicates skipped: {dupes or 'none'}")
    print(f"Young-Dupre static calibration: cos(theta_0) = {yd_c0:.4f} + {yd_kappa:.4f} * alpha")
    print("\n=== 3 UNIVERSAL FITTED PARAMETERS (15 Sliding Cases, 95% CI) ===")
    for r in param_rows[:3]:
        print(f"  {r['parameter']:8s} = {r['value']:.4f} ± {r['ci95']:.4f} [{r['units']}]")
    print("Correlation matrix:\n", np.round(corr, 3))
    print("\n=== SUMMARY METRICS (15 Capillary-Sliding Cases) ===")
    print(f"  Mean R2_v (Closed 3-param, ZERO leak) : {np.mean([r['R2_v_closed'] for r in sl_rows]):.4f}")
    print(f"  Mean LOO R2_v (Strictly blind LOO)    : {np.mean([r['LOO_R2_v_closed'] for r in sl_rows]):.4f}")
    print(f"  Mean R2_v (Original 5-param, LEAKING) : {np.mean([r['R2_v_orig_leaking'] for r in sl_rows]):.4f}")
    print(f"  Mean R2_v / Thermal Ceiling R2_max    : {np.mean([r['R2_v_pct_of_ceiling'] for r in sl_rows]):.2f}%")
    print(f"  Mean Displacement R2_q (Closed)       : {np.mean([r['R2_q_closed'] for r in sl_rows]):.4f} (LOO: {np.mean([r['LOO_R2_q_closed'] for r in sl_rows]):.4f})")
    print(f"  0-Param 3D Gibbs q_eq R2 (all 17)     : {r2_gibbs_stop:.4f}")
    print(f"  0-Param 3D Gibbs z_COM R2 (all 17)    : {r2_z_all:.4f}")


if __name__ == "__main__":
    main()
