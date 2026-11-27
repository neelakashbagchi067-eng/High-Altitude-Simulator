"""
SIH-4 High-Altitude Anti-Drone Management System
Interactive Multi-Physics & Tactical Engagement Digital Twin (Streamlit App)
=============================================================================
Integrates all team subsystem models into one interactive web application:
  1. 5-Node Coupled Thermal Transient Solver (RK4):
       - RF Power Amplifier, Processor/SoC, Power Electronics, Gimbal Drive + Al 6061-T6 Enclosure Skin
  2. Diurnal Site Profiles & ISA Atmosphere (0–11,000 m):
       - HAA Summer (4,500 m), HAA Winter (4,500 m), Leh Winter (3,500 m), or Custom Altitude/Ambient
  3. Altitude-Degraded Convection & Proportional Cooling:
       - Churchill-Chu natural convection, wind flat-plate convection, Dittus-Boelter fan duct flow
  4. Thermo-Elastic Gimbal Pointing Drift (Al 6061 vs CFRP) & Sub-Zero Polymer Cable Torque
  5. Aerodynamic Wind Drag, Enclosure Differential Pressure (ΔP), & Wall Biot Number Check
  6. Paschen's Law High-Altitude Arc Breakdown Voltage (Vb) & IEC Clearance Factor (ka)
  7. Live Tactical Anti-Drone Engagement Simulator:
       - Probabilistic HAP/Ground Radar, Alpha-Beta Track Filter & Proportional-Navigation Interceptors
  8. Dynamic Movable Diagrams, Real-Time Play Mode, & One-Click Presentation GIF Export

Run locally:
    streamlit run sih4_interactive_streamlit_app.py
"""

from __future__ import annotations

import os
import tempfile
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle, Wedge
import numpy as np
import pandas as pd
import streamlit as st

# ==============================================================================
# 1. PAGE CONFIG & DARK AEROSPACE STYLING
# ==============================================================================
st.set_page_config(
    page_title="SIH-4 Anti-Drone Digital Twin",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.2rem;
            padding-bottom: 2.0rem;
            max-width: 1440px;
        }
        .hero-banner {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #0c4a6e 100%);
            border: 1px solid rgba(56, 189, 248, 0.35);
            border-radius: 14px;
            padding: 1.1rem 1.5rem;
            margin-bottom: 1.0rem;
            box-shadow: 0 8px 24px rgba(2, 6, 23, 0.35);
        }
        .hero-title {
            color: #38bdf8;
            font-size: 1.55rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
            letter-spacing: -0.01em;
        }
        .hero-sub {
            color: #cbd5e1;
            font-size: 0.92rem;
            margin: 0;
        }
        [data-testid="stMetric"] {
            background: rgba(15, 23, 42, 0.72);
            border: 1px solid rgba(56, 189, 248, 0.22);
            border-radius: 10px;
            padding: 0.65rem 0.9rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# 2. PHYSICAL CONSTANTS & REFERENCE DATA
# ==============================================================================
G = 9.80665             # m/s^2
R_AIR = 287.05          # J/(kg·K)
SIGMA = 5.670374e-8     # W/(m^2·K^4)
CP_AIR = 1006.0         # J/(kg·K)
T0_ISA = 288.15         # K
P0_ISA = 101325.0       # Pa
LAPSE = 0.0065          # K/m

PASCHEN_A = 112.5       # (Pa·m)^-1
PASCHEN_B = 2737.5      # V/(Pa·m)
GAMMA_SE = 0.01

AL6061_K = 154.37       # W/(m·K) NIST reference at 293 K
AL6061_RHO = 2700.0     # kg/m^3

NODES = ["RF Power Amp", "Processor / SoC", "Power Electronics", "Gimbal Drive"]
NODE_COLORS = ["#ef4444", "#f97316", "#eab308", "#22c55e"]

SITE_PROFILES = {
    "HAA Summer (4,500 m)": ("environment_profile_HAA_summer.csv", 4500.0),
    "HAA Winter (4,500 m)": ("environment_profile_HAA_winter.csv", 4500.0),
    "Leh Winter (3,500 m)": ("environment_profile_Leh_winter.csv", 3500.0),
    "Custom Altitude & Environment": (None, 4500.0),
}


# ==============================================================================
# 3. MULTI-PHYSICS EQUATIONS (ATMOSPHERE, CONVECTION, PASCHEN, STRUCTURAL)
# ==============================================================================
def isa_atmosphere(h_m: float | np.ndarray) -> tuple[Any, Any, Any]:
    """ISA tropospheric model (0–11,000 m): returns T_amb [°C], P [Pa], rho [kg/m^3]."""
    h = np.clip(h_m, 0.0, 11000.0)
    T_k = T0_ISA - LAPSE * h
    P_pa = P0_ISA * (T_k / T0_ISA) ** (G / (R_AIR * LAPSE))
    rho = P_pa / (R_AIR * T_k)
    return T_k - 273.15, P_pa, rho


def air_properties(T_k: float, P_pa: float) -> dict[str, float]:
    """Sutherland viscosity/conductivity + ideal-gas density at film temperature."""
    T_k = max(float(T_k), 150.0)
    mu = 1.716e-5 * (T_k / 273.15) ** 1.5 * (273.15 + 110.4) / (T_k + 110.4)
    k = 0.0241 * (T_k / 273.15) ** 1.5 * (273.15 + 194.0) / (T_k + 194.0)
    rho = P_pa / (R_AIR * T_k)
    nu = mu / rho
    alpha = k / (rho * CP_AIR)
    Pr = mu * CP_AIR / k
    return {"rho": rho, "mu": mu, "k": k, "nu": nu, "alpha": alpha, "Pr": Pr, "beta": 1.0 / T_k}


def compute_convection(
    T_skin_c: float,
    T_amb_c: float,
    P_pa: float,
    U_wind: float,
    L_wall: float,
    fan_duty: float,
    V_fan_max_ls: float,
    D_h: float = 0.010,
    A_flow: float = 0.004,
) -> tuple[float, float, float, float, float]:
    """Return (h_total, h_nat, h_wind, h_fan, mdot_fan_kg_s)."""
    T_film_k = 0.5 * (T_skin_c + T_amb_c) + 273.15
    p = air_properties(T_film_k, P_pa)
    dT = max(abs(T_skin_c - T_amb_c), 0.1)

    # 1. Natural convection (Churchill-Chu vertical plate)
    Ra = G * p["beta"] * dT * (L_wall ** 3) / (p["nu"] * p["alpha"])
    Nu_nat = (0.825 + 0.387 * (Ra ** (1.0 / 6.0)) / ((1.0 + (0.492 / p["Pr"]) ** (9.0 / 16.0)) ** (8.0 / 27.0))) ** 2
    h_nat = Nu_nat * p["k"] / L_wall

    # 2. Wind forced convection (flat plate)
    Re_w = max(U_wind, 0.05) * L_wall / p["nu"]
    if Re_w < 5e5:
        Nu_w = 0.664 * (Re_w ** 0.5) * (p["Pr"] ** (1.0 / 3.0))
    else:
        Nu_w = (0.037 * (Re_w ** 0.8) - 871.0) * (p["Pr"] ** (1.0 / 3.0))
    h_wind = Nu_w * p["k"] / L_wall

    # 3. Fan-driven fin-channel convection (Dittus-Boelter / laminar blend)
    Vdot = (V_fan_max_ls / 1000.0) * fan_duty
    if Vdot > 1e-6:
        V_duct = Vdot / A_flow
        Re_d = V_duct * D_h / p["nu"]
        if Re_d < 2300.0:
            Nu_d = 3.66
        elif Re_d < 10000.0:
            Nu_t = 0.023 * (1e4 ** 0.8) * (p["Pr"] ** 0.4)
            Nu_d = 3.66 + (Re_d - 2300.0) / 7700.0 * (Nu_t - 3.66)
        else:
            Nu_d = 0.023 * (Re_d ** 0.8) * (p["Pr"] ** 0.4)
        h_fan = 0.45 * (Nu_d * p["k"] / D_h)
    else:
        h_fan = 0.0

    h_total = (h_nat ** 3 + h_wind ** 3) ** (1.0 / 3.0) + h_fan
    mdot = p["rho"] * Vdot
    return h_total, h_nat, h_wind, h_fan, mdot


def paschen_metrics(P_pa: float | np.ndarray, d_gap_mm: float) -> tuple[Any, Any, Any]:
    """Compute breakdown voltage Vb [kV], % drop vs sea level, and IEC clearance factor ka."""
    d_m = max(d_gap_mm, 0.05) / 1000.0
    denom_sea = np.log(PASCHEN_A * P0_ISA * d_m) - np.log(np.log(1.0 + 1.0 / GAMMA_SE))
    vb_sea = (PASCHEN_B * P0_ISA * d_m) / max(float(denom_sea), 0.15)

    denom_alt = np.log(np.maximum(PASCHEN_A * P_pa * d_m, 1.05)) - np.log(np.log(1.0 + 1.0 / GAMMA_SE))
    vb_alt = (PASCHEN_B * P_pa * d_m) / np.maximum(denom_alt, 0.15)
    drop_pct = ((vb_sea - vb_alt) / vb_sea) * 100.0
    ka = P0_ISA / P_pa
    return vb_alt / 1000.0, drop_pct, ka


def build_environment_dataframe(
    site_name: str,
    custom_alt_m: float,
    custom_tamb_c: float,
    custom_diurnal_swing_c: float,
    custom_wind_ms: float,
    custom_peak_solar_wm2: float,
) -> tuple[pd.DataFrame, float]:
    """Load site CSV if available or generate matching 24-hr diurnal profile."""
    csv_file, default_alt = SITE_PROFILES[site_name]
    if csv_file and os.path.exists(csv_file):
        df = pd.read_csv(csv_file)
        return df, default_alt

    alt_m = custom_alt_m if site_name == "Custom Altitude & Environment" else default_alt
    t_hr = np.linspace(0.0, 24.0, 97)
    _, P_pa, _ = isa_atmosphere(alt_m)

    if site_name == "HAA Summer (4,500 m)":
        T_mean, T_amp, sky_offset, U_mean, Gh_peak = 10.0, 10.0, 22.0, 6.0, 1045.0
    elif site_name == "HAA Winter (4,500 m)":
        T_mean, T_amp, sky_offset, U_mean, Gh_peak = -22.5, 12.5, 32.0, 8.0, 617.0
    elif site_name == "Leh Winter (3,500 m)":
        T_mean, T_amp, sky_offset, U_mean, Gh_peak = -7.5, 7.5, 26.5, 4.0, 625.0
    else:
        T_mean = custom_tamb_c
        T_amp = custom_diurnal_swing_c
        sky_offset = 25.0
        U_mean = custom_wind_ms
        Gh_peak = custom_peak_solar_wm2

    T_amb = T_mean - T_amp * np.cos(2.0 * np.pi * (t_hr - 7.0) / 24.0)
    T_sky = T_amb - sky_offset
    solar_arc = np.clip(np.sin(np.pi * (t_hr - 5.0) / 14.0), 0.0, None)
    Gh = Gh_peak * (solar_arc ** 1.3)
    U = np.maximum(0.2, U_mean + 0.35 * U_mean * np.sin(2.0 * np.pi * (t_hr - 10.0) / 24.0))
    rho = P_pa / (R_AIR * (T_amb + 273.15))

    df = pd.DataFrame({
        "t": t_hr,
        "T_amb_C": T_amb,
        "T_sky_C": T_sky,
        "Gh": Gh,
        "p": np.full_like(t_hr, P_pa),
        "rho": rho,
        "U": U,
    })
    return df, alt_m


@st.cache_data(show_spinner=False)
def run_coupled_24h_simulation(params: dict[str, Any]) -> dict[str, np.ndarray]:
    """Integrate the 5-node RK4 transient thermal network + coupled mechanical/electrical metrics."""
    df, alt_m = build_environment_dataframe(
        params["site_name"],
        params["altitude_m"],
        params["custom_tamb_c"],
        params["diurnal_swing_c"],
        params["wind_speed_ms"],
        params["peak_solar_wm2"],
    )

    t_hr = df["t"].to_numpy()
    dt_sub = 15.0  # 15 s RK4 step over 24 h
    t_fine = np.arange(0.0, 24.0 * 3600.0 + dt_sub, dt_sub)
    t_fine_hr = t_fine / 3600.0

    T_amb_f = np.interp(t_fine_hr, t_hr, df["T_amb_C"].to_numpy())
    T_sky_f = np.interp(t_fine_hr, t_hr, df["T_sky_C"].to_numpy())
    Gh_f = np.interp(t_fine_hr, t_hr, df["Gh"].to_numpy())
    P_f = np.interp(t_fine_hr, t_hr, df["p"].to_numpy())
    U_f = np.interp(t_fine_hr, t_hr, df["U"].to_numpy())

    # Apply user scale overrides for wind & solar on preset profiles if modified
    if params["site_name"] != "Custom Altitude & Environment":
        U_f = U_f * params["wind_multiplier"]
        Gh_f = Gh_f * params["solar_multiplier"]

    rho_f = P_f / (R_AIR * (T_amb_f + 273.15))

    Q_gen = np.array([
        params["q_rf_w"],
        params["q_soc_w"],
        params["q_pwr_w"],
        params["q_gimbal_w"],
    ])
    C_nodes = np.array([320.0, 240.0, 280.0, 410.0]) * params["thermal_mass_scale"]
    R_cond = np.array([0.85, 1.15, 0.95, 1.35]) * params["r_cond_scale"]
    T_limits = np.array([
        params["limit_rf_c"],
        params["limit_soc_c"],
        params["limit_pwr_c"],
        params["limit_gimbal_c"],
    ])

    A_ext = params["enclosure_area_m2"]
    L_wall = params["wall_height_m"]
    C_skin = 1850.0 * params["thermal_mass_scale"]
    alpha_sol = params["solar_absorptivity"]
    eps_ir = params["ir_emissivity"]
    f_sky = params["sky_view_factor"]
    fan_setpoint = params["fan_trigger_c"]
    v_fan_max = params["fan_max_ls"]

    n_steps = len(t_fine)
    T_nodes = np.zeros((n_steps, 4))
    T_skin = np.zeros(n_steps)
    fan_duty = np.zeros(n_steps)
    h_tot_arr = np.zeros(n_steps)
    h_nat_arr = np.zeros(n_steps)
    h_wind_arr = np.zeros(n_steps)
    h_fan_arr = np.zeros(n_steps)
    mdot_arr = np.zeros(n_steps)
    q_sol_arr = np.zeros(n_steps)

    T_skin[0] = T_amb_f[0] + 6.0
    T_nodes[0] = T_skin[0] + Q_gen * R_cond

    def rhs(Tn: np.ndarray, Ts: float, idx: int):
        duty = float(np.clip((Tn[0] - fan_setpoint) / 10.0, 0.0, 1.0)) if v_fan_max > 0 else 0.0
        h_tot, h_nat, h_wind, h_fan, mdot = compute_convection(
            Ts, T_amb_f[idx], P_f[idx], U_f[idx], L_wall, duty, v_fan_max
        )
        q_int = (Tn - Ts) / R_cond
        dTn = (Q_gen - q_int) / C_nodes

        q_sol = alpha_sol * (0.35 * A_ext) * Gh_f[idx]
        q_conv = h_tot * A_ext * (Ts - T_amb_f[idx])
        Ts_k = Ts + 273.15
        Tsky_k = T_sky_f[idx] + 273.15
        Tamb_k = T_amb_f[idx] + 273.15
        q_rad = eps_ir * SIGMA * A_ext * (
            f_sky * (Ts_k ** 4 - Tsky_k ** 4) + (1.0 - f_sky) * (Ts_k ** 4 - Tamb_k ** 4)
        )
        dTs = (np.sum(q_int) + q_sol - q_conv - q_rad) / C_skin
        return dTn, dTs, duty, h_tot, h_nat, h_wind, h_fan, mdot, q_sol

    for i in range(n_steps - 1):
        Tn_c, Ts_c = T_nodes[i], T_skin[i]
        k1_n, k1_s, duty, ht, hn, hw, hf, md, qs = rhs(Tn_c, Ts_c, i)
        k2_n, k2_s, *_ = rhs(Tn_c + 0.5 * dt_sub * k1_n, Ts_c + 0.5 * dt_sub * k1_s, i)
        k3_n, k3_s, *_ = rhs(Tn_c + 0.5 * dt_sub * k2_n, Ts_c + 0.5 * dt_sub * k2_s, i)
        k4_n, k4_s, *_ = rhs(Tn_c + dt_sub * k3_n, Ts_c + dt_sub * k3_s, i + 1)

        T_nodes[i + 1] = Tn_c + (dt_sub / 6.0) * (k1_n + 2 * k2_n + 2 * k3_n + k4_n)
        T_skin[i + 1] = Ts_c + (dt_sub / 6.0) * (k1_s + 2 * k2_s + 2 * k3_s + k4_s)
        fan_duty[i] = duty
        h_tot_arr[i] = ht
        h_nat_arr[i] = hn
        h_wind_arr[i] = hw
        h_fan_arr[i] = hf
        mdot_arr[i] = md
        q_sol_arr[i] = qs

    for arr in (fan_duty, h_tot_arr, h_nat_arr, h_wind_arr, h_fan_arr, mdot_arr, q_sol_arr):
        arr[-1] = arr[-2]

    # Sample every 5 minutes (289 points across 24 hours)
    stride = 20
    sl = slice(0, n_steps, stride)
    Ts_s = T_skin[sl]
    Tn_s = T_nodes[sl]
    P_s = P_f[sl]
    rho_s = rho_f[sl]
    U_s = U_f[sl]

    # Coupled Mechanical, Structural, Aerodynamic & High-Voltage Paschen Calculations
    alpha_diff = (params["cte_al_ppm"] - params["cte_cfrp_ppm"]) * 1e-6
    delta_T_struct = 25.0 - Ts_s
    drift_urad = np.abs(alpha_diff * delta_T_struct * (params["arm_length_m"] / params["pivot_radius_m"]) * 1e6)
    miss_4km_m = (drift_urad * 1e-6) * 4000.0

    E_cab = 0.5 * np.exp(0.025 * np.maximum(0.0, -Ts_s))
    torque_nm = E_cab * 1e9 * 1.2e-10 * params["cable_curvature"]

    drag_n = 0.5 * rho_s * params["cd_enclosure"] * params["frontal_area_m2"] * (U_s ** 2)
    delta_p_kpa = (P0_ISA - P_s) / 1000.0
    vb_kv, vb_drop_pct, ka_iec = paschen_metrics(P_s, params["paschen_gap_mm"])

    # Wall Biot number check (Al 6061-T6 reference)
    vol_wall = params["wall_mass_kg"] / AL6061_RHO
    L_c_wall = vol_wall / max(A_ext, 1e-4)
    biot_arr = (h_tot_arr[sl] * L_c_wall) / AL6061_K

    return {
        "alt_m": alt_m,
        "t_hr": t_fine_hr[sl],
        "T_amb": T_amb_f[sl],
        "T_sky": T_sky_f[sl],
        "Gh": Gh_f[sl],
        "P_kpa": P_s / 1000.0,
        "rho": rho_s,
        "U": U_s,
        "T_nodes": Tn_s,
        "T_skin": Ts_s,
        "T_limits": T_limits,
        "fan_duty": fan_duty[sl] * 100.0,
        "h_tot": h_tot_arr[sl],
        "h_nat": h_nat_arr[sl],
        "h_wind": h_wind_arr[sl],
        "h_fan": h_fan_arr[sl],
        "mdot_gs": mdot_arr[sl] * 1000.0,
        "q_solar": q_sol_arr[sl],
        "drift_urad": drift_urad,
        "miss_4km_m": miss_4km_m,
        "torque_nm": torque_nm,
        "drag_n": drag_n,
        "delta_p_kpa": delta_p_kpa,
        "vb_kv": vb_kv,
        "vb_drop_pct": vb_drop_pct,
        "ka_iec": ka_iec,
        "biot": biot_arr,
    }


# ==============================================================================
# 4. TACTICAL ENGAGEMENT ENGINE (RADAR + ALPHA-BETA TRACKER + PN INTERCEPTORS)
# ==============================================================================
@st.cache_data(show_spinner=False)
def simulate_tactical_engagement(
    n_drones: int,
    drone_speed: float,
    int_speed: float,
    pn_gain: float,
    engage_radius_m: float,
    seed: int = 7,
) -> dict[str, Any]:
    """Pre-compute full tactical engagement timeline (289 frames matching 24h scrub/play)."""
    rng = np.random.default_rng(seed)
    dt = 0.5
    n_frames = 289
    spawn_r = 4300.0
    breach_r = 120.0
    kill_r = 75.0

    drones = []
    for i in range(n_drones):
        ang = rng.uniform(0, 2 * np.pi)
        r0 = spawn_r + rng.uniform(-250, 250)
        pos = np.array([r0 * np.cos(ang), r0 * np.sin(ang)])
        vel = -drone_speed * pos / np.linalg.norm(pos)
        drones.append({
            "id": i, "pos": pos, "vel": vel, "alive": True, "breached": False,
            "hits": 0, "assigned": False, "est": pos.copy(), "est_vel": np.zeros(2)
        })

    interceptors = []
    frames = []
    kills_total = 0
    leakers_total = 0

    for f in range(n_frames):
        t_sec = f * dt
        radar_deg = (f * 14.0) % 360.0

        # Radar scan + alpha-beta update
        for d in drones:
            if d["alive"] and not d["breached"]:
                z = d["pos"] + rng.normal(0, 12.0, 2)
                if d["hits"] == 0:
                    d["est"] = z
                else:
                    pred = d["est"] + d["est_vel"] * dt
                    resid = z - pred
                    d["est"] = pred + 0.6 * resid
                    d["est_vel"] = d["est_vel"] + 0.25 * resid / dt
                d["hits"] += 1

        # Launch PN interceptors against confirmed tracks inside engagement radius
        candidates = [
            d for d in drones
            if d["alive"] and not d["breached"] and not d["assigned"]
            and d["hits"] >= 2 and np.linalg.norm(d["est"]) <= engage_radius_m
        ]
        candidates.sort(key=lambda x: np.linalg.norm(x["est"]))
        if candidates and len(interceptors) < 12 and f % 2 == 0:
            tgt = candidates[0]
            tgt["assigned"] = True
            v0 = int_speed * tgt["est"] / (np.linalg.norm(tgt["est"]) + 1e-6)
            interceptors.append({"pos": np.array([0.0, 0.0]), "vel": v0, "target": tgt, "active": True})

        # Step drones
        for d in drones:
            if d["alive"] and not d["breached"]:
                d["pos"] = d["pos"] + d["vel"] * dt
                if np.linalg.norm(d["pos"]) <= breach_r:
                    d["breached"] = True
                    leakers_total += 1

        # Step PN interceptors
        explosions = []
        for it in interceptors:
            if not it["active"]:
                continue
            tgt = it["target"]
            if not tgt["alive"] or tgt["breached"]:
                it["active"] = False
                continue
            r = tgt["est"] - it["pos"]
            rng_m = np.linalg.norm(r) + 1e-6
            v_rel = tgt["est_vel"] - it["vel"]
            omega = (r[0] * v_rel[1] - r[1] * v_rel[0]) / (rng_m ** 2)
            perp = np.array([-it["vel"][1], it["vel"][0]])
            acc = pn_gain * omega * perp
            it["vel"] = it["vel"] + acc * dt
            it["vel"] = int_speed * it["vel"] / (np.linalg.norm(it["vel"]) + 1e-6)
            it["pos"] = it["pos"] + it["vel"] * dt

            if np.linalg.norm(tgt["pos"] - it["pos"]) <= kill_r:
                tgt["alive"] = False
                it["active"] = False
                kills_total += 1
                explosions.append(tgt["pos"].copy())

        frames.append({
            "t_sec": t_sec,
            "radar_deg": radar_deg,
            "drone_pos": np.array([d["pos"].copy() for d in drones]),
            "drone_alive": np.array([d["alive"] and not d["breached"] for d in drones]),
            "int_pos": np.array([it["pos"].copy() for it in interceptors]) if interceptors else np.empty((0, 2)),
            "int_active": np.array([it["active"] for it in interceptors]) if interceptors else np.empty(0, dtype=bool),
            "explosions": np.array(explosions) if explosions else np.empty((0, 2)),
            "kills": kills_total,
            "leakers": leakers_total,
        })

        # Respawn wave automatically so animation stays continuous
        if all((not d["alive"]) or d["breached"] for d in drones):
            for d in drones:
                ang = rng.uniform(0, 2 * np.pi)
                r0 = spawn_r + rng.uniform(-250, 250)
                d["pos"] = np.array([r0 * np.cos(ang), r0 * np.sin(ang)])
                d["vel"] = -drone_speed * d["pos"] / np.linalg.norm(d["pos"])
                d["alive"] = True
                d["breached"] = False
                d["hits"] = 0
                d["assigned"] = False

    return {"frames": frames, "engage_radius_m": engage_radius_m}


# ==============================================================================
# 5. DYNAMIC MOVABLE SCHEMATIC & RADAR RENDERER
# ==============================================================================
def render_live_stage_figure(
    sim: dict[str, np.ndarray],
    tac: dict[str, Any],
    frame_idx: int,
    params: dict[str, Any],
) -> plt.Figure:
    """Render the colorful, dynamic multi-panel stage for the active time index."""
    k = int(np.clip(frame_idx, 0, len(sim["t_hr"]) - 1))
    hr = sim["t_hr"][k]
    T_amb = sim["T_amb"][k]
    T_sky = sim["T_sky"][k]
    T_skin = sim["T_skin"][k]
    Tn = sim["T_nodes"][k]
    T_lim = sim["T_limits"]
    duty = sim["fan_duty"][k]
    h_tot = sim["h_tot"][k]
    Gh = sim["Gh"][k]
    U_w = sim["U"][k]
    rho = sim["rho"][k]

    plt.style.use("dark_background")
    fig = plt.figure(figsize=(15.5, 8.2), dpi=120)
    fig.patch.set_facecolor("#090d16")

    gs = fig.add_gridspec(
        2, 3,
        width_ratios=[1.18, 1.12, 1.05],
        height_ratios=[1.12, 1.0],
        left=0.04, right=0.98, top=0.92, bottom=0.07,
        wspace=0.22, hspace=0.30,
    )

    # --- PANEL 1: Movable Enclosure Thermal & Airflow Schematic ---
    ax_enc = fig.add_subplot(gs[:, 0])
    ax_enc.set_facecolor("#101726")
    ax_enc.set_xlim(0, 10)
    ax_enc.set_ylim(0, 10)
    ax_enc.axis("off")
    ax_enc.set_title(
        f"1. Live Enclosure Thermal & Airflow Schematic  (t = {hr:05.2f} h)",
        color="#e2e8f0", fontsize=10.5, fontweight="bold", pad=8,
    )

    # Movable Sun along diurnal sky arc
    sun_x = 2.6 + 5.8 * (hr / 24.0)
    sun_y = 8.35 + 0.85 * np.sin(np.pi * np.clip((hr - 5.0) / 14.0, 0.0, 1.0))
    sun_alpha = 0.95 if Gh > 15.0 else 0.22
    ax_enc.add_patch(Circle((sun_x, sun_y), 0.44, color="#facc15", alpha=sun_alpha, zorder=5))
    ax_enc.text(sun_x, sun_y, "☀" if Gh > 15 else "☾", ha="center", va="center", fontsize=13, color="#0f172a", zorder=6)
    ax_enc.text(
        sun_x, sun_y - 0.72,
        f"Solar: {Gh:.0f} W/m² | T_sky: {T_sky:.1f} °C",
        ha="center", fontsize=7.4, color="#fde047", fontweight="bold",
    )

    # Animated Wind Streamlines (phase-shifted by frame_idx)
    pulse = 0.30 * np.sin(k * 0.45)
    for y_w in [6.65, 7.15, 7.65]:
        ax_enc.annotate(
            "", xy=(2.30, y_w), xytext=(0.35 + pulse, y_w),
            arrowprops=dict(arrowstyle="->", color="#38bdf8", lw=1.7, alpha=0.85),
        )
    ax_enc.text(
        1.30, 8.05,
        f"Wind: {U_w:.1f} m/s\nρ = {rho:.2f} kg/m³\nh = {h_tot:.1f} W/m²K",
        color="#38bdf8", fontsize=7.4, ha="center", fontweight="bold",
    )

    # Al 6061-T6 Enclosure Skin (border color dynamically reflects skin temperature)
    skin_norm = float(np.clip((T_skin + 35.0) / 75.0, 0.0, 1.0))
    skin_rgb = (0.20 + 0.75 * skin_norm, 0.78 - 0.45 * skin_norm, 0.95 - 0.75 * skin_norm)
    ax_enc.add_patch(
        FancyBboxPatch(
            (2.35, 2.15), 5.3, 5.05,
            boxstyle="round,pad=0.14,rounding_size=0.28",
            facecolor="#1e293b", edgecolor=skin_rgb, linewidth=2.8, zorder=2,
        )
    )
    ax_enc.text(
        5.0, 6.86,
        f"Al 6061-T6 Skin: {T_skin:.1f} °C (Tamb {T_amb:.1f} °C) | ΔP = +{sim['delta_p_kpa'][k]:.1f} kPa",
        ha="center", fontsize=7.5, color="#7dd3fc", fontweight="bold", zorder=4,
    )

    # Heatsink Fins + Animated Exhaust Plume
    for fy in np.linspace(2.75, 6.15, 7):
        ax_enc.add_patch(Rectangle((7.65, fy), 0.52, 0.14, color="#64748b", zorder=3))
    if duty > 1.0:
        for fy in [3.15, 4.45, 5.75]:
            ax_enc.annotate(
                "", xy=(9.65, fy), xytext=(8.25 + pulse, fy),
                arrowprops=dict(arrowstyle="->", color="#34d399", lw=1.8, alpha=min(0.95, duty / 55.0)),
            )
    ax_enc.text(
        8.95, 2.35,
        f"Fan: {duty:.0f}%\n({sim['mdot_gs'][k]:.1f} g/s)",
        color="#34d399", fontsize=7.5, ha="center", fontweight="bold",
    )

    # 4 Internal Electronics Subsystems (dynamically color-coded by thermal safety margin)
    coords = [(2.75, 4.78), (5.15, 4.78), (2.75, 2.68), (5.15, 2.68)]
    margins = T_lim - Tn
    for idx_n, (nx, ny) in enumerate(coords):
        m_val = margins[idx_n]
        box_col = "#ef4444" if m_val < 10.0 else ("#f97316" if m_val < 20.0 else "#22c55e")
        ax_enc.add_patch(
            FancyBboxPatch(
                (nx, ny), 2.1, 1.52,
                boxstyle="round,pad=0.06,rounding_size=0.18",
                facecolor=box_col, alpha=0.28, edgecolor=box_col, linewidth=1.9, zorder=3,
            )
        )
        ax_enc.text(
            nx + 1.05, ny + 0.76,
            f"{NODES[idx_n]}\n{Tn[idx_n]:.1f} °C / {T_lim[idx_n]:.0f} °C\n(Margin: {m_val:+.1f} K)",
            ha="center", va="center", fontsize=7.2, color="#f8fafc", fontweight="bold", zorder=4,
        )

    # Paschen Breakdown & Structural/Aerodynamic Status Banners
    ax_enc.text(
        5.0, 1.40,
        f"Paschen ({params['paschen_gap_mm']:.1f} mm gap): {sim['vb_kv'][k]:.1f} kV "
        f"(-{sim['vb_drop_pct'][k]:.1f}% vs Sea Level)  |  IEC Clearance: {sim['ka_iec'][k]:.2f}×",
        ha="center", fontsize=7.4, color="#f472b6",
        bbox=dict(boxstyle="round,pad=0.26", fc="#1f1635", ec="#db2777", lw=1.0),
    )
    ax_enc.text(
        5.0, 0.56,
        f"Gimbal Drift: {sim['drift_urad'][k]:.0f} μrad ({sim['miss_4km_m'][k]:.2f} m @ 4 km)  |  "
        f"Cable Torque: {sim['torque_nm'][k]:.4f} N·m  |  Drag: {sim['drag_n'][k]:.1f} N",
        ha="center", fontsize=7.3, color="#c4b5fd",
        bbox=dict(boxstyle="round,pad=0.26", fc="#171933", ec="#7c3aed", lw=1.0),
    )

    # --- PANEL 2: Live Tactical Anti-Drone Engagement Radar ---
    ax_tac = fig.add_subplot(gs[:, 1])
    ax_tac.set_facecolor("#07101d")
    ax_tac.set_xlim(-4.7, 4.7)
    ax_tac.set_ylim(-4.7, 4.7)
    ax_tac.set_aspect("equal")
    ax_tac.set_title(
        f"2. Live Tactical Radar & PN Interceptors ({sim['alt_m']:.0f} m)",
        color="#e2e8f0", fontsize=10.5, fontweight="bold", pad=8,
    )

    eng_km = tac["engage_radius_m"] / 1000.0
    for r_km, col, ls in [(eng_km, "#38bdf8", "--"), (2.0, "#475569", ":"), (0.15, "#ef4444", "-")]:
        ax_tac.add_patch(Circle((0, 0), r_km, fill=False, edgecolor=col, linestyle=ls, linewidth=1.1, alpha=0.75))
    ax_tac.plot(0, 0, "s", color="#22c55e", markersize=9, zorder=5, label="Protected Asset")

    tframe = tac["frames"][k]
    deg = tframe["radar_deg"]
    ax_tac.add_patch(Wedge((0, 0), 4.4, deg - 30.0, deg, color="#22c55e", alpha=0.16, zorder=2))

    # Plot historical trails from recent frames
    trail_start = max(0, k - 14)
    for d_idx in range(tframe["drone_pos"].shape[0]):
        if tframe["drone_alive"][d_idx]:
            pts = np.array([tac["frames"][j]["drone_pos"][d_idx] / 1000.0 for j in range(trail_start, k + 1)])
            ax_tac.plot(pts[:, 0], pts[:, 1], "--", color="#f87171", lw=1.0, alpha=0.65)
            ax_tac.plot(pts[-1, 0], pts[-1, 1], "^", color="#ef4444", markersize=8, zorder=6)
            ax_tac.text(pts[-1, 0] + 0.12, pts[-1, 1] + 0.12, f"D{d_idx}", color="#fca5a5", fontsize=7.5)

    if len(tframe["int_pos"]) > 0:
        act = tframe["int_active"]
        if np.any(act):
            ip = tframe["int_pos"][act] / 1000.0
            ax_tac.scatter(ip[:, 0], ip[:, 1], marker="o", s=55, c="#38bdf8", zorder=7, label="PN Interceptor")
            for pt in ip:
                ax_tac.plot([0, pt[0]], [0, pt[1]], "-", color="#38bdf8", lw=1.0, alpha=0.45)

    if len(tframe["explosions"]) > 0:
        ex = tframe["explosions"] / 1000.0
        ax_tac.scatter(ex[:, 0], ex[:, 1], marker="*", s=240, c="#facc15", zorder=8, label="Intercept Kill")

    ax_tac.set_xlabel("East-West [km]", fontsize=8, color="#94a3b8")
    ax_tac.set_ylabel("North-South [km]", fontsize=8, color="#94a3b8")
    ax_tac.tick_params(colors="#64748b", labelsize=7.5)
    ax_tac.text(
        0, -4.35,
        f"Active Threats: {int(np.sum(tframe['drone_alive']))}  |  Kills: {tframe['kills']}  |  Leakers: {tframe['leakers']}",
        ha="center", fontsize=7.8, color="#34d399", fontweight="bold",
    )

    # --- PANEL 3: 24-Hr Diurnal Thermal Transient ---
    ax_tr = fig.add_subplot(gs[0, 2])
    ax_tr.set_facecolor("#101726")
    for idx_n, (name, col) in enumerate(zip(NODES, NODE_COLORS)):
        ax_tr.plot(sim["t_hr"], sim["T_nodes"][:, idx_n], color=col, lw=1.5, label=name.split()[0])
    ax_tr.plot(sim["t_hr"], sim["T_skin"], color="#38bdf8", lw=1.5, label="Skin")
    ax_tr.plot(sim["t_hr"], sim["T_amb"], "--", color="#94a3b8", lw=1.2, label="Ambient")
    ax_tr.axvline(hr, color="#facc15", lw=1.4, ls="-.")
    ax_tr.set_xlim(0, 24)
    ax_tr.set_title("3. 24-Hr Diurnal Thermal Cycle [°C]", color="#e2e8f0", fontsize=9.8, fontweight="bold")
    ax_tr.set_ylabel("Temp [°C]", fontsize=8, color="#94a3b8")
    ax_tr.tick_params(colors="#64748b", labelsize=7.5)
    ax_tr.grid(alpha=0.2)
    ax_tr.legend(fontsize=6.8, loc="upper left", ncol=3, frameon=False)

    # --- PANEL 4: Coupled Gimbal Drift & Fan Duty ---
    ax_b = fig.add_subplot(gs[1, 2])
    ax_b.set_facecolor("#101726")
    ax_b.plot(sim["t_hr"], sim["drift_urad"], color="#a78bfa", lw=1.7, label="Gimbal Drift [μrad]")
    ax_b.axvline(hr, color="#facc15", lw=1.3, ls="-.")
    ax_b.set_xlim(0, 24)
    ax_b.set_title("4. Thermo-Elastic Gimbal Drift [μrad]", color="#e2e8f0", fontsize=9.8, fontweight="bold")
    ax_b.set_xlabel("Solar Time [h]", fontsize=8, color="#94a3b8")
    ax_b.set_ylabel("Drift [μrad]", fontsize=8, color="#a78bfa")
    ax_b.tick_params(colors="#64748b", labelsize=7.5)
    ax_b.grid(alpha=0.2)

    ax_b2 = ax_b.twinx()
    ax_b2.plot(sim["t_hr"], sim["fan_duty"], color="#34d399", lw=1.4, ls="--", label="Fan Duty [%]")
    ax_b2.set_ylabel("Fan Duty [%]", fontsize=8, color="#34d399")
    ax_b2.set_ylim(-5, 110)
    ax_b2.tick_params(colors="#34d399", labelsize=7.2)

    return fig


def generate_presentation_gif(sim: dict[str, np.ndarray], tac: dict[str, Any], params: dict[str, Any]) -> bytes:
    """Render an animated GIF of the coupled 24-hr simulation for presentations."""
    frame_indices = np.linspace(0, len(sim["t_hr"]) - 1, 36, dtype=int)
    fig = render_live_stage_figure(sim, tac, 0, params)

    def _anim_step(i: int):
        fig.clear()
        tmp = render_live_stage_figure(sim, tac, int(frame_indices[i]), params)
        tmp.canvas.draw()
        img = np.asarray(tmp.canvas.buffer_rgba())
        plt.close(tmp)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        ax.imshow(img)
        return []

    ani = FuncAnimation(fig, _anim_step, frames=len(frame_indices), interval=120)
    with tempfile.NamedTemporaryFile(suffix=".gif", delete=False) as tmp_f:
        out_path = tmp_f.name
    ani.save(out_path, writer=PillowWriter(fps=8))
    plt.close(fig)
    with open(out_path, "rb") as f:
        data = f.read()
    os.remove(out_path)
    return data


# ==============================================================================
# 6. MAIN INTERACTIVE STREAMLIT APPLICATION
# ==============================================================================
def main() -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <p class="hero-title">🛡️ SIH-4 High-Altitude Anti-Drone System — Interactive Digital Twin</p>
            <p class="hero-sub">
                Adjust environmental, thermal, structural, high-voltage, and tactical radar parameters in real time.
                Scrub through the 24-hour diurnal cycle or press Play for live coupled motion.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------------------------
    # SIDEBAR: FULL USER-CONFIGURABLE PARAMETER CONTROLS
    # --------------------------------------------------------------------------
    with st.sidebar:
        st.header("⚙️ System Parameters")

        with st.expander("1. Altitude & Site Environment", expanded=True):
            site_name = st.selectbox("Operating Profile", list(SITE_PROFILES.keys()), index=0)
            default_alt = SITE_PROFILES[site_name][1]
            altitude_m = st.slider(
                "Altitude above Sea Level [m]", 0.0, 11000.0, float(default_alt), step=250.0,
                disabled=(site_name != "Custom Altitude & Environment"),
            )
            isa_t, isa_p, isa_rho = isa_atmosphere(altitude_m)
            st.caption(f"ISA Reference @ {altitude_m:.0f} m: **{isa_t:.1f} °C** | **{isa_p/1000:.1f} kPa** | **{isa_rho:.3f} kg/m³**")

            custom_tamb_c = st.slider("Mean Ambient Temp [°C]", -45.0, 45.0, float(round(isa_t, 1)), step=1.0)
            diurnal_swing_c = st.slider("Day-Night Temp Swing [±°C]", 0.0, 25.0, 10.0, step=1.0)
            wind_speed_ms = st.slider("Mean Wind Speed [m/s]", 0.5, 30.0, 6.0, step=0.5)
            peak_solar_wm2 = st.slider("Peak Solar Irradiance [W/m²]", 0.0, 1200.0, 1000.0, step=25.0)
            wind_multiplier = st.slider("Wind Scale Multiplier (Preset)", 0.2, 2.5, 1.0, step=0.1)
            solar_multiplier = st.slider("Solar Scale Multiplier (Preset)", 0.0, 1.5, 1.0, step=0.1)

        with st.expander("2. Electronics Heat Loads & Limits", expanded=False):
            q_rf_w = st.number_input("RF Power Amp Heat [W]", 0.0, 500.0, 42.0, step=2.0)
            q_soc_w = st.number_input("Processor / SoC Heat [W]", 0.0, 300.0, 26.0, step=2.0)
            q_pwr_w = st.number_input("Power Electronics Heat [W]", 0.0, 300.0, 18.0, step=2.0)
            q_gimbal_w = st.number_input("Gimbal Drive Heat [W]", 0.0, 200.0, 14.0, step=2.0)

            limit_rf_c = st.number_input("RF Amp Max Limit [°C]", 40.0, 150.0, 100.0, step=5.0)
            limit_soc_c = st.number_input("SoC Max Limit [°C]", 40.0, 135.0, 85.0, step=5.0)
            limit_pwr_c = st.number_input("Power Elec Max Limit [°C]", 40.0, 140.0, 90.0, step=5.0)
            limit_gimbal_c = st.number_input("Gimbal Max Limit [°C]", 30.0, 120.0, 80.0, step=5.0)

        with st.expander("3. Enclosure Geometry & Active Fan", expanded=False):
            enclosure_area_m2 = st.slider("Outer Surface Area [m²]", 0.15, 2.50, 0.60, step=0.05)
            wall_height_m = st.slider("Vertical Wall Height [m]", 0.15, 1.50, 0.40, step=0.05)
            wall_mass_kg = st.slider("Al 6061-T6 Wall Mass [kg]", 0.2, 15.0, 2.4, step=0.2)
            thermal_mass_scale = st.slider("Thermal Capacitance Scale", 0.3, 3.0, 1.0, step=0.1)
            r_cond_scale = st.slider("Internal R_cond Scale", 0.3, 3.0, 1.0, step=0.1)
            solar_absorptivity = st.slider("Surface Solar Absorptivity (α)", 0.10, 0.95, 0.55, step=0.05)
            ir_emissivity = st.slider("Surface IR Emissivity (ε)", 0.10, 0.98, 0.85, step=0.05)
            sky_view_factor = st.slider("Clear-Sky View Factor", 0.0, 1.0, 0.65, step=0.05)
            fan_max_ls = st.slider("Max Proportional Fan Flow [L/s]", 0.0, 40.0, 12.0, step=1.0)
            fan_trigger_c = st.slider("Fan Activation Temp (RF Amp) [°C]", 40.0, 95.0, 74.0, step=1.0)

        with st.expander("4. Structural, Aero & High-Voltage (Paschen)", expanded=False):
            cte_al_ppm = st.number_input("Enclosure CTE (Al 6061) [ppm/K]", 1.0, 40.0, 23.0, step=0.5)
            cte_cfrp_ppm = st.number_input("Optics Frame CTE (CFRP) [ppm/K]", 0.1, 20.0, 1.5, step=0.5)
            arm_length_m = st.slider("Structural Arm Length [m]", 0.10, 1.50, 0.45, step=0.05)
            pivot_radius_m = st.slider("Pivot Radius [m]", 0.03, 0.50, 0.12, step=0.01)
            cable_curvature = st.slider("Cable Bend Curvature [rad/m]", 1.0, 30.0, 12.0, step=1.0)
            frontal_area_m2 = st.slider("Aerodynamic Frontal Area [m²]", 0.10, 3.00, 0.85, step=0.05)
            cd_enclosure = st.slider("Drag Coefficient (Cd)", 0.30, 2.00, 1.20, step=0.05)
            paschen_gap_mm = st.slider("HV Clearance Gap [mm]", 0.2, 10.0, 1.0, step=0.2)

        with st.expander("5. Tactical Anti-Drone Engagement", expanded=False):
            n_drones = st.slider("Incoming Hostile Drones", 1, 10, 5, step=1)
            drone_speed = st.slider("Hostile Drone Speed [m/s]", 15.0, 80.0, 35.0, step=5.0)
            int_speed = st.slider("Interceptor Speed [m/s]", 50.0, 180.0, 95.0, step=5.0)
            pn_gain = st.slider("Proportional Nav Gain (N)", 2.0, 6.0, 4.0, step=0.5)
            engage_radius_m = st.slider("Engagement Radius [m]", 1500.0, 4200.0, 3500.0, step=250.0)

    params = {
        "site_name": site_name,
        "altitude_m": altitude_m,
        "custom_tamb_c": custom_tamb_c,
        "diurnal_swing_c": diurnal_swing_c,
        "wind_speed_ms": wind_speed_ms,
        "peak_solar_wm2": peak_solar_wm2,
        "wind_multiplier": wind_multiplier,
        "solar_multiplier": solar_multiplier,
        "q_rf_w": q_rf_w,
        "q_soc_w": q_soc_w,
        "q_pwr_w": q_pwr_w,
        "q_gimbal_w": q_gimbal_w,
        "limit_rf_c": limit_rf_c,
        "limit_soc_c": limit_soc_c,
        "limit_pwr_c": limit_pwr_c,
        "limit_gimbal_c": limit_gimbal_c,
        "enclosure_area_m2": enclosure_area_m2,
        "wall_height_m": wall_height_m,
        "wall_mass_kg": wall_mass_kg,
        "thermal_mass_scale": thermal_mass_scale,
        "r_cond_scale": r_cond_scale,
        "solar_absorptivity": solar_absorptivity,
        "ir_emissivity": ir_emissivity,
        "sky_view_factor": sky_view_factor,
        "fan_max_ls": fan_max_ls,
        "fan_trigger_c": fan_trigger_c,
        "cte_al_ppm": cte_al_ppm,
        "cte_cfrp_ppm": cte_cfrp_ppm,
        "arm_length_m": arm_length_m,
        "pivot_radius_m": pivot_radius_m,
        "cable_curvature": cable_curvature,
        "frontal_area_m2": frontal_area_m2,
        "cd_enclosure": cd_enclosure,
        "paschen_gap_mm": paschen_gap_mm,
    }

    sim = run_coupled_24h_simulation(params)
    tac = simulate_tactical_engagement(n_drones, drone_speed, int_speed, pn_gain, engage_radius_m)

    # --------------------------------------------------------------------------
    # PLAYBACK & TIME SCRUBBER BAR
    # --------------------------------------------------------------------------
    st.session_state.setdefault("frame_idx", 144)  # Default to 12:00 solar noon
    st.session_state.setdefault("is_playing", False)

    c_play, c_step, c_scrub, c_gif = st.columns([1.0, 1.0, 4.2, 1.5])
    with c_play:
        if st.button("⏸ Pause" if st.session_state.is_playing else "▶ Play Live", use_container_width=True, type="primary"):
            st.session_state.is_playing = not st.session_state.is_playing
            st.rerun()
    with c_step:
        if st.button("⏭ +30 Min", use_container_width=True):
            st.session_state.is_playing = False
            st.session_state.frame_idx = (st.session_state.frame_idx + 6) % len(sim["t_hr"])
    with c_scrub:
        selected_hr = st.slider(
            "Solar Time [Hours] — Scrub to inspect any instant of the 24-hour cycle",
            min_value=0.0,
            max_value=24.0,
            value=float(sim["t_hr"][st.session_state.frame_idx]),
            step=0.25,
        )
        if not st.session_state.is_playing:
            st.session_state.frame_idx = int(np.argmin(np.abs(sim["t_hr"] - selected_hr)))
    with c_gif:
        if st.button("🎞️ Render GIF", use_container_width=True):
            with st.spinner("Rendering animated GIF..."):
                st.session_state["gif_bytes"] = generate_presentation_gif(sim, tac, params)

    if "gif_bytes" in st.session_state:
        st.download_button(
            "⬇️ Download Animated Simulation (.GIF)",
            data=st.session_state["gif_bytes"],
            file_name="SIH4_Anti_Drone_Digital_Twin.gif",
            mime="image/gif",
        )

    k = st.session_state.frame_idx

    # --------------------------------------------------------------------------
    # LIVE TELEMETRY KPI STRIP
    # --------------------------------------------------------------------------
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Peak RF Amp Temp", f"{sim['T_nodes'][k, 0]:.1f} °C", delta=f"{sim['T_nodes'][k, 0] - params['limit_rf_c']:+.1f} K vs limit", delta_color="inverse")
    m2.metric("Enclosure Skin", f"{sim['T_skin'][k]:.1f} °C", delta=f"Tamb {sim['T_amb'][k]:.1f} °C")
    m3.metric("Convection h_total", f"{sim['h_tot'][k]:.1f} W/m²K", delta=f"Fan {sim['fan_duty'][k]:.0f}%")
    m4.metric("Gimbal Drift @ 4km", f"{sim['miss_4km_m'][k]:.2f} m", delta=f"{sim['drift_urad'][k]:.0f} μrad")
    m5.metric("Paschen Breakdown", f"{sim['vb_kv'][k]:.1f} kV", delta=f"-{sim['vb_drop_pct'][k]:.1f}% vs sea level", delta_color="inverse")
    m6.metric("Aerodynamic Drag", f"{sim['drag_n'][k]:.1f} N", delta=f"ΔP +{sim['delta_p_kpa'][k]:.1f} kPa")

    # --------------------------------------------------------------------------
    # DYNAMIC MOVABLE DIAGRAM & RADAR CANVAS
    # --------------------------------------------------------------------------
    fig_live = render_live_stage_figure(sim, tac, k, params)
    st.pyplot(fig_live, clear_figure=True, use_container_width=True)
    plt.close(fig_live)

    # --------------------------------------------------------------------------
    # DETAILED ENGINEERING TABLES & DATA EXPORTS
    # --------------------------------------------------------------------------
    tab_data, tab_altitude, tab_summary = st.tabs([
        "📊 24-Hr Coupled Telemetry Table & CSV Export",
        "🏔️ Altitude Sweep (0–6,000 m)",
        "📘 Subsystem Physics Summary",
    ])

    with tab_data:
        export_df = pd.DataFrame({
            "Solar_Time_hr": np.round(sim["t_hr"], 2),
            "Ambient_Temp_C": np.round(sim["T_amb"], 2),
            "Sky_Temp_C": np.round(sim["T_sky"], 2),
            "Solar_Irradiance_Wm2": np.round(sim["Gh"], 1),
            "RF_Amp_Temp_C": np.round(sim["T_nodes"][:, 0], 2),
            "SoC_Temp_C": np.round(sim["T_nodes"][:, 1], 2),
            "Power_Elec_Temp_C": np.round(sim["T_nodes"][:, 2], 2),
            "Gimbal_Temp_C": np.round(sim["T_nodes"][:, 3], 2),
            "Enclosure_Skin_C": np.round(sim["T_skin"], 2),
            "Fan_Duty_pct": np.round(sim["fan_duty"], 1),
            "h_total_Wm2K": np.round(sim["h_tot"], 2),
            "Gimbal_Drift_urad": np.round(sim["drift_urad"], 1),
            "Miss_Dist_4km_m": np.round(sim["miss_4km_m"], 2),
            "Cable_Torque_Nm": np.round(sim["torque_nm"], 4),
            "Wind_Drag_N": np.round(sim["drag_n"], 2),
            "Paschen_Vb_kV": np.round(sim["vb_kv"], 2),
            "IEC_Clearance_Factor_ka": np.round(sim["ka_iec"], 2),
            "Wall_Biot_Number": np.round(sim["biot"], 6),
        })
        st.dataframe(export_df, use_container_width=True, height=280)
        st.download_button(
            "⬇️ Download Full 24-Hr Simulation Dataset (CSV)",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name="SIH4_Coupled_24Hr_Simulation.csv",
            mime="text/csv",
        )

    with tab_altitude:
        alt_rows = []
        for z in np.arange(0, 6001, 500):
            t_c, p_pa, rho_z = isa_atmosphere(float(z))
            h_tot_z, h_nat_z, h_wind_z, _, _ = compute_convection(
                t_c + 25.0, t_c, p_pa, wind_speed_ms, wall_height_m, 0.0, fan_max_ls
            )
            vb_z, drop_z, ka_z = paschen_metrics(p_pa, paschen_gap_mm)
            drag_z = 0.5 * rho_z * cd_enclosure * frontal_area_m2 * (wind_speed_ms ** 2)
            alt_rows.append({
                "Altitude (m)": int(z),
                "ISA Temp (°C)": round(t_c, 1),
                "Pressure (kPa)": round(p_pa / 1000.0, 2),
                "Density (kg/m³)": round(rho_z, 4),
                "h_natural (W/m²K)": round(h_nat_z, 2),
                "h_wind (W/m²K)": round(h_wind_z, 2),
                "Drag Force (N)": round(drag_z, 1),
                "Outward ΔP (kPa)": round((P0_ISA - p_pa) / 1000.0, 2),
                "Paschen Vb (kV)": round(vb_z, 2),
                "Arc Drop (%)": round(drop_z, 1),
                "IEC ka": round(ka_z, 2),
            })
        st.dataframe(pd.DataFrame(alt_rows), use_container_width=True, hide_index=True)

    with tab_summary:
        st.markdown(
            f"""
            ### Coupled Multi-Physics Architecture
            - **5-Node Lumped Thermal Solver (RK4):** Resolves transient temperatures for **RF Power Amp**, **Processor/SoC**, **Power Electronics**, **Gimbal Drive**, and the **Al 6061-T6 Enclosure Skin** ($\\text{{Bi}} \\approx {np.mean(sim['biot']):.2e} \\ll 0.1$).
            - **Altitude-Degraded Convection:** Combines Churchill-Chu natural convection, flat-plate wind convection, and Dittus-Boelter fin-channel flow using Sutherland air properties at film temperature.
            - **Thermo-Elastic & Cold-Soak Mechanics:** Models differential CTE drift between Al 6061 ($23.0\\,\\text{{ppm/K}}$) and CFRP ($1.5\\,\\text{{ppm/K}}$) plus exponential sub-zero stiffening of polymer cable bundles.
            - **High-Voltage Paschen Scaling:** Evaluates breakdown voltage drop and required IEC 60664 clearance multiplier ($k_a = P_0 / P(z)$) across the configured **{paschen_gap_mm:.1f} mm** gap.
            - **Tactical Radar & PN Interceptors:** Runs probabilistic radar scanning, $\\alpha$-$\\beta$ track filtering, and proportional navigation ($N = {pn_gain:.1f}$) in lockstep with the environmental timeline.
            """
        )

    # Auto-advance animation loop when Play Live is active
    if st.session_state.is_playing:
        time.sleep(0.18)
        st.session_state.frame_idx = (st.session_state.frame_idx + 2) % len(sim["t_hr"])
        st.rerun()


if __name__ == "__main__":
    main()