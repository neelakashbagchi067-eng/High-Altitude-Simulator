"""Unified Streamlit application for High-Altitude Anti-Drone Management System
thermal and atmospheric simulation.

Run locally with:
    streamlit run combined_app.py
"""
from __future__ import annotations

import math
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import dashboard_logic as dl
from stage3_parameter_studies import BASE as TWO_NODE_BASE
from stage3_parameter_studies import STUDIES

# ==============================================================================
# PAGE & VISUAL STYLING
# ==============================================================================

st.set_page_config(
    page_title="Anti-Drone Thermal & Altitude Simulator",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* Subtle spacing & refined hierarchy */
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2.5rem;
        max-width: 1360px;
    }
    [data-testid="stMetric"] {
        background-color: rgba(248, 250, 252, 0.75);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 10px;
        padding: 0.75rem 1rem;
    }
    @media (prefers-color-scheme: dark) {
        [data-testid="stMetric"] {
            background-color: rgba(30, 41, 59, 0.55);
            border: 1px solid rgba(148, 163, 184, 0.18);
        }
    }
    .hero-card {
        padding: 1.15rem 1.4rem;
        border-radius: 12px;
        border: 1px solid rgba(99, 102, 241, 0.22);
        background: linear-gradient(135deg, rgba(59, 130, 246, 0.06), rgba(14, 165, 233, 0.03));
        margin-bottom: 1rem;
    }
    .hero-title {
        font-size: 1.55rem;
        font-weight: 650;
        letter-spacing: -0.02em;
        margin: 0 0 0.25rem 0;
    }
    .hero-sub {
        font-size: 0.94rem;
        opacity: 0.82;
        margin: 0;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.4rem;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 0.5rem 1rem;
        font-weight: 500;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

plt.rcParams.update({
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "grid.linestyle": "--",
    "font.size": 9.5,
})

SINGLE_DEFAULT = dl.SINGLE_NODE_DEFAULT
TWO_DEFAULT = TWO_NODE_BASE


# ==============================================================================
# ATMOSPHERIC & LUMPED SENSITIVITY HELPERS
# ==============================================================================

def standard_atmosphere(altitude_m: float) -> tuple[float, float, float]:
    """Approximate ISA standard atmosphere from 0 to 11,000 m."""
    clamped_alt = max(0.0, min(11000.0, float(altitude_m)))
    temperature_k = 288.15 - 0.0065 * clamped_alt
    pressure_pa = 101325.0 * (temperature_k / 288.15) ** 5.25588
    density_kg_m3 = pressure_pa / (287.05 * temperature_k)
    return temperature_k - 273.15, pressure_pa / 1000.0, density_kg_m3


def simulate_lumped_step(
    ambient: float,
    initial: float,
    power: float,
    duration_seconds: float,
    capacity: float,
    transfer: float,
    requested_dt: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Explicit Euler single-lump check for quick sensitivity sweeps."""
    if capacity <= 0 or transfer <= 0:
        raise ValueError("Thermal capacity and heat transfer must be positive.")
    if duration_seconds <= 0 or requested_dt <= 0:
        raise ValueError("Duration and time step must be positive.")

    steps = max(1, math.ceil(duration_seconds / requested_dt))
    actual_dt = duration_seconds / steps
    time = np.linspace(0.0, duration_seconds, steps + 1)
    temp = np.zeros(steps + 1)
    temp[0] = initial

    for i in range(1, len(time)):
        rate = (power - transfer * (temp[i - 1] - ambient)) / capacity
        temp[i] = temp[i - 1] + rate * actual_dt

    equilibrium = ambient + power / transfer
    return time, temp, equilibrium


def _lump_params_from_state(mode: str, values: dict[str, float]) -> tuple[float, float, float, float]:
    """Extract (ambient_C, initial_C, heat_W, capacity_J_per_K, conductance_W_per_K) summary."""
    if mode == "Single-node":
        cap = values["mass_kg"] * values["specific_heat_J_per_kgK"]
        cond = values["h_W_per_m2K"] * values["area_m2"]
        return values["ambient_C"], values["initial_C"], values["heat_generation_W"], cap, cond  # type: ignore[return-value]
    # Two-node: combined thermal capacity & series resistance approximation for OAT screening
    cap = (
        values["component_mass_kg"] * values["component_specific_heat_J_per_kgK"]
        + values["wall_mass_kg"] * values["wall_specific_heat_J_per_kgK"]
    )
    r_cond = values["conduction_thickness_m"] / (
        values["conduction_conductivity_W_per_mK"] * values["conduction_area_m2"]
    )
    r_conv = 1.0 / (values["convection_h_W_per_m2K"] * values["convection_area_m2"])
    eff_conductance = 1.0 / max(r_cond + r_conv, 1e-12)
    return values["ambient_C"], values["initial_component_C"], values["heat_generation_W"], cap, eff_conductance


# ==============================================================================
# SESSION STATE MANAGEMENT
# ==============================================================================

def _default_single_values() -> dict[str, float]:
    return {
        "heat_generation_W": SINGLE_DEFAULT.heat_generation_W,
        "mass_kg": SINGLE_DEFAULT.mass_kg,
        "specific_heat_J_per_kgK": SINGLE_DEFAULT.specific_heat_J_per_kgK,
        "area_m2": SINGLE_DEFAULT.area_m2,
        "h_W_per_m2K": SINGLE_DEFAULT.h_W_per_m2K,
        "ambient_C": SINGLE_DEFAULT.ambient_C,
        "initial_C": SINGLE_DEFAULT.initial_C,
        "duration_s": SINGLE_DEFAULT.duration_s,
        "dt_s": SINGLE_DEFAULT.dt_s,
    }


def _default_two_values() -> dict[str, float]:
    return {
        "heat_generation_W": TWO_DEFAULT.heat_generation_W,
        "component_mass_kg": TWO_DEFAULT.component_mass_kg,
        "component_specific_heat_J_per_kgK": TWO_DEFAULT.component_specific_heat_J_per_kgK,
        "wall_mass_kg": TWO_DEFAULT.wall_mass_kg,
        "wall_specific_heat_J_per_kgK": TWO_DEFAULT.wall_specific_heat_J_per_kgK,
        "conduction_thickness_m": TWO_DEFAULT.conduction_thickness_m,
        "conduction_conductivity_W_per_mK": TWO_DEFAULT.conduction_conductivity_W_per_mK,
        "conduction_area_m2": TWO_DEFAULT.conduction_area_m2,
        "convection_h_W_per_m2K": TWO_DEFAULT.convection_h_W_per_m2K,
        "convection_area_m2": TWO_DEFAULT.convection_area_m2,
        "ambient_C": TWO_DEFAULT.ambient_C,
        "initial_component_C": TWO_DEFAULT.initial_component_C,
        "initial_wall_C": TWO_DEFAULT.initial_wall_C,
        "duration_s": TWO_DEFAULT.duration_s,
        "dt_s": TWO_DEFAULT.dt_s,
    }


def _init_state() -> None:
    st.session_state.setdefault("mode", "Two-node")
    st.session_state.setdefault("single_values", _default_single_values())
    st.session_state.setdefault("two_values", _default_two_values())
    st.session_state.setdefault("threshold_C", dl.TWO_NODE_THRESHOLD_DEFAULT)
    st.session_state.setdefault("altitude_m", 3000.0)
    st.session_state.setdefault("sensitivity_pct", 20.0)
    st.session_state.setdefault("current_result", None)
    st.session_state.setdefault("scenario_results", [])


def _reset_defaults() -> None:
    st.session_state.single_values = _default_single_values()
    st.session_state.two_values = _default_two_values()
    st.session_state.threshold_C = (
        dl.SINGLE_THRESHOLD_DEFAULT if st.session_state.mode == "Single-node" else dl.TWO_NODE_THRESHOLD_DEFAULT
    )
    st.session_state.altitude_m = 3000.0
    st.session_state.sensitivity_pct = 20.0
    st.session_state.current_result = None
    st.session_state.scenario_results = []


def _apply_isa_ambient_to_active_model() -> None:
    isa_temp_c, _, _ = standard_atmosphere(st.session_state.altitude_m)
    rounded_temp = round(isa_temp_c, 2)
    if st.session_state.mode == "Single-node":
        st.session_state.single_values["ambient_C"] = rounded_temp
        st.session_state.single_values["initial_C"] = rounded_temp
    else:
        st.session_state.two_values["ambient_C"] = rounded_temp
        st.session_state.two_values["initial_component_C"] = rounded_temp
        st.session_state.two_values["initial_wall_C"] = rounded_temp
    st.session_state.current_result = None


def _load_example(name: str) -> None:
    if st.session_state.mode == "Single-node":
        st.session_state.single_values = dl.apply_example("Single-node", name, st.session_state.single_values)
    else:
        st.session_state.two_values = dl.apply_example("Two-node", name, st.session_state.two_values)
    st.session_state.current_result = None


# ==============================================================================
# INPUT WIDGETS
# ==============================================================================

def _num_input(
    label: str,
    key: str,
    value: float,
    unit: str,
    *,
    min_value: float | None = None,
    step: float | None = None,
    help_text: str | None = None,
) -> float:
    return st.number_input(
        f"{label} [{unit}]",
        min_value=min_value,
        value=float(value),
        step=step,
        format="%.6g",
        key=key,
        help=help_text,
    )


def _collect_single_inputs() -> tuple[dict[str, float], float]:
    v = st.session_state.single_values
    c1, c2 = st.columns(2)
    with c1:
        v["heat_generation_W"] = _num_input(
            "Heat generation", "s_q", v["heat_generation_W"], "W",
            min_value=0.0, help_text="Net heat generated by the component."
        )
        v["mass_kg"] = _num_input("Component mass", "s_m", v["mass_kg"], "kg", min_value=1e-12)
        v["specific_heat_J_per_kgK"] = _num_input(
            "Specific heat", "s_cp", v["specific_heat_J_per_kgK"], "J/(kg·K)", min_value=1e-12
        )
        v["area_m2"] = _num_input("Effective exposed area", "s_area", v["area_m2"], "m²", min_value=1e-12)
        v["h_W_per_m2K"] = _num_input(
            "Convection coefficient", "s_h", v["h_W_per_m2K"], "W/(m²·K)", min_value=1e-12
        )
    with c2:
        v["ambient_C"] = _num_input("Ambient temperature", "s_amb", v["ambient_C"], "°C")
        v["initial_C"] = _num_input("Initial component temperature", "s_init", v["initial_C"], "°C")
        v["duration_s"] = _num_input("Simulation duration", "s_duration", v["duration_s"], "s", min_value=1e-12)
        v["dt_s"] = _num_input("Time step", "s_dt", v["dt_s"], "s", min_value=1e-12)
        st.session_state.threshold_C = _num_input(
            "Temperature threshold", "s_threshold", st.session_state.threshold_C, "°C"
        )
    return dict(v), float(st.session_state.threshold_C)


def _collect_two_inputs() -> tuple[dict[str, float], float]:
    v = st.session_state.two_values
    c1, c2 = st.columns(2)
    with c1:
        v["heat_generation_W"] = _num_input("Heat generation", "t_q", v["heat_generation_W"], "W", min_value=0.0)
        v["component_mass_kg"] = _num_input("Component mass", "t_cm", v["component_mass_kg"], "kg", min_value=1e-12)
        v["component_specific_heat_J_per_kgK"] = _num_input(
            "Component specific heat", "t_ccp", v["component_specific_heat_J_per_kgK"], "J/(kg·K)", min_value=1e-12
        )
        v["wall_mass_kg"] = _num_input("Wall mass", "t_wm", v["wall_mass_kg"], "kg", min_value=1e-12)
        v["wall_specific_heat_J_per_kgK"] = _num_input(
            "Wall specific heat", "t_wcp", v["wall_specific_heat_J_per_kgK"], "J/(kg·K)", min_value=1e-12
        )
        v["conduction_thickness_m"] = _num_input(
            "Conduction thickness", "t_L", v["conduction_thickness_m"], "m", min_value=1e-12
        )
        v["conduction_conductivity_W_per_mK"] = _num_input(
            "Conduction conductivity", "t_k", v["conduction_conductivity_W_per_mK"], "W/(m·K)", min_value=1e-12
        )
        v["conduction_area_m2"] = _num_input("Conduction area", "t_Ac", v["conduction_area_m2"], "m²", min_value=1e-12)
    with c2:
        v["convection_h_W_per_m2K"] = _num_input(
            "Convection coefficient", "t_h", v["convection_h_W_per_m2K"], "W/(m²·K)", min_value=1e-12
        )
        v["convection_area_m2"] = _num_input("Convection area", "t_Av", v["convection_area_m2"], "m²", min_value=1e-12)
        v["ambient_C"] = _num_input("Ambient temperature", "t_amb", v["ambient_C"], "°C")
        v["initial_component_C"] = _num_input(
            "Initial component temperature", "t_ic", v["initial_component_C"], "°C"
        )
        v["initial_wall_C"] = _num_input("Initial wall temperature", "t_iw", v["initial_wall_C"], "°C")
        v["duration_s"] = _num_input("Simulation duration", "t_duration", v["duration_s"], "s", min_value=1e-12)
        v["dt_s"] = _num_input("Time step", "t_dt", v["dt_s"], "s", min_value=1e-12)
        st.session_state.threshold_C = _num_input(
            "Temperature threshold", "t_threshold", st.session_state.threshold_C, "°C"
        )
    st.caption("Derived resistances: $R_{\\text{cond}} = L/(kA)$ and $R_{\\text{conv}} = 1/(hA)$.")
    return dict(v), float(st.session_state.threshold_C)


# ==============================================================================
# PLOTTING & RENDERING SECTIONS
# ==============================================================================

def _plot_thermal_result(result: dict[str, Any], *, compare_results: list[dict[str, Any]] | None = None) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.8))
    t = result["time_s"]
    ax.plot(t, result["component_C"], label="Component (num)", linewidth=2.1, color="#1d4ed8")
    ax.plot(t, result["analytical_component_C"], linestyle="--", label="Component (analytical)", color="#60a5fa")

    if result["wall_C"] is not None:
        ax.plot(t, result["wall_C"], label="Enclosure wall (num)", linewidth=2.0, color="#0d9488")
        ax.plot(t, result["analytical_wall_C"], linestyle="--", label="Wall (analytical)", color="#5eead4")

    ax.axhline(result["ambient_C"], linestyle=":", color="#64748b", label=f"Ambient ({result['ambient_C']:.1f} °C)")
    ax.axhline(result["threshold_C"], linestyle="-.", color="#dc2626", label=f"Threshold ({result['threshold_C']:.1f} °C)")
    ax.axhline(
        result["component_ss_C"],
        linestyle=":",
        color="#2563eb",
        alpha=0.7,
        label=f"Component SS ({result['component_ss_C']:.2f} °C)",
    )
    if result["wall_ss_C"] is not None:
        ax.axhline(
            result["wall_ss_C"],
            linestyle=":",
            color="#0f766e",
            alpha=0.7,
            label=f"Wall SS ({result['wall_ss_C']:.2f} °C)",
        )

    if compare_results:
        for r in compare_results:
            ax.plot(r["time_s"], r["component_C"], alpha=0.78, label=f"{r.get('scenario', 'Scenario')} — Comp")
            if r["wall_C"] is not None:
                ax.plot(r["time_s"], r["wall_C"], linestyle="--", alpha=0.72, label=f"{r.get('scenario', 'Scenario')} — Wall")

    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Temperature [°C]")
    ax.set_title(f"{result['mode']} Thermal Transient Response")
    ax.legend(loc="best", fontsize=8, ncol=2, frameon=True, facecolor="white", framealpha=0.85)
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True, use_container_width=True)
    plt.close(fig)


def _render_thermal_results(result: dict[str, Any]) -> None:
    st.subheader("Thermal Simulation Results")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Final Component Temp", f"{result['component_C'][-1]:.2f} °C")
    m2.metric("Peak Component Temp", f"{float(np.max(result['component_C'])):.2f} °C")
    m3.metric("Component Steady State", f"{result['component_ss_C']:.2f} °C")
    m4.metric(
        "Threshold Crossing",
        "Not reached" if result["threshold_num_s"] is None else f"{result['threshold_num_s']:.1f} s",
    )

    if result["wall_C"] is not None:
        w1, w2, w3, w4 = st.columns(4)
        w1.metric("Final Wall Temp", f"{result['wall_C'][-1]:.2f} °C")
        w2.metric("Wall Steady State", f"{result['wall_ss_C']:.2f} °C")
        w3.metric("Slow Time Constant", f"{result['time_constant_s']:.1f} s")
        w4.metric("Fast Time Constant", f"{result['fast_time_constant_s']:.2f} s")
    else:
        st.metric("Thermal Time Constant", f"{result['time_constant_s']:.1f} s")

    if result["reached_steady_state"]:
        st.success(
            f"Endpoint converged within ±{dl.STEADY_STATE_TOLERANCE_K:g} K of the analytical steady state."
        )
    else:
        st.info(
            f"Endpoint has not converged within ±{dl.STEADY_STATE_TOLERANCE_K:g} K; "
            "final temperature is treated as transient rather than steady state."
        )

    _plot_thermal_result(result)

    with st.expander("Numerical Verification & Energy Balance"):
        st.write(f"Max component numerical vs. analytical error: `{result['max_error_component_K']:.3e} K`")
        if result["wall_C"] is not None:
            st.write(f"Max wall numerical vs. analytical error: `{result['max_error_wall_K']:.3e} K`")
        st.json(result["energy"])

    st.markdown("#### Export Run Data")
    e1, e2, e3 = st.columns(3)
    with e1:
        ts_df = dl.current_timeseries_dataframe(result)
        st.download_button(
            "Download Time Series (CSV)",
            data=dl.make_download_bytes(ts_df),
            file_name="antidrone_thermal_timeseries.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with e2:
        ps_df = dl.parameter_summary_dataframe(result)
        st.download_button(
            "Download Parameter Summary (CSV)",
            data=dl.make_download_bytes(ps_df),
            file_name="antidrone_parameter_summary.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with e3:
        st.download_button(
            "Download Summary Report (TXT)",
            data=dl.make_summary_text(result).encode("utf-8"),
            file_name="antidrone_thermal_summary.txt",
            mime="text/plain",
            use_container_width=True,
        )


def _scenario_editor(mode: str, slot: int) -> tuple[str, dict[str, float], float]:
    base = dict(st.session_state.single_values if mode == "Single-node" else st.session_state.two_values)
    prefix = f"sc{slot}_"
    name = st.text_input("Scenario label", value=f"Scenario {slot}", key=prefix + "name")
    compatible = {
        "Single-node": {
            "Heat generation": "heat_generation_W",
            "Ambient temperature": "ambient_C",
            "Convection coefficient": "h_W_per_m2K",
            "Component mass": "mass_kg",
        },
        "Two-node": {
            "Heat generation": "heat_generation_W",
            "Ambient temperature": "ambient_C",
            "Conduction thickness": "conduction_thickness_m",
            "Convection coefficient": "convection_h_W_per_m2K",
            "Convection area": "convection_area_m2",
            "Component mass": "component_mass_kg",
            "Wall mass": "wall_mass_kg",
        },
    }[mode]
    param_label = st.selectbox("Varied parameter", list(compatible), key=prefix + "param")
    field = compatible[param_label]
    val = st.number_input("Target value", value=float(base[field]), format="%.6g", key=prefix + "val")

    scenario_vals = dict(base)
    scenario_vals[field] = val
    if field == "ambient_C":
        if mode == "Two-node":
            scenario_vals["initial_component_C"] = val
            scenario_vals["initial_wall_C"] = val
        else:
            scenario_vals["initial_C"] = val

    return name or f"Scenario {slot}", scenario_vals, float(st.session_state.threshold_C)


def _render_scenarios_tab(mode: str) -> None:
    st.subheader("Custom Scenario Comparison")
    st.caption(
        "Compare custom operating cases against your current configuration using the validated model."
    )
    count = st.slider("Number of custom scenarios", 1, 3, 2, key="scenario_count_slider")
    cols = st.columns(count)
    specs = []
    for idx, col in enumerate(cols, start=1):
        with col:
            st.markdown(f"**Case {idx}**")
            specs.append(_scenario_editor(mode, idx))

    if st.button("Run Scenario Comparison", type="primary"):
        try:
            base_vals = dict(st.session_state.single_values if mode == "Single-node" else st.session_state.two_values)
            base_res = dl.run_model(mode, base_vals, float(st.session_state.threshold_C))
            base_res["scenario"] = "Current baseline"
            all_res = [base_res]
            for s_name, s_vals, s_thresh in specs:
                r = dl.run_model(mode, s_vals, s_thresh)
                r["scenario"] = s_name
                all_res.append(r)
            st.session_state.scenario_results = all_res
        except ValueError as exc:
            st.error(f"Scenario input error: {exc}")

    results = st.session_state.scenario_results
    if results:
        comp_df = dl.scenario_comparison_dataframe(results)
        st.dataframe(comp_df, use_container_width=True, hide_index=True)
        _plot_thermal_result(results[0], compare_results=results[1:])
        st.download_button(
            "Download Scenario Comparison (CSV)",
            data=dl.make_download_bytes(comp_df),
            file_name="antidrone_scenario_comparison.csv",
            mime="text/csv",
        )


def _render_oat_sensitivity_tab(mode: str, values: dict[str, float]) -> None:
    st.subheader("One-Parameter-at-a-Time (OAT) Sensitivity Screening")
    st.caption(
        "Evaluates local sensitivity around your current parameters using the configured simulation duration and time step."
    )
    amb, init_t, power, cap, cond = _lump_params_from_state(mode, values)
    duration_s = float(values["duration_s"])
    dt_s = float(values["dt_s"])
    var_frac = float(st.session_state.sensitivity_pct) / 100.0

    _, base_temp, _ = simulate_lumped_step(amb, init_t, power, duration_s, cap, cond, dt_s)
    baseline_final = float(base_temp[-1])

    tests = [
        ("Ambient temp (-5 °C)", amb - 5.0, power, cap, cond),
        ("Ambient temp (+5 °C)", amb + 5.0, power, cap, cond),
        (f"Heat load (-{st.session_state.sensitivity_pct:g}%)", amb, power * (1.0 - var_frac), cap, cond),
        (f"Heat load (+{st.session_state.sensitivity_pct:g}%)", amb, power * (1.0 + var_frac), cap, cond),
        (f"Thermal capacity (-{st.session_state.sensitivity_pct:g}%)", amb, power, cap * (1.0 - var_frac), cond),
        (f"Thermal capacity (+{st.session_state.sensitivity_pct:g}%)", amb, power, cap * (1.0 + var_frac), cond),
        (f"Effective conductance (-{st.session_state.sensitivity_pct:g}%)", amb, power, cap, cond * (1.0 - var_frac)),
        (f"Effective conductance (+{st.session_state.sensitivity_pct:g}%)", amb, power, cap, cond * (1.0 + var_frac)),
    ]

    rows = []
    for label, t_amb, q_w, c_jk, g_wk in tests:
        _, t_arr, _ = simulate_lumped_step(t_amb, init_t, q_w, duration_s, c_jk, g_wk, dt_s)
        final_t = float(t_arr[-1])
        rows.append({
            "Parameter Perturbation": label,
            "Final Temp (°C)": round(final_t, 2),
            "Delta vs. Baseline (°C)": round(final_t - baseline_final, 2),
        })

    sens_df = pd.DataFrame(rows)
    st.metric("Baseline Screening Final Temp", f"{baseline_final:.2f} °C")

    c_tbl, c_plt = st.columns([1.05, 1.15])
    with c_tbl:
        st.dataframe(sens_df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download Sensitivity Results (CSV)",
            data=sens_df.to_csv(index=False).encode("utf-8"),
            file_name="antidrone_sensitivity_results.csv",
            mime="text/csv",
        )
    with c_plt:
        fig, ax = plt.subplots(figsize=(7.5, 4.3))
        colors = ["#dc2626" if d > 0 else "#0284c7" for d in sens_df["Delta vs. Baseline (°C)"]]
        ax.barh(sens_df["Parameter Perturbation"], sens_df["Delta vs. Baseline (°C)"], color=colors, alpha=0.88)
        ax.axvline(0.0, color="#475569", linewidth=1.0)
        ax.set_xlabel("Temperature Change vs. Baseline [°C]")
        ax.set_title("OAT Sensitivity Impact")
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True, use_container_width=True)
        plt.close(fig)


@st.cache_data(show_spinner=False)
def _cached_stage3_study(study_name: str) -> pd.DataFrame:
    field, vals = STUDIES[study_name]
    rows = []
    for v in vals:
        changes = {field: v}
        if field == "ambient_C":
            changes["initial_component_C"] = v
            changes["initial_wall_C"] = v
        p = TWO_NODE_BASE.with_changes(**changes)
        r = dl.run_two_node(p, dl.TWO_NODE_THRESHOLD_DEFAULT)
        rows.append({
            "study": study_name,
            "parameter": field,
            "value": v,
            "unit": dl._PARAMETER_UNITS.get(field, ""),
            "component_steady_state_C": r["component_ss_C"],
            "wall_steady_state_C": r["wall_ss_C"],
            "threshold_time_s": r["threshold_num_s"],
        })
    return pd.DataFrame(rows)


def _render_stage3_tab(mode: str) -> None:
    if mode != "Two-node":
        st.info(
            "Predefined Stage 3 sensitivity studies are defined on the validated two-node model. "
            "Switch to **Two-node** mode in the sidebar to inspect Stage 3 sweeps."
        )
        return

    st.subheader("Stage 3 Reference Sensitivity Studies")
    study_name = st.selectbox("Reference study", list(STUDIES), key="stage3_study_select")
    field, _ = STUDIES[study_name]
    df = _cached_stage3_study(study_name)

    st.dataframe(df, use_container_width=True, hide_index=True)
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    ax.plot(df["value"], df["component_steady_state_C"], marker="o", label="Component steady state")
    ax.plot(df["value"], df["wall_steady_state_C"], marker="s", label="Wall steady state")
    ax.set_xlabel(f"{field} [{dl._PARAMETER_UNITS.get(field, '')}]")
    ax.set_ylabel("Steady-State Temperature [°C]")
    ax.set_title(f"Stage 3 — {study_name.replace('_', ' ').title()}")
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True, use_container_width=True)
    plt.close(fig)

    st.download_button(
        "Download Stage 3 Study (CSV)",
        data=dl.make_download_bytes(df),
        file_name=f"stage3_{study_name}.csv",
        mime="text/csv",
    )


def _render_atmosphere_tab(values: dict[str, float]) -> None:
    st.subheader("High-Altitude Atmospheric Profile (0–11,000 m ISA)")
    alt_m = float(st.session_state.altitude_m)
    atm_c, p_kpa, rho_kg_m3 = standard_atmosphere(alt_m)
    sea_c, sea_p_kpa, sea_rho = standard_atmosphere(0.0)

    c1, c2, c3 = st.columns(3)
    c1.metric("ISA Air Temperature", f"{atm_c:.2f} °C", delta=f"{atm_c - sea_c:.1f} °C vs. sea level")
    c2.metric("Atmospheric Pressure", f"{p_kpa:.2f} kPa", delta=f"{(p_kpa / sea_p_kpa - 1.0) * 100.0:.1f}% vs. sea level")
    c3.metric("Air Density", f"{rho_kg_m3:.4f} kg/m³", delta=f"{(rho_kg_m3 / sea_rho - 1.0) * 100.0:.1f}% vs. sea level")

    alt_grid = np.linspace(0.0, 11000.0, 120)
    p_grid = [standard_atmosphere(h)[1] for h in alt_grid]
    rho_grid = [standard_atmosphere(h)[2] for h in alt_grid]

    g1, g2 = st.columns(2)
    with g1:
        fig_p, ax_p = plt.subplots(figsize=(6.5, 3.8))
        ax_p.plot(alt_grid, p_grid, color="#2563eb", linewidth=2)
        ax_p.axvline(alt_m, color="#dc2626", linestyle="--", label=f"Selected ({alt_m:.0f} m)")
        ax_p.set_xlabel("Altitude [m]")
        ax_p.set_ylabel("Pressure [kPa]")
        ax_p.set_title("ISA Pressure vs. Altitude")
        ax_p.legend(fontsize=8)
        fig_p.tight_layout()
        st.pyplot(fig_p, clear_figure=True, use_container_width=True)
        plt.close(fig_p)

    with g2:
        fig_r, ax_r = plt.subplots(figsize=(6.5, 3.8))
        ax_r.plot(alt_grid, rho_grid, color="#0d9488", linewidth=2)
        ax_r.axvline(alt_m, color="#dc2626", linestyle="--", label=f"Selected ({alt_m:.0f} m)")
        ax_r.set_xlabel("Altitude [m]")
        ax_r.set_ylabel("Density [kg/m³]")
        ax_r.set_title("ISA Air Density vs. Altitude")
        ax_r.legend(fontsize=8)
        fig_r.tight_layout()
        st.pyplot(fig_r, clear_figure=True, use_container_width=True)
        plt.close(fig_r)

    st.markdown("#### Combined Environmental & Thermal Snapshot")
    env_df = pd.DataFrame([
        {"Parameter": "Selected altitude", "Value": round(alt_m, 1), "Unit": "m"},
        {"Parameter": "ISA standard temperature", "Value": round(atm_c, 2), "Unit": "°C"},
        {"Parameter": "Model ambient temperature", "Value": round(values["ambient_C"], 2), "Unit": "°C"},
        {"Parameter": "Atmospheric pressure", "Value": round(p_kpa, 3), "Unit": "kPa"},
        {"Parameter": "Air density", "Value": round(rho_kg_m3, 4), "Unit": "kg/m³"},
        {"Parameter": "Component heat generation", "Value": round(values["heat_generation_W"], 3), "Unit": "W"},
    ])
    st.dataframe(env_df, use_container_width=True, hide_index=True)

    st.markdown("#### Environmental Coverage & Scope Matrix")
    matrix_df = pd.DataFrame([
        {"Factor": "Ambient temperature", "Status": "Modelled", "Notes": "Imposed boundary condition in lumped thermal solver."},
        {"Factor": "Altitude, pressure & density", "Status": "ISA estimated", "Notes": "0–11,000 m standard atmosphere; not local weather."},
        {"Factor": "Convection coefficient (h)", "Status": "User/scenario input", "Notes": "Not automatically derived from CFD or altitude alone."},
        {"Factor": "Wind, gusts & icing/snow", "Status": "Not modelled", "Notes": "Requires dedicated external/environmental sub-models."},
        {"Factor": "Dust, vibration & reliability", "Status": "Not modelled", "Notes": "Illustrative prototype; no field reliability prediction."},
    ])
    st.dataframe(matrix_df, use_container_width=True, hide_index=True)


def _render_assumptions_tab() -> None:
    st.subheader("Model Assumptions, References & Scope Boundaries")
    with st.expander("Governing Equations", expanded=True):
        st.markdown(
            "- **Single-node:** $m c_p \\frac{dT}{dt} = Q_{\\text{gen}} - hA(T - T_{\\infty})$\n"
            "- **Two-node:** $C_c \\frac{dT_c}{dt} = Q_{\\text{gen}} - \\frac{T_c - T_w}{R_{\\text{cond}}}$ and "
            "$C_w \\frac{dT_w}{dt} = \\frac{T_c - T_w}{R_{\\text{cond}}} - \\frac{T_w - T_{\\infty}}{R_{\\text{conv}}}$\n"
            "- **ISA Troposphere (0–11,000 m):** $T(z) = 288.15 - 0.0065z\\text{ [K]}$, "
            "$P(z) = 101325\\left(\\frac{T(z)}{288.15}\\right)^{5.25588}\\text{ [Pa]}$, $\\rho = \\frac{P}{287.05 T}\\text{ [kg/m}^3\\text{]}$"
        )
    with st.expander("Engineering Assumptions & Limitations"):
        st.markdown(
            "- Temperatures are spatially uniform within each lumped node.\n"
            "- Material properties, heat generation, resistances, and boundary temperatures are held constant during a run.\n"
            "- Radiation, internal air circulation, contact resistance, structural vibration, icing, and dust accumulation are not modelled.\n"
            "- Default and example numbers are illustrative unless explicitly identified as Stage 3 reference values; this tool does not perform 3-D CFD or FEA."
        )
    with st.expander("Reference Background"):
        st.markdown(
            "- [NASA Glenn: Earth Atmosphere Equation](https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/earth-atmosphere-equation-metric/)\n"
            "- [NASA: Passive Thermal Control Engineering Guidebook](https://ntrs.nasa.gov/citations/20230013900)\n"
            "- [U.S. DLA: MIL-STD-810 Environmental Engineering Considerations](https://quicksearch.dla.mil/qaDocDetails.aspx?ident_number=35978)"
        )


# ==============================================================================
# MAIN APPLICATION ENTRYPOINT
# ==============================================================================

def main() -> None:
    _init_state()

    st.markdown(
        """
        <div class="hero-card">
            <p class="hero-title">High-Altitude Anti-Drone Management System — Thermal &amp; Atmospheric Simulator</p>
            <p class="hero-sub">Combined lumped-parameter thermal transient solver, ISA altitude profile (0–11,000 m), scenario comparison, and sensitivity analysis</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Simulation Controls")
        mode = st.radio(
            "Thermal model",
            ["Single-node", "Two-node"],
            index=0 if st.session_state.mode == "Single-node" else 1,
        )
        if mode != st.session_state.mode:
            st.session_state.mode = mode
            st.session_state.current_result = None
            st.session_state.threshold_C = (
                dl.SINGLE_THRESHOLD_DEFAULT if mode == "Single-node" else dl.TWO_NODE_THRESHOLD_DEFAULT
            )

        example = st.selectbox(
            "Documented example preset",
            list(dl.EXAMPLE_SCENARIOS),
            help="Loads documented illustrative presets; not measured hardware limits.",
        )
        b1, b2 = st.columns(2)
        with b1:
            if st.button("Load Preset", use_container_width=True):
                _load_example(example)
                st.rerun()
        with b2:
            if st.button("Reset All", use_container_width=True):
                _reset_defaults()
                st.rerun()

        st.divider()
        st.subheader("Altitude & Sensitivity")
        st.session_state.altitude_m = st.number_input(
            "Operating altitude [m]",
            min_value=0.0,
            max_value=11000.0,
            value=float(st.session_state.altitude_m),
            step=250.0,
        )
        isa_c, isa_p, _ = standard_atmosphere(st.session_state.altitude_m)
        st.caption(f"ISA @ {st.session_state.altitude_m:.0f} m: **{isa_c:.1f} °C**, **{isa_p:.1f} kPa**")
        if st.button("Sync Ambient to ISA Temp", use_container_width=True):
            _apply_isa_ambient_to_active_model()
            st.rerun()

        st.session_state.sensitivity_pct = st.number_input(
            "OAT parameter variation [%]",
            min_value=1.0,
            max_value=50.0,
            value=float(st.session_state.sensitivity_pct),
            step=1.0,
        )

        st.divider()
        st.caption(
            "Illustrative engineering & educational prototype. No 3-D CFD/FEA, "
            "live telemetry, or validated operational reliability claims."
        )

    # Top status strip
    s1, s2, s3 = st.columns(3)
    s1.info(f"**Active Model:** {mode} lumped thermal solver")
    s2.info(f"**Heat Flow Path:** Component → Wall conduction → Ambient convection")
    s3.info(f"**Altitude Context:** {st.session_state.altitude_m:.0f} m ({isa_c:.1f} °C ISA)")

    # Parameter inputs
    st.markdown("### 1. Thermal Model Parameters")
    if mode == "Single-node":
        values, threshold = _collect_single_inputs()
        st.caption("Single-node mode treats the component as one uniform lumped thermal mass with convective heat rejection.")
    else:
        values, threshold = _collect_two_inputs()
        st.caption("Two-node mode resolves component and enclosure-wall temperatures with wall-to-ambient convection.")

    if st.button("Run Thermal Simulation", type="primary", use_container_width=True):
        try:
            st.session_state.current_result = dl.run_model(mode, values, threshold)
            st.session_state.scenario_results = []
        except ValueError as exc:
            st.session_state.current_result = None
            st.error(f"Input validation error: {exc}")

    if st.session_state.current_result is not None:
        st.divider()
        _render_thermal_results(st.session_state.current_result)

    # Multi-view analysis tabs
    st.divider()
    st.markdown("### 2. Extended Analysis & Documentation")
    tab_atm, tab_scen, tab_oat, tab_s3, tab_info = st.tabs([
        "Atmosphere & Impact",
        "Scenario Comparison",
        "OAT Sensitivity",
        "Stage 3 Studies",
        "Assumptions & Scope",
    ])

    with tab_atm:
        _render_atmosphere_tab(values)
    with tab_scen:
        _render_scenarios_tab(mode)
    with tab_oat:
        _render_oat_sensitivity_tab(mode, values)
    with tab_s3:
        _render_stage3_tab(mode)
    with tab_info:
        _render_assumptions_tab()


if __name__ == "__main__":
    main()