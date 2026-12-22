# ==============================================================================
# COCHLEAR MECHANICS MULTISCALE FRAMEWORK — CORRECTED & COMPLETE PYTHON SCRIPTS
# Stages 1–3 (Eqs. 1–11), Paired 1D Harmonic Balance, and Figures 1–4 (English)
# Author: Valter Nascimento (2026)
# Dependencies: numpy, scipy, matplotlib
# ==============================================================================

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve_banded
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "grid.color": "#CBD5E1",
    "grid.linestyle": "-",
    "grid.linewidth": 0.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# ==============================================================================
# STAGE 1 — LOCAL CALIBRATION OF THE ACTIVE AMPLIFIER (1-DOF, Eqs. 1–4)
# ==============================================================================
RHO_B = 1200.0                          # kg/m^3
H_B = 4.0e-6                            # m
M_B = RHO_B * H_B                       # 0.0048 kg/m^2
F_CF = 4000.0                           # Hz
OMEGA_CF = 2.0 * np.pi * F_CF
K_B = M_B * OMEGA_CF**2                 # N/m^3
R_0 = 0.25 * np.sqrt(K_B * M_B)         # N*s/m^3
P_REF = 20.0e-6                         # Pa (ISO/ANSI)


def spl_to_pamp(L_spl_dB):
    """Eq. (3): Convert dB SPL to sinusoidal peak pressure (Pa)."""
    return P_REF * (10.0 ** (L_spl_dB / 20.0)) * np.sqrt(2.0)


def r_eff_law(v, r_0, r_act, v_sat, alpha):
    """Eq. (2): Saturating velocity-dependent active damping law."""
    return r_0 - r_act / (1.0 + (np.abs(v) / v_sat) ** alpha)


def s_min_analytical(alpha):
    """Eq. (4): Analytical lower bound for compressive slope (dB/dB)."""
    return 1.0 / (1.0 + alpha)


def solve_1dof(f_hz, L_spl_dB, alpha=3.5, r_ratio=0.996, v_sat=2.0e-3, n_cycles=45):
    """Integrate Eq. (1) with RK45 and return y_rms (m), v_rms (m/s), r_eff/r_0."""
    p_amp = spl_to_pamp(L_spl_dB)
    r_act = r_ratio * R_0
    omega = 2.0 * np.pi * f_hz
    T = n_cycles / f_hz
    t_eval = np.linspace(0.7 * T, T, 300)

    def rhs(t, state):
        y, v = state
        r = r_eff_law(v, R_0, r_act, v_sat, alpha)
        a = (p_amp * np.sin(omega * t) - r * v - K_B * y) / M_B
        return [v, a]

    sol = solve_ivp(rhs, (0.0, T), [0.0, 0.0], method="RK45",
                    t_eval=t_eval, rtol=1e-5, atol=1e-9)
    y_rms = float(np.sqrt(np.mean(sol.y[0] ** 2)))
    v_rms = float(np.sqrt(np.mean(sol.y[1] ** 2)))
    r_ratio_eff = float(np.mean(r_eff_law(sol.y[1], R_0, r_act, v_sat, alpha)) / R_0)
    return y_rms, v_rms, r_ratio_eff


def compute_q10(freqs_khz, mag_db):
    idx_peak = int(np.argmax(mag_db))
    f_peak = freqs_khz[idx_peak]
    above = np.where(mag_db >= -10.0)[0]
    if len(above) < 2:
        return np.nan
    bw = freqs_khz[above[-1]] - freqs_khz[above[0]]
    return float(f_peak / bw) if bw > 0 else np.nan


def run_stage_1():
    spl_levels = np.arange(10, 105, 5)
    y_pas, y_a20, y_a35, r_a20, r_a35 = [], [], [], [], []
    for L in spl_levels:
        yp, _, _ = solve_1dof(F_CF, L, alpha=3.5, r_ratio=0.0, v_sat=2.0e-3)
        ya2, _, rr2 = solve_1dof(F_CF, L, alpha=2.0, r_ratio=0.990, v_sat=2.0e-3)
        ya3, _, rr3 = solve_1dof(F_CF, L, alpha=3.5, r_ratio=0.996, v_sat=2.0e-3)
        y_pas.append(yp); y_a20.append(ya2); y_a35.append(ya3)
        r_a20.append(rr2); r_a35.append(rr3)

    y_pas_db = 20.0 * np.log10(np.array(y_pas) / 1e-12)
    y_a20_db = 20.0 * np.log10(np.array(y_a20) / 1e-12)
    y_a35_db = 20.0 * np.log10(np.array(y_a35) / 1e-12)
    mask = (spl_levels >= 40) & (spl_levels <= 80)
    slope_a20 = float(np.polyfit(spl_levels[mask], y_a20_db[mask], 1)[0])
    slope_a35 = float(np.polyfit(spl_levels[mask], y_a35_db[mask], 1)[0])

    freqs_khz = np.linspace(1.5, 6.5, 41)
    mags = {}
    for L in [30, 60, 85]:
        ys = np.array([solve_1dof(f * 1000.0, L, alpha=3.5, r_ratio=0.996,
                                  v_sat=2.0e-3, n_cycles=35)[0] for f in freqs_khz])
        mags[L] = 20.0 * np.log10(ys / np.max(ys))
    q60 = compute_q10(freqs_khz, mags[60])
    q85 = compute_q10(freqs_khz, mags[85])

    print(f"[Stage 1] S_min(3.5)={s_min_analytical(3.5):.3f} | "
          f"slope(a=2.0)={slope_a20:.3f} | slope(a=3.5)={slope_a35:.3f} dB/dB | "
          f"Q10(60)={q60:.2f} | Q10(85)={q85:.2f}")

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3), dpi=300)

    ax = axes[0]
    ax.axvspan(40, 80, color="#E2E8F0", alpha=0.6, label="Compressive band (40–80 dB)")
    ax.plot(spl_levels, y_pas_db, "--", color="#64748B", lw=1.7, label="Passive (1.00 dB/dB)")
    ax.plot(spl_levels, y_a20_db, "-^", color="#2563EB", lw=1.8, ms=4,
            label=f"Active α=2.0 ({slope_a20:.2f} dB/dB)")
    ax.plot(spl_levels, y_a35_db, "-o", color="#1E3A8A", lw=2.0, ms=4,
            label=f"Active α=3.5 ({slope_a35:.2f} dB/dB)")
    ax.set_title("A. I/O Curve — Stage 1 (CF = 4 kHz)", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Input Level (dB SPL)")
    ax.set_ylabel("RMS Displacement (dB re 1 pm)")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=7.8, loc="upper left")

    ax = axes[1]
    ax.axvspan(40, 80, color="#E2E8F0", alpha=0.6)
    ax.axhline(1.0, ls="--", color="#64748B", lw=1.5, label="Passive regime ($r_0$)")
    ax.plot(spl_levels, r_a20, "-^", color="#2563EB", lw=1.8, ms=4,
            label="α=2.0 ($r_{act}/r_0$=0.990)")
    ax.plot(spl_levels, r_a35, "-s", color="#1E3A8A", lw=2.0, ms=4,
            label="α=3.5 ($r_{act}/r_0$=0.996)")
    ax.set_title("B. Saturation of $r_{eff}/r_0$ vs. SPL", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Input Level (dB SPL)")
    ax.set_ylabel("$r_{eff}(v)/r_0$")
    ax.set_ylim(-0.02, 1.12)
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=7.8, loc="lower right")

    ax = axes[2]
    ax.plot(freqs_khz, mags[30], color="#16A34A", lw=2.0, label="30 dB SPL")
    ax.plot(freqs_khz, mags[60], color="#EA580C", lw=2.0, label=f"60 dB SPL ($Q_{{10}}$ = {q60:.2f})")
    ax.plot(freqs_khz, mags[85], color="#DC2626", lw=2.0, label=f"85 dB SPL ($Q_{{10}}$ = {q85:.2f})")
    ax.axhline(-10.0, ls=":", color="#334155", lw=1.2, label="−10 dB threshold ($Q_{10}$)")
    ax.set_title("C. Normalized Active Tuning (α = 3.5)", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Frequency (kHz)")
    ax.set_ylabel("Relative Magnitude (dB)")
    ax.set_ylim(-25, 1.5)
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=7.8, loc="upper right")

    plt.tight_layout()
    plt.savefig("fig1_en.png", dpi=300, facecolor="white")
    plt.close(fig)


# ==============================================================================
# STAGE 2 — COUPLED 1D FLUID–STRUCTURE LINE + IHC + MEDDIS (Eqs. 5–9)
# ==============================================================================
def greenwood_cf(x_pos, L=35.0e-3, A=165.4, a_G=2.1, k=0.88):
    return A * (10.0 ** (a_G * (1.0 - x_pos / L)) - k)


def biharmonic_d4y(y, dx):
    d4 = np.zeros_like(y)
    d4[2:-2] = (y[:-4] - 4*y[1:-3] + 6*y[2:-2] - 4*y[3:-1] + y[4:]) / dx**4
    return d4


def boltzmann_met(u_nm, G_max=12.0, u0=20.0, s0=15.0, u1=50.0, s1=35.0):
    term1 = 1.0 + np.exp(-np.clip((u_nm - u0) / s0, -50, 50))
    term2 = 1.0 + np.exp(-np.clip((u_nm - u1) / s1, -50, 50))
    return G_max / (term1 * term2)


def run_stage_2(N=80, f_stim=4000.0, L_spl=60.0, t_end=4.0e-3, dt=2.0e-6):
    L_cochlea = 35.0e-3
    x = np.linspace(0.0, L_cochlea, N)
    dx = x[1] - x[0]
    f_cf_x = greenwood_cf(x, L=L_cochlea)
    rho_fluid = 1000.0
    H_x = np.linspace(1.0e-3, 0.5e-3, N)
    m_b = 0.0048
    k_b_x = m_b * (2.0 * np.pi * f_cf_x) ** 2
    D_x = 1.0e-11
    r_0_x = 0.25 * np.sqrt(k_b_x * m_b)

    A_p = np.zeros((N, N))
    for i in range(1, N - 1):
        A_p[i, i - 1] = 1.0 / dx**2
        A_p[i, i]     = -2.0 / dx**2
        A_p[i, i + 1] = 1.0 / dx**2
    A_p[0, 0] = 1.0
    A_p[-1, -1] = 1.0
    C_f = np.diag(2.0 * rho_fluid / H_x)
    C_f[0, 0] = 0.0
    C_f[-1, -1] = 0.0
    A_p_inv = np.linalg.inv(A_p)
    M_eff = m_b * np.eye(N) - A_p_inv @ C_f
    M_eff_inv = np.linalg.inv(M_eff)

    # First-order IHC stereocilia high-pass filter (fc = 470 Hz)
    tau_hp = 1.0 / (2.0 * np.pi * 470.0)
    hp_alpha = tau_hp / (tau_hp + dt)
    u_hp = np.zeros(N)
    y_prev = np.zeros(N)

    p_amp = spl_to_pamp(L_spl)
    n_steps = int(t_end / dt)
    y = np.zeros(N); v = np.zeros(N)
    q = np.ones(N); c = np.zeros(N); w = np.zeros(N)
    t_since_spike = np.full(N, 1e-2)
    M_max, y_m, l_m, r_m, x_m = 1.0, 5.05, 2500.0, 6580.0, 66.31
    tau_abs, tau_rel, c_rel = 0.75e-3, 0.80e-3, 0.5

    y_env = np.zeros((N, n_steps))
    neurogram = np.zeros((N, n_steps))
    b_unit = np.zeros(N); b_unit[0] = 1.0
    p_unit_drive = A_p_inv @ b_unit

    def accel(t_eval, y_s, v_s):
        p_in = p_amp * np.sin(2.0 * np.pi * f_stim * t_eval)
        p_drive = p_in * p_unit_drive
        r_e = r_0_x * (1.0 - 0.996 / (1.0 + (np.abs(v_s) / 2.0e-3) ** 3.5))
        rhs = p_drive - r_e * v_s - k_b_x * y_s - D_x * biharmonic_d4y(y_s, dx)
        return M_eff_inv @ rhs

    for n in range(n_steps):
        t = n * dt
        k1y, k1v = v, accel(t, y, v)
        k2y, k2v = v + 0.5 * dt * k1v, accel(t + 0.5 * dt, y + 0.5 * dt * k1y, v + 0.5 * dt * k1v)
        k3y, k3v = v + 0.5 * dt * k2v, accel(t + 0.5 * dt, y + 0.5 * dt * k2y, v + 0.5 * dt * k2v)
        k4y, k4v = v + dt * k3v, accel(t + dt, y + dt * k3y, v + dt * k3v)
        y += (dt / 6.0) * (k1y + 2 * k2y + 2 * k3y + k4y)
        v += (dt / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)

        u_hp = hp_alpha * (u_hp + (y - y_prev))
        y_prev = y.copy()
        u_nm = np.abs(u_hp) * 1e9 * 10.0

        k_perm = 25.0 * (boltzmann_met(u_nm) / 12.0)
        dq = (y_m * (M_max - q) + x_m * w - k_perm * q) * dt
        dc = (k_perm * q - l_m * c - r_m * c) * dt
        dw = (r_m * c - x_m * w) * dt
        q = np.clip(q + dq, 0.0, M_max)
        c = np.maximum(c + dc, 0.0)
        w = np.maximum(w + dw, 0.0)

        R_sin = l_m * c
        R_n = (R_sin / (1.0 + tau_abs * R_sin)) * (1.0 - c_rel * np.exp(-t_since_spike / tau_rel))
        y_env[:, n] = np.abs(y) * 1e9
        neurogram[:, n] = R_n

    print(f"[Stage 2] max|y|={np.max(y_env):.2f} nm | max R_neural={np.max(neurogram):.2f} sp/s")

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.5), dpi=300)
    extent = [0.0, t_end * 1e3, 0.0, L_cochlea * 1e3]

    im0 = axes[0].imshow(y_env, aspect="auto", origin="lower", extent=extent, cmap="viridis")
    axes[0].set_title("A. BM Envelope $|y(x, t)|$ (60 dB SPL, 4 kHz)", fontweight="bold", fontsize=10.5)
    axes[0].set_xlabel("Time (ms)")
    axes[0].set_ylabel("Cochlear Position x (mm: Base → Apex)")
    fig.colorbar(im0, ax=axes[0], label="Displacement (nm)")

    im1 = axes[1].imshow(neurogram, aspect="auto", origin="lower", extent=extent, cmap="inferno")
    axes[1].set_title("B. Space-Time Neurogram (IHC + Meddis)", fontweight="bold", fontsize=10.5)
    axes[1].set_xlabel("Time (ms)")
    axes[1].set_ylabel("Cochlear Position x (mm: Base → Apex)")
    fig.colorbar(im1, ax=axes[1], label="Firing Rate (spikes/s)")

    plt.tight_layout()
    plt.savefig("fig2_en.png", dpi=300, facecolor="white")
    plt.close(fig)


# ==============================================================================
# STAGE 3 — MOC EFFERENT REFLEX AND PSRI BIOMARKER (Eqs. 10–11)
# ==============================================================================
def simulate_moc_psri(L_spl_dB, k_scale=637.5, R_gain=4.13, T_dur=0.250, dt=5.0e-5,
                      moc_on=True, tau_moc=0.080, beta_moc=0.0045,
                      M_max=1.0, y_m=5.05, l_m=2500.0, r_m=6580.0, x_m=66.31,
                      tau_abs=0.75e-3, tau_rel=0.80e-3, c_rel=0.5):
    n_steps = int(T_dur / dt)
    t_arr = np.linspace(0.0, T_dur, n_steps)
    p_amp = spl_to_pamp(L_spl_dB)
    q, c, w = M_max, 0.0, 0.0
    R_bar = 0.0
    g_hist = np.ones(n_steps)
    q_hist = np.zeros(n_steps)
    r_hist = np.zeros(n_steps)

    for i, t in enumerate(t_arr):
        g_moc = 1.0 / (1.0 + beta_moc * R_bar) if moc_on else 1.0
        drive_eff = p_amp * (1.0 / (1.0 + 0.05 * p_amp)) * g_moc
        u_nm = 25.0 * (drive_eff / (drive_eff + 0.005)) + 5.0
        k_perm = k_scale * (boltzmann_met(u_nm) / 12.0)

        dq = (y_m * (M_max - q) + x_m * w - k_perm * q) * dt
        dc = (k_perm * q - l_m * c - r_m * c) * dt
        dw = (r_m * c - x_m * w) * dt
        q = float(np.clip(q + dq, 0.0, M_max))
        c = max(c + dc, 0.0)
        w = max(w + dw, 0.0)

        R_sin = R_gain * l_m * c
        R_neural = (R_sin / (1.0 + tau_abs * R_sin)) * (1.0 - c_rel * np.exp(-(t + 1e-4) / tau_rel))
        R_bar = max(R_bar + ((R_neural - R_bar) / tau_moc) * dt, 0.0)
        g_hist[i] = g_moc
        q_hist[i] = q / M_max
        r_hist[i] = R_neural

    psri_mean = float(_trapz(1.0 - q_hist, t_arr) / T_dur)
    return t_arr * 1e3, g_hist, q_hist, r_hist, psri_mean


def run_stage_3():
    levels = [50, 65, 85, 95]
    psri_off, psri_on = [], []
    data_on, data_off = {}, {}
    for L in levels:
        t_ms, _, qf, _, po = simulate_moc_psri(L, moc_on=False)
        _, g_on, qn, rn, pn = simulate_moc_psri(L, moc_on=True)
        psri_off.append(po)
        psri_on.append(pn)
        data_off[L] = (t_ms, qf)
        data_on[L] = (t_ms, g_on, qn, rn)
        print(f"[Stage 3] {L:2d} dB | g_MOC={g_on[-1]:.4f} | q_OFF={qf[-1]:.4f} | "
              f"q_ON={qn[-1]:.4f} | PSRI_OFF={po:.4f} | PSRI_ON={pn:.4f} | "
              f"Final_PSRI_ON={1-qn[-1]:.4f} | R={rn[-1]:.2f} sp/s")

    t_ms = data_on[65][0]
    g65, g85 = data_on[65][1], data_on[85][1]
    q65_off, q65_on = data_off[65][1], data_on[65][2]
    q85_off, q85_on = data_off[85][1], data_on[85][2]

    # Okabe-Ito colorblind-safe palette
    c_65 = "#0072B2"
    c_85 = "#D55E00"
    c_ref = "#334155"
    c_off_bar = "#CBD5E1"
    c_on_bar = "#0072B2"

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4), dpi=300)

    ax = axes[0]
    ax.plot(t_ms, g65, "-", color=c_65, lw=2.1, label=f"65 dB SPL ($g_{{final}}$ = {g65[-1]:.3f})")
    ax.plot(t_ms, g85, "-.", color=c_85, lw=2.1, label=f"85 dB SPL ($g_{{final}}$ = {g85[-1]:.3f})")
    ax.axhline(1.0, ls="--", color=c_ref, lw=1.4, label="MOC OFF ($g_{MOC}$ = 1.000)")
    ax.set_title("(a) Efferent Attenuation $g_{MOC}(t)$", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Efferent Gain $g_{MOC}$")
    ax.set_ylim(0.88, 1.02)
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8.0, loc="center right", bbox_to_anchor=(0.98, 0.72), frameon=True, facecolor="white", framealpha=0.95)

    ax = axes[1]
    ax.plot(t_ms, q65_on, "-", color=c_65, lw=2.1, zorder=2, label=f"65 dB MOC ON ({q65_on[-1]:.3f})")
    ax.plot(t_ms, q65_off, "--", color=c_65, lw=1.5, dashes=(5, 3), zorder=3, label=f"65 dB MOC OFF ({q65_off[-1]:.3f})")
    ax.plot(t_ms, q85_on, "-.", color=c_85, lw=2.1, zorder=2, label=f"85 dB MOC ON ({q85_on[-1]:.3f})")
    ax.plot(t_ms, q85_off, ":", color=c_85, lw=1.8, zorder=3, label=f"85 dB MOC OFF ({q85_off[-1]:.3f})")
    ax.set_title("(b) Free Vesicular Pool $q(t)/M_{max}$", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Free Fraction ($q / M_{max}$)")
    ax.set_ylim(0.05, 1.05)
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8.0, loc="upper right")

    ax = axes[2]
    idx = np.arange(len(levels))
    w = 0.36
    ax.bar(idx - w / 2, psri_off, width=w, color=c_off_bar, edgecolor="#475569",
           linewidth=0.8, hatch="//", label="MOC OFF")
    ax.bar(idx + w / 2, psri_on, width=w, color=c_on_bar, edgecolor="#0F172A",
           linewidth=0.8, label="MOC ON")
    for i in range(len(levels)):
        ax.text(idx[i] - w / 2, psri_off[i] + 0.004, f"{psri_off[i]:.3f}",
                ha="center", va="bottom", fontsize=7.0, color="#334155")
        ax.text(idx[i] + w / 2, psri_on[i] + 0.004, f"{psri_on[i]:.3f}",
                ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#004C78")
    ax.set_title("(c) Synaptic Risk Index (Mean PSRI)", fontweight="bold", fontsize=10.5)
    ax.set_xticks(idx)
    ax.set_xticklabels([f"{L} dB" for L in levels])
    ax.set_xlabel("Input Level (dB SPL)")
    ax.set_ylabel("PSRI (dimensionless, zoomed 0.65–0.90)")
    ax.set_ylim(0.65, 0.90)
    ax.grid(axis="y", alpha=0.35)
    ax.legend(fontsize=8.0, loc="upper left")

    plt.tight_layout()
    plt.savefig("fig3_v3.pdf", facecolor="white", bbox_inches="tight")
    plt.savefig("fig3_v3_en.png", dpi=600, facecolor="white", bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# STAGE 4 — PAIRED 1D HARMONIC BALANCE (FAST TRIDIAGONAL SOLVER)
# ==============================================================================
def solve_1d_harmonic_balance(f_hz, L_spl_dB, active=True, alpha=3.5,
                              r_ratio=0.992, N=200, n_iter=20):
    L = 35.0e-3
    x = np.linspace(0.0, L, N)
    dx = x[1] - x[0]
    inv_dx2 = 1.0 / dx**2
    f_cf = greenwood_cf(x, L=L)
    rho = 1000.0
    H_x = np.linspace(1.0e-3, 0.5e-3, N)
    m_b1d = 0.05
    k_b = m_b1d * (2.0 * np.pi * f_cf) ** 2
    r_0 = 0.22 * np.sqrt(k_b * m_b1d)
    r_act = (r_ratio if active else 0.0) * r_0
    v_sat = np.geomspace(5.93e-5, 3.79e-7, N)

    omega = 2.0 * np.pi * f_hz
    p_in = spl_to_pamp(L_spl_dB)
    r_eff = r_0 - r_act
    rhs = np.zeros(N, dtype=complex)
    rhs[0] = p_in

    ab = np.zeros((3, N), dtype=complex)
    ab[0, 2:] = inv_dx2   # superdiagonal
    ab[2, :-2] = inv_dx2  # subdiagonal

    for _ in range(n_iter):
        Z_bm = 1j * omega * m_b1d + r_eff + k_b / (1j * omega)
        coup = (2.0 * 1j * omega * rho) / (H_x * Z_bm)
        ab[1, 0] = 1.0
        ab[1, 1:-1] = -2.0 * inv_dx2 - coup[1:-1]
        ab[1, -1] = 1.0
        dp = solve_banded((1, 1), ab, rhs)
        V = dp / Z_bm
        if not active:
            break
        r_new = r_0 - r_act / (1.0 + (np.abs(V) / v_sat) ** alpha)
        r_eff = 0.5 * r_eff + 0.5 * r_new

    Y = V / (1j * omega)
    return x, np.abs(Y), np.abs(V)


def run_stage_4(N=200, n_freqs=90):
    freqs = np.geomspace(50.0, 18000.0, n_freqs)
    L = 35.0e-3
    x = np.linspace(0.0, L, N)
    x_mm = x * 1e3
    cf_greenwood = greenwood_cf(x, L=L)

    Y30_act = np.zeros((n_freqs, N))
    Y85_act = np.zeros((n_freqs, N))
    Y30_pas = np.zeros((n_freqs, N))
    Y85_pas = np.zeros((n_freqs, N))

    for k, f in enumerate(freqs):
        _, Y30_act[k], _ = solve_1d_harmonic_balance(f, 30.0, active=True, N=N)
        _, Y85_act[k], _ = solve_1d_harmonic_balance(f, 85.0, active=True, N=N)
        _, Y30_pas[k], _ = solve_1d_harmonic_balance(f, 30.0, active=False, N=N)
        _, Y85_pas[k], _ = solve_1d_harmonic_balance(f, 85.0, active=False, N=N)

    eps = 1e-30
    y30_act_db = 20.0 * np.log10(np.maximum(Y30_act.max(axis=0), eps) / 1e-12)
    y85_act_db = 20.0 * np.log10(np.maximum(Y85_act.max(axis=0), eps) / 1e-12)
    y30_pas_db = 20.0 * np.log10(np.maximum(Y30_pas.max(axis=0), eps) / 1e-12)
    y85_pas_db = 20.0 * np.log10(np.maximum(Y85_pas.max(axis=0), eps) / 1e-12)
    diff_db = y85_act_db - y30_act_db

    cf30_act = freqs[np.argmax(Y30_act, axis=0)]
    cf85_act = freqs[np.argmax(Y85_act, axis=0)]
    q10_30 = np.full(N, np.nan)
    for i in range(1, N - 1):
        col = Y30_act[:, i]
        if col.max() <= 0:
            continue
        mag = 20.0 * np.log10(np.maximum(col, eps) / col.max())
        above = np.where(mag >= -10.0)[0]
        if len(above) >= 2:
            bw = freqs[above[-1]] - freqs[above[0]]
            if bw > 0:
                q10_30[i] = cf30_act[i] / bw

    win = (x_mm >= 2.0) & (x_mm <= 32.0)
    print(f"[Stage 4] ΔL_BM (2–32 mm): mean={diff_db[win].mean():.2f} dB | "
          f"min={diff_db[win].min():.2f} dB | max={diff_db[win].max():.2f} dB")

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), dpi=300)
    # fig.suptitle removed for PRE compliance

    ax = axes[0, 0]
    ax.plot(x_mm, y85_act_db, "-", color="#DC2626", lw=2.0, label="Active 85 dB SPL (NOISY)")
    ax.plot(x_mm, y30_act_db, "-", color="#2563EB", lw=2.0, label="Active 30 dB SPL (CTRL)")
    ax.plot(x_mm, y85_pas_db, "--", color="#DC2626", lw=1.2, alpha=0.75, label="Passive 85 dB (Oliveira et al.)")
    ax.plot(x_mm, y30_pas_db, "--", color="#2563EB", lw=1.2, alpha=0.75, label="Passive 30 dB (Oliveira et al.)")
    ax.set_title("A. Longitudinal Peak Displacement (cf. Fig. 9A)", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Cochlear Position x (mm)")
    ax.set_ylabel("RMS Displacement (dB re 1 pm)")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.axhspan(25, 32, color="#BBF7D0", alpha=0.55, label="Compressive target band (25–32 dB)")
    ax.axhline(55.0, ls="--", color="#111827", lw=1.8, label="Passive (~55.0 dB linear)")
    ax.plot(x_mm[1:-1], diff_db[1:-1], color="#A21CAF", lw=2.0, label="Active α=3.5 (compressed)")
    ax.set_title("B. Difference NOISY − CTRL (cf. Fig. 9B)", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Cochlear Position x (mm)")
    ax.set_ylabel("Δ RMS Displacement (dB)")
    ax.set_ylim(15, 61)
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.semilogy(x_mm, cf_greenwood, "--", color="#111827", lw=1.8, label="Theoretical Greenwood (Eq. 5)")
    ax.semilogy(x_mm[1:-1], cf30_act[1:-1], color="#2563EB", lw=1.8, label="Active 30 dB SPL (CTRL)")
    ax.semilogy(x_mm[1:-1], cf85_act[1:-1], color="#DC2626", lw=1.5, alpha=0.85, label="Active 85 dB SPL (NOISY)")
    ax.axhline(200.0, ls=":", color="#F59E0B", lw=1.5, label="Apical limit Oliveira et al. (200 Hz)")
    ax.set_title("C. Longitudinal CF(x) Profile (cf. Fig. 11)", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Cochlear Position x (mm)")
    ax.set_ylabel("Characteristic Frequency (Hz)")
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.plot(x_mm[1:-1], q10_30[1:-1], color="#2563EB", lw=1.8, label="Active 30 dB SPL (high selectivity)")
    ax.axvline(24.0, ls=":", color="#F59E0B", lw=1.5, label="Oliveira et al. truncation (~24 mm)")
    ax.set_title("D. Longitudinal $Q_{10}(x)$ Profile (cf. Fig. 12)", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Cochlear Position x (mm)")
    ax.set_ylabel("Quality Factor $Q_{10}$")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("fig4_en.png", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    run_stage_1()
    run_stage_2()
    run_stage_3()
    run_stage_4()
    print("All 4 English figures generated successfully: fig1_en.png .. fig4_en.png")

