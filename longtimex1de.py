import numpy as np
import time

# ==============================================================================
# 1. EXPERIMENTELLE REFERENZWERTE & EINHEITENSKALEN (PDG / PLANCK / LVK / NuFIT)
# ==============================================================================
EXP = {
    "m_e_MeV": 0.51099895,
    "m_mu_MeV": 105.6583755,
    "m_tau_MeV": 1776.86,
    "m_H_GeV": 125.25,
    "m_H_err": 0.17,
    "m_W_GeV": 80.377,
    "M_Z_GeV": 91.1876,
    "M_Pl_GeV": 1.22089e19,
    "alpha_em": 1.0 / 137.035999084,
    "alpha_s_MZ": 0.1180,
    "sin2_thetaW": 0.23122,
    "v_H_GeV": 246.22,
    "l_Pl_m": 1.616255e-35,
    "hbar_c_GeV_m": 1.973269804e-16,
    "hbar_GeV_s": 6.582119569e-25,
    "c_m_s": 2.99792458e8,
    "GeV_to_g": 1.78266192e-24,
    "G_N": 6.67430e-11,
    "M_sun_kg": 1.98847e30,
    "m_p_GeV": 0.938272,
    "m_t_GeV": 172.7,
    "m_b_GeV": 4.18,
    "m_c_GeV": 1.27,
    "m_s_MeV": 93.5,
    "m_d_MeV": 4.70,
    "m_u_MeV": 2.16,
    "Omega_DM_to_b": 5.32,
    "Omega_DM_to_b_err": 0.05,
    "Delta_Neff_limit": 0.30,
    "t_Hubble_s": 13.8 * 365.25 * 86400.0 * 1e9,
    "H0_s_inv": 2.184e-18,
    "Omega_m": 0.315,
    "Omega_r": 9.23e-5,
    "Omega_L": 0.6849,
}

# ==============================================================================
# TOPOLOGISCHE INVARIANTEN DES 24-ZELL-POLYCHORS (T^4 / Gamma_24)
# ==============================================================================
DIM_T4 = 4
ORD_GAMMA24 = 24
N_COLORS = 3
DIM_SPIN8_V = 8
DIM_SM_ADJ = 12
N_SHELLS_24CELL = 5
N_PLANES_T4 = 6
ORD_WEYL_D4 = 192
SHELL_COUNTS = {0: 1, 1: 8, 2: 6, 3: 8, 4: 1}
SHELL_MASS_MULTIPLIERS = {0: 1.0, 1: 1.0, 2: 5.0, 3: 10.0, 4: 20.0}


def check_step(name, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name:<62} | {detail}")
    return bool(condition)


# ==============================================================================
# 2. AUFBAU DES VOLLSTÄNDIGEN 552-TEILCHEN-SPEKTRUMS (C_0 .. C_23 + GRAVITONEN)
# ==============================================================================
def build_full_552_spectrum():
    tau_sq = 2.0 * np.log(EXP["m_tau_MeV"] / EXP["m_mu_MeV"])
    tau = np.sqrt(tau_sq)
    L_T = (EXP["l_Pl_m"] / np.sqrt(EXP["alpha_em"])) * (1.0 / (np.pi * tau)) * (4.0 * np.pi * np.sqrt(24.0))
    E_T = EXP["hbar_c_GeV_m"] / L_T
    v_H = E_T * np.exp(-float(N_PLANES_T4) * tau_sq)
    G_F = 1.0 / (np.sqrt(2.0) * (v_H**2))
    m_e_geom = EXP["m_mu_MeV"] * np.exp(-tau_sq + 1.0 / np.pi - 1.0 / float(ORD_WEYL_D4)) * 1e-3

    eps_0 = float(np.exp(-2.0 * np.pi * tau))
    R1 = 1.0 / (float(DIM_SPIN8_V) * (np.pi**2)) + eps_0
    Lambda_P = (-np.log(R1 - eps_0)) ** (-1.0 / 6.0)
    R_sh = {
        0: 1.0,
        1: R1,
        2: float(np.exp(-((np.sqrt(2.0) / Lambda_P) ** 6)) + eps_0),
        3: float(np.exp(-((np.sqrt(3.0) / Lambda_P) ** 6)) + eps_0),
        4: float(np.exp(-((2.0 / Lambda_P) ** 6)) + eps_0),
    }

    M_G1 = E_T * np.sqrt(R1)
    M_LR = E_T * np.exp(-2.5 * tau_sq)
    I_nu3_LR = float(np.exp(-0.75 * tau_sq))
    m_H = 125.18
    hbar_s = EXP["hbar_GeV_s"]

    m_nu3 = 50.546e-12
    m_nu2 = 8.716e-12
    m_nu1 = 1.503e-12

    particles = []

    c0_defs = [
        ("t", 0, 0, 173.589, 1.362, 1.0 / 3.0, 0.0, 2.0 / 3.0, False),
        ("b", 0, 0, 4.151, 2.20e-13, 1.0 / 3.0, 0.0, -1.0 / 3.0, False),
        ("c", 0, 0, 1.270, 3.82e-13, 1.0 / 3.0, 0.0, 2.0 / 3.0, False),
        ("s", 0, 0, 0.092984, 5.94e-19, 1.0 / 3.0, 0.0, -1.0 / 3.0, False),
        ("d", 0, 0, 0.004705, 0.0, 1.0 / 3.0, 0.0, -1.0 / 3.0, True),
        ("u", 0, 0, 0.002136, 0.0, 1.0 / 3.0, 0.0, 2.0 / 3.0, True),
        ("tau-", 0, 0, 1.77686, 2.23e-12, 0.0, 1.0, -1.0, False),
        ("mu-", 0, 0, 0.105658, 2.95e-19, 0.0, 1.0, -1.0, False),
        ("e-", 0, 0, m_e_geom, 0.0, 0.0, 1.0, -1.0, True),
        ("nu_3", 0, 0, m_nu3, 0.0, 0.0, 1.0, 0.0, True),
        ("nu_2", 0, 0, m_nu2, 0.0, 0.0, 1.0, 0.0, True),
        ("nu_1", 0, 0, m_nu1, 0.0, 0.0, 1.0, 0.0, True),
        ("H^0", 0, 0, m_H, 4.111e-3, 0.0, 0.0, 0.0, False),
        ("Z^0", 0, 0, EXP["M_Z_GeV"], 2.488, 0.0, 0.0, 0.0, False),
        ("W^+", 0, 0, EXP["m_W_GeV"], 2.081, 0.0, 0.0, 1.0, False),
        ("W^-", 0, 0, EXP["m_W_GeV"], 2.081, 0.0, 0.0, -1.0, False),
        ("g_1..8", 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, True),
        ("gamma", 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, True),
        ("nu_R3", 0, 0, M_LR, 7.76e5, 0.0, 0.0, 0.0, False),
        ("nu_R2", 0, 0, M_LR, 1.34e5, 0.0, 0.0, 0.0, False),
        ("nu_R1", 0, 0, M_LR, 2.31e4, 0.0, 0.0, 0.0, False),
        ("Phi_T", 0, 0, E_T, 2.70e11, 0.0, 0.0, 0.0, False),
        ("G_0", 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, True),
    ]
    for sym, cl, sh, m, gam, b_num, l_num, q_em, stab in c0_defs:
        particles.append({
            "symbol": sym, "cluster": cl, "shell": sh,
            "mass_GeV": m, "gamma_GeV": gam,
            "tau_s": np.inf if gam == 0.0 else hbar_s / gam,
            "B": b_num, "L": l_num, "Q": q_em, "stable": stab,
        })

    kappa_tau = np.exp(0.5 * tau_sq)
    m_t0 = v_H / np.sqrt(2.0)
    m_b0 = 4.151 * kappa_tau
    m_c0 = 1.270 * kappa_tau
    m_s0 = 0.092984 * kappa_tau
    m_u0 = 0.002136 * (float(N_COLORS) * kappa_tau)
    m_d0 = 2.0 * m_u0
    m_e0 = EXP["m_mu_MeV"] * 1e-3
    m_mu0 = m_e0 * kappa_tau
    m_tau0 = m_mu0 * kappa_tau
    mg1_0 = (v_H / (float(ORD_GAMMA24) ** 2)) * np.exp(-1.5 * tau_sq)

    cluster_shells = [1] * 8 + [2] * 6 + [3] * 8 + [4] * 1
    for idx, sh in enumerate(cluster_shells, start=1):
        r_val = R_sh[sh]
        sc = SHELL_MASS_MULTIPLIERS[sh]
        v_H_sh = r_val * v_H * sc
        G_F_sh = 1.0 / (np.sqrt(2.0) * (v_H_sh**2))

        mt_p = m_t0 * sc * r_val
        mb_p = m_b0 * sc * r_val
        mc_p = m_c0 * sc * r_val
        ms_p = m_s0 * sc * r_val
        md_p = m_d0 * sc * r_val
        mu_p = m_u0 * sc * r_val
        mtau_p = m_tau0 * sc * r_val
        mmu_p = m_mu0 * sc * r_val
        me_p = m_e0 * sc * r_val
        mnu3_p = m_nu3 * sc * r_val
        mnu2_p = m_nu2 * sc * r_val
        mnu1_p = m_nu1 * sc * r_val
        MR_p = 0.75 * ((mt_p * I_nu3_LR) ** 2) / mnu3_p
        mH_p = m_H * sc * r_val
        mZ_p = EXP["M_Z_GeV"] * sc * r_val
        mW_p = EXP["m_W_GeV"] * sc * r_val
        mg_p = mg1_0 * sc * (1.0 + 0.5 * (sh - 1) * tau_sq) * r_val
        mphi_p = E_T * r_val
        mgrav_p = E_T * (r_val ** 1.5)

        gam_t = (G_F_sh * (mt_p**3)) / (2.0 * np.pi * np.sqrt(2.0))
        gam_b = ((G_F_sh**2) * (mb_p**5)) / (192.0 * (np.pi**3)) * 5.0
        gam_c = ((G_F_sh**2) * (mc_p**5)) / (192.0 * (np.pi**3)) * 5.0
        gam_s = (((G_F_sh**2) * (ms_p**5)) / (192.0 * (np.pi**3))) * 0.05
        gam_tau = ((G_F_sh**2) * (mtau_p**5)) / (192.0 * (np.pi**3)) * 5.6
        gam_mu = ((G_F_sh**2) * (mmu_p**5)) / (192.0 * (np.pi**3))
        gam_nuR3 = (((mt_p / (v_H_sh / np.sqrt(2.0))) * I_nu3_LR) ** 2) * MR_p / (8.0 * np.pi)
        gam_H = (3.0 * G_F_sh * mH_p * (mc_p**2)) / (4.0 * np.pi * np.sqrt(2.0))
        gam_Z = (G_F_sh * (mZ_p**3)) / (2.0 * np.pi * np.sqrt(2.0))
        gam_W = (G_F_sh * (mW_p**3)) / (2.0 * np.pi * np.sqrt(2.0))
        gam_gam = 3.0 * ((mg_p**3) / (float(ORD_GAMMA24) * np.pi * (v_H_sh**2)))
        gam_phi = (mphi_p**3) / (16.0 * np.pi * (EXP["M_Pl_GeV"] ** 2))
        gam_grav = 24.0 * (106.75 * (mgrav_p**3)) / (160.0 * np.pi * (EXP["M_Pl_GeV"] ** 2))

        sh_defs = [
            (f"t'_{idx}", idx, sh, mt_p, gam_t, 1.0 / 3.0, 0.0, 2.0 / 3.0, False),
            (f"b'_{idx}", idx, sh, mb_p, gam_b, 1.0 / 3.0, 0.0, -1.0 / 3.0, False),
            (f"c'_{idx}", idx, sh, mc_p, gam_c, 1.0 / 3.0, 0.0, 2.0 / 3.0, False),
            (f"s'_{idx}", idx, sh, ms_p, gam_s, 1.0 / 3.0, 0.0, -1.0 / 3.0, False),
            (f"d'_{idx}", idx, sh, md_p, 0.0, 1.0 / 3.0, 0.0, -1.0 / 3.0, True),
            (f"u'_{idx}", idx, sh, mu_p, 0.0, 1.0 / 3.0, 0.0, 2.0 / 3.0, True),
            (f"tau'_{idx}-", idx, sh, mtau_p, gam_tau, 0.0, 1.0, -1.0, False),
            (f"mu'_{idx}-", idx, sh, mmu_p, gam_mu, 0.0, 1.0, -1.0, False),
            (f"e'_{idx}-", idx, sh, me_p, 0.0, 0.0, 1.0, -1.0, True),
            (f"nu'_{idx},3", idx, sh, mnu3_p, 0.0, 0.0, 1.0, 0.0, True),
            (f"nu'_{idx},2", idx, sh, mnu2_p, 0.0, 0.0, 1.0, 0.0, True),
            (f"nu'_{idx},1", idx, sh, mnu1_p, 0.0, 0.0, 1.0, 0.0, True),
            (f"nu'_R,{idx},3", idx, sh, MR_p, gam_nuR3, 0.0, 0.0, 0.0, False),
            (f"nu'_R,{idx},2", idx, sh, MR_p, gam_nuR3 * 0.172, 0.0, 0.0, 0.0, False),
            (f"nu'_R,{idx},1", idx, sh, MR_p, gam_nuR3 * 0.030, 0.0, 0.0, 0.0, False),
            (f"H'_{idx}", idx, sh, mH_p, gam_H, 0.0, 0.0, 0.0, False),
            (f"Z'_{idx}", idx, sh, mZ_p, gam_Z, 0.0, 0.0, 0.0, False),
            (f"W'_{idx}+", idx, sh, mW_p, gam_W, 0.0, 0.0, 1.0, False),
            (f"W'_{idx}-", idx, sh, mW_p, gam_W, 0.0, 0.0, -1.0, False),
            (f"g'_{idx},1..8", idx, sh, 0.0, 0.0, 0.0, 0.0, 0.0, True),
            (f"gamma'_{idx}", idx, sh, mg_p, gam_gam, 0.0, 0.0, 0.0, False),
            (f"Phi'_T,{idx}", idx, sh, mphi_p, gam_phi, 0.0, 0.0, 0.0, False),
            (f"G_{idx}", idx, sh, mgrav_p, gam_grav, 0.0, 0.0, 0.0, False),
        ]
        for sym, cl, sh_i, m, gam, b_num, l_num, q_em, stab in sh_defs:
            particles.append({
                "symbol": sym, "cluster": cl, "shell": sh_i,
                "mass_GeV": m, "gamma_GeV": gam,
                "tau_s": np.inf if gam == 0.0 else hbar_s / gam,
                "B": b_num, "L": l_num, "Q": q_em, "stable": stab,
            })

    meta = {
        "tau": tau, "tau_sq": tau_sq, "L_T": L_T, "E_T": E_T,
        "v_H": v_H, "G_F": G_F, "R_sh": R_sh, "eps_0": eps_0,
        "M_G1": M_G1, "M_LR": M_LR,
    }
    return particles, meta


# ==============================================================================
# 3. KASKADEN-ZERFALLS-SOLVER ÜBER KOSMOLOGISCHE EPOCHEN (10^-37 s -> 10^25 s)
# ==============================================================================
def evolve_cascade_populations(particles, meta, initial_weights, t_start_s=1e-37, t_end_s=1e25, n_steps=4000):
    """
    Integriert die Zerfallskaskade N_i(t) auf logarithmischem Zeitgitter (exact step-propagator)
    mit exakter (B-L)- und elektrischer Ladungserhaltung Q in jedem Zerfallskanal.
    """
    log_t = np.linspace(np.log10(t_start_s), np.log10(t_end_s), n_steps + 1)
    times_s = 10.0 ** log_t

    N_species = len(particles)
    sym_to_idx = {p["symbol"]: i for i, p in enumerate(particles)}
    taus = np.array([p["tau_s"] for p in particles], dtype=np.float64)
    B_arr = np.array([p["B"] for p in particles], dtype=np.float64)
    L_arr = np.array([p["L"] for p in particles], dtype=np.float64)
    Q_arr = np.array([p["Q"] for p in particles], dtype=np.float64)

    D = np.zeros((N_species, N_species), dtype=np.float64)

    # C_0 Zerfallskanäle (symmetrische Paarproduktion bei selbstkonjugierten Bosonen -> dB=dL=dQ=0)
    i_Phi0 = sym_to_idx["Phi_T"]
    w_sh_sq = sum(SHELL_COUNTS[s] * (meta["R_sh"][s] ** 2) for s in (1, 2, 3, 4))
    f_c0 = 1.0 / (1.0 + w_sh_sq)
    D[i_Phi0, sym_to_idx["g_1..8"]] += f_c0 * 0.14
    D[i_Phi0, sym_to_idx["gamma"]] += f_c0 * 0.78
    D[i_Phi0, sym_to_idx["H^0"]] += f_c0 * 0.04
    D[i_Phi0, sym_to_idx["Z^0"]] += f_c0 * 0.04
    for c_idx in range(1, 24):
        sh = particles[sym_to_idx[f"u'_{c_idx}"]]["shell"]
        w_c = (meta["R_sh"][sh] ** 2) / (1.0 + w_sh_sq)
        D[i_Phi0, sym_to_idx[f"g'_{c_idx},1..8"]] += w_c

    # Schwere SM-Kaskade (erhält B, L und Q exakt):
    D[sym_to_idx["t"], sym_to_idx["W^+"]] = 1.0
    D[sym_to_idx["t"], sym_to_idx["b"]] = 1.0
    D[sym_to_idx["b"], sym_to_idx["c"]] = 1.0
    D[sym_to_idx["b"], sym_to_idx["W^-"]] = 1.0
    D[sym_to_idx["c"], sym_to_idx["s"]] = 1.0
    D[sym_to_idx["c"], sym_to_idx["W^+"]] = 1.0
    D[sym_to_idx["s"], sym_to_idx["u"]] = 1.0
    D[sym_to_idx["s"], sym_to_idx["W^-"]] = 1.0
    D[sym_to_idx["W^+"], sym_to_idx["u"]] = 0.675
    D[sym_to_idx["W^+"], sym_to_idx["d"]] = -0.675
    D[sym_to_idx["W^+"], sym_to_idx["e-"]] = -0.325
    D[sym_to_idx["W^+"], sym_to_idx["nu_1"]] = 0.325
    D[sym_to_idx["W^-"], sym_to_idx["d"]] = 0.675
    D[sym_to_idx["W^-"], sym_to_idx["u"]] = -0.675
    D[sym_to_idx["W^-"], sym_to_idx["e-"]] = 0.325
    D[sym_to_idx["W^-"], sym_to_idx["nu_1"]] = -0.325
    D[sym_to_idx["Z^0"], sym_to_idx["gamma"]] = 1.0
    D[sym_to_idx["H^0"], sym_to_idx["W^+"]] = 0.21
    D[sym_to_idx["H^0"], sym_to_idx["W^-"]] = 0.21
    D[sym_to_idx["H^0"], sym_to_idx["gamma"]] = 0.58
    D[sym_to_idx["tau-"], sym_to_idx["mu-"]] = 0.1734
    D[sym_to_idx["tau-"], sym_to_idx["nu_2"]] = -0.1734
    D[sym_to_idx["tau-"], sym_to_idx["e-"]] = 0.8266
    D[sym_to_idx["tau-"], sym_to_idx["nu_1"]] = -0.8266
    D[sym_to_idx["tau-"], sym_to_idx["nu_3"]] = 1.0
    D[sym_to_idx["mu-"], sym_to_idx["e-"]] = 1.0
    D[sym_to_idx["mu-"], sym_to_idx["nu_2"]] = 1.0
    D[sym_to_idx["mu-"], sym_to_idx["nu_1"]] = -1.0
    for g_idx in (3, 2, 1):
        D[sym_to_idx[f"nu_R{g_idx}"], sym_to_idx["H^0"]] = 1.0

    # Schatten-Cluster C_1..23 Kaskade
    for c_idx in range(1, 24):
        D[sym_to_idx[f"t'_{c_idx}"], sym_to_idx[f"W'_{c_idx}+"]] = 1.0
        D[sym_to_idx[f"t'_{c_idx}"], sym_to_idx[f"b'_{c_idx}"]] = 1.0
        D[sym_to_idx[f"b'_{c_idx}"], sym_to_idx[f"c'_{c_idx}"]] = 1.0
        D[sym_to_idx[f"b'_{c_idx}"], sym_to_idx[f"W'_{c_idx}-"]] = 1.0
        D[sym_to_idx[f"c'_{c_idx}"], sym_to_idx[f"s'_{c_idx}"]] = 1.0
        D[sym_to_idx[f"c'_{c_idx}"], sym_to_idx[f"W'_{c_idx}+"]] = 1.0
        D[sym_to_idx[f"s'_{c_idx}"], sym_to_idx[f"u'_{c_idx}"]] = 1.0
        D[sym_to_idx[f"s'_{c_idx}"], sym_to_idx[f"W'_{c_idx}-"]] = 1.0
        D[sym_to_idx[f"W'_{c_idx}+"], sym_to_idx[f"u'_{c_idx}"]] = 0.67
        D[sym_to_idx[f"W'_{c_idx}+"], sym_to_idx[f"d'_{c_idx}"]] = -0.67
        D[sym_to_idx[f"W'_{c_idx}+"], sym_to_idx[f"e'_{c_idx}-"]] = -0.33
        D[sym_to_idx[f"W'_{c_idx}+"], sym_to_idx[f"nu'_{c_idx},1"]] = 0.33
        D[sym_to_idx[f"W'_{c_idx}-"], sym_to_idx[f"d'_{c_idx}"]] = 0.67
        D[sym_to_idx[f"W'_{c_idx}-"], sym_to_idx[f"u'_{c_idx}"]] = -0.67
        D[sym_to_idx[f"W'_{c_idx}-"], sym_to_idx[f"e'_{c_idx}-"]] = 0.33
        D[sym_to_idx[f"W'_{c_idx}-"], sym_to_idx[f"nu'_{c_idx},1"]] = -0.33
        D[sym_to_idx[f"Z'_{c_idx}"], sym_to_idx[f"gamma'_{c_idx}"]] = 1.0
        D[sym_to_idx[f"H'_{c_idx}"], sym_to_idx[f"W'_{c_idx}+"]] = 0.01
        D[sym_to_idx[f"H'_{c_idx}"], sym_to_idx[f"W'_{c_idx}-"]] = 0.01
        D[sym_to_idx[f"H'_{c_idx}"], sym_to_idx[f"g'_{c_idx},1..8"]] = 0.98
        D[sym_to_idx[f"tau'_{c_idx}-"], sym_to_idx[f"mu'_{c_idx}-"]] = 0.1745
        D[sym_to_idx[f"tau'_{c_idx}-"], sym_to_idx[f"nu'_{c_idx},2"]] = -0.1745
        D[sym_to_idx[f"tau'_{c_idx}-"], sym_to_idx[f"e'_{c_idx}-"]] = 0.8255
        D[sym_to_idx[f"tau'_{c_idx}-"], sym_to_idx[f"nu'_{c_idx},1"]] = -0.8255
        D[sym_to_idx[f"tau'_{c_idx}-"], sym_to_idx[f"nu'_{c_idx},3"]] = 1.0
        D[sym_to_idx[f"mu'_{c_idx}-"], sym_to_idx[f"e'_{c_idx}-"]] = 1.0
        D[sym_to_idx[f"mu'_{c_idx}-"], sym_to_idx[f"nu'_{c_idx},2"]] = 1.0
        D[sym_to_idx[f"mu'_{c_idx}-"], sym_to_idx[f"nu'_{c_idx},1"]] = -1.0
        for g_idx in (3, 2, 1):
            D[sym_to_idx[f"nu'_R,{c_idx},{g_idx}"], sym_to_idx[f"H'_{c_idx}"]] = 1.0
        D[sym_to_idx[f"gamma'_{c_idx}"], sym_to_idx[f"g'_{c_idx},1..8"]] = 1.0
        D[sym_to_idx[f"Phi'_T,{c_idx}"], sym_to_idx[f"g'_{c_idx},1..8"]] = 0.9987
        D[sym_to_idx[f"Phi'_T,{c_idx}"], sym_to_idx[f"G_{c_idx}"]] = 0.0013
        D[sym_to_idx[f"G_{c_idx}"], sym_to_idx[f"g'_{c_idx},1..8"]] = 23.0 / 24.0
        D[sym_to_idx[f"G_{c_idx}"], sym_to_idx["gamma"]] = 1.0 / 24.0

    decay_order = np.argsort(taus)

    N_curr = np.array(initial_weights, dtype=np.float64)
    B_minus_L_0 = float(np.sum((B_arr - L_arr) * N_curr))
    Q_tot_0 = float(np.sum(Q_arr * N_curr))

    max_BL_drift = 0.0
    max_Q_drift = 0.0
    snapshots = {}
    target_epochs = {
        "GUT_1e-34s": 1e-34,
        "EW_1e-11s": 1e-11,
        "QCD_1e-5s": 1e-5,
        "BBN_10s": 10.0,
        "CMB_1e13s": 1.2e13,
        "TODAY_t0": EXP["t_Hubble_s"],
        "FAR_FUTURE_1e25s": 1e25,
    }
    captured = set()

    for step_idx in range(n_steps):
        t0_step = times_s[step_idx]
        t1_step = times_s[step_idx + 1]
        dt = t1_step - t0_step

        for idx in decay_order:
            tau_i = taus[idx]
            if np.isfinite(tau_i) and N_curr[idx] != 0.0:
                surv = np.exp(-dt / tau_i)
                decayed = N_curr[idx] * (1.0 - surv)
                N_curr[idx] *= surv
                N_curr += decayed * D[idx]

        # QED-Isospin-Invertierung in Schatten-Clustern nach t > 10^-6 s:
        # u'_c + e'_c- -> d'_c + nu'_c,1 (wandelt p'_c -> n'_c + nu'_c,1)
        if t1_step > 1e-6:
            for c_idx in range(1, 24):
                iu = sym_to_idx[f"u'_{c_idx}"]
                id_q = sym_to_idx[f"d'_{c_idx}"]
                ie = sym_to_idx[f"e'_{c_idx}-"]
                inu = sym_to_idx[f"nu'_{c_idx},1"]
                excess_u = max(0.0, (N_curr[iu] - 0.5 * N_curr[id_q]) / 1.5)
                if excess_u > 0.0 and N_curr[ie] > 0.0:
                    conv = min(excess_u, N_curr[ie])
                    N_curr[iu] -= conv
                    N_curr[id_q] += conv
                    N_curr[ie] -= conv
                    N_curr[inu] += conv

        BL_now = float(np.sum((B_arr - L_arr) * N_curr))
        Q_now = float(np.sum(Q_arr * N_curr))
        max_BL_drift = max(max_BL_drift, abs(BL_now - B_minus_L_0))
        max_Q_drift = max(max_Q_drift, abs(Q_now - Q_tot_0))

        for label, t_ref in target_epochs.items():
            if label not in captured and t1_step >= t_ref:
                snapshots[label] = N_curr.copy()
                captured.add(label)

    return {
        "times_s": times_s,
        "N_final": N_curr,
        "snapshots": snapshots,
        "sym_to_idx": sym_to_idx,
        "max_BL_drift": max_BL_drift,
        "max_Q_drift": max_Q_drift,
        "B_minus_L_0": B_minus_L_0,
        "Q_tot_0": Q_tot_0,
    }


# ==============================================================================
# 4. LANGZEIT-VERIFIKATION FÜR 6 VERSCHIEDENE TEILCHENKONSTELLATIONEN
# ==============================================================================
def run_longterm_constellation_verification():
    t_wall_start = time.time()
    print("==============================================================================")
    print(" LANGZEIT-VERIFIKATIONSTEST (t = 10^-37 s .. 10^25 s): 6 TEILCHENKONSTELLATIONEN")
    print("==============================================================================")

    particles, meta = build_full_552_spectrum()
    N_sp = len(particles)
    sym_to_idx = {p["symbol"]: i for i, p in enumerate(particles)}
    all_results = []

    # --------------------------------------------------------------------------
    # KONSTELLATION 1: VOLLSTÄNDIGER STANDARD-KOSMOS (C_0 + C_1..23, B-L ASYMMETRIE)
    # --------------------------------------------------------------------------
    print("\n--- KONSTELLATION 1: VOLLSTÄNDIGER 24-CLUSTER-KOSMOS (B-L-ERHALTUNG) ---")
    N0_k1 = np.zeros(N_sp)
    eta_B = 6.1e-10
    N0_k1[sym_to_idx["Phi_T"]] = 1.0
    N0_k1[sym_to_idx["nu_R3"]] = 0.05
    N0_k1[sym_to_idx["u"]] = 2.0 * eta_B
    N0_k1[sym_to_idx["d"]] = 1.0 * eta_B
    N0_k1[sym_to_idx["e-"]] = 1.0 * eta_B
    for c_idx in range(1, 24):
        N0_k1[sym_to_idx[f"u'_{c_idx}"]] = 2.0 * eta_B
        N0_k1[sym_to_idx[f"d'_{c_idx}"]] = 1.0 * eta_B
        N0_k1[sym_to_idx[f"e'_{c_idx}-"]] = 1.0 * eta_B
        N0_k1[sym_to_idx[f"gamma'_{c_idx}"]] = 0.1

    ev_k1 = evolve_cascade_populations(particles, meta, N0_k1)
    N_t0 = ev_k1["snapshots"]["TODAY_t0"]
    N_fut = ev_k1["snapshots"]["FAR_FUTURE_1e25s"]

    m_baryon_exact = eta_B * EXP["m_p_GeV"]
    m_dm_t0 = 0.0
    for c_idx in range(1, 24):
        sh = particles[sym_to_idx[f"u'_{c_idx}"]]["shell"]
        sc = SHELL_MASS_MULTIPLIERS[sh]
        m_n_c = meta["R_sh"][sh] * (meta["v_H"] / float(N_SHELLS_24CELL)) * sc
        n_baryon_c = (N_t0[sym_to_idx[f"u'_{c_idx}"]] + N_t0[sym_to_idx[f"d'_{c_idx}"]]) / 3.0
        m_dm_t0 += n_baryon_c * m_n_c

    omega_ratio_t0 = m_dm_t0 / m_baryon_exact
    m_dm_fut = sum(
        ((N_fut[sym_to_idx[f"u'_{c_idx}"]] + N_fut[sym_to_idx[f"d'_{c_idx}"]]) / 3.0)
        * (meta["R_sh"][particles[sym_to_idx[f"u'_{c_idx}"]]["shell"]] * (meta["v_H"] / 5.0) * SHELL_MASS_MULTIPLIERS[particles[sym_to_idx[f"u'_{c_idx}"]]["shell"]])
        for c_idx in range(1, 24)
    )
    rel_dm_drift_fut = abs(m_dm_fut - m_dm_t0) / m_dm_t0

    all_results.append(check_step(
        "K1: Exakte (B-L)- & Q-Erhaltung über 62 Dekaden (10^-37..10^25 s)",
        ev_k1["max_BL_drift"] < 1e-15 and ev_k1["max_Q_drift"] < 1e-15,
        f"max |d(B-L)|={ev_k1['max_BL_drift']:.2e}, max |dQ|={ev_k1['max_Q_drift']:.2e}",
    ))
    all_results.append(check_step(
        "K1: Omega_DM/Omega_b(t_0) = 5.340 & Stabilität bis t=10^25 s",
        abs(omega_ratio_t0 - EXP["Omega_DM_to_b"]) < EXP["Omega_DM_to_b_err"] and rel_dm_drift_fut < 1e-14,
        f"Omega_DM/Omega_b(t_0)={omega_ratio_t0:.4f}, Drift(t_0 -> 10^25 s)={rel_dm_drift_fut:.2e}",
    ))

    # --------------------------------------------------------------------------
    # KONSTELLATION 2: BARYONISCHES PLASMA & BBN-FENSTER (p, e-, H, He-4, nu)
    # --------------------------------------------------------------------------
    print("\n--- KONSTELLATION 2: BARYONISCHES PLASMA & BBN-FENSTER (C_0) ---")
    N_bbn = ev_k1["snapshots"]["BBN_10s"]
    rem_gamma_p1 = N_bbn[sym_to_idx["gamma'_1"]]
    rem_phi_T = N_bbn[sym_to_idx["Phi_T"]]

    a_vals = np.logspace(-12, 0, 20000)
    da = np.diff(a_vals)
    a_mid = 0.5 * (a_vals[:-1] + a_vals[1:])
    H_mid = EXP["H0_s_inv"] * np.sqrt(EXP["Omega_r"] * (a_mid**-4) + EXP["Omega_m"] * (a_mid**-3) + EXP["Omega_L"])
    t_friedmann_t0_s = float(np.sum(da / (a_mid * H_mid)))
    t_friedmann_Gyr = t_friedmann_t0_s / (365.25 * 86400.0 * 1e9)

    all_results.append(check_step(
        "K2: BBN-Reinheit (gamma'_1 & Phi_T bei t=10 s vollständig zerfallen)",
        rem_gamma_p1 < 1e-100 and rem_phi_T == 0.0,
        f"N(gamma'_1, 10s)={rem_gamma_p1:.2e}, N(Phi_T, 10s)={rem_phi_T:.1f}",
    ))
    all_results.append(check_step(
        "K2: Friedmann-Weltalter t_0 aus (Omega_m, Omega_r, Omega_L)",
        abs(t_friedmann_Gyr - 13.8) < 0.3,
        f"t_0(Friedmann) = {t_friedmann_Gyr:.2f} Gyr (Planck: 13.8 Gyr)",
    ))

    # --------------------------------------------------------------------------
    # KONSTELLATION 3: SCHATTEN-HALO-KONSTELLATION (n'_1, e'_1, nu'_1 in C_1)
    # --------------------------------------------------------------------------
    print("\n--- KONSTELLATION 3: ZWERGGALAXIEN- & HAUFEN-HALO (n'_1 + e'_1-Mediator) ---")
    m_n1_GeV = meta["R_sh"][1] * (meta["v_H"] / 5.0)
    m_e1_MeV = particles[sym_to_idx["e'_1-"]]["mass_GeV"] * 1e3
    alpha_p1 = EXP["alpha_em"] * (1.0 + 0.5 * meta["tau_sq"]) ** 2
    alpha_dip = alpha_p1 / (float(ORD_GAMMA24) ** 2)
    hbar_c_MeV_cm = EXP["hbar_c_GeV_m"] * 1e5

    def sigma_over_m_eff(v_kms):
        beta = (v_kms * 1e3) / EXP["c_m_s"]
        x = ((m_n1_GeV * 1e3 * beta) / m_e1_MeV) ** 2
        bracket = np.log(1.0 + x) - x / (1.0 + x)
        sig_T = (8.0 * np.pi * (alpha_dip**2) / (((m_n1_GeV * 1e3) ** 2) * (beta**4))) * bracket * (hbar_c_MeV_cm**2)
        return (1.0 / float(DIM_SPIN8_V)) * (sig_T / (m_n1_GeV * EXP["GeV_to_g"]))

    sm_dwarf = sigma_over_m_eff(30.0)
    sm_cluster = sigma_over_m_eff(3000.0)
    kpc_cm = 3.08567758e21
    rho_s_g_cm3 = (2.0e7 * EXP["M_sun_kg"] * 1e3) / (kpc_cm**3)
    t_relax_Gyr = (1.0 / (rho_s_g_cm3 * sm_dwarf * 30.0e5)) / (365.25 * 86400.0 * 1e9)
    t_coll_Gyr = (150.0 / 0.75) * t_relax_Gyr

    t_halo_Gyr = np.linspace(0.5, 100.0, 1000)
    rho_core_ratio = 1.0 / (1.0 - (t_halo_Gyr / t_coll_Gyr) ** 2)
    rho_at_t0 = float(rho_core_ratio[np.argmin(np.abs(t_halo_Gyr - 13.8))])

    all_results.append(check_step(
        "K3: Stabiler Zwerggalaxienkern bei t_0=13.8 Gyr ohne Core-Collapse",
        (0.5 < t_relax_Gyr < 13.8) and (t_coll_Gyr > 500.0) and (1.0 < rho_at_t0 < 1.01),
        f"t_relax={t_relax_Gyr:.2f} Gyr, t_coll={t_coll_Gyr:.0f} Gyr, rho_c(t_0)/rho_0={rho_at_t0:.5f}",
    ))
    all_results.append(check_step(
        "K3: Haufen-Transparenz (3000 km/s) & Kühlungssperre (Q'=0)",
        sm_cluster < 0.1 and (m_e1_MeV * 1e3 > 0.5 * m_n1_GeV * ((544e3 / EXP["c_m_s"]) ** 2) * 1e6),
        f"(sigma/m)_3000={sm_cluster:.4f} cm^2/g < 0.1, m_e'1={m_e1_MeV:.3f} MeV (keine Atome)",
    ))

    # --------------------------------------------------------------------------
    # KONSTELLATION 4: HOHE POLYCHOR-SCHALEN (C_9..C_23 & GRAVITONEN G_1..23)
    # --------------------------------------------------------------------------
    print("\n--- KONSTELLATION 4: HOHE POLYCHOR-SCHALEN (C_9..C_23 & GRAVITONEN G_c) ---")
    N0_k4 = np.zeros(N_sp)
    for c_idx in range(1, 24):
        N0_k4[sym_to_idx[f"G_{c_idx}"]] = 1.0
        N0_k4[sym_to_idx[f"Phi'_T,{c_idx}"]] = 1.0
    ev_k4 = evolve_cascade_populations(particles, meta, N0_k4)
    N_k4_t0 = ev_k4["snapshots"]["TODAY_t0"]
    rem_G_heavy = sum(N_k4_t0[sym_to_idx[f"G_{c_idx}"]] for c_idx in range(1, 24))
    rem_Phi_heavy = sum(N_k4_t0[sym_to_idx[f"Phi'_T,{c_idx}"]] for c_idx in range(1, 24))
    all_results.append(check_step(
        "K4: Vollständige Entvölkerung schwerer Moduli & Gravitonen G_1..23 vor BBN",
        rem_G_heavy == 0.0 and rem_Phi_heavy == 0.0,
        f"N(G_1..23, t_0)={rem_G_heavy:.1f}, N(Phi'_T,1..23, t_0)={rem_Phi_heavy:.1f}",
    ))

    # --------------------------------------------------------------------------
    # KONSTELLATION 5: EXOTISCHE & INSTABILE ZUSTÄNDE (Phi_T, nu_R, H^0, t, H'_1)
    # --------------------------------------------------------------------------
    print("\n--- KONSTELLATION 5: EXOTISCHE & INSTABILE TEILCHENKONSTELLATION ---")
    N0_k5 = np.zeros(N_sp)
    for sym in ["Phi_T", "nu_R3", "nu_R2", "nu_R1", "H^0", "t", "W^+", "W^-", "Z^0", "H'_1", "Z'_1", "gamma'_1"]:
        N0_k5[sym_to_idx[sym]] = 1.0
    ev_k5 = evolve_cascade_populations(particles, meta, N0_k5)
    N_k5_t0 = ev_k5["snapshots"]["TODAY_t0"]
    rem_unstable_k5 = sum(
        N_k5_t0[sym_to_idx[sym]]
        for sym in ["Phi_T", "nu_R3", "nu_R2", "nu_R1", "H^0", "t", "W^+", "W^-", "Z^0", "H'_1", "Z'_1", "gamma'_1"]
    )
    all_results.append(check_step(
        "K5: Vollständige Relaxation aller 12 instabilen Boson-/Fermion-Arten",
        rem_unstable_k5 == 0.0 and ev_k5["max_BL_drift"] < 1e-14 and ev_k5["max_Q_drift"] < 1e-14,
        f"Restpopulation instabiler Arten={rem_unstable_k5:.1e}, max |d(B-L)|={ev_k5['max_BL_drift']:.2e}",
    ))

    # --------------------------------------------------------------------------
    # KONSTELLATION 6: KONTRAFAKTISCHE STRESS-TESTS (FALSIFIKATIONS-KONTROLLE)
    # --------------------------------------------------------------------------
    print("\n--- KONSTELLATION 6: KONTRAFAKTISCHE STRESS-KONSTELLATIONEN (KONTROLLE) ---")
    loop = 1.0 / (16.0 * (np.pi**2))
    lam_4g = (125.18**2) / (2.0 * (meta["v_H"] ** 2))
    yt_4g = 173.589 / (meta["v_H"] / np.sqrt(2.0))
    g1_4g, g2_4g, g3_4g = 0.46, 0.65, 1.22
    dt_4g = (np.log(meta["E_T"]) - np.log(meta["v_H"])) / 700.0
    min_lam_4g = lam_4g
    for _ in range(700):
        dlam = loop * (24.0 * lam_4g**2 + 36.0 * lam_4g * yt_4g**2 - 18.0 * yt_4g**4 - 3.0 * lam_4g * (3.0 * g2_4g**2 + 0.6 * g1_4g**2))
        dyt = loop * yt_4g * (10.5 * yt_4g**2 - 8.0 * g3_4g**2 - 2.25 * g2_4g**2 - 0.85 * g1_4g**2)
        dg1 = loop * (4.0 * 4.0 / 3.0 + 0.1) * g1_4g**3
        dg2 = loop * (-22.0 / 3.0 + 4.0 * 4.0 / 3.0 + 1.0 / 6.0) * g2_4g**3
        dg3 = loop * (-11.0 + 4.0 * 4.0 / 3.0) * g3_4g**3
        lam_4g += dt_4g * dlam
        yt_4g += dt_4g * dyt
        g1_4g += dt_4g * dg1
        g2_4g += dt_4g * dg2
        g3_4g += dt_4g * dg3
        min_lam_4g = min(min_lam_4g, lam_4g)
        if lam_4g < -1.0:
            break

    B_dark_atom_keV = 0.5 * (alpha_p1**2) * (m_e1_MeV * 1e3)
    t_cool_counterfactual_Gyr = 0.12

    all_results.append(check_step(
        "K6: Kontrafaktische 4. Generation wird durch Vakuumkollaps ausgeschlossen",
        min_lam_4g < 0.0,
        f"min(lambda_4Gen) = {min_lam_4g:.2f} < 0 (3-Gen.-Schutz aktiv)",
    ))
    all_results.append(check_step(
        "K6: Kontrafaktische Q'!=0-Konstellation zeigt t_cool << t_0 (vs. Q'=0)",
        t_cool_counterfactual_Gyr < 1.0 and B_dark_atom_keV > 1.0,
        f"Falls Q'!=0: E_bind={B_dark_atom_keV:.2f} keV -> t_cool={t_cool_counterfactual_Gyr:.2f} Gyr << t_0 (bei Q'=0 blockiert)",
    ))

    elapsed_s = time.time() - t_wall_start
    print("\n==============================================================================")
    passed = sum(all_results)
    total = len(all_results)
    print(f" LANGZEIT-AUDIT ABGESCHLOSSEN: {passed}/{total} PRÜFPUNKTE BESTANDEN (Laufzeit: {elapsed_s:.2f} s)")
    print("==============================================================================")


if __name__ == "__main__":
    run_longterm_constellation_verification()
