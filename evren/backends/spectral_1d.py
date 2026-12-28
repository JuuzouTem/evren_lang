"""
EVREN MOTORU v3.0 — SPEKTRAL RADYAL MOTOR (4B DIRAC + GENEL d-BOYUTLU SCHRODINGER).
Herhangi bir .evren 'potential_expr' fonksiyonunu (V_extra_fn) dogrudan matrise alir!
"""

from __future__ import annotations
import math
from typing import Callable, Optional
import numpy as np

from evren import units

A_E_QED: float = (
    0.5 * (units.ALPHA / math.pi)
    - 0.328478965579 * ((units.ALPHA / math.pi) ** 2)
    + 1.181241456587 * ((units.ALPHA / math.pi) ** 3)
)

_GL_X, _GL_W = np.polynomial.legendre.leggauss(64)
_S_ALL = np.concatenate([1.0 * (_GL_X + 1.0), 2.0 + 7.0 * (_GL_X + 1.0)])
_W_ALL = np.concatenate([1.0 * _GL_W, 7.0 * _GL_W])
_COSH_S = np.cosh(_S_ALL)
_KERN_S = _W_ALL * (1.0 + 0.5 / (_COSH_S ** 2)) * (np.tanh(_S_ALL) ** 2)


def uehling_potential(r_arr: np.ndarray, Z: float = 1.0) -> np.ndarray:
    arg = 2.0 * units.C_AU * r_arr[:, None] * _COSH_S[None, :]
    exp_val = np.where(arg < 700.0, np.exp(-np.minimum(arg, 700.0)), 0.0)
    return -(2.0 * units.ALPHA / (3.0 * math.pi)) * (Z / r_arr) * (exp_val @ _KERN_S)


def finite_proton_potential(r_arr: np.ndarray, Z: float = 1.0, r_p_fm: float = units.R_PROTON_FM) -> np.ndarray:
    r_p_bohr = units.to_au(r_p_fm, "fm")
    lam = math.sqrt(12.0) / r_p_bohr
    lr = lam * r_arr
    exp_lr = np.where(lr < 700.0, np.exp(-np.minimum(lr, 700.0)), 0.0)
    factor = np.where(lr > 1e-5, 1.0 - exp_lr * (1.0 + 0.5 * lr), 0.5 * lr - (lr ** 2) / 3.0)
    return -(Z / r_arr) * factor


def fifth_force_yukawa_potential(r_arr: np.ndarray, alpha_5: float, mass_mev: float) -> np.ndarray:
    m_au = mass_mev / units.M_E_MEV
    mu_inv_bohr = m_au * units.C_AU
    arg = mu_inv_bohr * r_arr
    exp_v = np.where(arg < 700.0, np.exp(-np.minimum(arg, 700.0)), 0.0)
    return -alpha_5 * exp_v / r_arr


def compact_4d_potential(
    r_arr: np.ndarray, Z: float = 1.0, r4_fm: float = 0.5, r_p_fm: float = units.R_PROTON_FM
) -> np.ndarray:
    if r4_fm <= 0.0:
        return np.zeros_like(r_arr)
    r4_bohr = units.to_au(r4_fm, "fm")
    r_p_bohr = units.to_au(r_p_fm, "fm")
    r_eff = np.sqrt(r_arr ** 2 + r_p_bohr ** 2)
    ratio = r_eff / max(r4_bohr, 1e-18)
    inv_expm1 = np.where(ratio < 700.0, 1.0 / np.expm1(np.minimum(ratio, 700.0)), 0.0)
    return -2.0 * Z * inv_expm1 / r_eff


def _bspline_012(knots: np.ndarray, order_k: int, x_eval: np.ndarray):
    p = order_k - 1
    nk, nx = len(knots), len(x_eval)
    Bs = [np.zeros((nk - 1, nx), dtype=np.float64)]
    for i in range(nk - 1):
        if i == nk - 2:
            Bs[0][i] = ((x_eval >= knots[i]) & (x_eval <= knots[i + 1])).astype(np.float64)
        else:
            Bs[0][i] = ((x_eval >= knots[i]) & (x_eval < knots[i + 1])).astype(np.float64)
    for d in range(1, p + 1):
        prev = Bs[d - 1]
        cur = np.zeros((nk - 1 - d, nx), dtype=np.float64)
        for i in range(nk - 1 - d):
            d1 = knots[i + d] - knots[i]
            d2 = knots[i + d + 1] - knots[i + 1]
            if d1 > 0: cur[i] += ((x_eval - knots[i]) / d1) * prev[i]
            if d2 > 0: cur[i] += ((knots[i + d + 1] - x_eval) / d2) * prev[i + 1]
        Bs.append(cur)

    nb = nk - order_k
    d1B = np.zeros((nb, nx), dtype=np.float64)
    for i in range(nb):
        den1 = knots[i + p] - knots[i]; den2 = knots[i + p + 1] - knots[i + 1]
        if den1 > 0: d1B[i] += (p / den1) * Bs[p - 1][i]
        if den2 > 0: d1B[i] -= (p / den2) * Bs[p - 1][i + 1]

    d1B_pm1 = np.zeros((nb + 1, nx), dtype=np.float64)
    for i in range(nb + 1):
        den1 = knots[i + p - 1] - knots[i]; den2 = knots[i + p] - knots[i + 1]
        if den1 > 0: d1B_pm1[i] += ((p - 1) / den1) * Bs[p - 2][i]
        if den2 > 0: d1B_pm1[i] -= ((p - 1) / den2) * Bs[p - 2][i + 1]

    d2B = np.zeros((nb, nx), dtype=np.float64)
    for i in range(nb):
        den1 = knots[i + p] - knots[i]; den2 = knots[i + p + 1] - knots[i + 1]
        if den1 > 0: d2B[i] += (p / den1) * d1B_pm1[i]
        if den2 > 0: d2B[i] -= (p / den2) * d1B_pm1[i + 1]
    return Bs[p], d1B, d2B


def solve_dirac_radial(
    Z: float = 1.0,
    kappa: int = -1,
    mass_au: float = 1.0,
    use_finite_nucleus: bool = False,
    use_uehling: bool = False,
    use_pauli_g2: bool = False,
    fifth_force: Optional[tuple[float, float]] = None,
    compact_4d_r4_fm: float = 0.0,
    V_extra_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    n_int: int = 85,
    order_k: int = 8,
    r_max: float = 100.0,
    t_max: float = 15.0,
) -> dict:
    p = order_k - 1
    t_nodes = np.linspace(0.0, t_max, n_int + 1)
    r_nodes = r_max * (np.expm1(t_nodes) / np.expm1(t_max))
    knots = np.concatenate([np.full(p, 0.0), r_nodes, np.full(p, r_max)])
    gx, gw = np.polynomial.legendre.leggauss(order_k + 3)
    r_q = np.concatenate([0.5 * (r_nodes[k + 1] - r_nodes[k]) * gx + 0.5 * (r_nodes[k + 1] + r_nodes[k]) for k in range(n_int)])
    w_r = np.concatenate([0.5 * (r_nodes[k + 1] - r_nodes[k]) * gw for k in range(n_int)])

    B, d1B, d2B = _bspline_012(knots, order_k, r_q)
    F, dF, d2F = B[1:-1, :], d1B[1:-1, :], d2B[1:-1, :]

    inv_r = 1.0 / r_q[None, :]
    inv_r2 = inv_r ** 2
    Dp_F = dF + kappa * inv_r * F
    Dneg_F = dF - kappa * inv_r * F
    d_DpF = d2F + kappa * inv_r * dF - kappa * inv_r2 * F
    d_DnegF = d2F - kappa * inv_r * dF + kappa * inv_r2 * F

    c = units.C_AU
    s = 1.0 / (2.0 * mass_au * c)
    P_b = np.vstack([F, s * Dneg_F])
    Q_b = np.vstack([s * Dp_F, F])
    dP_b = np.vstack([dF, s * d_DnegF])
    dQ_b = np.vstack([s * d_DpF, dF])

    norms = np.sqrt(np.sum(w_r[None, :] * (P_b ** 2 + Q_b ** 2), axis=1))
    P_b /= norms[:, None]; Q_b /= norms[:, None]
    dP_b /= norms[:, None]; dQ_b /= norms[:, None]

    V_q = finite_proton_potential(r_q, Z) if use_finite_nucleus else (-Z / r_q)
    if use_uehling:
        V_q = V_q + uehling_potential(r_q, Z)
    if fifth_force is not None and fifth_force[0] != 0.0:
        V_q = V_q + fifth_force_yukawa_potential(r_q, fifth_force[0], fifth_force[1])
    if compact_4d_r4_fm > 0.0:
        V_q = V_q + compact_4d_potential(r_q, Z=Z, r4_fm=compact_4d_r4_fm)
    if V_extra_fn is not None:
        V_q = V_q + np.asarray(V_extra_fn(r_q), dtype=np.float64)
    V_q = V_q[None, :]

    if use_pauli_g2:
        r_p_bohr = units.to_au(units.R_PROTON_FM, "fm")
        lam = math.sqrt(12.0) / r_p_bohr
        lr = lam * r_q
        exp_lr = np.where(lr < 700.0, np.exp(-np.minimum(lr, 700.0)), 0.0)
        E_rad = (Z / (r_q ** 2)) * np.where(lr > 1e-4, 1.0 - exp_lr * (1.0 + lr + 0.5 * lr ** 2), (lr ** 3) / 6.0)
        pauli_off = -(A_E_QED / (2.0 * c)) * E_rad[None, :]
    else:
        pauli_off = 0.0

    S_mat = (P_b * w_r[None, :]) @ P_b.T + (Q_b * w_r[None, :]) @ Q_b.T
    H_V = (P_b * (w_r * V_q)) @ P_b.T + (Q_b * (w_r * (V_q - 2.0 * mass_au * c * c))) @ Q_b.T
    H_k = ((P_b * (w_r * (c * kappa * inv_r + pauli_off))) @ Q_b.T
           + (Q_b * (w_r * (c * kappa * inv_r + pauli_off))) @ P_b.T)
    H_d = 0.5 * c * ((dP_b * w_r[None, :]) @ Q_b.T - (P_b * w_r[None, :]) @ dQ_b.T
                     + (Q_b * w_r[None, :]) @ dP_b.T - (dQ_b * w_r[None, :]) @ P_b.T)
    H_mat = 0.5 * ((H_V + H_k + H_d) + (H_V + H_k + H_d).T)
    S_mat = 0.5 * (S_mat + S_mat.T)

    se, sv = np.linalg.eigh(S_mat)
    keep = se > 1e-14
    X_o = sv[:, keep] / np.sqrt(se[keep])
    H_o = X_o.T @ H_mat @ X_o
    H_o = 0.5 * (H_o + H_o.T)
    evals, evecs_o = np.linalg.eigh(H_o)
    evecs = X_o @ evecs_o
    b_idx = np.where((evals > -100.0) & (evals < -1e-4))[0]

    return dict(
        bound_evals_ha=evals[b_idx],
        bound_evecs=evecs[:, b_idx],
        P_basis=P_b, Q_basis=Q_b, r_q=r_q, w_r=w_r,
    )


def solve_radial_schrodinger_nd(
    spatial_dim: int = 3,
    V_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    mass_au: float = 1.0,
    l_ang: int = 0,
    n_int: int = 120,
    order_k: int = 8,
    r_max: float = 80.0,
    t_max: float = 14.5,
) -> dict:
    """
    GENEL d-BOYUTLU RADYAL SCHRODINGER COZUCUSU (d = 1, 2, 3, 4, 5...):
    Herhangi bir .evren 'potential_expr' (V_fn(r)) ile dogrudan calisir!
    """
    p = order_k - 1
    t_nodes = np.linspace(0.0, t_max, n_int + 1)
    r_nodes = r_max * (np.expm1(t_nodes) / np.expm1(t_max))
    knots = np.concatenate([np.full(p, 0.0), r_nodes, np.full(p, r_max)])
    gx, gw = np.polynomial.legendre.leggauss(order_k + 3)
    r_q = np.concatenate([0.5 * (r_nodes[k + 1] - r_nodes[k]) * gx + 0.5 * (r_nodes[k + 1] + r_nodes[k]) for k in range(n_int)])
    w_r = np.concatenate([0.5 * (r_nodes[k + 1] - r_nodes[k]) * gw for k in range(n_int)])

    B, d1B, _ = _bspline_012(knots, order_k, r_q)
    F, dF = B[1:-1, :], d1B[1:-1, :]

    V_q = np.asarray(V_fn(r_q), dtype=np.float64) if V_fn is not None else (-1.0 / r_q)
    cent_coef = (((l_ang + 0.5 * (spatial_dim - 2)) ** 2) - 0.25) / (2.0 * mass_au)
    V_eff = V_q + cent_coef / (r_q ** 2)

    S_mat = (F * w_r[None, :]) @ F.T
    T_mat = (0.5 / mass_au) * ((dF * w_r[None, :]) @ dF.T)
    V_mat = (F * (w_r * V_eff)[None, :]) @ F.T
    H_mat = 0.5 * ((T_mat + V_mat) + (T_mat + V_mat).T)
    S_mat = 0.5 * (S_mat + S_mat.T)

    se, sv = np.linalg.eigh(S_mat)
    keep = se > 1e-13
    X_o = sv[:, keep] / np.sqrt(se[keep])
    H_o = 0.5 * (X_o.T @ H_mat @ X_o + (X_o.T @ H_mat @ X_o).T)
    evals, evecs_o = np.linalg.eigh(H_o)
    evecs = X_o @ evecs_o

    bound_idx = np.where(evals < -1e-6)[0]
    n_bound = int(len(bound_idx))
    if n_bound > 0:
        E0 = float(evals[bound_idx[0]])
        u0 = evecs[:, bound_idx[0]] @ F
        u0_sq = u0 ** 2
        r_mean_bohr = float(np.sum(w_r * r_q * u0_sq) / np.sum(w_r * u0_sq))
    else:
        E0 = float(evals[0])
        r_mean_bohr = float("inf")

    return dict(
        spatial_dim=spatial_dim,
        n_bound=n_bound,
        bound_evals_ha=evals[bound_idx],
        E0_ha=E0,
        E0_ev=E0 * units.HARTREE_EV,
        r_mean_bohr=r_mean_bohr,
        r_mean_fm=r_mean_bohr * units.BOHR_FM if math.isfinite(r_mean_bohr) else float("inf"),
        r_q=r_q, w_r=w_r,
    )


def exact_sommerfeld_energy(Z: float, n: int, kappa: int, mass_au: float = 1.0) -> float:
    k = abs(kappa); nr = n - k
    gamma = math.sqrt(k ** 2 - (Z * units.ALPHA) ** 2)
    return mass_au * (units.C_AU ** 2) * (1.0 / math.sqrt(1.0 + (Z * units.ALPHA / (nr + gamma)) ** 2) - 1.0)


def solve_d_dim_atom_ehrenfest(spatial_dim: int = 4, g_coupling: float = 1.0, r_p_fm: float = units.R_PROTON_FM) -> dict:
    r_p_bohr = units.to_au(r_p_fm, "fm")
    if spatial_dim == 3:
        v_fn = lambda r: -g_coupling / np.sqrt(r ** 2 + r_p_bohr ** 2)
    elif spatial_dim == 4:
        v_fn = lambda r: -g_coupling / (r ** 2 + r_p_bohr ** 2)
    else:
        v_fn = lambda r: -g_coupling / ((r ** 2 + r_p_bohr ** 2) ** (0.5 * (spatial_dim - 2)))
    out = solve_radial_schrodinger_nd(spatial_dim=spatial_dim, V_fn=v_fn)
    out["g_coupling"] = g_coupling
    return out


def scan_fifth_force_exclusion_1s2s(masses_mev: np.ndarray, exp_uncertainty_mhz: float = 0.05) -> dict:
    ref = solve_dirac_radial(1.0, -1, mass_au=units.MU_H_AU, use_finite_nucleus=True, use_uehling=True, use_pauli_g2=True)
    df_ref_ha = float(ref["bound_evals_ha"][1] - ref["bound_evals_ha"][0])
    r_q, w_r = ref["r_q"], ref["w_r"]
    P1 = ref["bound_evecs"][:, 0] @ ref["P_basis"]; Q1 = ref["bound_evecs"][:, 0] @ ref["Q_basis"]
    P2 = ref["bound_evecs"][:, 1] @ ref["P_basis"]; Q2 = ref["bound_evecs"][:, 1] @ ref["Q_basis"]
    rho1 = P1 ** 2 + Q1 ** 2; rho1 /= np.sum(w_r * rho1)
    rho2 = P2 ** 2 + Q2 ** 2; rho2 /= np.sum(w_r * rho2)

    alpha5_bound = np.empty_like(masses_mev, dtype=np.float64)
    sens_mhz_per_a5 = np.empty_like(masses_mev, dtype=np.float64)
    for i, m_mev in enumerate(masses_mev):
        v_unit = fifth_force_yukawa_potential(r_q, 1.0, float(m_mev))
        dE_unit_ha = float(np.sum(w_r * (rho2 - rho1) * v_unit))
        sens_mhz = abs(dE_unit_ha) * units.HARTREE_MHZ
        sens_mhz_per_a5[i] = sens_mhz
        alpha5_bound[i] = exp_uncertainty_mhz / (sens_mhz + 1e-30)

    mid_i = len(masses_mev) // 2
    scale_chk = 1000.0
    a5_test = scale_chk * float(alpha5_bound[mid_i])
    pert = solve_dirac_radial(
        1.0, -1, mass_au=units.MU_H_AU, use_finite_nucleus=True, use_uehling=True,
        use_pauli_g2=True, fifth_force=(a5_test, float(masses_mev[mid_i])),
    )
    direct_shift_mhz = abs((float(pert["bound_evals_ha"][1] - pert["bound_evals_ha"][0]) - df_ref_ha) * units.HARTREE_MHZ) / scale_chk
    return dict(
        masses_mev=masses_mev, alpha5_bound=alpha5_bound, sens_mhz_per_a5=sens_mhz_per_a5,
        direct_check_shift_mhz=direct_shift_mhz, target_uncertainty_mhz=exp_uncertainty_mhz,
    )