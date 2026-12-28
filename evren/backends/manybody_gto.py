"""
EVREN MOTORU v3.0.3 — ARINDIRILMIS 0-HILE 3D COK-ELEKTRONLU KUANTUM MOTORU.

TAM ARINDIRMA GARANTISI:
  - Element bazli 'if Z == ...' ozel kurali YOK -> Tum periyodik tablo icin TEK ilk-ilke denklemi!
  - Fit edilmis kimya baz tablosu (STO-3G, 6-31G) YOK.
  - Hund / spin kurali YOK -> spin_mode='auto' tum spin sektorlerini kendi tarar.
  - 0. adim Fermi-Dirac simetrik on-perdelemesiyle dejenere 2s/2p eyer noktasi tuzagi kural yazmadan asilir.
  - VSEPR / bag acisi / bag uzunlugu YOK -> Kesin analitik kuvvetlerle (F = -grad E) 3D dogus.
  - Tek cozunurluk dugmesi: geometrik adim orani beta > 1, acisal momentum l_max, uzay kutusu r_box.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import math
from typing import Optional
import numpy as np
from scipy.optimize import minimize

from evren import units

try:
    from numba import njit, prange
except ImportError:
    def njit(*args, **kwargs):
        def _deco(fn):
            return fn
        return _deco
    prange = range


# ==============================================================================
# 1. NUMBA JIT — KESIN BOYS FONKSIYONU VE COK-CEKIRDEKLI McMURCHIE-DAVIDSON
# ==============================================================================
@njit(cache=True)
def _boys_scalar(n_max: int, T: float, F_out: np.ndarray) -> None:
    if T < 1e-8:
        t2 = 0.5 * T * T
        t3 = T * T * T / 6.0
        for n in range(n_max + 1):
            F_out[n] = (
                1.0 / (2 * n + 1)
                - T / (2 * n + 3)
                + t2 / (2 * n + 5)
                - t3 / (2 * n + 7)
            )
        return

    if T > 28.0:
        sqT = math.sqrt(T)
        F_out[0] = 0.5 * math.sqrt(math.pi / T) * math.erf(sqT)
        exp_mT = math.exp(-T)
        inv2T = 0.5 / T
        for n in range(n_max):
            F_out[n + 1] = ((2 * n + 1) * F_out[n] - exp_mT) * inv2T
        return

    exp_mT = math.exp(-T)
    n_top = n_max + 90
    val = 0.0
    two_T = 2.0 * T
    for n in range(n_top, -1, -1):
        val = (two_T * val + exp_mT) / (2 * n + 1)
        if n <= n_max:
            F_out[n] = val


@njit(cache=True)
def _fill_e_1d(la_max: int, lb_max: int, Qx: float, a: float, b: float, E: np.ndarray) -> None:
    p = a + b
    q = a * b / p
    pa = -q * Qx / a
    pb = q * Qx / b
    inv2p = 0.5 / p
    t_lim = la_max + lb_max

    for i in range(la_max + 1):
        for j in range(lb_max + 1):
            for t in range(t_lim + 1):
                E[i, j, t] = 0.0

    E[0, 0, 0] = math.exp(-q * Qx * Qx)

    for i in range(1, la_max + 1):
        for t in range(i + 1):
            val = pa * E[i - 1, 0, t]
            if t > 0:
                val += inv2p * E[i - 1, 0, t - 1]
            if t + 1 <= i - 1:
                val += (t + 1) * E[i - 1, 0, t + 1]
            E[i, 0, t] = val

    for j in range(1, lb_max + 1):
        for i in range(la_max + 1):
            for t in range(i + j + 1):
                val = pb * E[i, j - 1, t]
                if t > 0:
                    val += inv2p * E[i, j - 1, t - 1]
                if t + 1 <= i + j - 1:
                    val += (t + 1) * E[i, j - 1, t + 1]
                E[i, j, t] = val


@njit(cache=True)
def _fill_R_3d(
    L: int, tmax: int, umax: int, vmax: int,
    p: float, Rx: float, Ry: float, Rz: float,
    F_buf: np.ndarray, R_buf: np.ndarray,
) -> None:
    T_arg = p * (Rx * Rx + Ry * Ry + Rz * Rz)
    _boys_scalar(L, T_arg, F_buf)

    m2p = -2.0 * p
    pw = 1.0
    for n in range(L + 1):
        R_buf[n, 0, 0, 0] = pw * F_buf[n]
        pw *= m2p

    for t in range(1, tmax + 1):
        for n in range(L - t + 1):
            v = Rx * R_buf[n + 1, t - 1, 0, 0]
            if t > 1:
                v += (t - 1) * R_buf[n + 1, t - 2, 0, 0]
            R_buf[n, t, 0, 0] = v

    for u in range(1, umax + 1):
        t_lim = tmax if tmax <= L - u else L - u
        for t in range(t_lim + 1):
            for n in range(L - t - u + 1):
                v = Ry * R_buf[n + 1, t, u - 1, 0]
                if u > 1:
                    v += (u - 1) * R_buf[n + 1, t, u - 2, 0]
                R_buf[n, t, u, 0] = v

    for v_i in range(1, vmax + 1):
        u_lim = umax if umax <= L - v_i else L - v_i
        for u in range(u_lim + 1):
            t_lim = tmax if tmax <= L - u - v_i else L - u - v_i
            for t in range(t_lim + 1):
                for n in range(L - t - u - v_i + 1):
                    val = Rz * R_buf[n + 1, t, u, v_i - 1]
                    if v_i > 1:
                        val += (v_i - 1) * R_buf[n + 1, t, u, v_i - 2]
                    R_buf[n, t, u, v_i] = val


@njit(cache=True)
def _kin1d_val(E: np.ndarray, la: int, lb: int, b: float) -> float:
    val = b * (2 * lb + 1) * E[la, lb, 0] - 2.0 * b * b * E[la, lb + 2, 0]
    if lb >= 2:
        val -= 0.5 * lb * (lb - 1) * E[la, lb - 2, 0]
    return val


@njit(cache=True, parallel=True)
def _compute_eri_parallel(
    M: int, p_i: np.ndarray, p_j: np.ndarray, p_exp: np.ndarray,
    p_P: np.ndarray, p_pref: np.ndarray, p_maxl: np.ndarray,
    Ex0: np.ndarray, Ey0: np.ndarray, Ez0: np.ndarray,
    Ex0_s: np.ndarray, Ey0_s: np.ndarray, Ez0_s: np.ndarray,
    schwarz: np.ndarray,
) -> np.ndarray:
    P_len = p_i.shape[0]
    ERI = np.zeros((M, M, M, M), dtype=np.float64)
    two_pi_25 = 2.0 * (math.pi ** 2.5)

    for idx1 in prange(P_len):
        s1 = schwarz[idx1]
        if s1 < 1e-14:
            continue
        F_buf = np.zeros(12, dtype=np.float64)
        R_buf = np.zeros((11, 10, 10, 10), dtype=np.float64)
        Cx = np.zeros(10, dtype=np.float64)
        Cy = np.zeros(10, dtype=np.float64)
        Cz = np.zeros(10, dtype=np.float64)

        i, j = p_i[idx1], p_j[idx1]
        p1 = p_exp[idx1]
        P1x, P1y, P1z = p_P[idx1, 0], p_P[idx1, 1], p_P[idx1, 2]
        m1x, m1y, m1z = p_maxl[idx1, 0], p_maxl[idx1, 1], p_maxl[idx1, 2]
        pref1 = p_pref[idx1]

        for idx2 in range(idx1, P_len):
            if s1 * schwarz[idx2] < 1e-14:
                continue
            k, l = p_i[idx2], p_j[idx2]
            p2 = p_exp[idx2]
            alpha = (p1 * p2) / (p1 + p2)
            m2x, m2y, m2z = p_maxl[idx2, 0], p_maxl[idx2, 1], p_maxl[idx2, 2]
            tx, ty, tz = m1x + m2x, m1y + m2y, m1z + m2z
            _fill_R_3d(
                tx + ty + tz, tx, ty, tz, alpha,
                P1x - p_P[idx2, 0], P1y - p_P[idx2, 1], P1z - p_P[idx2, 2],
                F_buf, R_buf,
            )

            for T_i in range(tx + 1): Cx[T_i] = 0.0
            for t1 in range(m1x + 1):
                e1 = Ex0[idx1, t1]
                if abs(e1) < 1e-16: continue
                for t2 in range(m2x + 1): Cx[t1 + t2] += e1 * Ex0_s[idx2, t2]

            for U_i in range(ty + 1): Cy[U_i] = 0.0
            for u1 in range(m1y + 1):
                e1 = Ey0[idx1, u1]
                if abs(e1) < 1e-16: continue
                for u2 in range(m2y + 1): Cy[u1 + u2] += e1 * Ey0_s[idx2, u2]

            for V_i in range(tz + 1): Cz[V_i] = 0.0
            for v1 in range(m1z + 1):
                e1 = Ez0[idx1, v1]
                if abs(e1) < 1e-16: continue
                for v2 in range(m2z + 1): Cz[v1 + v2] += e1 * Ez0_s[idx2, v2]

            acc = 0.0
            for T_i in range(tx + 1):
                ct = Cx[T_i]
                if abs(ct) < 1e-16: continue
                for U_i in range(ty + 1):
                    ctu = ct * Cy[U_i]
                    if abs(ctu) < 1e-16: continue
                    for V_i in range(tz + 1):
                        acc += ctu * Cz[V_i] * R_buf[0, T_i, U_i, V_i]

            val = pref1 * p_pref[idx2] * (two_pi_25 / (p1 * p2 * math.sqrt(p1 + p2))) * acc
            ERI[i, j, k, l] = val; ERI[j, i, k, l] = val
            ERI[i, j, l, k] = val; ERI[j, i, l, k] = val
            ERI[k, l, i, j] = val; ERI[l, k, i, j] = val
            ERI[k, l, j, i] = val; ERI[l, k, j, i] = val

    return ERI


@njit(cache=True)
def _compute_1e_and_pairs_numba(
    alphas: np.ndarray, ls: np.ndarray, centers: np.ndarray,
    norms: np.ndarray, nuc_Z: np.ndarray, nuc_pos: np.ndarray,
):
    M = alphas.shape[0]
    N_nuc = nuc_Z.shape[0]
    P_len = M * (M + 1) // 2

    S = np.zeros((M, M), dtype=np.float64)
    T = np.zeros((M, M), dtype=np.float64)
    V = np.zeros((M, M), dtype=np.float64)
    Dx = np.zeros((M, M), dtype=np.float64)
    Dy = np.zeros((M, M), dtype=np.float64)
    Dz = np.zeros((M, M), dtype=np.float64)

    p_i = np.empty(P_len, dtype=np.int32)
    p_j = np.empty(P_len, dtype=np.int32)
    p_exp = np.empty(P_len, dtype=np.float64)
    p_P = np.empty((P_len, 3), dtype=np.float64)
    p_pref = np.empty(P_len, dtype=np.float64)
    p_maxl = np.empty((P_len, 3), dtype=np.int32)

    Ex0 = np.zeros((P_len, 5), dtype=np.float64)
    Ey0 = np.zeros((P_len, 5), dtype=np.float64)
    Ez0 = np.zeros((P_len, 5), dtype=np.float64)
    Dx_a = np.zeros((P_len, 6), dtype=np.float64)
    Dy_a = np.zeros((P_len, 6), dtype=np.float64)
    Dz_a = np.zeros((P_len, 6), dtype=np.float64)
    Dx_b = np.zeros((P_len, 6), dtype=np.float64)
    Dy_b = np.zeros((P_len, 6), dtype=np.float64)
    Dz_b = np.zeros((P_len, 6), dtype=np.float64)

    E_buf_x = np.zeros((5, 6, 10), dtype=np.float64)
    E_buf_y = np.zeros((5, 6, 10), dtype=np.float64)
    E_buf_z = np.zeros((5, 6, 10), dtype=np.float64)
    F_buf = np.zeros(12, dtype=np.float64)
    R_buf = np.zeros((11, 10, 10, 10), dtype=np.float64)

    idx = 0
    for i in range(M):
        ai = alphas[i]
        lxi, lyi, lzi = ls[i, 0], ls[i, 1], ls[i, 2]
        Axi, Ayi, Azi = centers[i, 0], centers[i, 1], centers[i, 2]
        ni = norms[i]
        for j in range(i, M):
            aj = alphas[j]
            lxj, lyj, lzj = ls[j, 0], ls[j, 1], ls[j, 2]
            Bxj, Byj, Bzj = centers[j, 0], centers[j, 1], centers[j, 2]
            nj = norms[j]

            p = ai + aj
            Px = (ai * Axi + aj * Bxj) / p
            Py = (ai * Ayi + aj * Byj) / p
            Pz = (ai * Azi + aj * Bzj) / p
            Qx = Axi - Bxj; Qy = Ayi - Byj; Qz = Azi - Bzj

            _fill_e_1d(lxi + 1, lxj + 2, Qx, ai, aj, E_buf_x)
            _fill_e_1d(lyi + 1, lyj + 2, Qy, ai, aj, E_buf_y)
            _fill_e_1d(lzi + 1, lzj + 2, Qz, ai, aj, E_buf_z)

            pref = ni * nj
            pi_p15 = (math.pi / p) ** 1.5
            ex0, ey0, ez0 = E_buf_x[lxi, lxj, 0], E_buf_y[lyi, lyj, 0], E_buf_z[lzi, lzj, 0]

            s_val = pref * pi_p15 * ex0 * ey0 * ez0
            S[i, j] = s_val; S[j, i] = s_val

            ex1 = E_buf_x[lxi, lxj, 1] if (lxi + lxj) >= 1 else 0.0
            ey1 = E_buf_y[lyi, lyj, 1] if (lyi + lyj) >= 1 else 0.0
            ez1 = E_buf_z[lzi, lzj, 1] if (lzi + lzj) >= 1 else 0.0
            dx_v = pref * pi_p15 * (ex1 + Px * ex0) * ey0 * ez0
            dy_v = pref * pi_p15 * ex0 * (ey1 + Py * ey0) * ez0
            dz_v = pref * pi_p15 * ex0 * ey0 * (ez1 + Pz * ez0)
            Dx[i, j] = dx_v; Dx[j, i] = dx_v
            Dy[i, j] = dy_v; Dy[j, i] = dy_v
            Dz[i, j] = dz_v; Dz[j, i] = dz_v

            tx_v = _kin1d_val(E_buf_x, lxi, lxj, aj)
            ty_v = _kin1d_val(E_buf_y, lyi, lyj, aj)
            tz_v = _kin1d_val(E_buf_z, lzi, lzj, aj)
            t_val = pref * pi_p15 * (tx_v * ey0 * ez0 + ex0 * ty_v * ez0 + ex0 * ey0 * tz_v)
            T[i, j] = t_val; T[j, i] = t_val

            mx, my, mz = lxi + lxj, lyi + lyj, lzi + lzj
            for t in range(mx + 1): Ex0[idx, t] = E_buf_x[lxi, lxj, t]
            for u in range(my + 1): Ey0[idx, u] = E_buf_y[lyi, lyj, u]
            for v in range(mz + 1): Ez0[idx, v] = E_buf_z[lzi, lzj, v]

            for t in range(mx + 2):
                va = 2.0 * ai * E_buf_x[lxi + 1, lxj, t]
                if lxi > 0 and t <= mx - 1: va -= lxi * E_buf_x[lxi - 1, lxj, t]
                Dx_a[idx, t] = va
                vb = 2.0 * aj * E_buf_x[lxi, lxj + 1, t]
                if lxj > 0 and t <= mx - 1: vb -= lxj * E_buf_x[lxi, lxj - 1, t]
                Dx_b[idx, t] = vb

            for u in range(my + 2):
                va = 2.0 * ai * E_buf_y[lyi + 1, lyj, u]
                if lyi > 0 and u <= my - 1: va -= lyi * E_buf_y[lyi - 1, lyj, u]
                Dy_a[idx, u] = va
                vb = 2.0 * aj * E_buf_y[lyi, lyj + 1, u]
                if lyj > 0 and u <= my - 1: vb -= lyj * E_buf_y[lyi, lyj - 1, u]
                Dy_b[idx, u] = vb

            for v in range(mz + 2):
                va = 2.0 * ai * E_buf_z[lzi + 1, lzj, v]
                if lzi > 0 and v <= mz - 1: va -= lzi * E_buf_z[lzi - 1, lzj, v]
                Dz_a[idx, v] = va
                vb = 2.0 * aj * E_buf_z[lzi, lzj + 1, v]
                if lzj > 0 and v <= mz - 1: vb -= lzj * E_buf_z[lzi, lzj - 1, v]
                Dz_b[idx, v] = vb

            v_sum = 0.0
            L_v = mx + my + mz
            two_pi_p = 2.0 * math.pi / p
            for c_i in range(N_nuc):
                _fill_R_3d(
                    L_v, mx, my, mz, p,
                    Px - nuc_pos[c_i, 0], Py - nuc_pos[c_i, 1], Pz - nuc_pos[c_i, 2],
                    F_buf, R_buf,
                )
                acc = 0.0
                for t in range(mx + 1):
                    et = Ex0[idx, t]
                    if abs(et) < 1e-16: continue
                    for u in range(my + 1):
                        etu = et * Ey0[idx, u]
                        if abs(etu) < 1e-16: continue
                        for v in range(mz + 1):
                            acc += etu * Ez0[idx, v] * R_buf[0, t, u, v]
                v_sum -= nuc_Z[c_i] * two_pi_p * acc
            v_val = pref * v_sum
            V[i, j] = v_val; V[j, i] = v_val

            p_i[idx] = i; p_j[idx] = j; p_exp[idx] = p
            p_P[idx, 0] = Px; p_P[idx, 1] = Py; p_P[idx, 2] = Pz
            p_pref[idx] = pref
            p_maxl[idx, 0] = mx; p_maxl[idx, 1] = my; p_maxl[idx, 2] = mz
            idx += 1

    Ex0_s = np.zeros_like(Ex0); Ey0_s = np.zeros_like(Ey0); Ez0_s = np.zeros_like(Ez0)
    for k in range(P_len):
        for t in range(5):
            sgn = -1.0 if (t & 1) else 1.0
            Ex0_s[k, t] = sgn * Ex0[k, t]
            Ey0_s[k, t] = sgn * Ey0[k, t]
            Ez0_s[k, t] = sgn * Ez0[k, t]

    Cx = np.zeros(10, dtype=np.float64); Cy = np.zeros(10, dtype=np.float64); Cz = np.zeros(10, dtype=np.float64)
    two_pi_25 = 2.0 * (math.pi ** 2.5)
    schwarz = np.zeros(P_len, dtype=np.float64)
    for idx1 in range(P_len):
        p1 = p_exp[idx1]
        alpha = 0.5 * p1
        m1x, m1y, m1z = p_maxl[idx1, 0], p_maxl[idx1, 1], p_maxl[idx1, 2]
        tx, ty, tz = 2 * m1x, 2 * m1y, 2 * m1z
        _fill_R_3d(tx + ty + tz, tx, ty, tz, alpha, 0.0, 0.0, 0.0, F_buf, R_buf)
        for T_i in range(tx + 1): Cx[T_i] = 0.0
        for t1 in range(m1x + 1):
            for t2 in range(m1x + 1): Cx[t1 + t2] += Ex0[idx1, t1] * Ex0_s[idx1, t2]
        for U_i in range(ty + 1): Cy[U_i] = 0.0
        for u1 in range(m1y + 1):
            for u2 in range(m1y + 1): Cy[u1 + u2] += Ey0[idx1, u1] * Ey0_s[idx1, u2]
        for V_i in range(tz + 1): Cz[V_i] = 0.0
        for v1 in range(m1z + 1):
            for v2 in range(m1z + 1): Cz[v1 + v2] += Ez0[idx1, v1] * Ez0_s[idx1, v2]
        acc = 0.0
        for T_i in range(tx + 1):
            ct = Cx[T_i]
            if abs(ct) < 1e-16: continue
            for U_i in range(ty + 1):
                ctu = ct * Cy[U_i]
                if abs(ctu) < 1e-16: continue
                for V_i in range(tz + 1): acc += ctu * Cz[V_i] * R_buf[0, T_i, U_i, V_i]
        diag_val = (p_pref[idx1] ** 2) * (two_pi_25 / (p1 * p1 * math.sqrt(2.0 * p1))) * acc
        schwarz[idx1] = math.sqrt(diag_val) if diag_val > 0.0 else 0.0

    pair_pack = (
        p_i, p_j, p_exp, p_P, p_pref, p_maxl,
        Ex0, Ey0, Ez0, Ex0_s, Ey0_s, Ez0_s,
        Dx_a, Dy_a, Dz_a, Dx_b, Dy_b, Dz_b, schwarz,
    )
    return S, T, V, Dx, Dy, Dz, pair_pack


@njit(cache=True)
def _compute_1e_grad_numba(
    alphas: np.ndarray, ls: np.ndarray, centers: np.ndarray, atom_ids: np.ndarray,
    nuc_Z: np.ndarray, nuc_pos: np.ndarray, P_tot: np.ndarray, W_ew: np.ndarray,
    p_i: np.ndarray, p_j: np.ndarray, p_exp: np.ndarray, p_P: np.ndarray,
    p_pref: np.ndarray, p_maxl: np.ndarray,
    Ex0: np.ndarray, Ey0: np.ndarray, Ez0: np.ndarray,
    Dx_a: np.ndarray, Dy_a: np.ndarray, Dz_a: np.ndarray,
    Dx_b: np.ndarray, Dy_b: np.ndarray, Dz_b: np.ndarray,
) -> np.ndarray:
    N_nuc = nuc_Z.shape[0]
    P_len = p_i.shape[0]
    grad = np.zeros((N_nuc, 3), dtype=np.float64)

    for a in range(N_nuc):
        for b in range(a + 1, N_nuc):
            dx = nuc_pos[a, 0] - nuc_pos[b, 0]
            dy = nuc_pos[a, 1] - nuc_pos[b, 1]
            dz = nuc_pos[a, 2] - nuc_pos[b, 2]
            r2 = dx * dx + dy * dy + dz * dz
            fac = -(nuc_Z[a] * nuc_Z[b]) / (r2 * math.sqrt(r2))
            grad[a, 0] += fac * dx; grad[b, 0] -= fac * dx
            grad[a, 1] += fac * dy; grad[b, 1] -= fac * dy
            grad[a, 2] += fac * dz; grad[b, 2] -= fac * dz

    E_buf_x = np.zeros((5, 6, 10), dtype=np.float64)
    E_buf_y = np.zeros((5, 6, 10), dtype=np.float64)
    E_buf_z = np.zeros((5, 6, 10), dtype=np.float64)
    F_buf = np.zeros(12, dtype=np.float64)
    R_buf = np.zeros((11, 10, 10, 10), dtype=np.float64)

    for idx in range(P_len):
        i, j = p_i[idx], p_j[idx]
        at_i, at_j = atom_ids[i], atom_ids[j]
        sym_w = 1.0 if i == j else 2.0
        wp = sym_w * P_tot[i, j]
        ww = sym_w * W_ew[i, j]
        ai, aj = alphas[i], alphas[j]
        lxi, lyi, lzi = ls[i, 0], ls[i, 1], ls[i, 2]
        lxj, lyj, lzj = ls[j, 0], ls[j, 1], ls[j, 2]
        p = p_exp[idx]
        Px, Py, Pz = p_P[idx, 0], p_P[idx, 1], p_P[idx, 2]
        pref = p_pref[idx]
        mx, my, mz = p_maxl[idx, 0], p_maxl[idx, 1], p_maxl[idx, 2]

        if at_i != at_j:
            _fill_e_1d(lxi + 1, lxj + 2, centers[i, 0] - centers[j, 0], ai, aj, E_buf_x)
            _fill_e_1d(lyi + 1, lyj + 2, centers[i, 1] - centers[j, 1], ai, aj, E_buf_y)
            _fill_e_1d(lzi + 1, lzj + 2, centers[i, 2] - centers[j, 2], ai, aj, E_buf_z)

            pi_p15 = pref * ((math.pi / p) ** 1.5)
            ex0, ey0, ez0 = Ex0[idx, 0], Ey0[idx, 0], Ez0[idx, 0]
            dxa0, dya0, dza0 = Dx_a[idx, 0], Dy_a[idx, 0], Dz_a[idx, 0]

            dS_x = pi_p15 * dxa0 * ey0 * ez0
            dS_y = pi_p15 * ex0 * dya0 * ez0
            dS_z = pi_p15 * ex0 * ey0 * dza0

            tx = _kin1d_val(E_buf_x, lxi, lxj, aj)
            ty = _kin1d_val(E_buf_y, lyi, lyj, aj)
            tz = _kin1d_val(E_buf_z, lzi, lzj, aj)
            dtx = 2.0 * ai * _kin1d_val(E_buf_x, lxi + 1, lxj, aj) - (lxi * _kin1d_val(E_buf_x, lxi - 1, lxj, aj) if lxi > 0 else 0.0)
            dty = 2.0 * ai * _kin1d_val(E_buf_y, lyi + 1, lyj, aj) - (lyi * _kin1d_val(E_buf_y, lyi - 1, lyj, aj) if lyi > 0 else 0.0)
            dtz = 2.0 * ai * _kin1d_val(E_buf_z, lzi + 1, lzj, aj) - (lzi * _kin1d_val(E_buf_z, lzi - 1, lzj, aj) if lzi > 0 else 0.0)

            dT_x = pi_p15 * (dtx * ey0 * ez0 + dxa0 * ty * ez0 + dxa0 * ey0 * tz)
            dT_y = pi_p15 * (tx * dya0 * ez0 + ex0 * dty * ez0 + ex0 * dya0 * tz)
            dT_z = pi_p15 * (tx * ey0 * dza0 + ex0 * ty * dza0 + ex0 * ey0 * dtz)

            gx = wp * dT_x - ww * dS_x
            gy = wp * dT_y - ww * dS_y
            gz = wp * dT_z - ww * dS_z
            grad[at_i, 0] += gx; grad[at_j, 0] -= gx
            grad[at_i, 1] += gy; grad[at_j, 1] -= gy
            grad[at_i, 2] += gz; grad[at_j, 2] -= gz

        if abs(wp) > 1e-16:
            L_v = mx + my + mz + 1
            two_pi_p = 2.0 * math.pi / p
            for c_i in range(N_nuc):
                if at_i == c_i and at_j == c_i:
                    continue
                _fill_R_3d(
                    L_v, mx + 1, my + 1, mz + 1, p,
                    Px - nuc_pos[c_i, 0], Py - nuc_pos[c_i, 1], Pz - nuc_pos[c_i, 2],
                    F_buf, R_buf,
                )
                c_fac = -wp * nuc_Z[c_i] * pref * two_pi_p

                ax_s = 0.0; bx_s = 0.0; cx_s = 0.0
                for u in range(my + 1):
                    eu = Ey0[idx, u]
                    if abs(eu) < 1e-16: continue
                    for v in range(mz + 1):
                        euv = eu * Ez0[idx, v]
                        if abs(euv) < 1e-16: continue
                        for t in range(mx + 2):
                            r_v = euv * R_buf[0, t, u, v]
                            ax_s += Dx_a[idx, t] * r_v; bx_s += Dx_b[idx, t] * r_v
                        for t in range(mx + 1):
                            cx_s -= Ex0[idx, t] * euv * R_buf[0, t + 1, u, v]
                grad[at_i, 0] += c_fac * ax_s; grad[at_j, 0] += c_fac * bx_s; grad[c_i, 0] += c_fac * cx_s

                ay_s = 0.0; by_s = 0.0; cy_s = 0.0
                for t in range(mx + 1):
                    et = Ex0[idx, t]
                    if abs(et) < 1e-16: continue
                    for v in range(mz + 1):
                        etv = et * Ez0[idx, v]
                        if abs(etv) < 1e-16: continue
                        for u in range(my + 2):
                            r_v = etv * R_buf[0, t, u, v]
                            ay_s += Dy_a[idx, u] * r_v; by_s += Dy_b[idx, u] * r_v
                        for u in range(my + 1):
                            cy_s -= Ey0[idx, u] * etv * R_buf[0, t, u + 1, v]
                grad[at_i, 1] += c_fac * ay_s; grad[at_j, 1] += c_fac * by_s; grad[c_i, 1] += c_fac * cy_s

                az_s = 0.0; bz_s = 0.0; cz_s = 0.0
                for t in range(mx + 1):
                    et = Ex0[idx, t]
                    if abs(et) < 1e-16: continue
                    for u in range(my + 1):
                        etu = et * Ey0[idx, u]
                        if abs(etu) < 1e-16: continue
                        for v in range(mz + 2):
                            r_v = etu * R_buf[0, t, u, v]
                            az_s += Dz_a[idx, v] * r_v; bz_s += Dz_b[idx, v] * r_v
                        for v in range(mz + 1):
                            cz_s -= Ez0[idx, v] * etu * R_buf[0, t, u, v + 1]
                grad[at_i, 2] += c_fac * az_s; grad[at_j, 2] += c_fac * bz_s; grad[c_i, 2] += c_fac * cz_s

    return grad


@njit(cache=True, parallel=True)
def _compute_eri_grad_parallel(
    N_nuc: int, atom_ids: np.ndarray, P_u: np.ndarray, P_d: np.ndarray, P_tot: np.ndarray,
    p_i: np.ndarray, p_j: np.ndarray, p_exp: np.ndarray, p_P: np.ndarray,
    p_pref: np.ndarray, p_maxl: np.ndarray,
    Ex0: np.ndarray, Ey0: np.ndarray, Ez0: np.ndarray,
    Ex0_s: np.ndarray, Ey0_s: np.ndarray, Ez0_s: np.ndarray,
    Dx_a: np.ndarray, Dy_a: np.ndarray, Dz_a: np.ndarray,
    Dx_b: np.ndarray, Dy_b: np.ndarray, Dz_b: np.ndarray,
    schwarz: np.ndarray,
) -> np.ndarray:
    P_len = p_i.shape[0]
    Dx_as = np.zeros_like(Dx_a); Dy_as = np.zeros_like(Dy_a); Dz_as = np.zeros_like(Dz_a)
    for k in range(P_len):
        for t in range(6):
            sgn = -1.0 if (t & 1) else 1.0
            Dx_as[k, t] = sgn * Dx_a[k, t]
            Dy_as[k, t] = sgn * Dy_a[k, t]
            Dz_as[k, t] = sgn * Dz_a[k, t]

    grad_loc = np.zeros((P_len, N_nuc, 3), dtype=np.float64)
    two_pi_25 = 2.0 * (math.pi ** 2.5)

    for idx1 in prange(P_len):
        s1 = schwarz[idx1]
        if s1 < 1e-14:
            continue
        F_buf = np.zeros(12, dtype=np.float64)
        R_buf = np.zeros((11, 10, 10, 10), dtype=np.float64)
        Cx0 = np.zeros(10, dtype=np.float64); Cy0 = np.zeros(10, dtype=np.float64); Cz0 = np.zeros(10, dtype=np.float64)
        Cx_ia = np.zeros(10, dtype=np.float64); Cx_jb = np.zeros(10, dtype=np.float64); Cx_ka = np.zeros(10, dtype=np.float64)
        Cy_ia = np.zeros(10, dtype=np.float64); Cy_jb = np.zeros(10, dtype=np.float64); Cy_ka = np.zeros(10, dtype=np.float64)
        Cz_ia = np.zeros(10, dtype=np.float64); Cz_jb = np.zeros(10, dtype=np.float64); Cz_ka = np.zeros(10, dtype=np.float64)
        S_T = np.zeros(10, dtype=np.float64); S_U = np.zeros(10, dtype=np.float64); S_V = np.zeros(10, dtype=np.float64)

        i, j = p_i[idx1], p_j[idx1]
        at_i, at_j = atom_ids[i], atom_ids[j]
        m_ij = 1.0 if i == j else 2.0
        p1 = p_exp[idx1]
        P1x, P1y, P1z = p_P[idx1, 0], p_P[idx1, 1], p_P[idx1, 2]
        m1x, m1y, m1z = p_maxl[idx1, 0], p_maxl[idx1, 1], p_maxl[idx1, 2]
        pref1 = p_pref[idx1]

        for idx2 in range(idx1, P_len):
            k, l = p_i[idx2], p_j[idx2]
            at_k, at_l = atom_ids[k], atom_ids[l]
            if at_i == at_j and at_i == at_k and at_i == at_l:
                continue
            s12 = s1 * schwarz[idx2]
            if s12 < 1e-14:
                continue

            gamma = 0.5 * P_tot[i, j] * P_tot[k, l] - 0.25 * (
                P_u[i, k] * P_u[j, l] + P_u[i, l] * P_u[j, k]
                + P_d[i, k] * P_d[j, l] + P_d[i, l] * P_d[j, k]
            )
            m_kl = 1.0 if k == l else 2.0
            m_bk = 1.0 if idx1 == idx2 else 2.0
            W_q = m_ij * m_kl * m_bk * gamma
            if abs(W_q) * s12 < 1e-13:
                continue

            p2 = p_exp[idx2]
            alpha = (p1 * p2) / (p1 + p2)
            m2x, m2y, m2z = p_maxl[idx2, 0], p_maxl[idx2, 1], p_maxl[idx2, 2]
            tx, ty, tz = m1x + m2x, m1y + m2y, m1z + m2z
            L_g = tx + ty + tz + 1

            _fill_R_3d(
                L_g, tx + 1, ty + 1, tz + 1, alpha,
                P1x - p_P[idx2, 0], P1y - p_P[idx2, 1], P1z - p_P[idx2, 2],
                F_buf, R_buf,
            )

            for T_i in range(tx + 2):
                Cx0[T_i] = 0.0; Cx_ia[T_i] = 0.0; Cx_jb[T_i] = 0.0; Cx_ka[T_i] = 0.0
            for t1 in range(m1x + 1):
                e1 = Ex0[idx1, t1]
                if abs(e1) < 1e-16: continue
                for t2 in range(m2x + 1): Cx0[t1 + t2] += e1 * Ex0_s[idx2, t2]
                for t2 in range(m2x + 2): Cx_ka[t1 + t2] += e1 * Dx_as[idx2, t2]
            for t1 in range(m1x + 2):
                da1 = Dx_a[idx1, t1]; db1 = Dx_b[idx1, t1]
                if abs(da1) < 1e-16 and abs(db1) < 1e-16: continue
                for t2 in range(m2x + 1):
                    e2s = Ex0_s[idx2, t2]
                    Cx_ia[t1 + t2] += da1 * e2s; Cx_jb[t1 + t2] += db1 * e2s

            for U_i in range(ty + 2):
                Cy0[U_i] = 0.0; Cy_ia[U_i] = 0.0; Cy_jb[U_i] = 0.0; Cy_ka[U_i] = 0.0
            for u1 in range(m1y + 1):
                e1 = Ey0[idx1, u1]
                if abs(e1) < 1e-16: continue
                for u2 in range(m2y + 1): Cy0[u1 + u2] += e1 * Ey0_s[idx2, u2]
                for u2 in range(m2y + 2): Cy_ka[u1 + u2] += e1 * Dy_as[idx2, u2]
            for u1 in range(m1y + 2):
                da1 = Dy_a[idx1, u1]; db1 = Dy_b[idx1, u1]
                if abs(da1) < 1e-16 and abs(db1) < 1e-16: continue
                for u2 in range(m2y + 1):
                    e2s = Ey0_s[idx2, u2]
                    Cy_ia[u1 + u2] += da1 * e2s; Cy_jb[u1 + u2] += db1 * e2s

            for V_i in range(tz + 2):
                Cz0[V_i] = 0.0; Cz_ia[V_i] = 0.0; Cz_jb[V_i] = 0.0; Cz_ka[V_i] = 0.0
            for v1 in range(m1z + 1):
                e1 = Ez0[idx1, v1]
                if abs(e1) < 1e-16: continue
                for v2 in range(m2z + 1): Cz0[v1 + v2] += e1 * Ez0_s[idx2, v2]
                for v2 in range(m2z + 2): Cz_ka[v1 + v2] += e1 * Dz_as[idx2, v2]
            for v1 in range(m1z + 2):
                da1 = Dz_a[idx1, v1]; db1 = Dz_b[idx1, v1]
                if abs(da1) < 1e-16 and abs(db1) < 1e-16: continue
                for v2 in range(m2z + 1):
                    e2s = Ez0_s[idx2, v2]
                    Cz_ia[v1 + v2] += da1 * e2s; Cz_jb[v1 + v2] += db1 * e2s

            for T_i in range(tx + 2):
                acc = 0.0
                for U_i in range(ty + 1):
                    cu = Cy0[U_i]
                    if abs(cu) < 1e-16: continue
                    for V_i in range(tz + 1): acc += cu * Cz0[V_i] * R_buf[0, T_i, U_i, V_i]
                S_T[T_i] = acc

            for U_i in range(ty + 2):
                acc = 0.0
                for T_i in range(tx + 1):
                    ct = Cx0[T_i]
                    if abs(ct) < 1e-16: continue
                    for V_i in range(tz + 1): acc += ct * Cz0[V_i] * R_buf[0, T_i, U_i, V_i]
                S_U[U_i] = acc

            for V_i in range(tz + 2):
                acc = 0.0
                for T_i in range(tx + 1):
                    ct = Cx0[T_i]
                    if abs(ct) < 1e-16: continue
                    for U_i in range(ty + 1): acc += ct * Cy0[U_i] * R_buf[0, T_i, U_i, V_i]
                S_V[V_i] = acc

            fac = W_q * pref1 * p_pref[idx2] * (two_pi_25 / (p1 * p2 * math.sqrt(p1 + p2)))

            dix = 0.0; djx = 0.0; dkx = 0.0
            for T_i in range(tx + 2):
                st_v = S_T[T_i]
                dix += Cx_ia[T_i] * st_v; djx += Cx_jb[T_i] * st_v; dkx += Cx_ka[T_i] * st_v
            grad_loc[idx1, at_i, 0] += fac * dix; grad_loc[idx1, at_j, 0] += fac * djx
            grad_loc[idx1, at_k, 0] += fac * dkx; grad_loc[idx1, at_l, 0] -= fac * (dix + djx + dkx)

            diy = 0.0; djy = 0.0; dky = 0.0
            for U_i in range(ty + 2):
                su_v = S_U[U_i]
                diy += Cy_ia[U_i] * su_v; djy += Cy_jb[U_i] * su_v; dky += Cy_ka[U_i] * su_v
            grad_loc[idx1, at_i, 1] += fac * diy; grad_loc[idx1, at_j, 1] += fac * djy
            grad_loc[idx1, at_k, 1] += fac * dky; grad_loc[idx1, at_l, 1] -= fac * (diy + djy + dky)

            diz = 0.0; djz = 0.0; dkz = 0.0
            for V_i in range(tz + 2):
                sv_v = S_V[V_i]
                diz += Cz_ia[V_i] * sv_v; djz += Cz_jb[V_i] * sv_v; dkz += Cz_ka[V_i] * sv_v
            grad_loc[idx1, at_i, 2] += fac * diz; grad_loc[idx1, at_j, 2] += fac * djz
            grad_loc[idx1, at_k, 2] += fac * dkz; grad_loc[idx1, at_l, 2] -= fac * (diz + djz + dkz)

    return np.sum(grad_loc, axis=0)


# ==============================================================================
# 2. TEK EVRENSEL ILK-ILKE COZUNURLUK YASASI (0 ELEMENT OZEL KURALI!)
# ==============================================================================
_ANGULAR_SHELLS: dict[int, tuple[tuple[int, int, int], ...]] = {
    0: ((0, 0, 0),),
    1: ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    2: ((2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1)),
}


def _norm_gto(alpha: float, lx: int, ly: int, lz: int) -> float:
    def dfact(n: int) -> int:
        r = 1
        while n > 1:
            r *= n
            n -= 2
        return r
    L = lx + ly + lz
    return (
        ((2.0 * alpha / math.pi) ** 0.75)
        * ((4.0 * alpha) ** (0.5 * L))
        / math.sqrt(dfact(2 * lx - 1) * dfact(2 * ly - 1) * dfact(2 * lz - 1))
    )


def build_universal_basis(
    nuc_Z: np.ndarray,
    nuc_pos: np.ndarray,
    beta: float = 4.6,
    l_max: int = 2,
    r_box: float = 2.8,
    k_depth: float = 24.0,
):
    """
    TUM PERIYODIK TABLO ICIN TEK EVRENSEL COZUNURLUK YASASI (0 'if Z ==' KURALI!):
      - Dis uzay kutusu R_box  -> alpha_min(l)   = (2*l + 3) / (4 * R_box^2)
      - Hidrojenik + Kato kusp -> alpha_max(Z,l) = k_depth * Z^2 / ((l+1)^4 * (l+2))
      - Cozunurluk dugmesi     -> yalnizca beta > 1 (geometrik adim orani) ve l_max!
    """
    if beta <= 1.05:
        raise ValueError(f"Geometrik adim orani beta > 1.05 olmali (verilen: {beta})")
    if l_max not in (0, 1, 2):
        raise ValueError(f"Desteklenen l_max: 0, 1 veya 2 (verilen: {l_max})")

    alphas_l, ls_l, centers_l, norms_l, atoms_l = [], [], [], [], []
    sqrt_beta = math.sqrt(beta)
    log_beta = math.log(beta)

    for a_idx in range(len(nuc_Z)):
        Z_q = float(nuc_Z[a_idx])
        pos = nuc_pos[a_idx]
        for l_ang in range(l_max + 1):
            a_min = (2.0 * l_ang + 3.0) / (4.0 * (r_box ** 2))
            a_max = (k_depth * (Z_q ** 2)) / (((l_ang + 1) ** 4) * (l_ang + 2))
            if a_max < a_min:
                continue
            ratio = a_max / a_min
            if ratio < sqrt_beta:
                exps = [math.sqrt(a_min * a_max)]
            else:
                n_sh = int(math.ceil(math.log(ratio) / log_beta)) + 1
                exps = list(np.geomspace(a_min, a_max, n_sh))

            for a in exps:
                for lv in _ANGULAR_SHELLS[l_ang]:
                    alphas_l.append(float(a))
                    ls_l.append(lv)
                    centers_l.append(pos)
                    norms_l.append(_norm_gto(a, *lv))
                    atoms_l.append(a_idx)

    return (
        np.array(alphas_l, dtype=np.float64),
        np.array(ls_l, dtype=np.int32),
        np.array(centers_l, dtype=np.float64),
        np.array(norms_l, dtype=np.float64),
        np.array(atoms_l, dtype=np.int32),
    )


# ==============================================================================
# 3. DIIS UHF + KOR SPIN SEKTORU TARAMASI + SIFIR PARAMETRELI UMP2 KORELASYON
# ==============================================================================
@dataclass
class ElectronicResult:
    E_uhf: float
    E_mp2_corr: float
    E_total: float
    n_up: int
    n_dn: int
    multiplicity: int
    s2_expectation: float
    dipole_debye: float
    dipole_vec_au: np.ndarray
    ev_u: np.ndarray
    ev_d: np.ndarray
    P_u: np.ndarray
    P_d: np.ndarray
    W_ew: np.ndarray
    converged: bool
    n_iter: int
    n_basis: int
    spin_sector_energies: dict[int, float] = field(default_factory=dict)


def _nuclear_repulsion(nuc_Z: np.ndarray, nuc_pos: np.ndarray) -> float:
    E_nn = 0.0
    n = len(nuc_Z)
    for a in range(n):
        for b in range(a + 1, n):
            E_nn += (nuc_Z[a] * nuc_Z[b]) / float(np.linalg.norm(nuc_pos[a] - nuc_pos[b]))
    return E_nn


def _solve_diis_extrapolation(F_list: list[np.ndarray], err_list: list[np.ndarray]) -> Optional[np.ndarray]:
    k = len(err_list)
    B = np.empty((k + 1, k + 1), dtype=np.float64)
    B[-1, :] = -1.0; B[:, -1] = -1.0; B[-1, -1] = 0.0
    for i in range(k):
        for j in range(i, k):
            val = float(np.dot(err_list[i], err_list[j]))
            B[i, j] = B[j, i] = val
    B[np.arange(k), np.arange(k)] += 1e-13
    rhs = np.zeros(k + 1, dtype=np.float64); rhs[-1] = -1.0
    try:
        coeff = np.linalg.solve(B, rhs)[:-1]
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(coeff)) or np.max(np.abs(coeff)) > 1e4:
        return None
    out = np.zeros_like(F_list[0])
    for c, Fm in zip(coeff, F_list):
        out += c * Fm
    return out


def _fermi_occupations(evals: np.ndarray, n_occ: int, temp: float = 0.15) -> np.ndarray:
    """0. adim icin tamamen simetrik, kural icermeyen Fermi-Dirac sonlu-sicaklik dagilimi."""
    if n_occ <= 0:
        return np.zeros_like(evals)
    lo, hi = float(evals[0]) - 20.0 * temp, float(evals[-1]) + 20.0 * temp
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        occ = 1.0 / (1.0 + np.exp(np.clip((evals - mid) / temp, -60.0, 60.0)))
        if float(np.sum(occ)) < n_occ:
            lo = mid
        else:
            hi = mid
    return 1.0 / (1.0 + np.exp(np.clip((evals - 0.5 * (lo + hi)) / temp, -60.0, 60.0)))


def solve_uhf_sector(
    S: np.ndarray, T: np.ndarray, V: np.ndarray, ERI: np.ndarray,
    D_mats: tuple[np.ndarray, np.ndarray, np.ndarray],
    nuc_Z: np.ndarray, nuc_pos: np.ndarray,
    n_up: int, n_dn: int, tol: float = 1e-10, max_iter: int = 120,
    break_sym: bool = True, kick_sign: float = 1.0,
) -> tuple[ElectronicResult, np.ndarray, np.ndarray]:
    M = S.shape[0]
    E_nn = _nuclear_repulsion(nuc_Z, nuc_pos)

    if n_up + n_dn == 0:
        z = np.zeros((M, M), dtype=np.float64)
        mu_nuc = np.sum(nuc_Z[:, None] * nuc_pos, axis=0)
        res = ElectronicResult(
            E_uhf=E_nn, E_mp2_corr=0.0, E_total=E_nn, n_up=0, n_dn=0, multiplicity=1,
            s2_expectation=0.0, dipole_debye=float(np.linalg.norm(mu_nuc) * units.AU_DIPOLE_DEBYE),
            dipole_vec_au=mu_nuc, ev_u=np.array([]), ev_d=np.array([]),
            P_u=z, P_d=z, W_ew=z, converged=True, n_iter=0, n_basis=M,
        )
        return res, np.zeros((M, 0)), np.zeros((M, 0))

    H_core = T + V
    s_eval, s_evec = np.linalg.eigh(S)
    keep = s_eval > 1e-8
    X = s_evec[:, keep] / np.sqrt(s_eval[keep])

    # 0. adim: Tamamen simetrik Fermi-yayilmis on-perdeleme (2s/2p dejenere tuzagini kural yazmadan cozer!)
    H_o0 = X.T @ H_core @ X
    ev0, C0_p = np.linalg.eigh(0.5 * (H_o0 + H_o0.T))
    C0 = X @ C0_p
    occ_u0 = _fermi_occupations(ev0, n_up, temp=0.15)
    occ_d0 = _fermi_occupations(ev0, n_dn, temp=0.15)
    Pu0 = (C0 * occ_u0[None, :]) @ C0.T if n_up > 0 else np.zeros((M, M))
    Pd0 = (C0 * occ_d0[None, :]) @ C0.T if n_dn > 0 else np.zeros((M, M))
    J0 = np.einsum("ijkl,kl->ij", ERI, Pu0 + Pd0, optimize=True)
    Ku0 = np.einsum("ikjl,kl->ij", ERI, Pu0, optimize=True) if n_up > 0 else np.zeros((M, M))
    Kd0 = np.einsum("ikjl,kl->ij", ERI, Pd0, optimize=True) if n_dn > 0 else np.zeros((M, M))
    F_u = H_core + J0 - Ku0
    F_d = H_core + J0 - Kd0

    if break_sym:
        idx_v = np.arange(1, M + 1, dtype=np.float64)
        kick_sp = (kick_sign * 1e-4) * np.diag(np.sin(idx_v * 1.73205))
        kick_ud = (kick_sign * 2e-4) * np.diag(np.cos(idx_v * 2.23606))
        F_u = F_u + kick_sp + kick_ud
        F_d = F_d + kick_sp - kick_ud

    P_u = np.zeros((M, M), dtype=np.float64); P_d = np.zeros((M, M), dtype=np.float64)
    Fu_hist: list[np.ndarray] = []; Fd_hist: list[np.ndarray] = []; err_hist: list[np.ndarray] = []

    E_old = 1e12; converged = False
    ev_u = np.zeros(X.shape[1]); ev_d = np.zeros(X.shape[1])
    C_u = np.zeros((M, X.shape[1])); C_d = np.zeros((M, X.shape[1]))

    for it in range(1, max_iter + 1):
        Fu_o = X.T @ F_u @ X; Fd_o = X.T @ F_d @ X
        ev_u, Cu_p = np.linalg.eigh(0.5 * (Fu_o + Fu_o.T))
        ev_d, Cd_p = np.linalg.eigh(0.5 * (Fd_o + Fd_o.T))
        C_u = X @ Cu_p; C_d = X @ Cd_p

        P_u_new = C_u[:, :n_up] @ C_u[:, :n_up].T if n_up > 0 else np.zeros((M, M))
        P_d_new = C_d[:, :n_dn] @ C_d[:, :n_dn].T if n_dn > 0 else np.zeros((M, M))

        if it <= 2:
            P_u = 0.5 * P_u_new + 0.5 * P_u if it > 1 else P_u_new
            P_d = 0.5 * P_d_new + 0.5 * P_d if it > 1 else P_d_new
        else:
            P_u, P_d = P_u_new, P_d_new

        P_tot = P_u + P_d
        J = np.einsum("ijkl,kl->ij", ERI, P_tot, optimize=True)
        K_u = np.einsum("ikjl,kl->ij", ERI, P_u, optimize=True) if n_up > 0 else np.zeros((M, M))
        K_d = np.einsum("ikjl,kl->ij", ERI, P_d, optimize=True) if n_dn > 0 else np.zeros((M, M))

        F_u_raw = H_core + J - K_u
        F_d_raw = H_core + J - K_d
        E_el = 0.5 * np.sum(P_u * (H_core + F_u_raw)) + 0.5 * np.sum(P_d * (H_core + F_d_raw))

        eu = X.T @ (F_u_raw @ P_u @ S - S @ P_u @ F_u_raw) @ X if n_up > 0 else np.zeros((X.shape[1], X.shape[1]))
        ed = X.T @ (F_d_raw @ P_d @ S - S @ P_d @ F_d_raw) @ X if n_dn > 0 else np.zeros((X.shape[1], X.shape[1]))
        err_vec = np.concatenate([eu.ravel(), ed.ravel()])
        err_norm = float(np.linalg.norm(err_vec))

        if it > 3 and abs(E_el - E_old) < tol and err_norm < 1e-6:
            F_u, F_d = F_u_raw, F_d_raw
            converged = True
            break

        E_old = E_el
        if it >= 2:
            Fu_hist.append(F_u_raw); Fd_hist.append(F_d_raw); err_hist.append(err_vec)
            if len(err_hist) > 8:
                Fu_hist.pop(0); Fd_hist.pop(0); err_hist.pop(0)
            Fu_diis = _solve_diis_extrapolation(Fu_hist, err_hist)
            Fd_diis = _solve_diis_extrapolation(Fd_hist, err_hist)
            if Fu_diis is not None and Fd_diis is not None:
                F_u, F_d = Fu_diis, Fd_diis
            else:
                F_u = 0.5 * F_u_raw + 0.5 * F_u; F_d = 0.5 * F_d_raw + 0.5 * F_d
        else:
            F_u, F_d = F_u_raw, F_d_raw

    Fu_o = X.T @ F_u @ X; Fd_o = X.T @ F_d @ X
    ev_u, Cu_p = np.linalg.eigh(0.5 * (Fu_o + Fu_o.T))
    ev_d, Cd_p = np.linalg.eigh(0.5 * (Fd_o + Fd_o.T))
    C_u = X @ Cu_p; C_d = X @ Cd_p
    P_u = C_u[:, :n_up] @ C_u[:, :n_up].T if n_up > 0 else np.zeros((M, M))
    P_d = C_d[:, :n_dn] @ C_d[:, :n_dn].T if n_dn > 0 else np.zeros((M, M))
    P_tot = P_u + P_d

    W_ew = np.zeros((M, M), dtype=np.float64)
    if n_up > 0: W_ew += (C_u[:, :n_up] * ev_u[:n_up][None, :]) @ C_u[:, :n_up].T
    if n_dn > 0: W_ew += (C_d[:, :n_dn] * ev_d[:n_dn][None, :]) @ C_d[:, :n_dn].T

    J = np.einsum("ijkl,kl->ij", ERI, P_tot, optimize=True)
    K_u = np.einsum("ikjl,kl->ij", ERI, P_u, optimize=True) if n_up > 0 else np.zeros((M, M))
    K_d = np.einsum("ikjl,kl->ij", ERI, P_d, optimize=True) if n_dn > 0 else np.zeros((M, M))
    E_uhf = float(0.5 * np.sum(P_u * (2.0 * H_core + J - K_u)) + 0.5 * np.sum(P_d * (2.0 * H_core + J - K_d)) + E_nn)

    mu_nuc = np.sum(nuc_Z[:, None] * nuc_pos, axis=0)
    mu_el = np.array([np.sum(P_tot * D_mats[k]) for k in range(3)], dtype=np.float64)
    mu_vec = mu_nuc - mu_el
    dip_debye = float(np.linalg.norm(mu_vec) * units.AU_DIPOLE_DEBYE)

    s_z = 0.5 * (n_up - n_dn)
    s2_exact = s_z * (s_z + 1.0)
    if n_up > 0 and n_dn > 0:
        S_ab = C_u[:, :n_up].T @ S @ C_d[:, :n_dn]
        s2_exp = float(s2_exact + n_dn - np.sum(S_ab ** 2))
    else:
        s2_exp = float(s2_exact)

    res = ElectronicResult(
        E_uhf=E_uhf, E_mp2_corr=0.0, E_total=E_uhf,
        n_up=n_up, n_dn=n_dn, multiplicity=(n_up - n_dn) + 1,
        s2_expectation=s2_exp, dipole_debye=dip_debye, dipole_vec_au=mu_vec,
        ev_u=ev_u, ev_d=ev_d, P_u=P_u, P_d=P_d, W_ew=W_ew,
        converged=converged, n_iter=it, n_basis=M,
    )
    return res, C_u, C_d


def compute_ump2_correlation(
    ERI: np.ndarray, C_u: np.ndarray, C_d: np.ndarray,
    ev_u: np.ndarray, ev_d: np.ndarray, n_up: int, n_dn: int,
) -> float:
    n_mo = C_u.shape[1]
    n_va = n_mo - n_up; n_vb = n_mo - n_dn
    E_corr = 0.0

    if n_up >= 2 and n_va >= 2:
        Co_a, Cv_a = C_u[:, :n_up], C_u[:, n_up:]
        mo_aa = np.einsum("pqrs,pi,qa,rj,sb->iajb", ERI, Co_a, Cv_a, Co_a, Cv_a, optimize=True)
        anti_aa = mo_aa - mo_aa.transpose(0, 3, 2, 1)
        denom_aa = (ev_u[:n_up, None, None, None] + ev_u[None, None, :n_up, None]
                    - ev_u[None, n_up:, None, None] - ev_u[None, None, None, n_up:])
        E_corr += 0.25 * float(np.sum((anti_aa ** 2) / denom_aa))

    if n_dn >= 2 and n_vb >= 2:
        Co_b, Cv_b = C_d[:, :n_dn], C_d[:, n_dn:]
        mo_bb = np.einsum("pqrs,pi,qa,rj,sb->iajb", ERI, Co_b, Cv_b, Co_b, Cv_b, optimize=True)
        anti_bb = mo_bb - mo_bb.transpose(0, 3, 2, 1)
        denom_bb = (ev_d[:n_dn, None, None, None] + ev_d[None, None, :n_dn, None]
                    - ev_d[None, n_dn:, None, None] - ev_d[None, None, None, n_dn:])
        E_corr += 0.25 * float(np.sum((anti_bb ** 2) / denom_bb))

    if n_up >= 1 and n_dn >= 1 and n_va >= 1 and n_vb >= 1:
        Co_a, Cv_a = C_u[:, :n_up], C_u[:, n_up:]
        Co_b, Cv_b = C_d[:, :n_dn], C_d[:, n_dn:]
        mo_ab = np.einsum("pqrs,pi,qa,rj,sb->iajb", ERI, Co_a, Cv_a, Co_b, Cv_b, optimize=True)
        denom_ab = (ev_u[:n_up, None, None, None] + ev_d[None, None, :n_dn, None]
                    - ev_u[None, n_up:, None, None] - ev_d[None, None, None, n_dn:])
        E_corr += float(np.sum((mo_ab ** 2) / denom_ab))

    return E_corr


def solve_electronic_structure(
    nuc_Z: np.ndarray, nuc_pos: np.ndarray, n_electrons: int,
    spin_diff: Optional[int] = None, correlation: str = "hf",
    beta: float = 4.6, l_max: int = 2, r_box: float = 2.8, k_depth: float = 24.0,
    compute_gradient: bool = False, max_auto_spin: int = 4,
):
    nuc_Z = np.asarray(nuc_Z, dtype=np.float64)
    nuc_pos = np.asarray(nuc_pos, dtype=np.float64)

    alphas, ls, centers, norms, atom_ids = build_universal_basis(
        nuc_Z, nuc_pos, beta=beta, l_max=l_max, r_box=r_box, k_depth=k_depth
    )
    S, T, V, Dx, Dy, Dz, pair_pack = _compute_1e_and_pairs_numba(
        alphas, ls, centers, norms, nuc_Z, nuc_pos
    )
    (p_i, p_j, p_exp, p_P, p_pref, p_maxl,
     Ex0, Ey0, Ez0, Ex0_s, Ey0_s, Ez0_s,
     Dx_a, Dy_a, Dz_a, Dx_b, Dy_b, Dz_b, schwarz) = pair_pack

    ERI = _compute_eri_parallel(
        alphas.shape[0], p_i, p_j, p_exp, p_P, p_pref, p_maxl,
        Ex0, Ey0, Ez0, Ex0_s, Ey0_s, Ez0_s, schwarz,
    )
    D_mats = (Dx, Dy, Dz)

    if spin_diff is not None:
        sectors = [spin_diff]
    else:
        start_s = n_electrons % 2
        lim_s = min(n_electrons, max_auto_spin)
        sectors = list(range(start_s, lim_s + 1, 2))

    best_res: Optional[ElectronicResult] = None
    best_Cu: Optional[np.ndarray] = None
    best_Cd: Optional[np.ndarray] = None
    sector_map: dict[int, float] = {}

    for two_s in sectors:
        n_up = (n_electrons + two_s) // 2
        n_dn = (n_electrons - two_s) // 2
        if n_dn < 0 or n_up > S.shape[0]:
            continue
        res, Cu, Cd = solve_uhf_sector(
            S, T, V, ERI, D_mats, nuc_Z, nuc_pos, n_up, n_dn, kick_sign=+1.0
        )
        sector_map[two_s + 1] = res.E_uhf
        if best_res is None or res.E_uhf < best_res.E_uhf:
            best_res, best_Cu, best_Cd = res, Cu, Cd

    assert best_res is not None and best_Cu is not None and best_Cd is not None
    best_res.spin_sector_energies = sector_map

    if correlation == "mp2":
        e_mp2 = compute_ump2_correlation(ERI, best_Cu, best_Cd, best_res.ev_u, best_res.ev_d, best_res.n_up, best_res.n_dn)
        best_res.E_mp2_corr = e_mp2
        best_res.E_total = best_res.E_uhf + e_mp2

    grad = None
    if compute_gradient:
        P_tot = best_res.P_u + best_res.P_d
        g1 = _compute_1e_grad_numba(
            alphas, ls, centers, atom_ids, nuc_Z, nuc_pos, P_tot, best_res.W_ew,
            p_i, p_j, p_exp, p_P, p_pref, p_maxl,
            Ex0, Ey0, Ez0, Dx_a, Dy_a, Dz_a, Dx_b, Dy_b, Dz_b,
        )
        g2 = _compute_eri_grad_parallel(
            len(nuc_Z), atom_ids, best_res.P_u, best_res.P_d, P_tot,
            p_i, p_j, p_exp, p_P, p_pref, p_maxl,
            Ex0, Ey0, Ez0, Ex0_s, Ey0_s, Ez0_s,
            Dx_a, Dy_a, Dz_a, Dx_b, Dy_b, Dz_b, schwarz,
        )
        grad = g1 + g2

    return best_res, grad


# ==============================================================================
# 4. KOR 3D MOLEKUL GEOMETRI OPTIMIZASYONU (ONBELLEKLI BFGS)
# ==============================================================================
def relax_geometry_3d(
    nuc_Z: np.ndarray, init_pos: np.ndarray, n_electrons: int,
    spin_diff: Optional[int] = None,
    beta: float = 4.6, l_max: int = 2, r_box: float = 2.8, k_depth: float = 24.0,
    gtol: float = 1e-4, maxiter: int = 60, eval_mp2_at_min: bool = True,
) -> dict:
    nuc_Z = np.asarray(nuc_Z, dtype=np.float64)
    pos0 = np.asarray(init_pos, dtype=np.float64).copy()
    n_atoms = len(nuc_Z)

    res0, g0 = solve_electronic_structure(
        nuc_Z, pos0, n_electrons, spin_diff=spin_diff, correlation="hf",
        beta=beta, l_max=l_max, r_box=r_box, k_depth=k_depth, compute_gradient=True,
    )
    active_spin = res0.n_up - res0.n_dn

    traj_pos = [pos0.copy()]
    traj_E = [res0.E_uhf]
    traj_gnorm = [float(np.linalg.norm(g0))]
    cache: dict = {"x": pos0.ravel().copy(), "e": res0.E_uhf, "g": g0.ravel().copy()}

    def fun_and_grad(x_flat: np.ndarray):
        if np.array_equal(x_flat, cache["x"]):
            return cache["e"], cache["g"]
        pos = x_flat.reshape(n_atoms, 3)
        for a in range(n_atoms):
            for b in range(a + 1, n_atoms):
                if np.linalg.norm(pos[a] - pos[b]) < 0.35:
                    return 1e4, np.zeros_like(x_flat)
        res, grad = solve_electronic_structure(
            nuc_Z, pos, n_electrons, spin_diff=active_spin, correlation="hf",
            beta=beta, l_max=l_max, r_box=r_box, k_depth=k_depth, compute_gradient=True,
        )
        g_flat = grad.ravel()
        cache["x"] = x_flat.copy(); cache["e"] = res.E_uhf; cache["g"] = g_flat
        return res.E_uhf, g_flat

    def cb(xk: np.ndarray):
        e_v, g_v = fun_and_grad(xk)
        traj_pos.append(xk.reshape(n_atoms, 3).copy())
        traj_E.append(e_v)
        traj_gnorm.append(float(np.linalg.norm(g_v)))

    opt = minimize(
        fun_and_grad, pos0.ravel(), method="BFGS", jac=True,
        callback=cb, options={"gtol": gtol, "maxiter": maxiter},
    )
    final_pos = opt.x.reshape(n_atoms, 3)
    final_pos = final_pos - np.mean(final_pos, axis=0, keepdims=True)

    final_res, final_grad = solve_electronic_structure(
        nuc_Z, final_pos, n_electrons, spin_diff=active_spin,
        correlation="mp2" if eval_mp2_at_min else "hf",
        beta=beta, l_max=l_max, r_box=r_box, k_depth=k_depth, compute_gradient=True,
    )

    return dict(
        init_pos=pos0, final_pos=final_pos, electronic=final_res,
        final_grad=final_grad, newton3_err=float(np.linalg.norm(np.sum(final_grad, axis=0))),
        traj_pos=np.array(traj_pos), traj_E=np.array(traj_E), traj_gnorm=np.array(traj_gnorm),
        success=bool(opt.success or float(np.linalg.norm(final_grad)) < 5e-4),
        nit=int(opt.nit),
    )


def analyze_central_geometry(nuc_Z: np.ndarray, pos: np.ndarray) -> dict:
    i_c = int(np.argmax(nuc_Z))
    others = [k for k in range(len(nuc_Z)) if k != i_c]
    vecs = [pos[k] - pos[i_c] for k in others]
    bonds = [float(np.linalg.norm(v)) for v in vecs]
    angles_deg = []
    for a in range(len(vecs)):
        for b in range(a + 1, len(vecs)):
            cos_th = float(np.dot(vecs[a], vecs[b]) / (bonds[a] * bonds[b] + 1e-15))
            angles_deg.append(math.degrees(math.acos(np.clip(cos_th, -1.0, 1.0))))
    return dict(
        central_index=i_c, bond_lengths_bohr=bonds, angles_deg=angles_deg,
        mean_bond_bohr=float(np.mean(bonds)) if bonds else 0.0,
        mean_angle_deg=float(np.mean(angles_deg)) if angles_deg else 0.0,
        std_angle_deg=float(np.std(angles_deg)) if angles_deg else 0.0,
    )