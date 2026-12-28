"""
EVREN MOTORU v3.0 — BIRLESIK ND DALGA-ALAN MOTORU (4/4 SUTUN TAMAMLANDI).
Destekler: 1D..ND uzay, serbest potential/kinetic/nonlinear ifadeleri,
serbest baslangic durumu (state_expr), kesin 2-parcacik dolaniklik entropisi (SVD)
ve genel olasilik bolge olcumleri (prob_masks).
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import numpy as np

from evren import units


@dataclass
class GridND:
    dim: int
    shape: tuple[int, ...]
    box_au: tuple[float, ...]
    dx: tuple[float, ...]
    dV: float
    axes: tuple[np.ndarray, ...]
    coords: tuple[np.ndarray, ...]
    k_axes: tuple[np.ndarray, ...]
    K2: np.ndarray
    G_poisson_rfft: Optional[np.ndarray] = None


def make_grid(shape: tuple[int, ...], box_au: tuple[float, ...], with_poisson: bool = False) -> GridND:
    dim = len(shape)
    dx = tuple(L / N for N, L in zip(shape, box_au))
    dV = float(np.prod(dx))
    axes = tuple((np.arange(N) - 0.5 * (N - 1)) * d for N, d in zip(shape, dx))
    coords = tuple(np.meshgrid(*axes, indexing="ij")) if dim > 1 else (axes[0],)
    k_axes = tuple(2.0 * np.pi * np.fft.fftfreq(N, d=d) for N, d in zip(shape, dx))
    k_meshes = tuple(np.meshgrid(*k_axes, indexing="ij")) if dim > 1 else (k_axes[0],)
    K2 = sum(km ** 2 for km in k_meshes)

    G_pois = None
    if with_poisson and dim == 3:
        rk_axes = list(k_axes[:-1]) + [2.0 * np.pi * np.fft.rfftfreq(shape[-1], d=dx[-1])]
        RK = np.meshgrid(*rk_axes, indexing="ij")
        RK2 = RK[0] ** 2 + RK[1] ** 2 + RK[2] ** 2
        RK_norm = np.sqrt(RK2)
        R_cut = 0.495 * min(box_au)
        with np.errstate(divide="ignore", invalid="ignore"):
            G_pois = np.where(
                RK2 > 0.0,
                (4.0 * np.pi / RK2) * (1.0 - np.cos(RK_norm * R_cut)),
                2.0 * np.pi * (R_cut ** 2),
            )

    return GridND(
        dim=dim, shape=shape, box_au=box_au, dx=dx, dV=dV,
        axes=axes, coords=coords, k_axes=k_axes, K2=K2, G_poisson_rfft=G_pois,
    )


def solve_poisson_3d(grid: GridND, rho: np.ndarray) -> np.ndarray:
    if grid.G_poisson_rfft is None:
        raise ValueError("Grid with_poisson=True (3D) ile olusturulmalidir.")
    ax = tuple(range(grid.dim))
    return np.fft.irfftn(np.fft.rfftn(rho, axes=ax) * grid.G_poisson_rfft, s=grid.shape, axes=ax)


def make_gaussian_packet(
    grid: GridND,
    center_au: tuple[float, ...],
    sigma_au: tuple[float, ...],
    momentum_au: Optional[tuple[float, ...]] = None,
) -> np.ndarray:
    if momentum_au is None:
        momentum_au = tuple(0.0 for _ in range(grid.dim))
    arg = np.zeros(grid.shape, dtype=np.float64)
    phase = np.zeros(grid.shape, dtype=np.float64)
    for c_arr, x0, sig, p0 in zip(grid.coords, center_au, sigma_au, momentum_au):
        arg -= ((c_arr - x0) ** 2) / (4.0 * (sig ** 2))
        if p0 != 0.0:
            phase += p0 * (c_arr - x0)
    psi = np.exp(arg) * np.exp(1j * phase)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2) * grid.dV)
    return psi.astype(np.complex128)


def measure_packet_moments(grid: GridND, psi: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    rho = np.abs(psi) ** 2
    norm = float(np.sum(rho) * grid.dV)
    inv_n = 1.0 / (norm + 1e-30)
    means = np.empty(grid.dim, dtype=np.float64)
    stds = np.empty(grid.dim, dtype=np.float64)
    for d in range(grid.dim):
        m = float(np.sum(grid.coords[d] * rho) * grid.dV) * inv_n
        v = float(np.sum(((grid.coords[d] - m) ** 2) * rho) * grid.dV) * inv_n
        means[d] = m
        stds[d] = float(np.sqrt(max(0.0, v)))
    return norm, means, stds


def measure_bipartite_entanglement_bits(grid: GridND, psi: np.ndarray) -> float:
    """2+ boyutlu dalga fonksiyonu Psi(x, y, ...) icin 1. eksen ile geri kalanlar arasi kesin Von Neumann dolanikligi."""
    if grid.dim < 2:
        return 0.0
    mat = (psi * np.sqrt(grid.dV)).reshape(grid.shape[0], -1)
    s = np.linalg.svd(mat, compute_uv=False)
    lam = (s ** 2)
    lam = lam[lam > 1e-14]
    lam = lam / (np.sum(lam) + 1e-30)
    return float(-np.sum(lam * np.log2(lam)))


def evolve_schrodinger_nd(
    grid: GridND,
    psi0: np.ndarray,
    mass_au: float,
    dt_au: float,
    steps: int,
    V_ext: Optional[np.ndarray] = None,
    self_gravity_G_au: float = 0.0,
    T_extra_k: Optional[np.ndarray] = None,
    V_nonlinear_fn=None,
    track_entanglement: bool = False,
    prob_masks: Optional[dict[str, np.ndarray]] = None,
) -> dict:
    psi = psi0.astype(np.complex128).copy()
    T_k = 0.5 * grid.K2 / mass_au
    if T_extra_k is not None:
        T_k = T_k + np.asarray(T_extra_k, dtype=np.float64)
    exp_T = np.exp(-1j * T_k * dt_au)

    V_base = np.zeros(grid.shape, dtype=np.float64) if V_ext is None else np.asarray(V_ext, dtype=np.float64)
    has_grav = (self_gravity_G_au > 0.0)
    has_nl = (V_nonlinear_fn is not None) or has_grav
    need_pois = has_grav or (V_nonlinear_fn is not None and "phi_poisson" in getattr(V_nonlinear_fn, "names", set()))
    if need_pois and grid.dim != 3:
        raise ValueError("phi_poisson / self_gravity 3D acik-uzay izgarasi gerektirir.")

    axis_names = ["x", "y", "z", "w", "v", "u"]
    coord_kw = {axis_names[d]: grid.coords[d] for d in range(min(grid.dim, len(axis_names)))}
    coord_kw["r"] = np.sqrt(sum(c ** 2 for c in grid.coords))

    t_arr = np.arange(steps + 1, dtype=np.float64) * dt_au
    norms = np.empty(steps + 1, dtype=np.float64)
    means = np.empty((steps + 1, grid.dim), dtype=np.float64)
    stds = np.empty((steps + 1, grid.dim), dtype=np.float64)
    ent_arr = np.zeros(steps + 1, dtype=np.float64) if track_entanglement else None
    prob_hist = {k: np.zeros(steps + 1, dtype=np.float64) for k in (prob_masks or {})}

    def record(st_i: int, p_cur: np.ndarray) -> None:
        norms[st_i], means[st_i], stds[st_i] = measure_packet_moments(grid, p_cur)
        if ent_arr is not None:
            ent_arr[st_i] = measure_bipartite_entanglement_bits(grid, p_cur)
        if prob_masks:
            r_cur = np.abs(p_cur) ** 2
            for mk, m_arr in prob_masks.items():
                prob_hist[mk][st_i] = float(np.sum(r_cur[m_arr]) * grid.dV)

    def eval_nl(p_cur: np.ndarray) -> np.ndarray:
        rho = np.abs(p_cur) ** 2
        norm = float(np.sum(rho) * grid.dV) + 1e-30
        phi = solve_poisson_3d(grid, rho) if need_pois else None
        v_nl = np.zeros(grid.shape, dtype=np.float64)
        if has_grav:
            v_nl -= (self_gravity_G_au * (mass_au ** 2)) * phi
        if V_nonlinear_fn is not None:
            nl_kw = dict(coord_kw)
            nl_kw["rho"] = rho
            nl_kw["phi_poisson"] = phi
            nl_kw["mass"] = mass_au
            for d in range(min(grid.dim, len(axis_names))):
                nl_kw[f"mean_{axis_names[d]}"] = float(np.sum(grid.coords[d] * rho) * grid.dV / norm)
            v_nl = v_nl + np.asarray(V_nonlinear_fn(**nl_kw), dtype=np.float64)
        return v_nl

    record(0, psi)
    exp_V_static = np.exp(-0.5j * V_base * dt_au) if not has_nl else None

    for st in range(1, steps + 1):
        if not has_nl:
            psi = exp_V_static * np.fft.ifftn(np.fft.fftn(exp_V_static * psi) * exp_T)
        else:
            V_1 = V_base + eval_nl(psi)
            psi_half = np.exp(-0.5j * V_1 * dt_au) * psi
            psi_kin = np.fft.ifftn(np.fft.fftn(psi_half) * exp_T)
            V_2 = V_base + eval_nl(psi_kin)
            psi = np.exp(-0.5j * V_2 * dt_au) * psi_kin
        record(st, psi)

    out = dict(
        psi_final=psi, t_au=t_arr, norms=norms,
        norm_err=float(np.max(np.abs(norms - 1.0))),
        means_au=means, stds_au=stds,
        sigma_rms_au=np.sqrt(np.mean(stds ** 2, axis=1)),
    )
    if ent_arr is not None:
        out["entanglement_bits"] = ent_arr
    if prob_hist:
        out["prob_observables"] = prob_hist
    return out


def evolve_dirac_1d(
    grid: GridND, x0_au: float, sigma_au: float, p0_au: float,
    mass_au: float, dt_au: float, steps: int, V_ext: Optional[np.ndarray] = None,
) -> dict:
    if grid.dim != 1:
        raise ValueError("evolve_dirac_1d yalnizca 1D izgara icindir.")
    x = grid.coords[0]; k = grid.k_axes[0]
    c = units.C_AU; mc2 = mass_au * (c ** 2)
    E_k = np.sqrt((c * k) ** 2 + mc2 ** 2)

    env = np.exp(-((x - x0_au) ** 2) / (4.0 * sigma_au ** 2)) * np.exp(1j * p0_au * (x - x0_au))
    env_k = np.fft.fft(env)
    norm_u = np.sqrt((E_k + mc2) ** 2 + (c * k) ** 2)
    psi1 = np.fft.ifft(((E_k + mc2) / norm_u) * env_k)
    psi2 = np.fft.ifft(((c * k) / norm_u) * env_k)
    n0 = np.sqrt(np.sum(np.abs(psi1) ** 2 + np.abs(psi2) ** 2) * grid.dV)
    psi1 /= n0; psi2 /= n0

    V_arr = np.zeros_like(x) if V_ext is None else np.asarray(V_ext, dtype=np.float64)
    exp_V_h = np.exp(-0.5j * V_arr * dt_au)
    cos_E = np.cos(E_k * dt_au); sin_iE = np.sin(E_k * dt_au) / E_k
    m11 = cos_E - 1j * mc2 * sin_iE; m22 = cos_E + 1j * mc2 * sin_iE; m12 = -1j * (c * k) * sin_iE

    x_means = np.empty(steps + 1, dtype=np.float64)
    norms = np.empty(steps + 1, dtype=np.float64)
    rho = np.abs(psi1) ** 2 + np.abs(psi2) ** 2
    norms[0] = float(np.sum(rho) * grid.dV)
    x_means[0] = float(np.sum(x * rho) * grid.dV) / norms[0]

    for st in range(1, steps + 1):
        psi1 *= exp_V_h; psi2 *= exp_V_h
        f1, f2 = np.fft.fft(psi1), np.fft.fft(psi2)
        psi1 = np.fft.ifft(m11 * f1 + m12 * f2) * exp_V_h
        psi2 = np.fft.ifft(m12 * f1 + m22 * f2) * exp_V_h
        rho = np.abs(psi1) ** 2 + np.abs(psi2) ** 2
        norms[st] = float(np.sum(rho) * grid.dV)
        x_means[st] = float(np.sum(x * rho) * grid.dV) / norms[st]

    return dict(
        psi1=psi1, psi2=psi2, t_au=np.arange(steps + 1) * dt_au,
        x_means_au=x_means, norms=norms, norm_err=float(np.max(np.abs(norms - 1.0))),
    )


def evolve_csl_1d_physical(
    grid: GridND, psi0: np.ndarray, mass_au: float, dt_au: float, steps: int,
    lambda_csl_s_inv: float = 1e-8, r_c_nm: float = 100.0, n_trajectories: int = 80, seed: int = 42,
) -> dict:
    if grid.dim != 1:
        raise ValueError("evolve_csl_1d_physical 1D izgara gerektirir.")
    y = grid.coords[0]; ky = grid.k_axes[0]; dy = grid.dx[0]
    r_c_au = units.to_au(r_c_nm, "nm")
    lambda_au = lambda_csl_s_inv * units.AU_TIME_S
    gamma_eff = lambda_au * ((mass_au / units.AMU_OVER_M_E) ** 2)

    n_loc = min(65, max(15, int(round(grid.box_au[0] / (0.5 * r_c_au))) + 1))
    y_loc = np.linspace(y[0], y[-1], n_loc)
    G_mat = np.exp(-0.5 * ((y[None, :] - y_loc[:, None]) / r_c_au) ** 2)
    inner = np.abs(y) <= 0.35 * grid.box_au[0]
    G_mat /= np.sqrt(np.mean(np.sum(G_mat ** 2, axis=0)[inner]) + 1e-30)
    G2_y = np.sum(G_mat ** 2, axis=0, keepdims=True)

    exp_T = np.exp(-1j * (0.5 * (ky ** 2) / mass_au) * dt_au)
    rng = np.random.default_rng(seed)
    psi_e = np.tile(psi0[None, :], (n_trajectories, 1)).astype(np.complex128)
    sq_dt = np.sqrt(dt_au); sq_g = np.sqrt(gamma_eff)

    for _ in range(steps):
        psi_e = np.fft.ifft(np.fft.fft(psi_e, axis=1) * exp_T[None, :], axis=1)
        if gamma_eff > 0.0:
            rho = np.abs(psi_e) ** 2
            Gb = (rho @ G_mat.T) * dy
            dW = rng.normal(0.0, sq_dt, size=(n_trajectories, n_loc))
            lin = dW @ G_mat - np.sum(Gb * dW, axis=1, keepdims=True)
            drf = G2_y - 2.0 * (Gb @ G_mat) + np.sum(Gb ** 2, axis=1, keepdims=True)
            psi_e *= np.exp(sq_g * lin - gamma_eff * drf * dt_au)
            psi_e /= np.sqrt(np.sum(np.abs(psi_e) ** 2, axis=1, keepdims=True) * dy)

    rhos = np.abs(psi_e) ** 2
    y_means = np.sum(rhos * y[None, :], axis=1) * dy
    sig_single = float(np.mean(np.sqrt(np.sum(rhos * (y[None, :] - y_means[:, None]) ** 2, axis=1) * dy)))
    return dict(rho_ensemble=np.mean(rhos, axis=0), psi_ensemble=psi_e, mean_single_width_au=sig_single, gamma_eff_au=gamma_eff)


def solve_1d_periodic_crystal(
    n_atoms: int, lattice_a_au: float, Z_atoms: np.ndarray,
    r_soft_au: float = 0.55, n_grid_per_atom: int = 20, mass_au: float = 1.0,
) -> dict:
    L = n_atoms * lattice_a_au; N = n_atoms * n_grid_per_atom; dx = L / N
    x = np.arange(N, dtype=np.float64) * dx - 0.5 * L
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=dx)
    atom_x = (np.arange(n_atoms, dtype=np.float64) + 0.5) * lattice_a_au - 0.5 * L
    V = np.zeros(N, dtype=np.float64)
    for x_a, Z_a in zip(atom_x, Z_atoms):
        dr = ((x - x_a + 0.5 * L) % L) - 0.5 * L
        V -= float(Z_a) / np.sqrt(dr * dr + r_soft_au * r_soft_au)
    F = np.fft.fft(np.eye(N, dtype=np.complex128), axis=0) / np.sqrt(N)
    T_mat = (F.conj().T * ((0.5 * (k ** 2) / mass_au)[None, :])) @ F
    H = np.real(T_mat) + np.diag(V)
    H = 0.5 * (H + H.T)
    evals, evecs = np.linalg.eigh(H)
    return dict(x_au=x, atom_x_au=atom_x, V_au=V, dx=dx, L_au=L, evals_ha=evals, evecs=evecs / np.sqrt(dx))