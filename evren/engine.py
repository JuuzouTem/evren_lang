"""
EVREN MOTORU v3.0 — GENEL ORKESTRATOR (4/4 SUTUN TAMAMLANDI).
"""

from __future__ import annotations
import numpy as np
from evren import ir, units
from evren.backends import manybody_gto, wave_fft, spectral_1d, quantum_net
from evren.dsl.expr import compile_math_expr

_BASE_CONSTS = {
    "G_CODATA": units.G_AU, "ALPHA": units.ALPHA, "C_AU": units.C_AU,
    "MU_H": units.MU_H_AU, "M_PROTON": units.M_P_OVER_M_E,
    "M_E_MEV": units.M_E_MEV, "R_PROTON": units.to_au(units.R_PROTON_FM, "fm"),
}


def _collect_exprs(exp: ir.Experiment, target_kind: str) -> list[str]:
    out = [l.params["expr"] for l in exp.laws if l.kind == target_kind and "expr" in l.params]
    out += [h.params["expr"] for h in exp.hypotheses if h.name == target_kind and "expr" in h.params]
    return out


def _extract_nuclei_and_electrons(exp: ir.Experiment):
    nuc_Z, nuc_pos = [], []
    n_electrons = 0; spin_diff = None
    for ent in exp.entities:
        sp = ent.species
        if sp.symbol == "e-":
            n_electrons += ent.count
            if ent.spin_mode == "up": spin_diff = ent.count
            elif ent.spin_mode == "down": spin_diff = -ent.count
            elif ent.spin_mode == "auto": spin_diff = None
        elif sp.atomic_number is not None and sp.atomic_number >= 1:
            if ent.positions_au is None:
                raise ValueError(f"{sp.symbol} cekirdegi icin positions_au belirtilmelidir.")
            for k in range(ent.count):
                nuc_Z.append(float(sp.atomic_number))
                nuc_pos.append(ent.positions_au[k])
        else:
            raise NotImplementedError(f"manybody_gto yalnizca cekirdek + e- destekler (verilen: {sp.symbol}).")
    if not nuc_Z:
        raise ValueError("En az bir atom cekirdegi gereklidir.")
    return np.array(nuc_Z, dtype=np.float64), np.array(nuc_pos, dtype=np.float64), n_electrons, spin_diff


def run(exp: ir.Experiment) -> dict:
    backend = exp.select_backend()
    expr_env = dict(_BASE_CONSTS)
    expr_env.update(exp.env_vars)

    if backend == "manybody_gto":
        nuc_Z, nuc_pos, n_e, spin_diff = _extract_nuclei_and_electrons(exp)
        mode = exp.evolution.mode; corr = exp.evolution.correlation; p = exp.evolution.params
        is_single = (len(nuc_Z) == 1)
        beta = float(p.get("beta", 3.0 if is_single else 4.6))
        l_max = int(p.get("l_max", 1 if is_single else 2))
        r_box = float(p.get("r_box", 5.0 if is_single else 2.8))
        k_depth = float(p.get("k_depth", 24.0))

        if mode == "ground_state":
            res, grad = manybody_gto.solve_electronic_structure(
                nuc_Z, nuc_pos, n_e, spin_diff=spin_diff, correlation=corr,
                beta=beta, l_max=l_max, r_box=r_box, k_depth=k_depth,
                compute_gradient=bool(p.get("compute_gradient", False)),
            )
            return {"backend": backend, "mode": mode, "electronic": res, "grad": grad}
        if mode == "relax_geometry":
            out = manybody_gto.relax_geometry_3d(
                nuc_Z, nuc_pos, n_e, spin_diff=spin_diff,
                beta=beta, l_max=l_max, r_box=r_box, k_depth=k_depth,
                gtol=float(p.get("gtol", 1e-4)), maxiter=int(p.get("maxiter", 60)),
                eval_mp2_at_min=(corr == "mp2"),
            )
            out["backend"] = backend; out["mode"] = mode
            out["geometry"] = manybody_gto.analyze_central_geometry(nuc_Z, out["final_pos"])
            return out
        raise NotImplementedError(f"manybody_gto icin '{mode}' modu yok.")

    if backend == "wave_fft":
        p = exp.evolution.params
        mode = exp.evolution.mode
        law_kinds = {law.kind for law in exp.laws}
        hyp_map = {h.name: h for h in exp.hypotheses}
        ent = exp.entities[0]
        mass_au = float(p.get("mass_au", ent.species.mass_au))

        pot_exprs = _collect_exprs(exp, "potential_expr")
        kin_exprs = _collect_exprs(exp, "kinetic_expr")
        nl_exprs = _collect_exprs(exp, "nonlinear_expr")

        V_nl_fn = None
        need_pois = ("self_gravity" in hyp_map and exp.space.dimensions == 3)
        if nl_exprs:
            compiled_nls = [compile_math_expr(ex, expr_env) for ex in nl_exprs]
            all_names = set().union(*(f.names for f in compiled_nls))
            if "phi_poisson" in all_names:
                need_pois = True
            def V_nl_fn(**kw):
                return sum(f(**kw) for f in compiled_nls)
            V_nl_fn.names = all_names

        grid = wave_fft.make_grid(exp.space.grid_shape, exp.space.box_size_au, with_poisson=need_pois)

        axis_names = ["x", "y", "z", "w", "v", "u"]
        coord_kw = {axis_names[d]: grid.coords[d] for d in range(min(grid.dim, len(axis_names)))}
        coord_kw["r"] = np.sqrt(sum(c ** 2 for c in grid.coords))
        coord_kw["mass"] = mass_au

        V_ext = p.get("V_ext", None)
        if pot_exprs:
            V_acc = np.zeros(grid.shape, dtype=np.float64) if V_ext is None else np.array(V_ext, dtype=np.float64)
            for ex in pot_exprs:
                V_acc = V_acc + np.asarray(compile_math_expr(ex, expr_env)(**coord_kw), dtype=np.float64)
            V_ext = V_acc

        T_extra_k = None
        if kin_exprs:
            k_kw = {"k2": grid.K2, "k": np.sqrt(grid.K2), "mass": mass_au}
            T_extra_k = sum(np.asarray(compile_math_expr(ex, expr_env)(**k_kw), dtype=np.float64) for ex in kin_exprs)

        # Sutun 4: Genel observe problari (entanglement ve prob(...) bolgeleri)
        track_ent = any(pr.kind == "observe_entanglement" for pr in exp.probes)
        prob_masks: dict[str, np.ndarray] = {}
        for pr in exp.probes:
            if pr.kind == "observe_prob":
                ex = pr.params["expr"]
                prob_masks[ex] = np.asarray(compile_math_expr(ex, expr_env)(**coord_kw), dtype=bool)

        if mode == "real_time":
            center = tuple(ent.positions_au[0]) if ent.positions_au is not None else tuple(0.0 for _ in range(grid.dim))
            sigma = tuple(p.get("sigma_au", tuple(2.0 for _ in range(grid.dim))))
            mom = tuple(p.get("momentum_au", tuple(0.0 for _ in range(grid.dim))))

            # Sutun 3: Serbest baslangic durumu (state_expr) -> her turlu superpozisyon / dalga!
            if "state_expr" in p:
                psi_raw = np.asarray(compile_math_expr(p["state_expr"], expr_env)(**coord_kw), dtype=np.complex128)
                psi0 = psi_raw / (np.sqrt(np.sum(np.abs(psi_raw) ** 2) * grid.dV) + 1e-30)
            else:
                psi0 = p.get("psi0", wave_fft.make_gaussian_packet(grid, center, sigma, mom))

            if "kinetic_dirac_4c" in law_kinds:
                out = wave_fft.evolve_dirac_1d(
                    grid, center[0], sigma[0], mom[0], mass_au,
                    exp.evolution.dt_au, exp.evolution.steps, V_ext=V_ext,
                )
            elif "csl_collapse" in hyp_map:
                h = hyp_map["csl_collapse"]
                out = wave_fft.evolve_csl_1d_physical(
                    grid, psi0, mass_au, exp.evolution.dt_au, exp.evolution.steps,
                    lambda_csl_s_inv=h.coupling, r_c_nm=float(h.params.get("r_c_nm", 100.0)),
                    n_trajectories=int(h.params.get("n_trajectories", 60)),
                )
            else:
                G_val = hyp_map["self_gravity"].coupling if "self_gravity" in hyp_map else 0.0
                out = wave_fft.evolve_schrodinger_nd(
                    grid, psi0, mass_au, exp.evolution.dt_au, exp.evolution.steps,
                    V_ext=V_ext, self_gravity_G_au=G_val, T_extra_k=T_extra_k,
                    V_nonlinear_fn=V_nl_fn, track_entanglement=track_ent,
                    prob_masks=prob_masks if prob_masks else None,
                )
            out["backend"] = backend; out["grid"] = grid
            return out
        raise NotImplementedError(f"wave_fft icin '{mode}' modu yok.")

    if backend == "spectral_1d":
        p = exp.evolution.params; law_kinds = {law.kind for law in exp.laws}; hyp_map = {h.name: h for h in exp.hypotheses}
        nuc = next((e.species for e in exp.entities if e.species.atomic_number), None)
        Z = float(nuc.atomic_number) if nuc is not None else 1.0
        pot_exprs = _collect_exprs(exp, "potential_expr")
        mass_au = float(p.get("mass_au", 1.0))

        V_extra_fn = None
        if pot_exprs:
            c_fns = [compile_math_expr(ex, expr_env) for ex in pot_exprs]
            V_extra_fn = lambda r_arr: sum(np.asarray(f(r=r_arr, Z=Z, mass=mass_au), dtype=np.float64) for f in c_fns)

        if "kinetic_schrodinger" in law_kinds and "kinetic_dirac_4c" not in law_kinds:
            def V_total_fn(r_arr):
                v = np.zeros_like(r_arr, dtype=np.float64)
                if "coulomb_exact" in law_kinds: v = v - Z / r_arr
                if V_extra_fn is not None: v = v + V_extra_fn(r_arr)
                return v
            out = spectral_1d.solve_radial_schrodinger_nd(
                spatial_dim=exp.space.dimensions, V_fn=V_total_fn, mass_au=mass_au, l_ang=int(p.get("l_ang", 0)),
            )
            out["backend"] = backend
            return out

        fifth = None
        if "fifth_force_yukawa" in hyp_map:
            h = hyp_map["fifth_force_yukawa"]
            fifth = (float(h.coupling), float(h.params.get("mass_mev", 0.1)))
        r4_fm = float(hyp_map["compact_4d_dim"].params.get("r4_fm", 0.5)) if "compact_4d_dim" in hyp_map else 0.0
        out = spectral_1d.solve_dirac_radial(
            Z=Z, kappa=int(p.get("kappa", -1)), mass_au=mass_au,
            use_finite_nucleus=("finite_nucleus" in law_kinds),
            use_uehling=("qed_uehling" in law_kinds),
            use_pauli_g2=("qed_pauli_g2" in law_kinds),
            fifth_force=fifth, compact_4d_r4_fm=r4_fm, V_extra_fn=V_extra_fn,
        )
        out["backend"] = backend
        return out

    if backend == "quantum_net":
        p = exp.evolution.params; kind = p.get("net_model", "darwinism")
        if kind == "darwinism":
            out = quantum_net.run_quantum_darwinism(
                n_env=int(p.get("n_env", 8)), regime=str(p.get("regime", "broadcast")), t_eval=float(p.get("t_eval", 4.5)),
            )
        elif kind == "schwinger_qed":
            out = quantum_net.run_schwinger_lattice_qed(
                n_sites=int(p.get("n_sites", 10)), mass=float(p.get("mass", 0.40)),
                g_coupling=float(p.get("g_coupling", 1.0)), E_field=float(p.get("E_field", 1.50)),
                t_max=float(p.get("t_max", 8.0)),
            )
        else:
            raise ValueError(f"Bilinmeyen quantum_net modeli: '{kind}'")
        out["backend"] = backend
        return out

    raise NotImplementedError(f"Desteklenmeyen backend: '{backend}'")