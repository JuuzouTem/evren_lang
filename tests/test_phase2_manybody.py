import math
import numpy as np

from evren import engine, ir, registry, benchmarks
from evren.backends import manybody_gto


def test_analytical_gradient_matches_finite_difference():
    """Evrensel s, p, d katmanlarinda analitik UHF kuvveti sonlu farkla birebir tutmali."""
    nuc_Z = np.array([8.0, 1.0, 1.0])
    pos = np.array([
        [0.05, -0.03,  0.02],
        [1.45,  1.15,  0.18],
        [-1.60, 0.90, -0.22],
    ], dtype=np.float64)

    res, grad_ana = manybody_gto.solve_electronic_structure(
        nuc_Z, pos, n_electrons=10, spin_diff=0, correlation="hf",
        beta=5.0, l_max=2, r_box=2.8, compute_gradient=True,
    )
    assert res.converged
    assert float(np.linalg.norm(np.sum(grad_ana, axis=0))) < 1e-11

    h = 1e-5
    grad_fd = np.zeros_like(grad_ana)
    for a in range(3):
        for c in range(3):
            p_plus = pos.copy(); p_plus[a, c] += h
            p_minus = pos.copy(); p_minus[a, c] -= h
            r_p, _ = manybody_gto.solve_electronic_structure(
                nuc_Z, p_plus, 10, spin_diff=0, correlation="hf", beta=5.0, l_max=2, r_box=2.8
            )
            r_m, _ = manybody_gto.solve_electronic_structure(
                nuc_Z, p_minus, 10, spin_diff=0, correlation="hf", beta=5.0, l_max=2, r_box=2.8
            )
            grad_fd[a, c] = (r_p.E_uhf - r_m.E_uhf) / (2.0 * h)

    max_diff = float(np.max(np.abs(grad_ana - grad_fd)))
    assert max_diff < 5e-7, f"Analitik vs sonlu fark sapmasi: {max_diff:.2e}"


def test_variational_convergence_without_tuning():
    """Hicbir katsayi oynanmadan radyal (beta) ve acisal (l_max) yakinsama enerjiyi tekduze dusurmeli!"""
    nuc_Z = np.array([8.0, 1.0, 1.0])
    pos = np.array([[0.0, 0.0, 0.0], [1.43, 1.11, 0.0], [-1.43, 1.11, 0.0]], dtype=np.float64)

    # 1) Sabit l_max=1'de radyal siklastirma: beta 5.5 -> 4.6 -> 3.6
    r_b55_l1, _ = manybody_gto.solve_electronic_structure(nuc_Z, pos, 10, spin_diff=0, beta=5.5, l_max=1, r_box=2.8)
    r_b46_l1, _ = manybody_gto.solve_electronic_structure(nuc_Z, pos, 10, spin_diff=0, beta=4.6, l_max=1, r_box=2.8)
    r_b36_l1, _ = manybody_gto.solve_electronic_structure(nuc_Z, pos, 10, spin_diff=0, beta=3.6, l_max=1, r_box=2.8)
    assert r_b46_l1.E_uhf < r_b55_l1.E_uhf
    assert r_b36_l1.E_uhf < r_b46_l1.E_uhf

    # 2) Sabit beta=4.6'da acisal siklastirma (kesin ust-kume!): l_max=1 -> l_max=2
    r_b46_l2, _ = manybody_gto.solve_electronic_structure(nuc_Z, pos, 10, spin_diff=0, beta=4.6, l_max=2, r_box=2.8)
    assert r_b46_l2.E_uhf < r_b46_l1.E_uhf


def test_blind_hund_rule_without_spin_input():
    """KÖR SINAV 1: Tek evrensel denklem + spin_mode='auto' -> Z=1..10 Hund kurali 10/10!"""
    for Z in range(1, 11):
        exp = ir.Experiment(
            name=f"Kor_Atom_Z{Z}",
            space=ir.SpaceSpec(dimensions=3, topology="open"),
            entities=[
                ir.EntityPlacement(registry.make_nucleus(Z), count=1, positions_au=[[0.0, 0.0, 0.0]]),
                ir.EntityPlacement(registry.get_particle("e-"), count=Z, spin_mode="auto"),
            ],
            laws=[ir.LawSpec("kinetic_schrodinger"), ir.LawSpec("coulomb_exact")],
            evolution=ir.EvolutionSpec(mode="ground_state", correlation="hf", params={"beta": 3.0, "l_max": 1, "r_box": 5.0}),
        )
        el = engine.run(exp)["electronic"]
        expected_mult = benchmarks.NATURE_GROUND_MULTIPLICITY[Z]
        assert el.multiplicity == expected_mult, f"Z={Z}: beklenen {expected_mult}, bulunan {el.multiplicity}"


def test_blind_3d_molecule_self_assembly():
    """KÖR SINAV 2: Tek evrensel denklem (0 element kurali!) ile BeH2 (180°), H2O (bukuk+polar), CH4 (109.5°)."""
    univ_params = {"beta": 4.8, "l_max": 2, "r_box": 2.8}

    exp_beh2 = ir.Experiment(
        name="Kor_BeH2",
        space=ir.SpaceSpec(dimensions=3, topology="open"),
        entities=[
            ir.EntityPlacement(registry.make_nucleus(4), count=1, positions_au=[[0.0, 0.0, 0.0]]),
            ir.EntityPlacement(registry.make_nucleus(1), count=2, positions_au=[[1.8, 1.2, 0.1], [-2.1, 1.5, -0.1]]),
            ir.EntityPlacement(registry.get_particle("e-"), count=6, spin_mode="auto"),
        ],
        laws=[ir.LawSpec("kinetic_schrodinger"), ir.LawSpec("coulomb_exact")],
        evolution=ir.EvolutionSpec(mode="relax_geometry", correlation="mp2", params=univ_params),
    )
    out_b = engine.run(exp_beh2)
    assert out_b["geometry"]["angles_deg"][0] > 179.0
    assert out_b["electronic"].dipole_debye < 0.05

    exp_h2o = ir.Experiment(
        name="Kor_H2O",
        space=ir.SpaceSpec(dimensions=3, topology="open"),
        entities=[
            ir.EntityPlacement(registry.make_nucleus(8), count=1, positions_au=[[0.0, 0.0, 0.0]]),
            ir.EntityPlacement(registry.make_nucleus(1), count=2, positions_au=[[1.55, 0.25, 0.0], [-2.15, 0.35, 0.05]]),
            ir.EntityPlacement(registry.get_particle("e-"), count=10, spin_mode="auto"),
        ],
        laws=[ir.LawSpec("kinetic_schrodinger"), ir.LawSpec("coulomb_exact")],
        evolution=ir.EvolutionSpec(mode="relax_geometry", correlation="mp2", params=univ_params),
    )
    out_w = engine.run(exp_h2o)
    theta_w = out_w["geometry"]["angles_deg"][0]
    assert 102.0 <= theta_w <= 109.0, f"H2O acisi: {theta_w:.2f}°"
    assert 1.6 <= out_w["electronic"].dipole_debye <= 2.3

    exp_ch4 = ir.Experiment(
        name="Kor_CH4",
        space=ir.SpaceSpec(dimensions=3, topology="open"),
        entities=[
            ir.EntityPlacement(registry.make_nucleus(6), count=1, positions_au=[[0.0, 0.0, 0.0]]),
            ir.EntityPlacement(registry.make_nucleus(1), count=4, positions_au=[
                [ 1.6,  0.9,  1.1],
                [-1.3, -1.5,  0.8],
                [-1.1,  1.4, -1.5],
                [ 1.4, -0.8, -1.6],
            ]),
            ir.EntityPlacement(registry.get_particle("e-"), count=10, spin_mode="auto"),
        ],
        laws=[ir.LawSpec("kinetic_schrodinger"), ir.LawSpec("coulomb_exact")],
        evolution=ir.EvolutionSpec(mode="relax_geometry", correlation="mp2", params=univ_params),
    )
    out_c = engine.run(exp_ch4)
    angles_c = np.array(out_c["geometry"]["angles_deg"])
    tet_exact = math.degrees(math.acos(-1.0 / 3.0))
    assert float(np.max(np.abs(angles_c - tet_exact))) < 0.8
    assert out_c["electronic"].dipole_debye < 0.05


def test_ump2_correlation_improves_he():
    r_he, _ = manybody_gto.solve_electronic_structure(
        np.array([2.0]), np.array([[0.0, 0.0, 0.0]]), 2, spin_diff=0,
        correlation="mp2", beta=3.0, l_max=1, r_box=5.0,
    )
    assert r_he.E_mp2_corr < -0.025  # p-kabugu otomatik geldigi icin acisal korelasyonu da yakalar!
    assert r_he.E_total < r_he.E_uhf