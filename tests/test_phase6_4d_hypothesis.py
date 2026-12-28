import math
from pathlib import Path

from evren import engine, ir, registry
from evren.backends import spectral_1d
from evren.dsl import compile_source, run_evren_file, run_evren_source

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def test_4d_spatial_free_wavepacket_exact_spreading():
    sig0 = 1.6
    t_spread = 2.0 * 1.0 * (sig0 ** 2)
    exp = ir.Experiment(
        name="4D_Serbest_Paket",
        space=ir.SpaceSpec(dimensions=4, topology="open", grid_shape=(14, 14, 14, 14), box_size_au=(16.0, 16.0, 16.0, 16.0)),
        entities=[ir.EntityPlacement(registry.get_particle("e-"), count=1, positions_au=[[0.0, 0.0, 0.0, 0.0]])],
        laws=[ir.LawSpec("kinetic_schrodinger")],
        evolution=ir.EvolutionSpec(mode="real_time", dt_au=t_spread / 16.0, steps=16, params={"sigma_au": (sig0, sig0, sig0, sig0)}),
    )
    out = engine.run(exp)
    assert out["norm_err"] < 1e-13
    assert math.isclose(out["sigma_rms_au"][-1], sig0 * math.sqrt(2.0), rel_tol=2e-2)


def test_ehrenfest_open_4d_atom_instability():
    r3 = spectral_1d.solve_d_dim_atom_ehrenfest(spatial_dim=3, g_coupling=1.0)
    r4_weak = spectral_1d.solve_d_dim_atom_ehrenfest(spatial_dim=4, g_coupling=0.45)
    r4_strong = spectral_1d.solve_d_dim_atom_ehrenfest(spatial_dim=4, g_coupling=1.00)

    assert math.isclose(r3["E0_ha"], -0.5, rel_tol=1e-4)
    assert r4_weak["n_bound"] == 0
    assert r4_strong["n_bound"] >= 1
    assert r4_strong["r_mean_fm"] < 15.0


def test_evrenlang_v2_zero_python_custom_hypotheses():
    # 1) Saf .evren 4D acik uzay taramasi (0 Python!)
    rep_4d = run_evren_file(EXAMPLES_DIR / "hipotez_4d_acik_evren.evren", make_plot=False)
    assert len(rep_4d.sweep_rows) == 8
    assert rep_4d.sweep_rows[0]["report"].result["n_bound"] == 0       # g4=0.30 -> 0 atom!
    assert rep_4d.sweep_rows[-1]["report"].result["r_mean_fm"] < 15.0  # g4=1.00 -> protona coktu!

    # 2) Saf .evren serbest nonlinear_expr oz-kutlecekim (0 Python!)
    rep_nl = run_evren_file(EXAMPLES_DIR / "hipotez_oz_kutlecekim_formul.evren", make_plot=False)
    assert rep_nl.all_passed
    assert any("büzüşme" in m for m in rep_nl.hypothesis_findings)

    # 3) Saf .evren 4D dalga paketi + ozel kinetic_expr (Planck olcegi k^4 testi!)
    rep_k4 = run_evren_source("""
    experiment "Planck_Dagilim_Testi" {
        space: 4D grid(8, 8, 8, 8) box(12.0, 12.0, 12.0, 12.0) bohr
        entities:
            1 * electron(spin=auto) at (0.0, 0.0, 0.0, 0.0) bohr
        laws:
            kinetic_schrodinger
        hypotheses:
            kinetic_expr = 0.01 * (k^4)
        evolve:
            mode = real_time
            sigma = 1.5 bohr
            dt = 0.05
            steps = 4
        invariants:
            unitarity < 1e-12
    }
    """, make_plot=False)
    assert rep_k4.all_passed
    assert rep_k4.control_result is not None