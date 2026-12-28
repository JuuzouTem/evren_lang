import math
import numpy as np

from evren import engine, ir, registry
from evren.backends import spectral_1d, quantum_net


def test_spectral_4c_dirac_11_digit_precision_and_fifth_force():
    exp = ir.Experiment(
        name="Dirac_11Basamak_Testi",
        space=ir.SpaceSpec(dimensions=1, topology="radial_spectral"),
        entities=[
            ir.EntityPlacement(registry.make_nucleus(1), count=1, positions_au=[[0.0]]),
            ir.EntityPlacement(registry.get_particle("e-"), count=1),
        ],
        laws=[ir.LawSpec("kinetic_dirac_4c"), ir.LawSpec("coulomb_exact")],
        evolution=ir.EvolutionSpec(mode="spectral_eigenstates", params={"kappa": -1, "mass_au": 1.0}),
    )
    out = engine.run(exp)
    E_1s_num = float(out["bound_evals_ha"][0])
    E_1s_ref = spectral_1d.exact_sommerfeld_energy(1.0, 1, -1, 1.0)
    assert abs(E_1s_num - E_1s_ref) / abs(E_1s_ref) < 1e-11

    scan = spectral_1d.scan_fifth_force_exclusion_1s2s(np.array([0.01, 0.1, 1.0]), exp_uncertainty_mhz=0.05)
    assert math.isclose(scan["direct_check_shift_mhz"], 0.05, rel_tol=1e-2)


def test_quantum_darwinism_broadcast_vs_chaotic():
    exp_br = ir.Experiment(
        name="Darwinizm_Yayin",
        space=ir.SpaceSpec(dimensions=1, topology="discrete_graph"),
        entities=[ir.EntityPlacement(registry.get_particle("e-"), count=1)],
        laws=[ir.LawSpec("spin_bath")],
        evolution=ir.EvolutionSpec(mode="real_time", dt_au=0.1, steps=1, params={"net_model": "darwinism", "n_env": 8, "regime": "broadcast", "t_eval": 4.5}),
    )
    exp_ch = ir.Experiment(
        name="Darwinizm_Kaotik",
        space=ir.SpaceSpec(dimensions=1, topology="discrete_graph"),
        entities=[ir.EntityPlacement(registry.get_particle("e-"), count=1)],
        laws=[ir.LawSpec("spin_bath")],
        evolution=ir.EvolutionSpec(mode="real_time", dt_au=0.1, steps=1, params={"net_model": "darwinism", "n_env": 8, "regime": "chaotic", "t_eval": 4.5}),
    )
    br = engine.run(exp_br)
    ch = engine.run(exp_ch)
    assert br["norm_err"] < 1e-13 and ch["norm_err"] < 1e-13
    assert br["mutual_info_bits"][2] > 0.80
    assert ch["mutual_info_bits"][2] < 0.30


def test_schwinger_2nd_quantized_vacuum_pair_creation():
    weak = quantum_net.run_schwinger_lattice_qed(n_sites=10, mass=0.45, E_field=0.20, t_max=6.0)
    strong = quantum_net.run_schwinger_lattice_qed(n_sites=10, mass=0.45, E_field=1.55, t_max=6.0)

    assert weak["norm_err"] < 1e-13 and strong["norm_err"] < 1e-13
    assert weak["Q_tot_err"] < 1e-13 and strong["Q_tot_err"] < 1e-13
    assert float(np.max(weak["delta_pairs_t"])) < 0.25
    assert float(np.max(strong["delta_pairs_t"])) > 1.0
    assert float(np.min(strong["E_avg_t"])) < 0.70 * strong["E_initial"]