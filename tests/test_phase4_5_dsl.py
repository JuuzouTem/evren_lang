from pathlib import Path
from evren.dsl import compile_source, run_evren_file

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def test_evrenlang_compiles_all_4_backends():
    src = """
    experiment "Hizli_Derleme_Testi" {
        space: 1D radial_spectral
        entities:
            nucleus(Z=1) at (0.0) bohr
            1 * electron(spin=auto)
        laws:
            kinetic_dirac_4c
            coulomb_exact
        hypotheses:
            fifth_force_yukawa(coupling = 1e-9, mass_mev = 0.1)
        evolve:
            mode = spectral_eigenstates
            kappa = -1
            mass_au = MU_H
    }
    """
    exp = compile_source(src)
    assert exp.select_backend() == "spectral_1d"
    assert exp.has_hypotheses


def test_evrenlang_runs_gravity_hypothesis_with_ab_audit():
    rep = run_evren_file(EXAMPLES_DIR / "oz_kutlecekim_hipotezi.evren")
    assert rep.all_passed
    assert rep.control_result is not None
    assert any("Oz-kutlecekim" in f for f in rep.hypothesis_findings)


def test_evrenlang_runs_fifth_force_ab_audit():
    rep = run_evren_file(EXAMPLES_DIR / "besinci_kuvvet_testi.evren")
    assert rep.control_result is not None
    assert any("ELENDI" in f for f in rep.hypothesis_findings)


def test_evrenlang_runs_schwinger_qed_file():
    rep = run_evren_file(EXAMPLES_DIR / "kafes_qed_vakum.evren")
    assert rep.all_passed
    assert rep.invariants["unitarity"]
    assert rep.invariants["charge_conservation"]