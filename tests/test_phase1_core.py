import math
import numpy as np
import pytest

from evren import units, registry, ir, benchmarks


def test_codata_unit_algebraic_consistency():
    # Bohr yaricapi, Hartree ve atomik zaman CODATA 2022 ile 10+ basamak tutmali
    assert math.isclose(units.BOHR_M, 5.291_772_105_44e-11, rel_tol=1e-10)
    assert math.isclose(units.HARTREE_EV, 27.211_386_245_981, rel_tol=1e-10)
    assert math.isclose(units.HARTREE_MHZ, 6.579_683_920_500e9, rel_tol=1e-10)
    assert math.isclose(units.AU_TIME_FS, 0.024_188_843_265_86, rel_tol=1e-10)
    assert math.isclose(units.AU_DIPOLE_DEBYE, 2.541_746_473, rel_tol=1e-8)

    # Elektron-proton kutlecekim / elektromanyetik orani ~ 4.408e-40
    ratio_ep = units.G_AU * units.M_P_OVER_M_E
    assert math.isclose(ratio_ep, 4.4079e-40, rel_tol=1e-3)

    # Birim gidis-donus hatasi < 1e-14
    for val, u in [(104.5, "deg"), (1.855, "debye"), (150.0, "kev"), (0.84075, "fm"), (12.0, "amu")]:
        assert math.isclose(units.from_au(units.to_au(val, u), u), val, rel_tol=1e-14)

    with pytest.raises(TypeError):
        units.convert(1.0, "nm", "ev")


def test_standard_model_cpt_and_quark_structure():
    # Tam 17 Standart Model temel parcacigi
    assert len(registry.SM_CATALOG) == 17
    fermions = [p for p in registry.SM_CATALOG.values() if p.statistics == "fermion"]
    bosons = [p for p in registry.SM_CATALOG.values() if p.statistics == "boson"]
    assert len(fermions) == 12
    assert len(bosons) == 5

    # CPT involusyonu: anti(anti(p)) == p ve yuk terslenmesi
    for p in registry.SM_CATALOG.values():
        anti = p.antiparticle()
        assert anti.antiparticle() == p
        assert anti.charge_thirds == -p.charge_thirds
        if not p.self_conjugate:
            assert anti.matter_bit == 0 and p.matter_bit == 1
        else:
            assert anti == p

    # Proton (uud) = +1e, Notron (udd) = 0e
    u, d = registry.get_particle("u"), registry.get_particle("d")
    assert 2 * u.charge_thirds + d.charge_thirds == registry.PROTON.charge_thirds == +3
    assert u.charge_thirds + 2 * d.charge_thirds == registry.NEUTRON.charge_thirds == 0

    # Antimadde sorgusu ve hipotez izolasyonu
    e_plus = registry.get_particle("e+")
    assert e_plus.charge_thirds == +3 and e_plus.is_antimatter
    grav = registry.make_graviton()
    dm = registry.make_dark_matter()
    assert grav.status == "hypothesis" and grav.spin == 2.0 and not grav.em_capable
    assert dm.status == "hypothesis" and not dm.em_capable and not dm.color_capable


def test_ir_validation_and_backend_routing():
    # 1) Kor Su deneyi: spin_mode='auto' (Hund/spin verilmedi!) -> manybody_gto secmeli
    exp_h2o = ir.Experiment(
        name="Kor_Su_Geometrisi",
        space=ir.SpaceSpec(dimensions=3, topology="open"),
        entities=[
            ir.EntityPlacement(registry.make_nucleus(8), count=1, positions_au=[[0.0, 0.0, 0.0]]),
            ir.EntityPlacement(registry.make_nucleus(1), count=2, positions_au=[[1.5, 1.0, 0.0], [-1.5, 1.0, 0.0]]),
            ir.EntityPlacement(registry.get_particle("e-"), count=10),  # spin_mode='auto'!
        ],
        laws=[ir.LawSpec("kinetic_schrodinger"), ir.LawSpec("coulomb_exact")],
        evolution=ir.EvolutionSpec(mode="relax_geometry", correlation="mp2"),
    )
    assert exp_h2o.total_charge_thirds == 0
    assert not exp_h2o.has_hypotheses
    assert exp_h2o.select_backend() == "manybody_gto"
    assert "Kor_Su_Geometrisi" in exp_h2o.summary()

    # 2) Oz-kutlecekim hipotez deneyi -> wave_fft ve has_hypotheses=True
    exp_grav = ir.Experiment(
        name="Schrodinger_Newton_Testi",
        space=ir.SpaceSpec(dimensions=3, topology="open", grid_shape=(32, 32, 32), box_size_au=(40.0, 40.0, 40.0)),
        entities=[ir.EntityPlacement(registry.make_dark_matter(mass_mev=1e5), count=1)],
        laws=[ir.LawSpec("kinetic_schrodinger")],
        hypotheses=[ir.HypothesisLawSpec("self_gravity", coupling=units.G_AU)],
        evolution=ir.EvolutionSpec(mode="real_time", dt_au=0.05, steps=100),
    )
    assert exp_grav.has_hypotheses
    assert exp_grav.select_backend() == "wave_fft"

    # 3) Cakisan kinetik yasalar reddedilmeli
    bad_exp = ir.Experiment(
        name="Cakisan_Yasa",
        space=ir.SpaceSpec(dimensions=3, topology="open"),
        entities=[ir.EntityPlacement(registry.get_particle("e-"), count=1)],
        laws=[ir.LawSpec("kinetic_schrodinger"), ir.LawSpec("kinetic_dirac_4c")],
    )
    with pytest.raises(ValueError, match="Cakisan kinetik"):
        bad_exp.validate()


def test_auditor_two_track_residual_and_invariants():
    # v0.3.1'de yakaladigimiz H2 korelasyon boslugunu iki-kulvar denetcisiyle test et
    rep = benchmarks.compare_with_nature(
        "H2_De_eV", simulated_value=3.64, rel_tol=0.05, known_theory_value=3.64
    )
    assert not rep.passed
    assert math.isclose(rep.numerical_gap, 0.0, abs_tol=1e-12)
    assert math.isclose(rep.missing_physics_gap, 4.747 - 3.64, abs_tol=1e-6)

    inv = benchmarks.check_invariants(unitarity_err=3.7e-14, no_signaling_err=2.2e-16, energy_drift_rel=1e-8)
    assert all(inv.values())