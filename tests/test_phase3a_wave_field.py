import math
import numpy as np

from evren import engine, ir, registry, units
from evren.backends import wave_fft


def test_3d_free_wavepacket_exact_spreading_and_unitarity():
    """3D serbest dalga paketi kesin analitik sigma(t) = sigma0 * sqrt(1 + (t / (2 m sigma0^2))^2) tutmali!"""
    m_au = 2.5
    sig0 = 1.6
    t_spread = 2.0 * m_au * (sig0 ** 2)
    dt = t_spread / 30.0
    exp = ir.Experiment(
        name="3D_Serbest_Yayilma",
        space=ir.SpaceSpec(dimensions=3, topology="open", grid_shape=(28, 28, 28), box_size_au=(22.0, 22.0, 22.0)),
        entities=[ir.EntityPlacement(registry.get_particle("e-"), count=1, positions_au=[[0.0, 0.0, 0.0]])],
        laws=[ir.LawSpec("kinetic_schrodinger")],
        evolution=ir.EvolutionSpec(
            mode="real_time", dt_au=dt, steps=30,
            params={"mass_au": m_au, "sigma_au": (sig0, sig0, sig0)},
        ),
    )
    out = engine.run(exp)
    assert out["norm_err"] < 1e-13
    sig_exact = sig0 * math.sqrt(2.0)  # t = t_spread -> sqrt(1 + 1^2)
    assert math.isclose(out["sigma_rms_au"][-1], sig_exact, rel_tol=2e-3)


def test_1d_dirac_relativistic_group_velocity():
    """1+1D Dirac: 150 keV elektron Einstein grup hizi v_g = c^2 p / E'yi 0 gorelilik formuluyle bulmali!"""
    K_au = units.to_au(150.0, "kev")
    E_tot = units.MC2_AU + K_au
    p_rel = math.sqrt(E_tot ** 2 - units.MC2_AU ** 2) / units.C_AU
    v_einstein = p_rel * (units.C_AU ** 2) / E_tot
    lam_rel = 2.0 * math.pi / p_rel

    L = 40.0 * lam_rel
    dt = (8.0 * lam_rel / v_einstein) / 120.0
    exp = ir.Experiment(
        name="1D_Dirac_Einstein_Hiz",
        space=ir.SpaceSpec(dimensions=1, topology="open", grid_shape=(256,), box_size_au=(L,)),
        entities=[ir.EntityPlacement(registry.get_particle("e-"), count=1, positions_au=[[-6.0 * lam_rel]])],
        laws=[ir.LawSpec("kinetic_dirac_4c")],
        evolution=ir.EvolutionSpec(
            mode="real_time", dt_au=dt, steps=120,
            params={"sigma_au": (2.5 * lam_rel,), "momentum_au": (p_rel,)},
        ),
    )
    out = engine.run(exp)
    assert out["norm_err"] < 1e-13
    v_meas = (out["x_means_au"][-1] - out["x_means_au"][0]) / out["t_au"][-1]
    assert math.isclose(v_meas, v_einstein, rel_tol=1e-3)


def test_blind_semiconductor_band_gap_and_doping():
    """KÖR SINAV 3: 12 atomluk saf kristalden bant araligi + 1 atom katkilamayla lokalize donor seviyesi dogmali!"""
    n_at = 12
    pure = wave_fft.solve_1d_periodic_crystal(n_at, 4.0, np.ones(n_at))
    ev_p = pure["evals_ha"]
    bw1 = ev_p[n_at - 1] - ev_p[0]       # 1. bant genisligi (12 durum)
    gap1 = ev_p[n_at] - ev_p[n_at - 1]   # 1. yasak bant araligi!
    assert gap1 > 2.5 * bw1              # Keskin yasak aralik kendiliginden dogdu!

    # Sadece 1 atomun yukunu +0.35 artir (n-tipi katkilama / doping!)
    z_doped = np.ones(n_at); z_doped[n_at // 2] = 1.35
    doped = wave_fft.solve_1d_periodic_crystal(n_at, 4.0, z_doped)
    ev_d = doped["evals_ha"]

    # 12. ozdeger (indeks n_at) yasak araligin ICINE inmis olmali!
    assert ev_p[n_at - 1] < ev_d[n_at] < ev_p[n_at] - 0.05
    # Ve o durumun dalga fonksiyonu katki atomu etrafinda lokalize olmali!
    x_imp = doped["atom_x_au"][n_at // 2]
    psi_imp = doped["evecs"][:, n_at]
    near_prob = float(np.sum((np.abs(psi_imp) ** 2)[np.abs(doped["x_au"] - x_imp) < 4.0]) * doped["dx"])
    assert near_prob > 0.60


def test_real_codata_3d_schrodinger_newton_gravity_collapse():
    """HIPOTEZ #1: Gercek CODATA G_AU ile hafif kutle yayilir, agir kutle (~6e10 amu) yercekimiyle buzusur!"""
    L_au = units.to_au(16.0, "nm")
    sig0_au = units.to_au(1.6, "nm")

    def run_mass(m_amu: float):
        m_au = units.to_au(m_amu, "amu")
        t_end = 1.6 * (2.0 * m_au * (sig0_au ** 2))
        exp = ir.Experiment(
            name=f"SN_{m_amu:.1e}",
            space=ir.SpaceSpec(dimensions=3, topology="open", grid_shape=(24, 24, 24), box_size_au=(L_au, L_au, L_au)),
            entities=[ir.EntityPlacement(registry.make_dark_matter(), count=1, positions_au=[[0.0, 0.0, 0.0]])],
            laws=[ir.LawSpec("kinetic_schrodinger")],
            hypotheses=[ir.HypothesisLawSpec("self_gravity", coupling=units.G_AU)],
            evolution=ir.EvolutionSpec(
                mode="real_time", dt_au=t_end / 40.0, steps=40,
                params={"mass_au": m_au, "sigma_au": (sig0_au, sig0_au, sig0_au)},
            ),
        )
        return engine.run(exp)

    out_light = run_mass(5e9)    # 5 milyar amu -> kuantum basinci kazanir (yayilir!)
    out_heavy = run_mass(6e10)   # 60 milyar amu -> gercek CODATA G kazanir (buzusur!)
    assert out_light["norm_err"] < 1e-13
    assert out_heavy["norm_err"] < 1e-13
    assert out_light["sigma_rms_au"][-1] > 1.75 * sig0_au
    assert float(np.min(out_heavy["sigma_rms_au"])) < 0.70 * sig0_au
    assert float(np.max(out_heavy["sigma_rms_au"])) < 1.35 * sig0_au