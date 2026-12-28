"""
KOR SINAV 1: SPINSIZ GIRDIDEN HUND KURALI VE 3 SATIRLI PERIYODIK TABLO (H -> Ar, Z=1..18)
Tum 18 element icin TEK evrensel denklem (beta=3.0, l_max=1, r_box=5.0) — 0 element kurali, 0 spin kurali!
"""

import time
import numpy as np
import matplotlib.pyplot as plt

from evren import engine, ir, registry, units
from evren.auditor.benchmarks import NATURE_GROUND_MULTIPLICITY

t0 = time.time()

NIST_IE1 = {
    1: ("H", 13.598),  2: ("He", 24.587), 3: ("Li", 5.392),  4: ("Be", 9.323),
    5: ("B",  8.298),  6: ("C",  11.260), 7: ("N", 14.534),  8: ("O", 13.618),
    9: ("F", 17.423), 10: ("Ne", 21.565), 11: ("Na", 5.139), 12: ("Mg", 7.646),
    13: ("Al", 5.986), 14: ("Si", 8.152), 15: ("P", 10.487), 16: ("S", 10.360),
    17: ("Cl", 12.968), 18: ("Ar", 15.760),
}

Zs = list(range(1, 19))
syms, ie_uhf_l, ie_mp2_l, ie_nat_l = [], [], [], []
mult_sim_l, mult_nat_l = [], []
univ_atom_params = {"beta": 3.0, "l_max": 1, "r_box": 5.0}

print("=" * 90)
print("EVREN MOTORU v3.0.2 — KOR SINAV 1: TEK EVRENSEL DENKLEMLE HUND & PERIYODIK TABLO (H -> Ar)")
print("=" * 90)
print(f"{'Z':>2s} {'Sem':>3s} | {'M':>3s} | {'Hund (2S+1)':>14s} | {'UHF IE1 (eV)':>12s} | {'UMP2 IE1 (eV)':>13s} | {'Doga (eV)':>9s}")
print("-" * 90)

for Z in Zs:
    sym, ie_exp = NIST_IE1[Z]
    exp_n = ir.Experiment(
        name=f"Kor_Z{Z}",
        space=ir.SpaceSpec(dimensions=3, topology="open"),
        entities=[
            ir.EntityPlacement(registry.make_nucleus(Z), count=1, positions_au=[[0.0, 0.0, 0.0]]),
            ir.EntityPlacement(registry.get_particle("e-"), count=Z, spin_mode="auto"),
        ],
        laws=[ir.LawSpec("kinetic_schrodinger"), ir.LawSpec("coulomb_exact")],
        evolution=ir.EvolutionSpec(mode="ground_state", correlation="mp2", params=univ_atom_params),
    )
    el_n = engine.run(exp_n)["electronic"]

    ents_c = [ir.EntityPlacement(registry.make_nucleus(Z), count=1, positions_au=[[0.0, 0.0, 0.0]])]
    if Z > 1:
        ents_c.append(ir.EntityPlacement(registry.get_particle("e-"), count=Z - 1, spin_mode="auto"))
    exp_c = ir.Experiment(
        name=f"Kor_Z{Z}_katyon",
        space=ir.SpaceSpec(dimensions=3, topology="open"),
        entities=ents_c,
        laws=[ir.LawSpec("kinetic_schrodinger"), ir.LawSpec("coulomb_exact")],
        evolution=ir.EvolutionSpec(mode="ground_state", correlation="mp2", params=univ_atom_params),
    )
    el_c = engine.run(exp_c)["electronic"]

    ie_uhf = (el_c.E_uhf - el_n.E_uhf) * units.HARTREE_EV
    ie_mp2 = (el_c.E_total - el_n.E_total) * units.HARTREE_EV
    m_exp = NATURE_GROUND_MULTIPLICITY[Z]
    ok = "OK" if el_n.multiplicity == m_exp else "HATA!"

    syms.append(sym); ie_uhf_l.append(ie_uhf); ie_mp2_l.append(ie_mp2); ie_nat_l.append(ie_exp)
    mult_sim_l.append(el_n.multiplicity); mult_nat_l.append(m_exp)
    print(f"{Z:2d} {sym:>3s} | {el_n.n_basis:3d} | {el_n.multiplicity:2d} [Doga:{m_exp:2d} {ok:>2s}] | {ie_uhf:12.3f} | {ie_mp2:13.3f} | {ie_exp:9.3f}")

hits = sum(a == b for a, b in zip(mult_sim_l, mult_nat_l))
mae_uhf = float(np.mean(np.abs(np.array(ie_uhf_l) - np.array(ie_nat_l))))
mae_mp2 = float(np.mean(np.abs(np.array(ie_mp2_l) - np.array(ie_nat_l))))
print("-" * 90)
print(f"HUND KURALI KOR ISABETI : {hits}/18 element! (0 spin kurali, 0 element ozel kodu!)")
print(f"ORTALAMA IE1 SAPMASI    : UHF = {mae_uhf:.2f} eV  --->  UMP2 = {mae_mp2:.2f} eV | Sure: {time.time()-t0:.2f} sn")

plt.style.use("dark_background")
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.5, 9.2), dpi=120, gridspec_kw={"height_ratios": [1.5, 1.0]})
fig.suptitle("EVREN MOTORU v3.0.2 — KOR SINAV 1: TEK EVRENSEL DENKLEMLE HUND & PERIYODIK TABLO (H -> Ar)",
             fontsize=12.4, fontweight="bold", color="#7FDBFF", y=0.98)

ax1.plot(Zs, ie_nat_l, "o--", color="#7CFC00", lw=2.0, ms=6, label="Gercek Doga (NIST ASD)")
ax1.plot(Zs, ie_uhf_l, "^:",  color="#FF6B6B", lw=1.8, ms=5, alpha=0.85, label=f"v3.0.2 UHF (Korelasyonsuz, MAE={mae_uhf:.2f} eV)")
ax1.plot(Zs, ie_mp2_l, "s-",  color="#00FFFF", lw=2.6, ms=6, label=f"v3.0.2 UHF+UMP2 (Korelasyonlu, MAE={mae_mp2:.2f} eV!)")
for z, s, y in zip(Zs, syms, ie_mp2_l):
    ax1.annotate(s, (z, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, fontweight="bold", color="#FFF3B0")
ax1.set_xticks(Zs); ax1.set_xticklabels([f"{z}\n{s}" for z, s in zip(Zs, syms)], fontsize=8)
ax1.set_ylabel("1. Iyonlasma Enerjisi (eV)")
ax1.set_title("1) 3 Periyot (1s, 2s/2p, 3s/3p) & Tum Zikzaklar (0 Element Kurali, 0 Spin Kurali!)", color="#FFD700")
ax1.legend(loc="upper right", fontsize=8.5, framealpha=0.8)

ax2.bar(np.array(Zs) - 0.18, mult_nat_l, width=0.35, color="#7CFC00", alpha=0.75, label="Gercek Doga Taban Spin Katliligi (2S+1)")
ax2.bar(np.array(Zs) + 0.18, mult_sim_l, width=0.35, color="#FF00FF", alpha=0.85, label=f"v3.0.2 Kor Kesif ({hits}/18 Tam Isabet!)")
ax2.set_xticks(Zs); ax2.set_xticklabels([f"{z}\n{s}" for z, s in zip(Zs, syms)], fontsize=8)
ax2.set_yticks([1, 2, 3, 4])
ax2.set_ylabel("Spin Katliligi (2S + 1)")
ax2.set_title("2) Hund Kurali Kendiliginden Dogdu: C(3), N(4), O(3), Si(3), P(4), S(3)!", color="#FF77FF")
ax2.legend(loc="upper right", fontsize=8.5, framealpha=0.8)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("blind_01_periodic.png", dpi=130)
print("[GORSEL KAYDEDILDI] -> blind_01_periodic.png")
plt.show()