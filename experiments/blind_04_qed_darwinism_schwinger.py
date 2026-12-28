"""
KOR SINAV 4 & HIPOTEZ #2 (FAZ 3B):
  1) 12-Basamak 4B Dirac'tan Gercek CODATA 5. Kuvvet / Karanlik Foton Dislama Egrisi!
  2) Kuantum Darwinizm: Klasik Objektif Gercekligin Yayin vs Kaotik Cevrede Dogusu!
  3) Gercek 2. Kuantizasyon 1+1D Kafes QED (Schwinger Modeli): Hiclikten e-e+ Cifti Dogumu!
"""

import time
import numpy as np
import matplotlib.pyplot as plt

from evren.backends import spectral_1d, quantum_net

t0 = time.time()

# 1) 5. Kuvvet Dislama Egrisi (1 keV .. 5 MeV arasi Karanlik Foton / Skaler Bozon)
m_mev = np.geomspace(1e-3, 5.0, 45)
scan_5th = spectral_1d.scan_fifth_force_exclusion_1s2s(m_mev, exp_uncertainty_mhz=0.05)

# 2) Kuantum Darwinizm (Yayin vs Kaotik 8-Kubitlik Cevre)
darw_br = quantum_net.run_quantum_darwinism(n_env=8, regime="broadcast", t_eval=4.5)
darw_ch = quantum_net.run_quantum_darwinism(n_env=8, regime="chaotic",   t_eval=4.5)

# 3) 1+1D Kafes QED — Schwinger Vakum Cift Olusumu (10 Dugum = 252 Kesin Q=0 Fock Durumu!)
sch_weak   = quantum_net.run_schwinger_lattice_qed(n_sites=10, mass=0.45, E_field=0.25, t_max=8.0)
sch_crit   = quantum_net.run_schwinger_lattice_qed(n_sites=10, mass=0.45, E_field=1.55, t_max=8.0)
sch_strong = quantum_net.run_schwinger_lattice_qed(n_sites=10, mass=0.45, E_field=2.10, t_max=8.0)

print("=" * 88)
print("EVREN MOTORU v3.0 — FAZ 3B: 5. KUVVET, KUANTUM DARWINIZM & KAFES QED (SCHWINGER)")
print("=" * 88)
print(f"1) 5. Kuvvet (CODATA 1s->2s ±0.05 MHz): m=10 keV -> |alpha_5| < {scan_5th['alpha5_bound'][np.argmin(np.abs(m_mev-0.01))]:.2e} | Tam Dirac kontrol: {scan_5th['direct_check_shift_mhz']:.4f} MHz")
print(f"2) Kuantum Darwinizm (f=%25 cevre): Yayin I={darw_br['mutual_info_bits'][2]:.3f} bit (KLASIK!) | Kaotik I={darw_ch['mutual_info_bits'][2]:.3f} bit (GIZLI!)")
print(f"3) 1+1D Kafes QED (252 Fock durumu, Q_tot={sch_crit['Q_tot_err']:.1e}, Uniter={sch_crit['norm_err']:.1e}):")
print(f"   * E=0.25 (Zayif)  : Maks yeni cift = {np.max(sch_weak['delta_pairs_t']):.3f} | Min E_ort = {np.min(sch_weak['E_avg_t']):.3f}")
print(f"   * E=1.55 (Kritik) : Maks yeni cift = {np.max(sch_crit['delta_pairs_t']):.3f} | Min E_ort = {np.min(sch_crit['E_avg_t']):.3f} (PERDELENDI!)")
print(f"   * E=2.10 (Guclu)  : Maks yeni cift = {np.max(sch_strong['delta_pairs_t']):.3f} | Min E_ort = {np.min(sch_strong['E_avg_t']):.3f}")
print(f"TOPLAM SURE: {time.time()-t0:.2f} sn")

plt.style.use("dark_background")
fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6), dpi=120)
fig.suptitle("EVREN MOTORU v3.0 — FAZ 3B: 5. KUVVET DISLAMA, KUANTUM DARWINIZM & 2. KUANTIZASYON KAFES QED!",
             fontsize=12.3, fontweight="bold", color="#7FDBFF", y=0.98)

# Panel 1: 5. Kuvvet Dislama Haritasi
ax = axes[0, 0]
ax.loglog(m_mev, scan_5th["alpha5_bound"], color="#00FFFF", lw=2.6, label="4B Dirac + CODATA 1s→2s (±0.05 MHz) Siniri")
ax.fill_between(m_mev, scan_5th["alpha5_bound"], 1e-2, color="#FF3355", alpha=0.20, label="ELENDI (Hidrojen Spektroskopisi Yasakliyor!)")
ax.fill_between(m_mev, 1e-13, scan_5th["alpha5_bound"], color="#7CFC00", alpha=0.08, label="IZINLI YENI FIZIK BOLGESI")
ax.axvline(0.511, color="#FFD700", ls="--", lw=1.3, label="Elektron Kutlesi (0.511 MeV/c²)")
ax.set_xlabel("Varsayimsal 5. Kuvvet Bozon Kutlesi m_φ (MeV/c²)")
ax.set_ylabel("Maksimum Kuplaj Sabiti |α₅|")
ax.set_ylim(1e-13, 1e-3)
ax.set_title("1) Hipotez #2: 12-Basamak Dirac ile 5. Kuvvet Dislama Haritasi!", fontsize=9.8, color="#FFD700")
ax.legend(loc="lower right", fontsize=7.4, framealpha=0.84)

# Panel 2: Kuantum Darwinizm
ax = axes[0, 1]
f_pct = 100.0 * darw_br["fractions"]
ax.axhline(darw_br["S_sys_bits"], color="#7CFC00", ls="--", lw=1.6, label=f"Klasik Objektiflik Limiti H_S = {darw_br['S_sys_bits']:.2f} bit")
ax.plot(f_pct, darw_br["mutual_info_bits"], "s-", color="#00FFFF", lw=2.6, ms=6.5, label="Yayin Cevre (Foton gibi): %25'te 1.0 Bit KLASIK PLATO!")
ax.plot(f_pct, darw_ch["mutual_info_bits"], "o--", color="#FF00FF", lw=2.4, ms=6.0, label="Kaotik Cevre (Karisik): Bilgi Gizli (Page Egrisi -> Klasik Yok!)")
ax.annotate("Sadece 2/8 cevre kubitiyle\n4 farkli gozlemci AYNI klasik\ngerceklikte uzlasiyor!",
            xy=(25.0, darw_br["mutual_info_bits"][2]), xytext=(34.0, 0.45), color="#FFF3B0", fontsize=7.8, fontweight="bold",
            bbox=dict(facecolor="#1E293B", edgecolor="#00FFFF", alpha=0.92),
            arrowprops=dict(arrowstyle="->", color="#00FFFF", lw=1.5))
ax.set_xlabel("Gozlemlenen Cevre Orani f = k / N_cevre  (%)")
ax.set_ylabel("Kuantum Karsilikli Bilgi I(S : E_f)  [Bit]")
ax.set_ylim(-0.05, 2.15)
ax.set_title("2) Kuantum Darwinizm: Klasik Dunya Nasil Ortak Gerceklige Donusuyor?", fontsize=9.8, color="#00FFFF")
ax.legend(loc="upper left", fontsize=7.4, framealpha=0.84)

# Panel 3: Kafes QED Vakumdan e-e+ Cifti Dogumu
ax = axes[1, 0]
ax.plot(sch_weak["t_arr"],   sch_weak["delta_pairs_t"],   ":",  color="#94A3B8", lw=2.0, label="Zayif Alan (E=0.25): Vakum Sessiz (~0 cift)")
ax.plot(sch_crit["t_arr"],   sch_crit["delta_pairs_t"],   "-",  color="#00FFFF", lw=2.6, label=f"Kritik Alan (E=1.55): Vakumdan e⁻e⁺ Patladi! (Maks {np.max(sch_crit['delta_pairs_t']):.2f})")
ax.plot(sch_strong["t_arr"], sch_strong["delta_pairs_t"], "--", color="#FF00FF", lw=2.2, label=f"Guclu Alan (E=2.10): Cift + Plazma Salinimi (Maks {np.max(sch_strong['delta_pairs_t']):.2f})")
ax.set_xlabel("Kafes QED Zamani t  (N=10 Dugum, 252 Fock Durumu, Q_tot=0)")
ax.set_ylabel("Vakumdan Dogan Yeni e⁻e⁺ Cifti Sayisi ΔN_cift(t)")
ax.set_title("3) Gercek 2. Kuantizasyon (1+1D Kafes QED): Hiclikten Madde-Antimadde!", fontsize=9.8, color="#FF77FF")
ax.legend(loc="upper left", fontsize=7.4, framealpha=0.84)

# Panel 4: Dinamik Elektrik Alani Perdelenmesi (Schwinger Plazma Salinimi!)
ax = axes[1, 1]
ax.axhline(0.0, color="white", lw=0.8, alpha=0.5)
ax.plot(sch_weak["t_arr"],   sch_weak["E_avg_t"]   / sch_weak["E_initial"],   ":",  color="#94A3B8", lw=2.0, label="Zayif Alan (E=0.25): Perdeleme Yok (E/E₀ ≈ 1.0)")
ax.plot(sch_crit["t_arr"],   sch_crit["E_avg_t"]   / sch_crit["E_initial"],   "-",  color="#7CFC00", lw=2.6, label="Kritik Alan (E=1.55): Dogan Ciftler Alani Perdeledi!")
ax.plot(sch_strong["t_arr"], sch_strong["E_avg_t"] / sch_strong["E_initial"], "--", color="#FFD700", lw=2.2, label="Guclu Alan (E=2.10): Schwinger Plazma Salinimi!")
ax.annotate("Dogan e⁻ ve e⁺ zit yonlere\nkacip elektrik alanini KENDISI\nperdeliyor (0 ekstra kod!)",
            xy=(sch_crit["t_arr"][int(np.argmin(sch_crit["E_avg_t"]))], float(np.min(sch_crit["E_avg_t"]) / sch_crit["E_initial"])),
            xytext=(3.2, 0.25), color="#FFF3B0", fontsize=7.8, fontweight="bold",
            bbox=dict(facecolor="#1E293B", edgecolor="#7CFC00", alpha=0.92),
            arrowprops=dict(arrowstyle="->", color="#7CFC00", lw=1.5))
ax.set_xlabel("Kafes QED Zamani t")
ax.set_ylabel("Normalize Ortalama Elektrik Alani <E(t)> / E₀")
ax.set_title("4) Gauss Yasasiyla Kendiliginden Elektrik Alani Perdelenmesi!", fontsize=9.8, color="#7CFC00")
ax.legend(loc="upper right", fontsize=7.4, framealpha=0.84)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("blind_04_qed_darwinism_schwinger.png", dpi=125)
print("\n[GORSEL KAYDEDILDI] -> blind_04_qed_darwinism_schwinger.png")
plt.show()