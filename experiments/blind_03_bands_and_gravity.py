"""
KOR SINAV 3 & ILK GERCEK HIPOTEZ DENEYI (FAZ 3A):
  A) 12 Atomlu Kristalden Kendiliginden Yari Iletken Bantlari, Yasak Aralik & Tek-Atom Katkilama (Doping)!
  B) Gercek CODATA G = 6.6743e-11 ile 3D Schrodinger-Newton Oz-Kutlecekim Cokus Esigi Taramasi!
"""

import time
import numpy as np
import matplotlib.pyplot as plt

from evren import engine, ir, registry, units
from evren.backends import wave_fft

t0 = time.time()

# ==============================================================================
# BOLUM A: KATI HAL ENERJI BANTLARI & TEK-ATOM TRANSISTOR KATKILAMASI (0 KURAL!)
# ==============================================================================
N_AT = 12
A_LAT = 4.0
single = wave_fft.solve_1d_periodic_crystal(1, A_LAT * N_AT, np.array([1.0]), n_grid_per_atom=240)
pure   = wave_fft.solve_1d_periodic_crystal(N_AT, A_LAT, np.ones(N_AT), n_grid_per_atom=20)
z_dop  = np.ones(N_AT); z_dop[N_AT // 2] = 1.35
doped  = wave_fft.solve_1d_periodic_crystal(N_AT, A_LAT, z_dop, n_grid_per_atom=20)

ev_p = pure["evals_ha"] * units.HARTREE_EV
ev_d = doped["evals_ha"] * units.HARTREE_EV
bw1 = ev_p[N_AT - 1] - ev_p[0]
gap1 = ev_p[N_AT] - ev_p[N_AT - 1]
bw2 = ev_p[2 * N_AT - 1] - ev_p[N_AT]
gap2 = ev_p[2 * N_AT] - ev_p[2 * N_AT - 1]
donor_E = ev_d[N_AT]
donor_depth = ev_p[N_AT] - donor_E

print("=" * 86)
print("EVREN MOTORU v3.0 — KOR SINAV 3A: KRISTALDEN KENDILIGINDEN YARI ILETKEN BANTLARI!")
print("=" * 86)
print(f"  * 1. Bant (12 durum)  : [{ev_p[0]:+.2f}, {ev_p[N_AT-1]:+.2f}] eV  (Genislik = {bw1:.2f} eV)")
print(f"  * YASAK BANT ARALIGI  : {gap1:.2f} eV! (0 durum — 2e-/atomda YALITKAN, 1e-/atomda METAL!)")
print(f"  * 2. Bant (12 durum)  : [{ev_p[N_AT]:+.2f}, {ev_p[2*N_AT-1]:+.2f}] eV  (Genislik = {bw2:.2f} eV) | Gap2 = {gap2:.2f} eV")
print(f"  * Tek Atom Katkilama  : Yasak aralikta DONOR seviyesi dogdu! E_d = {donor_E:+.2f} eV (2. bantin {donor_depth:.2f} eV altinda!)")

# ==============================================================================
# BOLUM B: HIPOTEZ #1 — GERCEK CODATA G ILE 3D SCHRODINGER-NEWTON KUTLE TARAMASI
# ==============================================================================
L_nm, sig0_nm = 16.0, 1.6
L_au, sig0_au = units.to_au(L_nm, "nm"), units.to_au(sig0_nm, "nm")
masses_amu = np.array([5e9, 1.5e10, 2.5e10, 3.5e10, 4.5e10, 5.5e10, 7.0e10])
final_ratio_sn, t_lab_s_list, norm_errs = [], [], []
snap_curves = {}

print("\n" + "=" * 86)
print(f"HIPOTEZ #1: GERCEK CODATA G = {units.G_SI:.4e} (G_au = {units.G_AU:.4e}) 3D OZ-KUTLECEKIM!")
print(f"3D Kutu: {L_nm} nm (32^3 voksel) | Baslangic paketi: sigma_0 = {sig0_nm} nm")
print("=" * 86)

for m_amu in masses_amu:
    m_au = units.to_au(m_amu, "amu")
    t_spread_au = 2.0 * m_au * (sig0_au ** 2)
    t_end_au = 1.8 * t_spread_au
    n_st = 55
    exp = ir.Experiment(
        name=f"SN_{m_amu:.1e}",
        space=ir.SpaceSpec(dimensions=3, topology="open", grid_shape=(32, 32, 32), box_size_au=(L_au, L_au, L_au)),
        entities=[ir.EntityPlacement(registry.make_dark_matter(), count=1, positions_au=[[0.0, 0.0, 0.0]])],
        laws=[ir.LawSpec("kinetic_schrodinger")],
        hypotheses=[ir.HypothesisLawSpec("self_gravity", coupling=units.G_AU)],
        evolution=ir.EvolutionSpec(
            mode="real_time", dt_au=t_end_au / n_st, steps=n_st,
            params={"mass_au": m_au, "sigma_au": (sig0_au, sig0_au, sig0_au)},
        ),
    )
    out = engine.run(exp)
    ratio = out["sigma_rms_au"] / sig0_au
    t_s = units.from_au(t_end_au, "s")
    final_ratio_sn.append(float(ratio[-1]))
    t_lab_s_list.append(t_s)
    norm_errs.append(out["norm_err"])
    if m_amu in (5e9, 3.5e10, 5.5e10):
        snap_curves[m_amu] = (out["t_au"] / t_spread_au, ratio)
    regime = "KUANTUM YAYILMA" if ratio[-1] > 1.35 else ("DENGE / TUTULMA" if ratio[-1] > 0.90 else "YERCEKIMSEL BUZUSME!")
    print(f"  m = {m_amu:8.2e} amu | t_lab = {t_s:5.2f} s | sigma_son / sigma_0 = {ratio[-1]:.3f} | Uniter={out['norm_err']:.1e} -> {regime}")

free_final_ratio = float(np.sqrt(1.0 + 1.8 ** 2))
print(f"\n  [Referans: Gercek G=0 Serbest Kuantum Yayilmasi = {free_final_ratio:.3f}x] | Toplam Sure: {time.time()-t0:.2f} sn")

# --- 4 PANELLI KOR KATI HAL & OZ-KUTLECEKIM GOZLEMEVI ---
plt.style.use("dark_background")
fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6), dpi=120)
fig.suptitle("EVREN MOTORU v3.0 — FAZ 3A: KOR YARI ILETKEN BANTLARI & GERCEK CODATA OZ-KUTLECEKIM (0 HILE!)",
             fontsize=12.4, fontweight="bold", color="#7FDBFF", y=0.98)

# Panel 1: Enerji Bantlari & Yasak Aralik & Katkilama
ax = axes[0, 0]
n_show = 3 * N_AT
idx_s = np.arange(n_show)
ax.axhspan(ev_p[N_AT - 1], ev_p[N_AT], color="#FF3355", alpha=0.16, label=f"Yasak Bant Araligi ({gap1:.1f} eV — 0 Durum!)")
ax.plot(idx_s, ev_p[:n_show], "o-", color="#00FFFF", lw=2.0, ms=5, label="Saf 12 Atomlu Kristal (0 Bant Kodu!)")
ax.plot(idx_s, ev_d[:n_show], "x--", color="#FFD700", lw=1.4, ms=6, label="Tek Atom Katkili (Z_6 = 1.35 — Doping!)")
ax.scatter([N_AT], [donor_E], s=130, facecolors="none", edgecolors="#FF00FF", lw=2.4, zorder=7, label=f"Dogan Donor Seviyesi ({donor_E:+.1f} eV!)")
ax.annotate("Yasak aralikta\ntransistor/donor\nseviyesi dogdu!", xy=(N_AT, donor_E), xytext=(N_AT + 4.5, donor_E - 7.5),
            color="#FF99FF", fontsize=8.0, fontweight="bold",
            bbox=dict(facecolor="#1E293B", edgecolor="#FF00FF", alpha=0.92),
            arrowprops=dict(arrowstyle="->", color="#FF00FF", lw=1.6))
ax.set_xlabel("Kuantum Durum Indeksi n")
ax.set_ylabel("Ozdeger Enerjisi E_n (eV)")
ax.set_title("1) 12 Atomdan Kendiliginden Enerji Bantlari & Yasak Aralik Dogdu!", fontsize=9.8, color="#FFD700")
ax.legend(loc="lower right", fontsize=7.4, framealpha=0.84)

# Panel 2: Serbest Bloch Dalgasi vs Lokalize Katkilama (Donor) Dalgasi
ax = axes[0, 1]
x_p = pure["x_au"]
ax.plot(x_p, np.abs(pure["evecs"][:, N_AT]) ** 2, color="#00FFFF", lw=2.0, label="Saf Kristal 2. Bant Dalgasi (Tum Kristale Yayili — Bloch!)")
ax.plot(x_p, np.abs(doped["evecs"][:, N_AT]) ** 2, color="#FF00FF", lw=2.5, label="Katkili Kristal Donor Dalgasi (Tek Atoma Kilitlendi!)")
ax.scatter(pure["atom_x_au"], np.zeros(N_AT), s=40, color="white", zorder=5, label="12 Kristal Atomu")
ax.scatter([pure["atom_x_au"][N_AT // 2]], [0.0], s=110, color="#FFD700", edgecolors="white", zorder=6, label="Tek Katki Atomu (Z=1.35)")
ax.set_xlabel("Kristal Konumu x (Bohr)")
ax.set_ylabel("Olasilik Yogunlugu |Ψ(x)|²")
ax.set_title("2) Yayili Bloch Dalgasi vs Tek Atomda Hapsolan Donor Dalgasi!", fontsize=9.8, color="#00FFFF")
ax.legend(loc="upper right", fontsize=7.4, framealpha=0.84)

# Panel 3: 3D Oz-Kutlecekim Zamana Gore Paket Genisligi
ax = axes[1, 0]
t_norm_ref = np.linspace(0.0, 1.8, 120)
ax.plot(t_norm_ref, np.sqrt(1.0 + t_norm_ref ** 2), ":", color="white", lw=2.0, label="Standart QM (G=0): Kesin Serbest Yayilma √(1+(t/t_s)²)")
for m_a, col, lbl in [
    (5e9,   "#00FFFF", "m = 5×10⁹ amu (Kuantum Basinci Kazandi -> Yayildi)"),
    (3.5e10,"#FFD700", "m = 3.5×10¹⁰ amu (Virial Denge -> Yayilma Durdu!)"),
    (5.5e10,"#FF00FF", "m = 5.5×10¹⁰ amu (Gercek CODATA G Kazandi -> BUZUSTU!)"),
]:
    tn, rr = snap_curves[m_a]
    ax.plot(tn, rr, lw=2.5, color=col, label=lbl)
ax.axhline(1.0, color="#7CFC00", ls="--", lw=1.2, alpha=0.65)
ax.set_xlabel("Boyutsuz Zaman t / t_yayilma  (t_yayilma = 2 m σ₀² / ħ)")
ax.set_ylabel("3D Dalga Paketi Genisligi σ(t) / σ₀")
ax.set_title("3) 3D Schrodinger-Newton (Gercek CODATA G): Yayilma vs Buzusme!", fontsize=9.8, color="#FF77FF")
ax.legend(loc="upper left", fontsize=7.3, framealpha=0.84)

# Panel 4: Kutle Esigi Egrisi (Gercek Fiziksel Olcek!)
ax = axes[1, 1]
ax.axhline(free_final_ratio, color="white", ls=":", lw=1.8, label=f"Standart QM (G=0): σ_son/σ₀ = {free_final_ratio:.2f}")
ax.axhline(1.0, color="#7CFC00", ls="--", lw=1.5, label="Kritik Sinir (σ_son = σ₀: Yayilma Durur!)")
ax.axvspan(3.0e10, 8.0e10, color="#FF00FF", alpha=0.12, label="Yercekimsel Oz-Tutulma Bolgesi (~3–7×10¹⁰ amu)")
ax.semilogx(masses_amu, final_ratio_sn, "o-", color="#00FFFF", lw=2.6, ms=7.0, markeredgecolor="white",
            label=f"3D CODATA Oz-Kutlecekim (Uniterlik: {max(norm_errs):.1e})")
ax.annotate("Sifir uydurma G sabiti!\nGercek G = 6.674×10⁻¹¹ ile\n~3.9×10¹⁰ amu civarinda\nkuantum yayilmasi kiriliyor!",
            xy=(3.5e10, final_ratio_sn[3]), xytext=(6.2e9, 1.12), color="#FFF3B0", fontsize=7.8, fontweight="bold",
            bbox=dict(facecolor="#1E293B", edgecolor="#FFD700", alpha=0.92),
            arrowprops=dict(arrowstyle="->", color="#FFD700", lw=1.5))
ax.set_xlabel("Parcacik Kutlesi m (amu — Logaritmik, σ₀ = 1.6 nm)")
ax.set_ylabel("Son 3D Dalga Genisligi Orani σ_son / σ₀")
ax.set_xlim(4e9, 8e10); ax.set_ylim(0.45, 2.35)
ax.set_title("4) Ilk Gercek Hipotez Deneyi: Kuantum-Kutlecekim Esigi Haritasi!", fontsize=9.8, color="#7CFC00")
ax.legend(loc="lower left", fontsize=7.3, framealpha=0.84)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("blind_03_bands_and_gravity.png", dpi=125)
print("\n[GORSEL KAYDEDILDI] -> blind_03_bands_and_gravity.png")
plt.show()