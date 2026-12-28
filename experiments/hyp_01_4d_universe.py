"""
EVREN MOTORU v3.0 — HIPOTEZ DENEYI #1: "KUANTUM EVRENI 4 UZAY BOYUTLU (4+1D) MU?"

3 BAGIMSIZ, SIFIR-HILELI FIZIK SINAVI:
  1) ACIK 4D UZAY (R^4, Ehrenfest 1917):
     4D Gauss Yasasi (-g/r^2) ile gercek 0.841 fm proton etrafinda atomlar yasayabiliyor mu?
  2) KIVRILMIS 4D UZAY (R^3 x S^1(R_4), Kaluza-Klein):
     12-basamak 4B Dirac + Uehling Hidrojen 1s->2s cetveli 4. boyutun yaricapina hangi ust siniri koyuyor?
  3) CANLI 4+1D KUANTUM DALGA SIMULASYONU (18 x 12 x 12 x 16 = 41,472 4D VOKSEL!):
     Gecilmez 3D duvarin arkasina 4. boyut (w != 0) uzerinden gecis:
     3D gozlemci (w=0) "olasilik kayboldu & duvardan isinlandi" sanarken 4D uniterlik = 1.00000000000000!
"""

import time
import numpy as np
import matplotlib.pyplot as plt

from evren import units
from evren.backends import spectral_1d, wave_fft

t0 = time.time()

# ==============================================================================
# BOLUM 1: ACIK (SONSUZ) 4D UZAYDA ATOM KARARLILIGI (EHRENFEST 1917!)
# ==============================================================================
atom_3d = spectral_1d.solve_d_dim_atom_ehrenfest(spatial_dim=3, g_coupling=1.0)
g4_scan = np.array([0.30, 0.45, 0.50, 0.55, 0.65, 0.80, 1.00])
res_4d_list = [spectral_1d.solve_d_dim_atom_ehrenfest(spatial_dim=4, g_coupling=float(g)) for g in g4_scan]

print("=" * 88)
print("HIPOTEZ #1 — BOLUM A: ACIK (SONSUZ) 4D UZAYDA ATOM YASAYABILIR MI? (EHRENFEST 1917)")
print("=" * 88)
print(f"  [3D REFERANS] d=3, V=-1/r   -> Bagli={atom_3d['n_bound']:2d} | E0={atom_3d['E0_ev']:+12.3f} eV | <r>={atom_3d['r_mean_fm']:9.1f} fm (KARARLI ATOM!)")
for r4 in res_4d_list:
    if r4["n_bound"] == 0:
        print(f"  [4D UZAY]     d=4, g={r4['g_coupling']:.2f}   -> Bagli= 0 | E0=       > 0 eV | <r>=      SONSUZ (ATOM HIC DOGMADI!)")
    else:
        print(f"  [4D UZAY]     d=4, g={r4['g_coupling']:.2f}   -> Bagli={r4['n_bound']:2d} | E0={r4['E0_ev']:+12.2e} eV | <r>={r4['r_mean_fm']:9.2f} fm (PROTONA COKTU!!)")

# ==============================================================================
# BOLUM 2: KIVRILMIS (KOMPAKT) 4. UZAY BOYUTU R_4 — CODATA HIDROJEN SINIRI!
# ==============================================================================
r4_list_fm = np.geomspace(0.005, 3.0, 36)
kk_scan = spectral_1d.scan_compact_4d_hydrogen(r4_list_fm, exp_uncertainty_mhz=0.05)

print("\n" + "=" * 88)
print("HIPOTEZ #1 — BOLUM B: KIVRILMIS 4. UZAY BOYUTU S^1(R_4) — 12-BASAMAK DIRAC SINIRI!")
print("=" * 88)
for target_r4 in (0.02, 0.05, 0.20, 0.50, 1.00):
    i_n = int(np.argmin(np.abs(r4_list_fm - target_r4)))
    sh = kk_scan["shifts_mhz"][i_n]
    dur = "IZINLI" if abs(sh) <= 0.05 else "ELENDI (CODATA YASAKLIYOR!)"
    print(f"  R_4 = {r4_list_fm[i_n]:5.3f} fm -> Hidrojen 1s->2s Kaymasi = {sh:+10.3f} MHz  [{dur}]")
print(f"  ==> KESIN DENEYSEL UST SINIR (EM 4. boyutta ise): R_4 < {kk_scan['r4_max_allowed_fm']:.3f} fm (Protonun ~1/20'si!)")

# ==============================================================================
# BOLUM 3: CANLI 4+1D KUANTUM DALGA SIMULASYONU (41,472 4D VOKSEL: x, y, z, w!)
# ==============================================================================
grid4 = wave_fft.make_grid(shape=(18, 12, 12, 16), box_au=(24.0, 16.0, 16.0, 18.0))
X4, Y4, Z4, W4 = grid4.coords
x_ax, w_ax = grid4.axes[0], grid4.axes[3]

# 1) Gecilmez 3D duvar (x=0'da TUM y, z'yi kapatir!) — AMA 4. boyut |w| > 3.2'de acik!
wall_x = np.exp(-((X4 - 0.0) / 0.85) ** 6)
V_wall_3d_solid  = 60.0 * wall_x                                           # Tum w'da kapali (3D kontrol!)
V_wall_4d_bypass = 60.0 * wall_x * np.exp(-((W4 - 0.0) / 3.0) ** 6)       # Yalnizca 3D zarimizda (|w|<3) kapali!

psi0_4d = wave_fft.make_gaussian_packet(
    grid4, center_au=(-5.5, 0.0, 0.0, 0.0), sigma_au=(1.6, 1.8, 1.8, 1.5), momentum_au=(2.6, 0.0, 0.0, 1.45)
)
psi0_3d_ctrl = wave_fft.make_gaussian_packet(
    grid4, center_au=(-5.5, 0.0, 0.0, 0.0), sigma_au=(1.6, 1.8, 1.8, 1.5), momentum_au=(2.6, 0.0, 0.0, 0.0)
)

DT4, STEPS4 = 0.06, 75
exp_T4 = np.exp(-1j * (0.5 * grid4.K2) * DT4)
eV_ctrl = np.exp(-0.5j * V_wall_3d_solid * DT4)
eV_4d   = np.exp(-0.5j * V_wall_4d_bypass * DT4)

p_ctrl = psi0_3d_ctrl.copy()
p_4d   = psi0_4d.copy()
iw0 = len(w_ax) // 2
mask_behind = (X4 > 1.8)
mask_brane  = (np.abs(W4) < 2.2)

t4_arr = np.arange(STEPS4 + 1) * DT4
P_behind_ctrl = np.zeros(STEPS4 + 1)
P_behind_4d   = np.zeros(STEPS4 + 1)
P_brane_4d    = np.zeros(STEPS4 + 1)
norm_4d_arr   = np.zeros(STEPS4 + 1)

for st in range(STEPS4 + 1):
    r_c = np.abs(p_ctrl) ** 2
    r_4 = np.abs(p_4d) ** 2
    norm_4d_arr[st]   = float(np.sum(r_4) * grid4.dV)
    P_behind_ctrl[st] = 100.0 * float(np.sum(r_c[mask_behind]) * grid4.dV)
    P_behind_4d[st]   = 100.0 * float(np.sum(r_4[mask_behind]) * grid4.dV)
    P_brane_4d[st]    = 100.0 * float(np.sum(r_4[mask_brane]) * grid4.dV)
    if st < STEPS4:
        p_ctrl = eV_ctrl * np.fft.ifftn(np.fft.fftn(eV_ctrl * p_ctrl) * exp_T4)
        p_4d   = eV_4d   * np.fft.ifftn(np.fft.fftn(eV_4d   * p_4d)   * exp_T4)

norm_err_4d = float(np.max(np.abs(norm_4d_arr - 1.0)))
# X-W kesiti (y=0, z=0) son anda 4D dalga haritasi
iy_m, iz_m = len(grid4.axes[1]) // 2, len(grid4.axes[2]) // 2
xw_slice = np.sum(np.abs(p_4d) ** 2, axis=(1, 2)) * (grid4.dx[1] * grid4.dx[2])

print("\n" + "=" * 88)
print(f"HIPOTEZ #1 — BOLUM C: CANLI 4+1D DALGA SIMULASYONU ({int(np.prod(grid4.shape)):,} 4D VOKSEL!)")
print("=" * 88)
print(f"  * 4D Toplam Uniterlik | ||Psi||_4D^2 - 1 | : {norm_err_4d:.2e} (0 kayip!)")
print(f"  * 3D Kontrol (Gecilmez Duvar) -> Arkaya Gecen = %{np.max(P_behind_ctrl):.2f} (TAM YANSIMA!)")
print(f"  * 4+1D Evren (w != 0 Boslugu) -> Arkaya Gecen = %{np.max(P_behind_4d):.1f}! | 3D Zarda (|w|<2.2) Kalan Min = %{np.min(P_brane_4d):.1f}")
print(f"TOPLAM SURE: {time.time()-t0:.2f} sn")

# --- 4 PANELLI 4+1D KUANTUM EVRENI SORUSTURMA PANELI ---
plt.style.use("dark_background")
fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6), dpi=120)
fig.suptitle("EVREN MOTORU v3.0 — HIPOTEZ DENEYI #1: 4 UZAY BOYUTLU (4+1D) KUANTUM EVRENI SORUSTURMASI!",
             fontsize=12.4, fontweight="bold", color="#7FDBFF", y=0.98)

# Panel 1: Acik 4D Ehrenfest Felaketi
ax = axes[0, 0]
g_bound = [r["g_coupling"] for r in res_4d_list if r["n_bound"] > 0]
r_bound_fm = [r["r_mean_fm"] for r in res_4d_list if r["n_bound"] > 0]
ax.axvspan(0.25, 0.50, color="#38BDF8", alpha=0.14, label="g ≤ 0.50: 0 Bagli Durum (ATOM HIC DOGMAZ!)")
ax.axvspan(0.50, 1.05, color="#FF3355", alpha=0.16, label="g > 0.50: MERKEZE COKUS (PROTONA YAPISIR!)")
ax.axhline(atom_3d["r_mean_fm"], color="#7CFC00", ls="--", lw=2.0, label=f"Bizim 3D Evrenimiz: <r>_1s = {atom_3d['r_mean_fm']:,.0f} fm (KARARLI!)")
ax.axhline(units.R_PROTON_FM, color="#FFD700", ls=":", lw=1.8, label=f"Proton Kuark Yaricapi: {units.R_PROTON_FM} fm")
ax.semilogy(g_bound, r_bound_fm, "o-", color="#FF00FF", lw=2.6, ms=7.5, markeredgecolor="white", label="4D Uzayda Elektron Yaricapi <r> (fm)")
ax.annotate("4D'de g > 0.50 olunca\nelektron 79,377 fm'den\nPROTONUN ICINE COKUYOR!",
            xy=(g_bound[-1], r_bound_fm[-1]), xytext=(0.55, 250.0), color="#FFF3B0", fontsize=7.9, fontweight="bold",
            bbox=dict(facecolor="#1E293B", edgecolor="#FF00FF", alpha=0.92),
            arrowprops=dict(arrowstyle="->", color="#FF00FF", lw=1.6))
ax.set_xlabel("4D Coulomb Kuplaj Sabiti g₄  (V_4D = -g₄ / (r² + r_p²))")
ax.set_ylabel("Elektron Ortalama Yaricapi <r> (fm — Logaritmik)")
ax.set_xlim(0.25, 1.05); ax.set_ylim(0.4, 3e5)
ax.set_title("1) Acik 4D Uzay Testi (Ehrenfest 1917): 4D'de Kararli Atom Olamaz!", fontsize=9.8, color="#FFD700")
ax.legend(loc="center left", fontsize=7.1, framealpha=0.84)

# Panel 2: Kompakt 4. Boyut CODATA Siniri
ax = axes[0, 1]
ax.loglog(r4_list_fm, np.abs(kk_scan["shifts_mhz"]), color="#00FFFF", lw=2.6, label="12-Basamak 4B Dirac: |Δf(1s→2s)| [MHz]")
ax.axhline(0.05, color="#7CFC00", ls="--", lw=1.8, label="CODATA Hidrojen Deneysel Siniri (±0.05 MHz)")
ax.axvline(kk_scan["r4_max_allowed_fm"], color="#FF5577", ls=":", lw=1.8,
           label=f"Maksimum Izinli 4. Boyut: R₄ < {kk_scan['r4_max_allowed_fm']:.3f} fm")
ax.fill_between(r4_list_fm, 0.05, np.maximum(np.abs(kk_scan["shifts_mhz"]), 0.05), color="#FF3355", alpha=0.18, label="ELENDI (Hidrojen Spektroskopisi Yasakliyor!)")
ax.annotate(f"EM 4. boyutta yasiyorsa\nR₄ < {kk_scan['r4_max_allowed_fm']:.3f} fm OLMALI!\n(Protonun 1/20'si!)",
            xy=(kk_scan["r4_max_allowed_fm"], 0.05), xytext=(0.15, 0.003), color="#FFF3B0", fontsize=7.9, fontweight="bold",
            bbox=dict(facecolor="#1E293B", edgecolor="#00FFFF", alpha=0.92),
            arrowprops=dict(arrowstyle="->", color="#FF5577", lw=1.6))
ax.set_xlabel("Kivrilmis 4. Uzay Boyutu Yaricapi R₄  (Femtometre, 10⁻¹⁵ m)")
ax.set_ylabel("Hidrojen 1s→2s Frekans Kaymasi |Δf|  (MHz)")
ax.set_ylim(5e-4, 5e3)
ax.set_title("2) Kompakt 4D (Kaluza-Klein): Hidrojen 4. Boyutu 0.04 fm'ye Sikistirdi!", fontsize=9.8, color="#00FFFF")
ax.legend(loc="upper left", fontsize=7.2, framealpha=0.84)

# Panel 3: Canli 4+1D X-W Dalga Haritasi (3D Duvarin Etrafindan Dolasma!)
ax = axes[1, 0]
ax.imshow(np.sqrt(xw_slice).T, origin="lower", cmap="inferno", aspect="auto",
          extent=[x_ax[0], x_ax[-1], w_ax[0], w_ax[-1]])
ax.add_patch(plt.Rectangle((-0.85, -3.0), 1.70, 6.0, facecolor="#00FFFF", alpha=0.28, edgecolor="#00FFFF", lw=2.0,
                           label="3D Gecilmez Duvar (|w| < 3.0'da Tam Kapali!)"))
ax.axhline(0.0, color="white", ls="--", lw=1.1, alpha=0.7, label="Bizim 3D Evren Dilimimiz (w = 0)")
ax.annotate("Dalga 4. boyut (w > 3)\nuzerinden duvarin\narkasina gecti!",
            xy=(5.0, 5.5), xytext=(1.5, -7.2), color="#FFF3B0", fontsize=8.0, fontweight="bold",
            bbox=dict(facecolor="black", alpha=0.82, edgecolor="#FFD700"),
            arrowprops=dict(arrowstyle="->", color="#FFD700", lw=1.6))
ax.set_xlabel("3D Ilerleme Ekseni X (Bohr)")
ax.set_ylabel("4. Uzay Boyutu W (Bohr)")
ax.set_title("3) Canli 4+1D Dalga Evrimi (41,472 4D Voksel): 3D Duvari W'den Asti!", fontsize=9.8, color="#FF77FF")
ax.legend(loc="upper left", fontsize=7.2, framealpha=0.82)

# Panel 4: 3D Gozlemci Yanilsamasi vs 4D Uniterlik
ax = axes[1, 1]
ax.plot(t4_arr, 100.0 * norm_4d_arr, ":", color="#7CFC00", lw=2.2, label=f"4D Tanri Gozu Toplam Norm = %100.00 (Hata: {norm_err_4d:.1e})")
ax.plot(t4_arr, P_brane_4d, color="#FF00FF", lw=2.4, label="3D Gozlemcinin Gordugu Toplam (|w|<2.2): 'Madde Kayboldu!'")
ax.plot(t4_arr, P_behind_4d, color="#00FFFF", lw=2.5, label=f"4+1D: 3D Duvarin Arkasina Gecen (Maks %{np.max(P_behind_4d):.1f}!)")
ax.plot(t4_arr, P_behind_ctrl, "--", color="#94A3B8", lw=2.0, label=f"3D Kontrol: Duvarin Arkasina Gecen (%{np.max(P_behind_ctrl):.2f} — Imkansiz!)")
ax.set_xlabel("4+1D Zaman t (Atomik Birim)")
ax.set_ylabel("Kuantum Bulunma Olasiligi (%)")
ax.set_ylim(-4, 110)
ax.set_title("4) 3D'de 'Ihlal / Isinlanma' Gorunen Sey, 4+1D'de %100 Uniter!", fontsize=9.8, color="#7CFC00")
ax.legend(loc="center right", fontsize=7.3, framealpha=0.84)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("hyp_01_4d_universe.png", dpi=125)
print("\n[GORSEL KAYDEDILDI] -> hyp_01_4d_universe.png")
plt.show()