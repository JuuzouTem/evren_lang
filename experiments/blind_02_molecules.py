"""
KOR SINAV 2: TEK EVRENSEL DENKLEMLE RASTGELE/BOZUK 3D'DEN MOLEKUL DOGUSU!
0 element ozel kodu, 0 VSEPR, 0 bag acisi kurali.
Ek olarak: H2O uzerinde VARYASYONEL COZUNURLUK YAKINSAMASI (cozunurluk vs eksik fizik ayrimi!).
"""

import time
import numpy as np
import matplotlib.pyplot as plt

from evren import engine, ir, registry, benchmarks
from evren.backends import manybody_gto

t0 = time.time()
univ_mol_params = {"beta": 4.6, "l_max": 2, "r_box": 2.8}

cases = [
    ("H2", [1, 1], [[-1.10, 0.0, 0.0], [1.10, 0.0, 0.0]], 2, "H2_bond_bohr", None),
    ("BeH2", [4, 1, 1], [[0.0, 0.0, 0.0], [1.80, 1.25, 0.10], [-2.10, 1.45, -0.10]], 6, "BeH2_angle_deg", "BeH2_dipole_D"),
    ("H2O", [8, 1, 1], [[0.0, 0.0, 0.0], [1.55, 0.25, 0.00], [-2.15, 0.35, 0.05]], 10, "H2O_angle_deg", "H2O_dipole_D"),
    ("NH3", [7, 1, 1, 1], [
        [0.0, 0.0, 0.0],
        [ 1.85,  0.10,  0.22],
        [-0.95,  1.75,  0.18],
        [-1.05, -1.55,  0.25],
    ], 10, "NH3_angle_deg", "NH3_dipole_D"),
    ("CH4", [6, 1, 1, 1, 1], [
        [0.0, 0.0, 0.0],
        [ 1.60,  0.90,  1.10],
        [-1.30, -1.50,  0.80],
        [-1.10,  1.40, -1.50],
        [ 1.40, -0.80, -1.60],
    ], 10, "CH4_angle_deg", "CH4_dipole_D"),
]

results = {}
print("=" * 92)
print("EVREN MOTORU v3.0.2 — KOR SINAV 2: ARINDIRILMIS TEK EVRENSEL DENKLEMLE 3D MOLEKUL DOGUSU!")
print(f"Evrensel Uzay Parametreleri: beta={univ_mol_params['beta']}, l_max={univ_mol_params['l_max']}, r_box={univ_mol_params['r_box']} Bohr")
print("=" * 92)

for name, z_list, pos0, ne, bench_geom, bench_dip in cases:
    ts = time.time()
    ents = [ir.EntityPlacement(registry.make_nucleus(z), count=1, positions_au=[p]) for z, p in zip(z_list, pos0)]
    ents.append(ir.EntityPlacement(registry.get_particle("e-"), count=ne, spin_mode="auto"))

    exp = ir.Experiment(
        name=f"Kor_{name}",
        space=ir.SpaceSpec(dimensions=3, topology="open"),
        entities=ents,
        laws=[ir.LawSpec("kinetic_schrodinger"), ir.LawSpec("coulomb_exact")],
        evolution=ir.EvolutionSpec(mode="relax_geometry", correlation="mp2", params=univ_mol_params),
    )
    out = engine.run(exp)
    results[name] = (np.array(z_list), out)

    g = out["geometry"]
    el = out["electronic"]
    g0 = manybody_gto.analyze_central_geometry(np.array(z_list, float), np.array(pos0, float))

    print(f"\n[{name:4s}] (M={el.n_basis:2d} | {time.time()-ts:.2f} sn, {out['nit']} BFGS | Newton-3: {out['newton3_err']:.1e})")
    if name == "H2":
        r_eq = g["mean_bond_bohr"]
        rep = benchmarks.compare_with_nature("H2_bond_bohr", r_eq, rel_tol=0.05)
        print(f"  * Bag Uzunlugu : {g0['mean_bond_bohr']:.3f} -> {r_eq:.4f} Bohr [Doga: 1.4011] | {rep.format_line()}")
    else:
        ang_str = ", ".join(f"{a:.1f}°" for a in g["angles_deg"])
        ang0_str = ", ".join(f"{a:.1f}°" for a in g0["angles_deg"])
        rep_a = benchmarks.compare_with_nature(bench_geom, g["mean_angle_deg"], rel_tol=0.05)
        rep_d = benchmarks.compare_with_nature(bench_dip, el.dipole_debye, rel_tol=0.25, abs_tol=0.05)
        print(f"  * Baslangic Acilari : [{ang0_str}]")
        print(f"  * Dogan Acilar      : [{ang_str}] (Ort={g['mean_angle_deg']:.2f}° ± {g['std_angle_deg']:.2f}°)")
        print(f"  * Ortalama Bag      : {g['mean_bond_bohr']:.4f} Bohr | Dipol = {el.dipole_debye:.3f} D")
        print(f"  * {rep_a.format_line()}")
        print(f"  * {rep_d.format_line()}")
    print(f"  * Enerji (Ha)       : UHF = {el.E_uhf:.6f} | UMP2 = {el.E_mp2_corr:+.6f} | Toplam = {el.E_total:.6f}")

# --- H2O VARYASYONEL COZUNURLUK YAKINSAMA MERDIVENI (0 ELLE AYAR!) ---
print("\n" + "=" * 92)
print("H2O VARYASYONEL COZUNURLUK MERDIVENI (Katsayi oynamadan sadece beta ve l_max!):")
print("  [Kesin HF CBS Limiti: E = -76.067 Ha, R_OH = 1.776 Bohr, theta = 106.3° | Doga: 104.5°]")
print("=" * 92)
for lbl, b_v, l_v in [("Kaba (s+p)", 5.5, 1), ("Orta (s+p)", 3.6, 1), ("Ince (s+p+d)", 4.6, 2)]:
    if lbl == "Ince (s+p+d)":
        out_c = results["H2O"][1]
    else:
        ents_w = [
            ir.EntityPlacement(registry.make_nucleus(8), count=1, positions_au=[[0.0, 0.0, 0.0]]),
            ir.EntityPlacement(registry.make_nucleus(1), count=2, positions_au=[[1.55, 0.25, 0.0], [-2.15, 0.35, 0.05]]),
            ir.EntityPlacement(registry.get_particle("e-"), count=10, spin_mode="auto"),
        ]
        exp_c = ir.Experiment(
            name=f"H2O_{lbl}",
            space=ir.SpaceSpec(dimensions=3, topology="open"),
            entities=ents_w,
            laws=[ir.LawSpec("kinetic_schrodinger"), ir.LawSpec("coulomb_exact")],
            evolution=ir.EvolutionSpec(mode="relax_geometry", correlation="mp2", params={"beta": b_v, "l_max": l_v, "r_box": 2.8}),
        )
        out_c = engine.run(exp_c)
    el_c = out_c["electronic"]; g_c = out_c["geometry"]
    print(f"  {lbl:14s} (beta={b_v:.1f}, l={l_v}, M={el_c.n_basis:2d}) -> E_UHF={el_c.E_uhf:10.5f} Ha | R={g_c['mean_bond_bohr']:.4f} B | θ={g_c['mean_angle_deg']:6.2f}° | μ={el_c.dipole_debye:.3f} D")

print(f"\nTOPLAM SURE: {time.time()-t0:.2f} sn")

plt.style.use("dark_background")
fig = plt.figure(figsize=(16, 10.2), dpi=120)
fig.suptitle("EVREN MOTORU v3.0.2 — ARINDIRILMIS TEK EVRENSEL DENKLEMLE 3D MOLEKUL DOGUSU (0 ELEMENT KURALI!)",
             fontsize=12.4, fontweight="bold", color="#7FDBFF", y=0.98)

atom_colors = {1: "#00FFFF", 4: "#7CFC00", 6: "#FFD700", 7: "#A78BFA", 8: "#FF4455"}
mol_panels = ["BeH2", "H2O", "NH3", "CH4"]

for idx_p, mname in enumerate(mol_panels, start=1):
    ax = fig.add_subplot(2, 3, idx_p, projection="3d")
    ax.set_facecolor("#050814")
    z_arr, out = results[mname]
    pos = out["final_pos"]
    pos_init = out["init_pos"] - np.mean(out["init_pos"], axis=0, keepdims=True)
    g = out["geometry"]; el = out["electronic"]
    ic = g["central_index"]
    for k in range(len(z_arr)):
        if k != ic:
            ax.plot([pos_init[ic, 0], pos_init[k, 0]], [pos_init[ic, 1], pos_init[k, 1]],
                    [pos_init[ic, 2], pos_init[k, 2]], ":", color="#64748B", lw=1.4, alpha=0.65)
            ax.plot([pos[ic, 0], pos[k, 0]], [pos[ic, 1], pos[k, 1]],
                    [pos[ic, 2], pos[k, 2]], "-", color="white", lw=2.8, alpha=0.95)
    for k, zq in enumerate(z_arr):
        ax.scatter(pos[k, 0], pos[k, 1], pos[k, 2], s=(260 if zq > 1 else 120),
                   color=atom_colors[int(zq)], edgecolors="white", depthshade=False, zorder=6)
    ax.set_xlim(-2.6, 2.6); ax.set_ylim(-2.6, 2.6); ax.set_zlim(-2.6, 2.6)
    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
    ax.set_title(f"{idx_p}) {mname}: θ = {g['mean_angle_deg']:.2f}° | μ = {el.dipole_debye:.2f} D", fontsize=9.8, color="#FFD700")

ax5 = fig.add_subplot(2, 3, 5)
for mname, col in zip(["H2", "BeH2", "H2O", "NH3", "CH4"], ["#38BDF8", "#7CFC00", "#FF4455", "#A78BFA", "#FFD700"]):
    gn = results[mname][1]["traj_gnorm"]
    ax5.semilogy(np.arange(len(gn)), gn, "o-", color=col, lw=2.0, ms=3.5, label=f"{mname} (Son ||F||={gn[-1]:.1e})")
ax5.set_xlabel("BFGS Geometri Adimi")
ax5.set_ylabel("Kuantum Kuvveti Normu ||∇E|| (Ha/Bohr)")
ax5.set_title("5) Analitik Kuantum Kuvvetlerinin 0'a Akisi", fontsize=9.8, color="#00FFFF")
ax5.legend(loc="upper right", fontsize=8, framealpha=0.8)

ax6 = fig.add_subplot(2, 3, 6)
labels_m = ["BeH2\n(Duz)", "H2O\n(Bukuk)", "NH3\n(Piramit)", "CH4\n(Dortyuzlu)"]
nat_angs = [benchmarks.NATURE_BENCHMARKS[f"{m}_angle_deg"].value for m in mol_panels]
sim_angs = [results[m][1]["geometry"]["mean_angle_deg"] for m in mol_panels]
x_i = np.arange(4)
ax6.bar(x_i - 0.18, nat_angs, width=0.35, color="#7CFC00", alpha=0.8, label="Gercek Doga (NIST)")
ax6.bar(x_i + 0.18, sim_angs, width=0.35, color="#00FFFF", alpha=0.9, label="v3.0.2 Evrensel Denklem (0 Ozel Kod!)")
for xi, na, sa in zip(x_i, nat_angs, sim_angs):
    ax6.text(xi + 0.18, sa + 2.5, f"{sa:.1f}°", ha="center", fontsize=8.3, fontweight="bold", color="#00FFFF")
    ax6.text(xi - 0.18, na + 2.5, f"{na:.1f}°", ha="center", fontsize=8.0, color="#7CFC00")
ax6.set_xticks(x_i); ax6.set_xticklabels(labels_m, fontsize=8.5)
ax6.set_ylim(0, 208)
ax6.set_ylabel("Denge Bag Acisi (Derece)")
ax6.set_title("6) 0 Element Kurali, 0 Aci Kodu -> 4 Farkli 3D Geometri!", fontsize=9.8, color="#7CFC00")
ax6.legend(loc="upper right", fontsize=8, framealpha=0.8)

plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig("blind_02_molecules.png", dpi=125)
print("\n[GORSEL KAYDEDILDI] -> blind_02_molecules.png")
plt.show()