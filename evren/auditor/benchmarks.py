"""
DEGISMEYEN DOGA CETVELI (Nature Benchmarks) & IKI-KULVAR REZIDUEL DENETCISI.

KRITIK KURAL:
  Hicbir fizik cozucusu (backends/*) bu dosyayi ASLA import etmez!
  Bu dosya yalnizca uretilen sonuclari gercek doga (CODATA 2022 / NIST) ve bilinen
  analitik teorilerle kiyaslamak, eksik fizigi teshis etmek ve korunum yasalarini
  denetlemek icin kullanilir.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Optional


@dataclass(frozen=True)
class NatureReference:
    key: str
    description: str
    value: float
    unit: str
    source: str


# Gercek Doga Referans Cetvelleri (CODATA 2022 / NIST ASD / NIST CCCBDB)
NATURE_BENCHMARKS: dict[str, NatureReference] = {
    # --- Hassas Hidrojen Spektroskopisi ---
    "H_1s_2s_MHz":       NatureReference("H_1s_2s_MHz", "Hidrojen 1s->2s gecisi", 2_466_061_413.187035, "MHz", "CODATA 2022"),
    "H_lamb_2s_2p_MHz":  NatureReference("H_lamb_2s_2p_MHz", "Hidrojen Lamb kaymasi", 1057.845, "MHz", "CODATA 2022"),
    "H_fine_2p_MHz":     NatureReference("H_fine_2p_MHz", "Hidrojen 2p ince yapi", 10_969.042, "MHz", "CODATA 2022"),
    "H_hfs_21cm_MHz":    NatureReference("H_hfs_21cm_MHz", "Hidrojen 21 cm asiri ince yapi", 1420.4057518, "MHz", "CODATA 2022"),
    "H_2p_lifetime_ns":  NatureReference("H_2p_lifetime_ns", "Hidrojen 2p kendiliginden omru", 1.5962, "ns", "NIST"),

    # --- 1. Iyonlasma Enerjileri (Z=1..18, eV) ---
    "IE1_H_eV":  NatureReference("IE1_H_eV",  "H  1. iyonlasma enerjisi", 13.5984, "eV", "NIST ASD"),
    "IE1_He_eV": NatureReference("IE1_He_eV", "He 1. iyonlasma enerjisi", 24.5874, "eV", "NIST ASD"),
    "IE1_Li_eV": NatureReference("IE1_Li_eV", "Li 1. iyonlasma enerjisi",  5.3917, "eV", "NIST ASD"),
    "IE1_Be_eV": NatureReference("IE1_Be_eV", "Be 1. iyonlasma enerjisi",  9.3227, "eV", "NIST ASD"),
    "IE1_B_eV":  NatureReference("IE1_B_eV",  "B  1. iyonlasma enerjisi",  8.2980, "eV", "NIST ASD"),
    "IE1_C_eV":  NatureReference("IE1_C_eV",  "C  1. iyonlasma enerjisi", 11.2603, "eV", "NIST ASD"),
    "IE1_N_eV":  NatureReference("IE1_N_eV",  "N  1. iyonlasma enerjisi", 14.5341, "eV", "NIST ASD"),
    "IE1_O_eV":  NatureReference("IE1_O_eV",  "O  1. iyonlasma enerjisi", 13.6181, "eV", "NIST ASD"),
    "IE1_F_eV":  NatureReference("IE1_F_eV",  "F  1. iyonlasma enerjisi", 17.4228, "eV", "NIST ASD"),
    "IE1_Ne_eV": NatureReference("IE1_Ne_eV", "Ne 1. iyonlasma enerjisi", 21.5645, "eV", "NIST ASD"),

    # --- Molekul Geometrileri & Dipoller (Kor Dogus Cetveli!) ---
    "H2_bond_bohr":   NatureReference("H2_bond_bohr",   "H2 denge bag uzunlugu",   1.4011, "bohr", "NIST"),
    "H2_De_eV":       NatureReference("H2_De_eV",       "H2 bag enerjisi D_e",     4.747,  "eV",   "NIST"),
    "BeH2_angle_deg": NatureReference("BeH2_angle_deg", "BeH2 H-Be-H bag acisi", 180.00,   "deg",  "NIST"),
    "BeH2_dipole_D":  NatureReference("BeH2_dipole_D",  "BeH2 dipol momenti",      0.000,  "D",    "NIST"),
    "H2O_angle_deg":  NatureReference("H2O_angle_deg",  "H2O H-O-H bag acisi",   104.48,   "deg",  "NIST"),
    "H2O_bond_bohr":  NatureReference("H2O_bond_bohr",  "H2O O-H bag uzunlugu",    1.809,  "bohr", "NIST"),
    "H2O_dipole_D":   NatureReference("H2O_dipole_D",   "H2O dipol momenti",       1.855,  "D",    "NIST"),
    "NH3_angle_deg":  NatureReference("NH3_angle_deg",  "NH3 H-N-H bag acisi",   106.67,   "deg",  "NIST"),
    "NH3_dipole_D":   NatureReference("NH3_dipole_D",   "NH3 dipol momenti",       1.472,  "D",    "NIST"),
    "CH4_angle_deg":  NatureReference("CH4_angle_deg",  "CH4 H-C-H dortyuzlu aci", math.degrees(math.acos(-1.0 / 3.0)), "deg", "Geometri/NIST"),
    "CH4_dipole_D":   NatureReference("CH4_dipole_D",   "CH4 dipol momenti",       0.000,  "D",    "NIST"),

    # --- Temel Kuantum Sinirlari ---
    "CHSH_tsirelson": NatureReference("CHSH_tsirelson", "Tsirelson kuantum siniri", 2.0 * math.sqrt(2.0), "1", "Teorem"),
    "CHSH_classical": NatureReference("CHSH_classical", "Bell yerel klasik siniri", 2.0, "1", "Teorem"),
}

# Hund Kurali Kor Sinav Cetveli: Z -> gercek taban durum (2S + 1) spin katliligi
NATURE_GROUND_MULTIPLICITY: dict[int, int] = {
    1: 2, 2: 1, 3: 2, 4: 1, 5: 2, 6: 3, 7: 4, 8: 3, 9: 2, 10: 1,
    11: 2, 12: 1, 13: 2, 14: 3, 15: 4, 16: 3, 17: 2, 18: 1,
}


@dataclass(frozen=True)
class ResidualReport:
    key: str
    unit: str
    nature_value: float
    simulated_value: float
    known_theory_value: Optional[float]
    abs_err_vs_nature: float
    rel_err_vs_nature: float
    matching_digits: float
    missing_physics_gap: Optional[float]   # Doga - Bilinen Teori (veya Doga - Simulasyon)
    numerical_gap: Optional[float]         # Simulasyon - Bilinen Teori
    passed: bool

    def format_line(self) -> str:
        status = "YESIL" if self.passed else "KIRMIZI"
        base = (
            f"[{status:7s}] {self.key:18s} | Motor={self.simulated_value:12.5g} {self.unit} "
            f"| Doga={self.nature_value:12.5g} | Sapma={self.rel_err_vs_nature:.2e} "
            f"({self.matching_digits:4.1f} bas.)"
        )
        if self.known_theory_value is not None:
            base += f" | Sayisal Fark={self.numerical_gap:+.3g} | Eksik Fizik={self.missing_physics_gap:+.3g}"
        return base


def compare_with_nature(
    key: str,
    simulated_value: float,
    rel_tol: float = 0.05,
    abs_tol: float = 1e-6,
    known_theory_value: Optional[float] = None,
) -> ResidualReport:
    """
    Iki-Kulvar Karsilastirma:
      1) Motorun kendi buldugu deger vs Gercek Doga (CODATA/NIST)
      2) Opsiyonel olarak bilinen teori (orn. HF limiti) verilirse:
         sayisal hata ile 'eksik fizik boslugunu' birbirinden ayirir!
    """
    if key not in NATURE_BENCHMARKS:
        raise KeyError(f"Doğa cetvelinde bulunamayan anahtar: '{key}'")
    ref = NATURE_BENCHMARKS[key]
    abs_err = abs(simulated_value - ref.value)
    denom = abs(ref.value)
    if denom > 1e-12:
        rel_err = abs_err / denom
        passed = rel_err <= rel_tol
    else:
        rel_err = abs_err
        passed = abs_err <= abs_tol

    digits = -math.log10(max(rel_err, 1e-16))
    num_gap = (simulated_value - known_theory_value) if known_theory_value is not None else None
    phys_gap = (ref.value - known_theory_value) if known_theory_value is not None else (ref.value - simulated_value)

    return ResidualReport(
        key=key,
        unit=ref.unit,
        nature_value=ref.value,
        simulated_value=simulated_value,
        known_theory_value=known_theory_value,
        abs_err_vs_nature=abs_err,
        rel_err_vs_nature=rel_err,
        matching_digits=digits,
        missing_physics_gap=phys_gap,
        numerical_gap=num_gap,
        passed=passed,
    )


def check_invariants(
    unitarity_err: Optional[float] = None,
    no_signaling_err: Optional[float] = None,
    energy_drift_rel: Optional[float] = None,
    unitarity_tol: float = 1e-11,
    no_signaling_tol: float = 1e-12,
    energy_tol: float = 1e-5,
) -> dict[str, bool]:
    """Temel fiziksel korunum ve nedensellik sinirlarini otomatik denetler."""
    results: dict[str, bool] = {}
    if unitarity_err is not None:
        results["unitarity"] = abs(unitarity_err) <= unitarity_tol
    if no_signaling_err is not None:
        results["no_signaling"] = abs(no_signaling_err) <= no_signaling_tol
    if energy_drift_rel is not None:
        results["energy_conservation"] = abs(energy_drift_rel) <= energy_tol
    return results