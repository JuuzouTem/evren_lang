"""
CODATA 2022 Evrensel Fizik Sabitleri ve Tek Tip Birim Donusum Motoru.

Ic hesaplamalarda kanonik birim sistemi: Atomik Birimler (hbar = m_e = e = 4*pi*eps_0 = 1).
Tum turetilmis birimler (Bohr, Hartree, zaman, dipol, G_au) kesin temel SI sabitlerinden
cebirsel olarak hesaplanir -> 0 dahili tutarsizlik!
"""

from __future__ import annotations
import math

# ==============================================================================
# 1. TEMEL SI / CODATA 2022 SABITLERI
# ==============================================================================
C_SI: float = 299_792_458.0                  # Isik hizi [m/s] (kesin)
H_SI: float = 6.626_070_15e-34               # Planck sabiti [J*s] (kesin)
HBAR_SI: float = H_SI / (2.0 * math.pi)      # Indirgenmis Planck [J*s]
E_SI: float = 1.602_176_634e-19              # Temel elektrik yuku [C] (kesin)
K_B_SI: float = 1.380_649e-23                # Boltzmann sabiti [J/K] (kesin)

INV_ALPHA: float = 137.035_999_177           # 1 / alpha (CODATA 2022)
ALPHA: float = 1.0 / INV_ALPHA               # Ince yapi sabiti
M_E_SI: float = 9.109_383_7139e-31           # Elektron kutlesi [kg] (CODATA 2022)
M_P_OVER_M_E: float = 1836.152_673_426       # m_p / m_e (CODATA 2022)
M_N_OVER_M_E: float = 1838.683_661_57        # m_n / m_e (CODATA 2022)
AMU_OVER_M_E: float = 1822.888_486_217       # 1 Dalton (u) / m_e (CODATA 2022)
G_SI: float = 6.674_30e-11                   # Newton kutlecekim sabiti [m^3/(kg*s^2)]
G_PROTON: float = 5.585_694_6893             # Proton g-faktoru (CODATA 2022)
R_PROTON_FM: float = 0.840_75                # Proton yuk yaricapi [fm] (CODATA 2022)

# ==============================================================================
# 2. CEBIRSEL OLARAK TURETILMIS ATOMIK BIRIMLER (0 YUVARLAMA KAYMASI)
# ==============================================================================
C_AU: float = INV_ALPHA                      # Atomik birimde isik hizi (c = 1/alpha)
MC2_AU: float = C_AU ** 2                    # Elektron durgun enerjisi [Ha]
MU_H_AU: float = 1.0 / (1.0 + 1.0 / M_P_OVER_M_E)  # Hidrojen indirgenmis kutlesi [m_e]

BOHR_M: float = HBAR_SI / (M_E_SI * C_SI * ALPHA)          # 1 Bohr [m]
BOHR_ANG: float = BOHR_M * 1e10                             # 1 Bohr [Angstrom]
BOHR_NM: float = BOHR_M * 1e9                               # 1 Bohr [nm]
BOHR_PM: float = BOHR_M * 1e12                              # 1 Bohr [pm]
BOHR_FM: float = BOHR_M * 1e15                              # 1 Bohr [fm]

HARTREE_J: float = M_E_SI * ((C_SI * ALPHA) ** 2)           # 1 Hartree [J]
HARTREE_EV: float = HARTREE_J / E_SI                        # 1 Hartree [eV]
HARTREE_HZ: float = HARTREE_J / H_SI                        # 1 Hartree [Hz]
HARTREE_MHZ: float = HARTREE_HZ * 1e-6                      # 1 Hartree [MHz]
M_E_MEV: float = (M_E_SI * (C_SI ** 2)) / (E_SI * 1e6)      # Elektron kutlesi [MeV/c^2]

AU_TIME_S: float = HBAR_SI / HARTREE_J                      # 1 atomik zaman [s]
AU_TIME_FS: float = AU_TIME_S * 1e15                        # 1 atomik zaman [fs]
AU_TIME_AS: float = AU_TIME_S * 1e18                        # 1 atomik zaman [as]
AU_TIME_NS: float = AU_TIME_S * 1e9                         # 1 atomik zaman [ns]

# 1 Debye = 1e-21 / c [C*m]
AU_DIPOLE_DEBYE: float = E_SI * BOHR_M * C_SI * 1e21        # 1 e*a0 -> Debye

# Atomik birimde Newton kutlecekim sabiti: F_grav(e,e) / F_elec(e,e) ~ 2.4006e-43
G_AU: float = G_SI * (M_E_SI ** 2) / (HARTREE_J * BOHR_M)

# ==============================================================================
# 3. TEK TIP BIRIM DONUSUM TABLOSU (to_au / from_au)
# ==============================================================================
_UNIT_TO_AU: dict[str, tuple[str, float]] = {
    # Uzunluk -> Bohr
    "bohr":     ("length", 1.0),
    "m":        ("length", 1.0 / BOHR_M),
    "nm":       ("length", 1.0 / BOHR_NM),
    "angstrom": ("length", 1.0 / BOHR_ANG),
    "ang":      ("length", 1.0 / BOHR_ANG),
    "pm":       ("length", 1.0 / BOHR_PM),
    "fm":       ("length", 1.0 / BOHR_FM),
    "cm":       ("length", 1.0 / (BOHR_M * 1e2)),
    "mm":       ("length", 1.0 / (BOHR_M * 1e3)),
    "um":       ("length", 1.0 / (BOHR_M * 1e6)),
    # Enerji -> Hartree
    "ha":       ("energy", 1.0),
    "hartree":  ("energy", 1.0),
    "ev":       ("energy", 1.0 / HARTREE_EV),
    "kev":      ("energy", 1e3 / HARTREE_EV),
    "mev":      ("energy", 1e6 / HARTREE_EV),
    "gev":      ("energy", 1e9 / HARTREE_EV),
    "j":        ("energy", 1.0 / HARTREE_J),
    "hz":       ("energy", 1.0 / HARTREE_HZ),
    "mhz":      ("energy", 1.0 / HARTREE_MHZ),
    # Kutle -> m_e
    "me":       ("mass", 1.0),
    "amu":      ("mass", AMU_OVER_M_E),
    "u":        ("mass", AMU_OVER_M_E),
    "kg":       ("mass", 1.0 / M_E_SI),
    "mev_c2":   ("mass", 1.0 / M_E_MEV),
    # Zaman -> atomik zaman (hbar / E_h)
    "au_t":     ("time", 1.0),
    "s":        ("time", 1.0 / AU_TIME_S),
    "ns":       ("time", 1.0 / AU_TIME_NS),
    "ps":       ("time", 1e-12 / AU_TIME_S),
    "fs":       ("time", 1.0 / AU_TIME_FS),
    "as":       ("time", 1.0 / AU_TIME_AS),
    # Dipol -> e * a0
    "au_d":     ("dipole", 1.0),
    "debye":    ("dipole", 1.0 / AU_DIPOLE_DEBYE),
    "d":        ("dipole", 1.0 / AU_DIPOLE_DEBYE),
    # Aci -> radyan
    "rad":      ("angle", 1.0),
    "deg":      ("angle", math.pi / 180.0),
}


def unit_dimension(unit: str) -> str:
    """Birimin fiziksel boyutunu ('length', 'energy', 'mass', ...) dondurur."""
    key = unit.strip().lower()
    if key not in _UNIT_TO_AU:
        raise ValueError(f"Bilinmeyen birim: '{unit}'. Desteklenenler: {sorted(_UNIT_TO_AU)}")
    return _UNIT_TO_AU[key][0]


def to_au(value: float, unit: str) -> float:
    """Verilen fiziksel buyuklugu atomik birimlere cevirir."""
    key = unit.strip().lower()
    if key not in _UNIT_TO_AU:
        raise ValueError(f"Bilinmeyen birim: '{unit}'")
    return float(value) * _UNIT_TO_AU[key][1]


def from_au(value_au: float, unit: str) -> float:
    """Atomik birimdeki bir buyuklugu istenen birime cevirir."""
    key = unit.strip().lower()
    if key not in _UNIT_TO_AU:
        raise ValueError(f"Bilinmeyen birim: '{unit}'")
    return float(value_au) / _UNIT_TO_AU[key][1]


def convert(value: float, from_unit: str, to_unit: str) -> float:
    """Ayni fiziksel boyuta sahip iki birim arasinda donusum yapar."""
    d1, d2 = unit_dimension(from_unit), unit_dimension(to_unit)
    if d1 != d2:
        raise TypeError(f"Boyut uyumsuzlugu: '{from_unit}' ({d1}) -> '{to_unit}' ({d2})")
    return from_au(to_au(value, from_unit), to_unit)