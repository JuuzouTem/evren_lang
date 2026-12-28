"""
Parcacik Kayitcisi (Particle Registry):
  - 17 Standart Model temel parcacigi (kesin: status='confirmed')
  - Otomatik CPT antimadde ureticisi (0=antimadde, 1=madde ikiligi)
  - Spin-Istatistik teoreminden otomatik fermiyon/bozon tespiti
  - Hipotez parcaciklari (Graviton, Karanlik Madde, 5. Kuvvet: status='hypothesis')
  - Kompozit cekirdek ureticisi (Z=1..18 kesin nukleer kutlelerle)
"""

from __future__ import annotations
from dataclasses import dataclass, replace
from typing import Literal, Optional
from evren import units

FamilyType = Literal[
    "quark", "lepton", "gauge_boson", "scalar_boson", "composite", "hypothesis"
]
StatusType = Literal["confirmed", "hypothesis"]
StatisticsType = Literal["fermion", "boson"]


@dataclass(frozen=True)
class ParticleSpecies:
    symbol: str
    name: str
    family: FamilyType
    status: StatusType
    charge_thirds: int                  # Kesin tamsayi: 1/3 elektrik yuku birimi (u:+2, d:-1, e:-3)
    spin_half_units: int                # Kesin tamsayi: hbar/2 birimi (s=0->0, 1/2->1, 1->2, 2->4)
    mass_mev: float                     # Kutle [MeV/c^2]
    mass_au_exact: Optional[float] = None  # CODATA yuksek hassasiyetli m/m_e orani (varsa)
    is_antimatter: bool = False         # False -> Madde (1), True -> Antimadde (0)
    self_conjugate: bool = False        # Kendi antiparcacigi mi? (gamma, Z0, H0, g, G)
    color_capable: bool = False         # Guclu (QCD) renk yuku tasir mi?
    weak_capable: bool = False          # Zayif etkilesime girer mi?
    em_capable: bool = False            # Elektromanyetik etkilesime girer mi?
    gravity_capable: bool = True        # Enerji-momentum -> kutlecekim etkilesimi
    generation: Optional[int] = None    # Fermiyon nesli (1, 2, 3)
    atomic_number: Optional[int] = None # Cekirdek ise Z
    mass_number: Optional[int] = None   # Cekirdek ise A
    charge_radius_fm: Optional[float] = None  # Sonlu yuk yaricapi [fm]

    @property
    def matter_bit(self) -> int:
        """Manifestodaki 1=Madde, 0=Antimadde ikili karsiligi."""
        return 0 if self.is_antimatter else 1

    @property
    def charge_au(self) -> float:
        return self.charge_thirds / 3.0

    @property
    def spin(self) -> float:
        return self.spin_half_units / 2.0

    @property
    def statistics(self) -> StatisticsType:
        """Spin-Istatistik Teoremi: Yarim tamsayi spin = Fermiyon, tamsayi = Bozon."""
        return "fermion" if (self.spin_half_units % 2 == 1) else "boson"

    @property
    def mass_au(self) -> float:
        if self.mass_au_exact is not None:
            return self.mass_au_exact
        return self.mass_mev / units.M_E_MEV

    def antiparticle(self) -> ParticleSpecies:
        """CPT donusumuyle kesin antiparcacigi uretir (involusyon: anti(anti(p)) == p)."""
        if self.self_conjugate:
            return self

        sym = self.symbol
        if sym.endswith("+"):
            new_sym = sym[:-1] + "-"
        elif sym.endswith("-"):
            new_sym = sym[:-1] + "+"
        elif sym.endswith("_bar"):
            new_sym = sym[:-4]
        else:
            new_sym = sym + "_bar"

        if self.is_antimatter:
            new_name = self.name.removeprefix("Anti-")
        else:
            new_name = f"Anti-{self.name}"

        return replace(
            self,
            symbol=new_sym,
            name=new_name,
            charge_thirds=-self.charge_thirds,
            is_antimatter=not self.is_antimatter,
        )


# ==============================================================================
# 1. STANDART MODEL (17 KESIN TEMEL PARCACIK)
# ==============================================================================
SM_CATALOG: dict[str, ParticleSpecies] = {
    # --- KUARKLAR (6) ---
    "u": ParticleSpecies(
        "u", "Yukari Kuark", "quark", "confirmed", +2, 1, 2.2,
        color_capable=True, weak_capable=True, em_capable=True, generation=1
    ),
    "d": ParticleSpecies(
        "d", "Asagi Kuark", "quark", "confirmed", -1, 1, 4.7,
        color_capable=True, weak_capable=True, em_capable=True, generation=1
    ),
    "c": ParticleSpecies(
        "c", "Tilsim Kuark", "quark", "confirmed", +2, 1, 1280.0,
        color_capable=True, weak_capable=True, em_capable=True, generation=2
    ),
    "s": ParticleSpecies(
        "s", "Garip Kuark", "quark", "confirmed", -1, 1, 96.0,
        color_capable=True, weak_capable=True, em_capable=True, generation=2
    ),
    "t": ParticleSpecies(
        "t", "Ust Kuark", "quark", "confirmed", +2, 1, 173100.0,
        color_capable=True, weak_capable=True, em_capable=True, generation=3
    ),
    "b": ParticleSpecies(
        "b", "Alt Kuark", "quark", "confirmed", -1, 1, 4180.0,
        color_capable=True, weak_capable=True, em_capable=True, generation=3
    ),
    # --- LEPTONLAR (6) ---
    "e-": ParticleSpecies(
        "e-", "Elektron", "lepton", "confirmed", -3, 1, units.M_E_MEV,
        mass_au_exact=1.0, weak_capable=True, em_capable=True, generation=1
    ),
    "mu-": ParticleSpecies(
        "mu-", "Muon", "lepton", "confirmed", -3, 1, 105.6583755,
        mass_au_exact=206.7682827, weak_capable=True, em_capable=True, generation=2
    ),
    "tau-": ParticleSpecies(
        "tau-", "Tau", "lepton", "confirmed", -3, 1, 1776.86,
        weak_capable=True, em_capable=True, generation=3
    ),
    "nu_e": ParticleSpecies(
        "nu_e", "Elektron Notrinosu", "lepton", "confirmed", 0, 1, 1e-6,
        weak_capable=True, em_capable=False, generation=1
    ),
    "nu_mu": ParticleSpecies(
        "nu_mu", "Muon Notrinosu", "lepton", "confirmed", 0, 1, 1e-6,
        weak_capable=True, em_capable=False, generation=2
    ),
    "nu_tau": ParticleSpecies(
        "nu_tau", "Tau Notrinosu", "lepton", "confirmed", 0, 1, 1e-6,
        weak_capable=True, em_capable=False, generation=3
    ),
    # --- AYAR BOZONLARI (4) ---
    "g": ParticleSpecies(
        "g", "Gluon", "gauge_boson", "confirmed", 0, 2, 0.0, mass_au_exact=0.0,
        self_conjugate=True, color_capable=True, weak_capable=False, em_capable=False
    ),
    "gamma": ParticleSpecies(
        "gamma", "Foton", "gauge_boson", "confirmed", 0, 2, 0.0, mass_au_exact=0.0,
        self_conjugate=True, color_capable=False, weak_capable=False, em_capable=True
    ),
    "Z0": ParticleSpecies(
        "Z0", "Z Bozonu", "gauge_boson", "confirmed", 0, 2, 91187.6,
        self_conjugate=True, color_capable=False, weak_capable=True, em_capable=False
    ),
    "W+": ParticleSpecies(
        "W+", "W Bozonu", "gauge_boson", "confirmed", +3, 2, 80377.0,
        self_conjugate=False, color_capable=False, weak_capable=True, em_capable=True
    ),
    # --- SKALER BOZON (1) ---
    "H0": ParticleSpecies(
        "H0", "Higgs Bozonu", "scalar_boson", "confirmed", 0, 0, 125250.0,
        self_conjugate=True, color_capable=False, weak_capable=True, em_capable=False
    ),
}

# ==============================================================================
# 2. KOMPOZIT NUKLEONLAR VE CEKIRDEK URETICISI (H -> Ar)
# ==============================================================================
PROTON = ParticleSpecies(
    "p+", "Proton (uud)", "composite", "confirmed", +3, 1,
    units.M_P_OVER_M_E * units.M_E_MEV,
    mass_au_exact=units.M_P_OVER_M_E,
    color_capable=False, weak_capable=True, em_capable=True,
    atomic_number=1, mass_number=1, charge_radius_fm=units.R_PROTON_FM,
)

NEUTRON = ParticleSpecies(
    "n0", "Notron (udd)", "composite", "confirmed", 0, 1,
    units.M_N_OVER_M_E * units.M_E_MEV,
    mass_au_exact=units.M_N_OVER_M_E,
    color_capable=False, weak_capable=True, em_capable=False,
    atomic_number=0, mass_number=1,
)

# Z: (Sembol, Ad, Baskin A, Ciplak Cekirdek Kutlesi [amu])
_NUCLEUS_TABLE: dict[int, tuple[str, str, int, float]] = {
    1:  ("H",  "Hidrojen",  1,  1.007276466621),
    2:  ("He", "Helyum",    4,  4.001506179127),
    3:  ("Li", "Lityum",    7,  7.014357915),
    4:  ("Be", "Berilyum",  9,  9.009988743),
    5:  ("B",  "Bor",      11, 11.00656245),
    6:  ("C",  "Karbon",   12, 11.99670852),
    7:  ("N",  "Azot",     14, 13.99923401),
    8:  ("O",  "Oksijen",  16, 15.99052598),
    9:  ("F",  "Flor",     19, 18.99346786),
    10: ("Ne", "Neon",     20, 19.98695443),
    11: ("Na", "Sodyum",   23, 22.98373082),
    12: ("Mg", "Magnezyum",24, 23.97845873),
    13: ("Al", "Aluminyum",27, 26.97440610),
    14: ("Si", "Silisyum", 28, 27.96924989),
    15: ("P",  "Fosfor",   31, 30.96553263),
    16: ("S",  "Kukurt",   32, 31.96329346),
    17: ("Cl", "Klor",     35, 34.95952840),
    18: ("Ar", "Argon",    40, 39.95250920),
}


def make_nucleus(Z: int, A: Optional[int] = None) -> ParticleSpecies:
    """Atom numarasi Z olan ciplak atom cekirdegini kesin nukleer kutlesiyle uretir."""
    if Z < 1:
        raise ValueError(f"Atom numarasi Z >= 1 olmalidir (verilen: {Z})")
    if Z == 1 and (A is None or A == 1):
        return PROTON
    if Z in _NUCLEUS_TABLE and (A is None or A == _NUCLEUS_TABLE[Z][2]):
        sym, name, A_def, mass_amu = _NUCLEUS_TABLE[Z]
        mass_au = mass_amu * units.AMU_OVER_M_E
    else:
        sym = _NUCLEUS_TABLE[Z][0] if Z in _NUCLEUS_TABLE else f"Z{Z}"
        name = _NUCLEUS_TABLE[Z][1] if Z in _NUCLEUS_TABLE else f"Cekirdek-{Z}"
        A_def = A if A is not None else 2 * Z
        mass_au = (Z * units.M_P_OVER_M_E) + ((A_def - Z) * units.M_N_OVER_M_E)

    return ParticleSpecies(
        symbol=f"{sym}({Z}+)",
        name=f"{name} Cekirdegi",
        family="composite",
        status="confirmed",
        charge_thirds=3 * Z,
        spin_half_units=1 if (A_def % 2 == 1) else 0,
        mass_mev=mass_au * units.M_E_MEV,
        mass_au_exact=mass_au,
        color_capable=False,
        weak_capable=True,
        em_capable=True,
        atomic_number=Z,
        mass_number=A_def,
    )


# ==============================================================================
# 3. HIPOTEZ PARCACIK YUVALARI (GRAVITON, KARANLIK MADDE, 5. KUVVET)
# ==============================================================================
def make_graviton() -> ParticleSpecies:
    """Spin-2 kutlesiz Graviton hipotez parcacigi (etkin alan teorisi kabul)."""
    return ParticleSpecies(
        symbol="G", name="Graviton (Hipotez)", family="hypothesis", status="hypothesis",
        charge_thirds=0, spin_half_units=4, mass_mev=0.0, mass_au_exact=0.0,
        self_conjugate=True, color_capable=False, weak_capable=False,
        em_capable=False, gravity_capable=True,
    )


def make_dark_matter(
    mass_mev: float = 50_000.0,
    spin_half_units: int = 1,
    self_conjugate: bool = False,
) -> ParticleSpecies:
    """Serbest parametreli Karanlik Madde hipotez parcacigi (EM=0, Renk=0, Sadece Kutlecekim)."""
    return ParticleSpecies(
        symbol="DM", name="Karanlik Madde (Hipotez)", family="hypothesis", status="hypothesis",
        charge_thirds=0, spin_half_units=spin_half_units, mass_mev=mass_mev,
        self_conjugate=self_conjugate, color_capable=False, weak_capable=False,
        em_capable=False, gravity_capable=True,
    )


def make_fifth_force_boson(mass_mev: float = 17.0, spin_half_units: int = 2) -> ParticleSpecies:
    """Yeni fizik taramasi icin Yukawa / Karanlik Foton tasiyici bozon hipotezi."""
    return ParticleSpecies(
        symbol="X", name="5. Kuvvet Bozonu (Hipotez)", family="hypothesis", status="hypothesis",
        charge_thirds=0, spin_half_units=spin_half_units, mass_mev=mass_mev,
        self_conjugate=True, color_capable=False, weak_capable=False,
        em_capable=False, gravity_capable=True,
    )


def get_particle(symbol: str) -> ParticleSpecies:
    """Sembolden Standart Model, nukleon veya otomatik antimadde parcacigini dondurur."""
    if symbol in SM_CATALOG:
        return SM_CATALOG[symbol]
    if symbol == "p+":
        return PROTON
    if symbol == "n0":
        return NEUTRON
    # Antimadde sorgusu kontrolu (orn: 'e+', 'W-', 'u_bar', 'p-')
    for base in (*SM_CATALOG.values(), PROTON, NEUTRON):
        anti = base.antiparticle()
        if anti.symbol == symbol:
            return anti
    raise KeyError(f"Kayitli parcacik bulunamadi: '{symbol}'")