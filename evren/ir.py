"""
Evrensel Ara Dil (IR - Intermediate Representation) — v2.0 (Sinirsiz Uzay Boyutu + Serbest Ifadeler).
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Literal, Optional
import numpy as np
from evren.registry import ParticleSpecies

TopologyType = Literal["open", "periodic", "radial_spectral", "discrete_graph"]
BoundaryType = Literal["none", "periodic", "absorbing"]
SpinModeType = Literal["auto", "up", "down", "unpolarized"]
EvolutionModeType = Literal[
    "ground_state", "relax_geometry", "real_time", "spectral_eigenstates", "molecular_dynamics"
]
CorrelationType = Literal["none", "hf", "mp2", "ci_exact"]
BackendType = Literal["manybody_gto", "wave_fft", "spectral_1d", "quantum_net"]

ALLOWED_LAWS = {
    "kinetic_schrodinger",
    "kinetic_dirac_4c",
    "coulomb_exact",
    "coulomb_screened",
    "qed_uehling",
    "qed_pauli_g2",
    "finite_nucleus",
    "quantized_photon_modes",
    "spin_bath",
    "potential_expr",
    "kinetic_expr",
    "nonlinear_expr",
}


@dataclass(frozen=True)
class SpaceSpec:
    dimensions: int = 3   # 1D, 2D, 3D, 4D, 5D... sinirsiz uzay boyutu!
    topology: TopologyType = "open"
    grid_shape: Optional[tuple[int, ...]] = None
    box_size_au: Optional[tuple[float, ...]] = None
    boundary: BoundaryType = "none"

    def validate(self) -> None:
        if self.dimensions < 1:
            raise ValueError(f"Uzay boyutu >= 1 olmali: {self.dimensions}")
        if self.grid_shape is not None and len(self.grid_shape) != self.dimensions:
            raise ValueError(
                f"grid_shape boyutu ({len(self.grid_shape)}) uzay boyutuyla ({self.dimensions}) uyusmuyor."
            )
        if self.box_size_au is not None:
            if len(self.box_size_au) != self.dimensions:
                raise ValueError("box_size_au boyutu uzay boyutuyla uyusmuyor.")
            if any(L <= 0.0 for L in self.box_size_au):
                raise ValueError("Tum kutu uzunluklari pozitif olmalidir.")


@dataclass
class EntityPlacement:
    species: ParticleSpecies
    count: int = 1
    positions_au: Optional[np.ndarray] = None
    velocities_au: Optional[np.ndarray] = None
    spin_mode: SpinModeType = "auto"
    initial_state: str = "auto"
    state_params: dict[str, Any] = field(default_factory=dict)
    fixed: bool = False

    def __post_init__(self) -> None:
        if self.positions_au is not None:
            self.positions_au = np.asarray(self.positions_au, dtype=np.float64)
            if self.positions_au.ndim == 1:
                self.positions_au = self.positions_au[None, :]
        if self.velocities_au is not None:
            self.velocities_au = np.asarray(self.velocities_au, dtype=np.float64)
            if self.velocities_au.ndim == 1:
                self.velocities_au = self.velocities_au[None, :]


@dataclass(frozen=True)
class LawSpec:
    kind: str
    params: dict[str, Any] = field(default_factory=dict)
    status: Literal["confirmed"] = "confirmed"

    def validate(self) -> None:
        if self.kind not in ALLOWED_LAWS:
            raise ValueError(f"Tanimsiz temel yasa: '{self.kind}'. Izin verilenler: {sorted(ALLOWED_LAWS)}")


@dataclass(frozen=True)
class HypothesisLawSpec:
    name: str
    coupling: float = 1.0
    params: dict[str, Any] = field(default_factory=dict)
    status: Literal["hypothesis"] = "hypothesis"


@dataclass(frozen=True)
class ProbeSpec:
    kind: str
    non_invasive: bool = True
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SweepSpec:
    var_name: str
    start_au: float
    end_au: float
    steps: int
    scale: Literal["lin", "log"] = "lin"
    display_unit: str = ""
    start_display: float = 0.0
    end_display: float = 0.0


@dataclass(frozen=True)
class EvolutionSpec:
    mode: EvolutionModeType = "ground_state"
    dt_au: Optional[float] = None
    steps: int = 1
    correlation: CorrelationType = "hf"
    tol: float = 1e-8
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class Experiment:
    name: str
    space: SpaceSpec
    entities: list[EntityPlacement]
    laws: list[LawSpec]
    evolution: EvolutionSpec = field(default_factory=EvolutionSpec)
    hypotheses: list[HypothesisLawSpec] = field(default_factory=list)
    probes: list[ProbeSpec] = field(default_factory=list)
    backend_override: Optional[BackendType] = None
    verify_invariants: dict[str, float] = field(
        default_factory=lambda: {"unitarity_tol": 1e-11, "no_signaling_tol": 1e-12}
    )
    env_vars: dict[str, float] = field(default_factory=dict)
    sweep: Optional[SweepSpec] = None
    plot_path: Optional[str] = None

    @property
    def has_hypotheses(self) -> bool:
        return bool(self.hypotheses) or any(e.species.status == "hypothesis" for e in self.entities)

    @property
    def total_charge_thirds(self) -> int:
        return sum(e.count * e.species.charge_thirds for e in self.entities)

    @property
    def total_charge_au(self) -> float:
        return self.total_charge_thirds / 3.0

    def validate(self) -> None:
        self.space.validate()
        if not self.entities:
            raise ValueError("Deneyde en az bir varlik (parcacik/alan) bulunmalidir.")
        if not self.laws:
            raise ValueError("Deneyde en az bir temel yasa (LawSpec) bulunmalidir.")

        law_kinds = {law.kind for law in self.laws}
        for law in self.laws:
            law.validate()

        if "kinetic_schrodinger" in law_kinds and "kinetic_dirac_4c" in law_kinds:
            raise ValueError(
                "Cakisan kinetik yasalar: 'kinetic_schrodinger' ve 'kinetic_dirac_4c' ayni anda secilemez."
            )

        for ent in self.entities:
            if ent.count < 1:
                raise ValueError(f"Parcacik sayisi >= 1 olmali: {ent.species.symbol} (count={ent.count})")
            # radial_spectral topolojisinde cekirdek her zaman merkezde (0,) olabilir
            if ent.positions_au is not None and self.space.topology != "radial_spectral":
                if ent.positions_au.shape != (ent.count, self.space.dimensions):
                    raise ValueError(
                        f"{ent.species.symbol} konum matrisi sekli {ent.positions_au.shape}, "
                        f"beklenen ({ent.count}, {self.space.dimensions})."
                    )
            if ent.velocities_au is not None:
                if ent.velocities_au.shape != (ent.count, self.space.dimensions):
                    raise ValueError(
                        f"{ent.species.symbol} hiz matrisi sekli {ent.velocities_au.shape}, "
                        f"beklenen ({ent.count}, {self.space.dimensions})."
                    )

        if self.evolution.mode in ("real_time", "molecular_dynamics"):
            if self.evolution.dt_au is None or self.evolution.dt_au <= 0.0:
                raise ValueError(f"'{self.evolution.mode}' modu icin pozitif dt_au zorunludur.")

    def select_backend(self) -> BackendType:
        self.validate()
        if self.backend_override is not None:
            return self.backend_override
        if self.space.topology == "discrete_graph":
            return "quantum_net"
        if self.space.topology == "radial_spectral":
            return "spectral_1d"
        if self.space.grid_shape is not None:
            return "wave_fft"
        if self.space.dimensions == 3 and self.space.topology == "open":
            return "manybody_gto"
        raise ValueError("Bu deney tanimi icin otomatik backend secilemedi; backend_override belirtin.")

    def summary(self) -> str:
        backend = self.select_backend()
        lines = [
            f"=== EVREN DENEYI: {self.name} ===",
            f"  Uzay      : {self.space.dimensions}D | Topoloji={self.space.topology} | Izgara={self.space.grid_shape}",
            f"  Backend   : {backend} | Evrim={self.evolution.mode} (korelasyon={self.evolution.correlation})",
            f"  Net Yuk   : {self.total_charge_au:+.3f} e | Hipotez Aktif={self.has_hypotheses}",
            "  Varliklar : " + ", ".join(
                f"{e.count}x {e.species.symbol}[spin={e.spin_mode}]" for e in self.entities
            ),
            "  Yasalar   : " + ", ".join(law.kind for law in self.laws),
        ]
        if self.hypotheses:
            lines.append("  Hipotezler: " + ", ".join(
                f"{h.name}({h.params.get('expr', f'g={h.coupling:.3e}')})" for h in self.hypotheses
            ))
        if self.sweep is not None:
            lines.append(
                f"  Tarama    : {self.sweep.var_name} = {self.sweep.start_display:g}..{self.sweep.end_display:g} "
                f"{self.sweep.display_unit} ({self.sweep.steps} adim, {self.sweep.scale})"
            )
        return "\n".join(lines)