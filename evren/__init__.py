"""
EVREN MOTORU v3.0 — Moduler Ab-Initio Fizik ve Hipotez Test Cekirdegi.

Mimari ilke:
  - Kural kodlama, ortami ve temel etkilesimleri ver -> fizik kendiliginden dogsun.
  - Kesin bilinen yasalar (confirmed) ile sinanan varsayimlar (hypothesis) her zaman ayridir.
  - Tum cozuculer ayni CODATA 2022 birim sistemini ve evrensel IR katmanini konusur.
"""

from evren import units, registry, ir
from evren.auditor import benchmarks

__version__ = "3.0.0-alpha.1"
__all__ = ["units", "registry", "ir", "benchmarks", "__version__"]