"""
FAZ 4: OTOMATIK IKI-KULVAR HIPOTEZ, DOLANIKLIK, SWEEP & DOGA DENETCISI.
"""

from __future__ import annotations
from dataclasses import dataclass, field, replace
import time
import numpy as np

from evren import engine, ir, units
from evren.auditor import benchmarks


@dataclass
class AuditReport:
    experiment_name: str
    backend: str
    elapsed_s: float
    result: dict
    control_result: dict | None = None
    invariants: dict[str, bool] = field(default_factory=dict)
    nature_checks: list[benchmarks.ResidualReport] = field(default_factory=list)
    hypothesis_findings: list[str] = field(default_factory=list)
    hypothesis_falsified: bool = False
    sweep_rows: list[dict] = field(default_factory=list)

    @property
    def all_passed(self) -> bool:
        inv_ok = all(self.invariants.values()) if self.invariants else True
        nat_ok = all(r.passed for r in self.nature_checks) if self.nature_checks else True
        return inv_ok and nat_ok

    def format_report(self) -> str:
        lines = [
            "=" * 86,
            f"EVREN DENETIM KARNESI: {self.experiment_name}  [Backend: {self.backend} | {self.elapsed_s:.2f} sn]",
            "=" * 86,
        ]
        if self.invariants:
            inv_str = " | ".join(f"{k}={'YESIL' if v else 'KIRMIZI'}" for k, v in self.invariants.items())
            lines.append(f"  Korunum Yasalari : {inv_str}")
        for rep in self.nature_checks:
            lines.append("  " + rep.format_line())
        if self.sweep_rows:
            lines.append("  --- OTOMATIK PARAMETRE TARAMASI (SWEEP) ---")
            for r in self.sweep_rows:
                mv = r.get("metric_val", float("nan")); mn = r.get("metric_name", "deger")
                mv_s = f"{mv:.4g}" if np.isfinite(mv) else "SONSUZ (0 bagli durum)"
                lines.append(f"  * {r['var_disp']:9.4g} -> {mn} = {mv_s:22s} | {r.get('extra', '')}")
        elif self.hypothesis_findings:
            lines.append("  --- HIPOTEZ A/B KARSILASTIRMA (HIPOTEZ ACIK vs KAPALI KONTROL) ---")
            for msg in self.hypothesis_findings:
                lines.append(f"  * {msg}")
        if self.hypothesis_falsified:
            verdict = "HIPOTEZ CODATA DOGA CETVELI ILE ELENDI! (Korunumlar YESIL)"
        elif self.all_passed:
            verdict = "TUM DENETIMLER GECTI (YESIL)"
        else:
            verdict = "UYARI / RED (KIRMIZI)"
        lines.append(f"  NIHAI KARAR      : {verdict}")
        lines.append("=" * 86)
        return "\n".join(lines)


def _extract_metric_for_benchmark(key: str, res: dict) -> float | None:
    if "geometry" in res:
        g = res["geometry"]
        if key.endswith("_angle_deg"): return float(g["mean_angle_deg"])
        if key.endswith("_bond_bohr"): return float(g["mean_bond_bohr"])
    if "electronic" in res and key.endswith("_dipole_D"):
        return float(res["electronic"].dipole_debye)
    if key == "H_1s_2s_MHz" and "bound_evals_ha" in res and len(res["bound_evals_ha"]) >= 2:
        ev = res["bound_evals_ha"]
        return float((ev[1] - ev[0]) * units.HARTREE_MHZ)
    return None


def run_and_audit(exp: ir.Experiment, run_hypothesis_control: bool = True) -> AuditReport:
    t0 = time.time()
    res = engine.run(exp)
    backend = res["backend"]

    inv: dict[str, bool] = {}
    u_tol = exp.verify_invariants.get("unitarity_tol", 1e-11)
    if "norm_err" in res: inv["unitarity"] = bool(res["norm_err"] <= u_tol)
    if "Q_tot_err" in res: inv["charge_conservation"] = bool(res["Q_tot_err"] <= 1e-12)
    if "newton3_err" in res: inv["newton_3rd_law"] = bool(res["newton3_err"] <= 1e-10)

    checks: list[benchmarks.ResidualReport] = []
    for pr in exp.probes:
        if pr.kind == "verify_nature":
            key = pr.params["key"]; tol = float(pr.params.get("tol", 0.05))
            val = _extract_metric_for_benchmark(key, res)
            if val is not None:
                checks.append(benchmarks.compare_with_nature(key, val, rel_tol=tol, abs_tol=tol))

    ctrl_res = None; findings: list[str] = []; falsified = False

    if "prob_observables" in res:
        for expr_k, arr in res["prob_observables"].items():
            findings.append(f"Olasilik Gozlemi prob({expr_k}): Bas={100*arr[0]:.2f}% | Maks={100*np.max(arr):.2f}% | Son={100*arr[-1]:.2f}%")

    if run_hypothesis_control and exp.hypotheses:
        exp_ctrl = replace(exp, name=f"{exp.name}_KONTROL", hypotheses=[])
        ctrl_res = engine.run(exp_ctrl)

        if "entanglement_bits" in res:
            s_max = float(np.max(res["entanglement_bits"]))
            s_end = float(res["entanglement_bits"][-1])
            s_ctrl = float(np.max(ctrl_res["entanglement_bits"])) if "entanglement_bits" in ctrl_res else 0.0
            findings.append(
                f"Dolaniklik Entropisi S(rho_A): Kontrol={s_ctrl:.6f} bit | "
                f"Hipotez: Maks={s_max:.4f} bit, Son={s_end:.4f} bit"
            )
            if s_max > 0.50:
                findings.append("TESPIT: Etkilesim iki ayri parcacigi KUANTUM DOLANIK hale getirdi (Klasik LOCC ile IMKANSIZ)!")
            elif s_max < 1e-4:
                findings.append("TESPIT: S(rho_A) = 0.0000 bit -> Bu yasa dolaniklik URETMIYOR (Tamamen Klasik / Ayrilabilir)!")

        if backend == "wave_fft" and "sigma_rms_au" in res and "sigma_rms_au" in ctrl_res and "entanglement_bits" not in res:
            s0 = float(res["sigma_rms_au"][0])
            min_h = float(np.min(res["sigma_rms_au"])) / s0
            end_h = float(res["sigma_rms_au"][-1]) / s0
            end_c = float(ctrl_res["sigma_rms_au"][-1]) / s0
            findings.append(
                f"Paket Genisligi (sigma/sigma0): Kontrol={end_c:.3f} | "
                f"Hipotez: Min={min_h:.3f}, Son={end_h:.3f} (Fark={end_h - end_c:+.3f})"
            )
            if min_h < 0.85:
                findings.append("TESPIT: Hipotez kuantum yayilmasini kirip büzüşme / soluklanma üretti!")

        if backend == "spectral_1d" and "bound_evals_ha" in res and "bound_evals_ha" in ctrl_res:
            if len(res["bound_evals_ha"]) >= 2 and len(ctrl_res["bound_evals_ha"]) >= 2:
                f_h = float((res["bound_evals_ha"][1] - res["bound_evals_ha"][0]) * units.HARTREE_MHZ)
                f_c = float((ctrl_res["bound_evals_ha"][1] - ctrl_res["bound_evals_ha"][0]) * units.HARTREE_MHZ)
                shift_mhz = f_h - f_c
                findings.append(f"Hidrojen 1s->2s Frekans Kaymasi (Hipotez - Kontrol): {shift_mhz:+.4f} MHz")
                if abs(shift_mhz) > 0.05:
                    falsified = True
                    findings.append("SONUC: |Delta f| > 0.05 MHz -> Bu hipotez CODATA Hidrojen cetveliyle ELENDI!")
                else:
                    findings.append("SONUC: |Delta f| <= 0.05 MHz -> CODATA sinirlarindan GECTI (Izinli bolge)!")

    return AuditReport(
        experiment_name=exp.name, backend=backend, elapsed_s=time.time() - t0,
        result=res, control_result=ctrl_res, invariants=inv, nature_checks=checks,
        hypothesis_findings=findings, hypothesis_falsified=falsified,
    )