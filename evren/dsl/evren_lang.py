"""
EVRENLANG v2.1 — 4/4 SUTUN TAMAMLANMIS GENEL FIZIK KODLAMA DILI:
  1) Uzay & Parcaciklar (1D..ND, CODATA birimler: fm..cm, amu, s, ha, ev...)
  2) Yasalar & Hipotezler (potential_expr, kinetic_expr, nonlinear_expr)
  3) Baslangic Durumu (state_expr -> her turlu superpozisyon / dalga!)
  4) Gozlemler (observe: entanglement, prob(...), sigma + sweep + plot!)
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any
import numpy as np

from evren import ir, registry, units
from evren.auditor import hypothesis_auditor

SYMBOLIC_CONSTANTS: dict[str, float] = {
    "G_CODATA": units.G_AU, "ALPHA": units.ALPHA, "C_AU": units.C_AU,
    "MU_H": units.MU_H_AU, "M_PROTON": units.M_P_OVER_M_E,
    "M_ELECTRON": 1.0, "M_E_MEV": units.M_E_MEV,
    "R_PROTON": units.to_au(units.R_PROTON_FM, "fm"),
}

SPECIES_ALIASES: dict[str, str] = {
    "electron": "e-", "positron": "e+", "proton": "p+", "neutron": "n0",
    "photon": "gamma", "gluon": "g", "muon": "mu-", "antimuon": "mu+", "higgs": "H0",
}

_UNIT_NAMES = {
    "bohr", "m", "cm", "mm", "um", "nm", "angstrom", "ang", "pm", "fm",
    "ha", "hartree", "ev", "kev", "mev", "gev", "j", "hz", "mhz",
    "me", "amu", "u", "kg", "mev_c2",
    "au_t", "s", "ns", "ps", "fs", "as",
    "au_d", "debye", "d", "rad", "deg",
}

_EXPR_LINE_RE = re.compile(r"^([ \t]*)(potential_expr|kinetic_expr|nonlinear_expr|state_expr)[ \t]*=[ \t]*(.+)$")
_PROB_LINE_RE = re.compile(r"^([ \t]*)prob[ \t]*\((.+)\)[ \t]*$")

_TOKEN_RE = re.compile(
    r"""
    (?P<WS>[ \t\r]+)
  | (?P<COMMENT>//[^\n]*|\#[^\n]*)
  | (?P<NL>\n)
  | (?P<STRING>"[^"]*")
  | (?P<DOTDOT>\.\.)
  | (?P<DIM>[1-9][0-9]*[Dd]\b)
  | (?P<NUMBER>[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)
  | (?P<IDENT>[A-Za-z_][A-Za-z0-9_+\-]*)
  | (?P<SYM>[{}\(\),=:<*])
    """,
    re.VERBOSE,
)


@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    line: int


class EvrenSyntaxError(SyntaxError):
    pass


def _preprocess_expr_lines(source: str) -> str:
    out_lines = []
    for raw in source.splitlines():
        clean = re.split(r"//|#", raw, maxsplit=1)[0]
        m = _EXPR_LINE_RE.match(clean)
        if m:
            indent, key, rhs = m.groups()
            rhs = rhs.strip()
            if not (rhs.startswith('"') and rhs.endswith('"')):
                rhs = f'"{rhs}"'
            out_lines.append(f"{indent}{key} = {rhs}")
            continue
        mp = _PROB_LINE_RE.match(clean)
        if mp:
            indent, inner = mp.groups()
            out_lines.append(f'{indent}prob = "{inner.strip()}"')
            continue
        out_lines.append(raw)
    return "\n".join(out_lines) + "\n"


def tokenize(source: str) -> list[Token]:
    src = _preprocess_expr_lines(source)
    tokens: list[Token] = []
    line = 1; pos = 0; n = len(src)
    while pos < n:
        m = _TOKEN_RE.match(src, pos)
        if not m:
            snippet = src[pos:pos + 20].replace("\n", "\\n")
            raise EvrenSyntaxError(f"Satir {line}: beklenmeyen karakter -> '{snippet}'")
        kind = m.lastgroup; val = m.group(); pos = m.end()
        if kind in ("WS", "COMMENT"): continue
        if kind == "NL":
            tokens.append(Token("NL", "\n", line)); line += 1; continue
        tokens.append(Token(kind, val, line))
    tokens.append(Token("EOF", "", line))
    return tokens


class _Parser:
    def __init__(self, tokens: list[Token], overrides: dict[str, float] | None = None):
        self.toks = tokens; self.i = 0
        self.overrides = dict(overrides or {}); self.vars: dict[str, float] = {}

    def _lookup_scalar(self, name: str) -> float | None:
        if name in self.vars: return self.vars[name]
        if name in SYMBOLIC_CONSTANTS: return SYMBOLIC_CONSTANTS[name]
        return None

    def peek(self, offset: int = 0) -> Token:
        return self.toks[min(self.i + offset, len(self.toks) - 1)]

    def skip_nl(self) -> None:
        while self.peek().kind == "NL": self.i += 1

    def eat(self, kind: str, value: str | None = None) -> Token:
        tok = self.peek()
        if tok.kind != kind or (value is not None and tok.value != value):
            exp = f"{kind}({value})" if value else kind
            raise EvrenSyntaxError(f"Satir {tok.line}: beklenen {exp}, gelen {tok.kind}('{tok.value}')")
        self.i += 1
        return tok

    def parse_scalar_with_unit_info(self) -> tuple[float, float, str]:
        tok = self.peek()
        if tok.kind == "NUMBER":
            val = float(self.eat("NUMBER").value)
        elif tok.kind == "IDENT" and self._lookup_scalar(tok.value) is not None:
            val = float(self._lookup_scalar(self.eat("IDENT").value))
        else:
            raise EvrenSyntaxError(f"Satir {tok.line}: sayisal deger/sabit bekleniyordu, gelen '{tok.value}'")

        if self.peek().kind == "SYM" and self.peek().value == "*":
            self.eat("SYM", "*")
            rhs = self.peek()
            if rhs.kind == "NUMBER": val *= float(self.eat("NUMBER").value)
            elif rhs.kind == "IDENT" and self._lookup_scalar(rhs.value) is not None:
                val *= float(self._lookup_scalar(self.eat("IDENT").value))
            else:
                raise EvrenSyntaxError(f"Satir {rhs.line}: '*' sonrasinda sayi veya sabit bekleniyordu")

        raw_val = val; u_name = ""
        if self.peek().kind == "IDENT" and self.peek().value.lower() in _UNIT_NAMES:
            u_name = self.eat("IDENT").value.lower()
            val = units.to_au(val, u_name)
        return val, raw_val, u_name

    def parse_scalar_expr(self) -> float:
        return self.parse_scalar_with_unit_info()[0]

    def parse_value(self) -> Any:
        tok = self.peek()
        if tok.kind == "STRING": return self.eat("STRING").value[1:-1]
        if tok.kind == "SYM" and tok.value == "(": return self.parse_tuple_with_optional_unit()
        if tok.kind == "NUMBER" or (tok.kind == "IDENT" and self._lookup_scalar(tok.value) is not None):
            return self.parse_scalar_expr()
        if tok.kind == "IDENT":
            v = self.eat("IDENT").value
            if v.lower() == "true": return True
            if v.lower() == "false": return False
            return v
        raise EvrenSyntaxError(f"Satir {tok.line}: gecersiz deger '{tok.value}'")

    def parse_tuple_with_optional_unit(self) -> tuple[float, ...]:
        self.eat("SYM", "(")
        vals = [self.parse_scalar_expr()]
        while self.peek().kind == "SYM" and self.peek().value == ",":
            self.eat("SYM", ","); vals.append(self.parse_scalar_expr())
        self.eat("SYM", ")")
        if self.peek().kind == "IDENT" and self.peek().value.lower() in _UNIT_NAMES:
            u_name = self.eat("IDENT").value.lower()
            vals = [units.to_au(v, u_name) for v in vals]
        return tuple(vals)

    def parse_kwargs(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        self.eat("SYM", "(")
        if not (self.peek().kind == "SYM" and self.peek().value == ")"):
            while True:
                k = self.eat("IDENT").value; self.eat("SYM", "="); out[k] = self.parse_value()
                if self.peek().kind == "SYM" and self.peek().value == ",": self.eat("SYM", ",")
                else: break
        self.eat("SYM", ")")
        return out

    def parse_experiment(self) -> ir.Experiment:
        self.skip_nl()
        self.eat("IDENT", "experiment")
        exp_name = self.eat("STRING").value[1:-1]
        self.skip_nl(); self.eat("SYM", "{")

        space: ir.SpaceSpec | None = None
        entities: list[ir.EntityPlacement] = []
        laws: list[ir.LawSpec] = []
        hypotheses: list[ir.HypothesisLawSpec] = []
        probes: list[ir.ProbeSpec] = []
        invariants: dict[str, float] = {"unitarity_tol": 1e-11, "no_signaling_tol": 1e-12}
        evolve_cfg: dict[str, Any] = {}
        sweep_spec: ir.SweepSpec | None = None
        plot_path: str | None = None

        while True:
            self.skip_nl()
            if self.peek().kind == "SYM" and self.peek().value == "}":
                self.eat("SYM", "}"); break

            if self.peek().kind == "IDENT" and self.peek().value == "let":
                self.eat("IDENT", "let"); vname = self.eat("IDENT").value; self.eat("SYM", "=")
                val_au = self.parse_scalar_expr()
                self.vars[vname] = self.overrides.get(vname, val_au)
                continue

            sec = self.eat("IDENT").value; self.eat("SYM", ":")

            if sec == "space":
                space = self._parse_space_line()
            elif sec == "plot":
                plot_path = self.eat("STRING").value[1:-1]
            elif sec == "entities":
                self.skip_nl()
                while not self._at_section_or_end():
                    entities.append(self._parse_entity_line()); self.skip_nl()
            elif sec == "laws":
                self.skip_nl()
                while not self._at_section_or_end():
                    law_name = self.eat("IDENT").value
                    if law_name in ("potential_expr", "kinetic_expr", "nonlinear_expr"):
                        self.eat("SYM", "="); expr_s = self.eat("STRING").value[1:-1]
                        laws.append(ir.LawSpec(law_name, params={"expr": expr_s}))
                    else:
                        params = self.parse_kwargs() if (self.peek().kind == "SYM" and self.peek().value == "(") else {}
                        laws.append(ir.LawSpec(law_name, params=params))
                    self.skip_nl()
            elif sec == "hypotheses":
                self.skip_nl()
                while not self._at_section_or_end():
                    h_name = self.eat("IDENT").value
                    if h_name in ("potential_expr", "kinetic_expr", "nonlinear_expr"):
                        self.eat("SYM", "="); expr_s = self.eat("STRING").value[1:-1]
                        hypotheses.append(ir.HypothesisLawSpec(h_name, coupling=1.0, params={"expr": expr_s}))
                    else:
                        kw = self.parse_kwargs() if (self.peek().kind == "SYM" and self.peek().value == "(") else {}
                        coupling = float(kw.pop("coupling", 1.0))
                        hypotheses.append(ir.HypothesisLawSpec(h_name, coupling=coupling, params=kw))
                    self.skip_nl()
            elif sec == "evolve":
                self.skip_nl()
                while not self._at_section_or_end():
                    k = self.eat("IDENT").value; self.eat("SYM", "="); evolve_cfg[k] = self.parse_value()
                    self.skip_nl()
            elif sec == "observe":
                self.skip_nl()
                while not self._at_section_or_end():
                    obs_k = self.eat("IDENT").value
                    if obs_k == "entanglement":
                        probes.append(ir.ProbeSpec("observe_entanglement"))
                    elif obs_k == "prob":
                        self.eat("SYM", "="); ex = self.eat("STRING").value[1:-1]
                        probes.append(ir.ProbeSpec("observe_prob", params={"expr": ex}))
                    elif obs_k == "sigma":
                        probes.append(ir.ProbeSpec("observe_sigma"))
                    else:
                        probes.append(ir.ProbeSpec(obs_k))
                    self.skip_nl()
            elif sec == "sweep":
                self.skip_nl()
                vname = self.eat("IDENT").value; self.eat("SYM", "=")
                s_au, s_disp, u1 = self.parse_scalar_with_unit_info()
                self.eat("DOTDOT")
                e_au, e_disp, u2 = self.parse_scalar_with_unit_info()
                self.eat("IDENT", "steps"); n_st = int(round(float(self.eat("NUMBER").value)))
                sc = "lin"
                if self.peek().kind == "IDENT" and self.peek().value in ("lin", "log"):
                    sc = self.eat("IDENT").value
                sweep_spec = ir.SweepSpec(
                    var_name=vname, start_au=s_au, end_au=e_au, steps=n_st,
                    scale=sc, display_unit=(u2 or u1), start_display=s_disp, end_display=e_disp,
                )
            elif sec == "verify":
                self.skip_nl()
                while not self._at_section_or_end():
                    b_key = self.eat("IDENT").value; tol = 0.05
                    if self.peek().kind == "IDENT" and self.peek().value == "tol":
                        self.eat("IDENT", "tol"); self.eat("SYM", "="); tol = float(self.parse_scalar_expr())
                    probes.append(ir.ProbeSpec("verify_nature", params={"key": b_key, "tol": tol}))
                    self.skip_nl()
            elif sec == "invariants":
                self.skip_nl()
                while not self._at_section_or_end():
                    inv_k = self.eat("IDENT").value; self.eat("SYM", "<"); val = float(self.parse_scalar_expr())
                    key_map = {"unitarity": "unitarity_tol", "no_signaling": "no_signaling_tol"}
                    invariants[key_map.get(inv_k, inv_k)] = val
                    self.skip_nl()
            else:
                raise EvrenSyntaxError(f"Bilinmeyen blok: '{sec}'")

        if space is None:
            raise EvrenSyntaxError("Deneyde 'space:' tanimi zorunludur.")

        mode = str(evolve_cfg.pop("mode", "ground_state"))
        correlation = str(evolve_cfg.pop("correlation", "hf"))
        steps = int(evolve_cfg.pop("steps", 1))
        dt_au = evolve_cfg.pop("dt", None); total_time = evolve_cfg.pop("time", None)
        if dt_au is None and total_time is not None:
            dt_au = float(total_time) / max(1, steps)
        elif dt_au is not None:
            dt_au = float(dt_au)

        if "sigma" in evolve_cfg:
            sv = evolve_cfg.pop("sigma")
            evolve_cfg["sigma_au"] = sv if isinstance(sv, tuple) else tuple(float(sv) for _ in range(space.dimensions))
        if "momentum" in evolve_cfg:
            mv = evolve_cfg.pop("momentum")
            evolve_cfg["momentum_au"] = mv if isinstance(mv, tuple) else tuple(float(mv) for _ in range(space.dimensions))

        evo = ir.EvolutionSpec(mode=mode, dt_au=dt_au, steps=steps, correlation=correlation, params=evolve_cfg)
        exp = ir.Experiment(
            name=exp_name, space=space, entities=entities, laws=laws,
            hypotheses=hypotheses, evolution=evo, probes=probes, verify_invariants=invariants,
            env_vars=dict(self.vars), sweep=sweep_spec, plot_path=plot_path,
        )
        exp.validate()
        return exp

    def _at_section_or_end(self) -> bool:
        t0 = self.peek(0)
        if t0.kind == "EOF" or (t0.kind == "SYM" and t0.value == "}"): return True
        if t0.kind == "IDENT" and t0.value == "let": return True
        if t0.kind == "IDENT" and self.peek(1).kind == "SYM" and self.peek(1).value == ":": return True
        return False

    def _parse_space_line(self) -> ir.SpaceSpec:
        dim_tok = self.eat("DIM").value.upper(); dim = int(dim_tok[:-1])
        topology = "open"; grid_shape = None; box_size = None
        while self.peek().kind not in ("NL", "EOF") and not (self.peek().kind == "SYM" and self.peek().value == "}"):
            kw = self.eat("IDENT").value
            if kw in ("open", "periodic", "radial_spectral", "discrete_graph"): topology = kw
            elif kw == "grid": grid_shape = tuple(int(round(v)) for v in self.parse_tuple_with_optional_unit())
            elif kw == "box": box_size = self.parse_tuple_with_optional_unit()
            else: raise EvrenSyntaxError(f"Gecersiz space ozelligi: '{kw}'")
        return ir.SpaceSpec(dimensions=dim, topology=topology, grid_shape=grid_shape, box_size_au=box_size)

    def _parse_entity_line(self) -> ir.EntityPlacement:
        count = 1
        if self.peek().kind == "NUMBER":
            count = int(round(float(self.eat("NUMBER").value))); self.eat("SYM", "*")
        sp_name = self.eat("IDENT").value
        kw = self.parse_kwargs() if (self.peek().kind == "SYM" and self.peek().value == "(") else {}
        spin_mode = str(kw.pop("spin", "auto"))

        pos = None
        if self.peek().kind == "IDENT" and self.peek().value == "at":
            self.eat("IDENT", "at"); p_tup = self.parse_tuple_with_optional_unit()
            pos = np.tile(np.array(p_tup, dtype=np.float64)[None, :], (count, 1))

        if sp_name == "nucleus":
            species = registry.make_nucleus(int(round(float(kw["Z"]))), int(round(float(kw["A"]))) if "A" in kw else None)
        elif sp_name == "graviton":
            species = registry.make_graviton()
        elif sp_name == "dark_matter":
            m_au = float(kw.get("mass", units.to_au(50_000.0, "mev_c2")))
            species = registry.make_dark_matter(mass_mev=m_au * units.M_E_MEV)
        else:
            species = registry.get_particle(SPECIES_ALIASES.get(sp_name.lower(), sp_name))
        return ir.EntityPlacement(species=species, count=count, positions_au=pos, spin_mode=spin_mode)


def compile_source(source: str, overrides: dict[str, float] | None = None) -> ir.Experiment:
    return _Parser(tokenize(source), overrides=overrides).parse_experiment()


def compile_file(path: str | Path, overrides: dict[str, float] | None = None) -> ir.Experiment:
    return compile_source(Path(path).read_text(encoding="utf-8"), overrides=overrides)


def run_evren_source(source: str, make_plot: bool = True) -> hypothesis_auditor.AuditReport:
    base_exp = compile_source(source)
    if base_exp.sweep is None:
        rep = hypothesis_auditor.run_and_audit(base_exp)
        if make_plot and base_exp.plot_path:
            _auto_plot_single(base_exp, rep)
        return rep

    sw = base_exp.sweep
    vals_au = np.geomspace(sw.start_au, sw.end_au, sw.steps) if sw.scale == "log" else np.linspace(sw.start_au, sw.end_au, sw.steps)
    vals_disp = np.geomspace(sw.start_display, sw.end_display, sw.steps) if sw.scale == "log" else np.linspace(sw.start_display, sw.end_display, sw.steps)

    sweep_rows = []; last_rep = None
    for v_au, v_d in zip(vals_au, vals_disp):
        exp_i = compile_source(source, overrides={sw.var_name: float(v_au)})
        rep_i = hypothesis_auditor.run_and_audit(exp_i)
        last_rep = rep_i
        row = {"var_disp": float(v_d), "var_au": float(v_au), "report": rep_i}
        res = rep_i.result
        if "entanglement_bits" in res:
            row["metric_name"] = "Maks Dolaniklik S (bit)"
            row["metric_val"] = float(np.max(res["entanglement_bits"]))
            row["extra"] = f"son={res['entanglement_bits'][-1]:.4f} bit"
        elif "r_mean_fm" in res:
            row["metric_name"] = "<r> (fm)"; row["metric_val"] = float(res["r_mean_fm"])
            row["extra"] = f"Bagli={res['n_bound']}, E0={res['E0_ev']:+.2e} eV"
        elif rep_i.control_result is not None and "bound_evals_ha" in res and len(res["bound_evals_ha"]) >= 2:
            f_h = float((res["bound_evals_ha"][1] - res["bound_evals_ha"][0]) * units.HARTREE_MHZ)
            f_c = float((rep_i.control_result["bound_evals_ha"][1] - rep_i.control_result["bound_evals_ha"][0]) * units.HARTREE_MHZ)
            row["metric_name"] = "|Δf(1s→2s)| (MHz)"; row["metric_val"] = abs(f_h - f_c)
            row["extra"] = "ELENDI" if abs(f_h - f_c) > 0.05 else "IZINLI"
        elif "sigma_rms_au" in res:
            s0 = float(res["sigma_rms_au"][0])
            row["metric_name"] = "min(σ/σ₀)"; row["metric_val"] = float(np.min(res["sigma_rms_au"]) / s0)
            row["extra"] = f"son={res['sigma_rms_au'][-1]/s0:.3f}"
        sweep_rows.append(row)

    assert last_rep is not None
    last_rep.sweep_rows = sweep_rows
    if make_plot and base_exp.plot_path:
        _auto_plot_sweep(base_exp, sw, sweep_rows)
    return last_rep


def run_evren_file(path: str | Path, make_plot: bool = True) -> hypothesis_auditor.AuditReport:
    return run_evren_source(Path(path).read_text(encoding="utf-8"), make_plot=make_plot)


def _auto_plot_single(exp: ir.Experiment, rep: hypothesis_auditor.AuditReport) -> None:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = rep.result
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=120)
    t_s = res["t_au"] * units.AU_TIME_S
    if "entanglement_bits" in res:
        ax.plot(t_s, res["entanglement_bits"], color="#00FFFF", lw=2.6, label=f"Dolaniklik S(ρ_A) [{exp.name}]")
        ax.axhline(1.0, color="#7CFC00", ls="--", lw=1.4, label="Maksimal Bell Dolanikligi (1.000 bit)")
        if rep.control_result is not None and "entanglement_bits" in rep.control_result:
            ax.plot(t_s, rep.control_result["entanglement_bits"], ":", color="#FF6B6B", lw=2.0, label="Kontrol (Hipotez KAPALI)")
        ax.set_ylabel("Von Neumann Dolaniklik Entropisi S(ρ_A) [Bit]")
        ax.set_ylim(-0.05, 1.12)
    elif "sigma_rms_au" in res:
        s0 = float(res["sigma_rms_au"][0])
        ax.plot(t_s, res["sigma_rms_au"] / s0, color="#00FFFF", lw=2.5, label=f"Hipotez ({exp.name})")
        if rep.control_result is not None and "sigma_rms_au" in rep.control_result:
            ax.plot(t_s, rep.control_result["sigma_rms_au"] / s0, "--", color="white", lw=2.0, label="Kontrol (Hipotez KAPALI)")
        ax.set_ylabel("Paket Genisligi σ(t) / σ₀")
    else:
        plt.close(fig); return
    ax.set_xlabel("Zaman (s)")
    ax.set_title(f"EvrenLang Otomatik Grafik: {exp.name}", color="#7FDBFF")
    ax.legend(); plt.tight_layout(); plt.savefig(exp.plot_path, dpi=120); plt.close(fig)


def _auto_plot_sweep(exp: ir.Experiment, sw: ir.SweepSpec, rows: list[dict]) -> None:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs = [r["var_disp"] for r in rows if np.isfinite(r.get("metric_val", np.nan))]
    ys = [r["metric_val"] for r in rows if np.isfinite(r.get("metric_val", np.nan))]
    if not xs: return
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(8.8, 5.2), dpi=120)
    if sw.scale == "log" and all(y > 0 for y in ys): ax.loglog(xs, ys, "o-", color="#00FFFF", lw=2.5, ms=7)
    elif sw.scale == "log": ax.semilogx(xs, ys, "o-", color="#00FFFF", lw=2.5, ms=7)
    else: ax.plot(xs, ys, "o-", color="#FF00FF", lw=2.5, ms=7)
    if rows[0].get("metric_name", "").startswith("|Δf"):
        ax.axhline(0.05, color="#7CFC00", ls="--", lw=1.6, label="CODATA Siniri (0.05 MHz)"); ax.legend()
    ax.set_xlabel(f"{sw.var_name} ({sw.display_unit or 'a.u.'})")
    ax.set_ylabel(rows[0].get("metric_name", "Olcum"))
    ax.set_title(f"EvrenLang Tarama: {exp.name}", color="#FFD700")
    plt.tight_layout(); plt.savefig(exp.plot_path, dpi=120); plt.close(fig)