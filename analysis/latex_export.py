"""Exportação de resultados e tabelas formatadas para CSV e LaTeX."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from simulation.runner import ScenarioResult

STABILITY_WAITING_THRESHOLD: float = 100.0

_LATEX_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("\\", r"\textbackslash{}"),
    ("&", r"\&"),
    ("%", r"\%"),
    ("$", r"\$"),
    ("#", r"\#"),
    ("_", r"\_"),
    ("{", r"\{"),
    ("}", r"\}"),
    ("~", r"\textasciitilde{}"),
    ("^", r"\textasciicircum{}"),
)


def _escape_latex(text: str) -> str:
    """Escapa caracteres especiais de LaTeX em texto literal."""
    escaped = text
    for old, new in _LATEX_REPLACEMENTS:
        escaped = escaped.replace(old, new)
    return escaped


def results_to_dataframe(results: Sequence[ScenarioResult]) -> pd.DataFrame:
    """Consolida resultados de simulação em um ``pandas.DataFrame``.

    Cada linha representa um par ``(regime, cenário)`` com estatísticas do
    tempo de espera ``W`` e da taxa de produção ``rho``.

    Args:
        results: Sequência não vazia de ``ScenarioResult``.

    Returns:
        ``DataFrame`` com colunas ``Regime``, ``Cenario``, ``W_Medio``,
        ``W_Variancia``, ``W_IC_Inf``, ``W_IC_Sup``, ``Rho_Medio``,
        ``Rho_IC_Inf``, ``Rho_IC_Sup`` e ``Estavel``.

    Raises:
        ValueError: Se ``results`` estiver vazio.
    """
    if not results:
        raise ValueError("A sequência de resultados não pode estar vazia.")

    rows = [
        {
            "Regime": res.regime_name,
            "Cenario": res.controller_name,
            "W_Medio": res.waiting_time_stats.mean,
            "W_Variancia": res.waiting_time_stats.variance,
            "W_IC_Inf": res.waiting_time_stats.ci_lower,
            "W_IC_Sup": res.waiting_time_stats.ci_upper,
            "Rho_Medio": res.throughput_stats.mean,
            "Rho_IC_Inf": res.throughput_stats.ci_lower,
            "Rho_IC_Sup": res.throughput_stats.ci_upper,
            "Estavel": bool(res.waiting_time_stats.mean < STABILITY_WAITING_THRESHOLD),
        }
        for res in results
    ]
    return pd.DataFrame(rows)


def export_results_csv(
    results: Sequence[ScenarioResult],
    output_dir: Path,
    filename: str = "simulation_results.csv",
) -> Path:
    """Exporta resultados consolidados e detalhamento por replicação em CSV.

    Cria dois arquivos em ``output_dir``:
    - ``filename`` (padrão: ``simulation_results.csv``): tabela consolidada.
    - ``replication_details.csv``: métricas individuais de cada rodada ``r``.

    Args:
        results: Sequência não vazia de ``ScenarioResult``.
        output_dir: Diretório de destino para os CSVs.
        filename: Nome do arquivo CSV consolidado.

    Returns:
        Caminho ``Path`` do CSV consolidado salvo.

    Raises:
        ValueError: Se ``results`` estiver vazio.
    """
    summary_df = results_to_dataframe(results)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / filename
    summary_df.to_csv(summary_path, index=False)

    detail_rows = [
        {
            "Regime": res.regime_name,
            "Cenario": res.controller_name,
            "Cenario_Curto": res.controller_short_name,
            "Replicacao": rep.replication_id,
            "Seed": rep.seed,
            "W_Medio": rep.mean_waiting_time,
            "Rho": rep.throughput,
        }
        for res in results
        for rep in res.replications
    ]
    details_df = pd.DataFrame(detail_rows)
    details_df.to_csv(out_dir / "replication_details.csv", index=False)

    return summary_path


def export_results_latex(
    results: Sequence[ScenarioResult],
    output_dir: Path,
    filename: str = "results_table.tex",
) -> Path:
    """Exporta tabela LaTeX no padrão ``booktabs`` pronta para ``\\input{}``.

    Formata ``W`` com 2 casas decimais, ``rho`` com 4 casas decimais e
    intervalos de confiança como ``[inf, sup]``, escapando caracteres especiais.

    Args:
        results: Sequência não vazia de ``ScenarioResult``.
        output_dir: Diretório de destino para o arquivo ``.tex``.
        filename: Nome do arquivo LaTeX gerado.

    Returns:
        Caminho ``Path`` do arquivo ``.tex`` salvo em UTF-8.

    Raises:
        ValueError: Se ``results`` estiver vazio.
    """
    df = results_to_dataframe(results)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lines: list[str] = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\caption{Resultados consolidados das simulações estocásticas (IC 95\%).}",
        r"\label{tab:resultados_simulacao}",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"Regime & Cenário & $\hat{\theta}$ & IC 95\% ($W$) & $\hat{\rho}$ & IC 95\% ($\rho$) & Estável \\",
        r"\midrule",
    ]

    prev_regime: str | None = None
    for _, row in df.iterrows():
        regime_raw = str(row["Regime"])
        if prev_regime is not None and regime_raw != prev_regime:
            lines.append(r"\addlinespace")
        prev_regime = regime_raw

        regime_tex = _escape_latex(regime_raw)
        cenario_tex = _escape_latex(str(row["Cenario"]))
        w_mean_tex = f"{float(row['W_Medio']):.2f}"
        w_ci_tex = f"[{float(row['W_IC_Inf']):.2f}, {float(row['W_IC_Sup']):.2f}]"
        rho_mean_tex = f"{float(row['Rho_Medio']):.4f}"
        rho_ci_tex = f"[{float(row['Rho_IC_Inf']):.4f}, {float(row['Rho_IC_Sup']):.4f}]"
        stable_tex = "Sim" if bool(row["Estavel"]) else "Não"

        lines.append(
            f"{regime_tex} & {cenario_tex} & {w_mean_tex} & {w_ci_tex} & "
            f"{rho_mean_tex} & {rho_ci_tex} & {stable_tex} \\\\"
        )

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )

    tex_path = out_dir / filename
    tex_path.write_text("\n".join(lines), encoding="utf-8")
    return tex_path
