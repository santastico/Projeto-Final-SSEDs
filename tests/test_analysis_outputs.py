"""Testes unitários para gráficos científicos e exportação CSV/LaTeX."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis import (
    ConfidenceIntervalResult,
    export_results_csv,
    export_results_latex,
    plot_robustness_comparison,
    plot_waiting_time_evolution,
    results_to_dataframe,
)
from simulation import ReplicationMetrics, ScenarioResult


def _make_ci(mean: float, margin: float, variance: float = 0.05, n: int = 3) -> ConfidenceIntervalResult:
    """Cria um ConfidenceIntervalResult sintético consistente para testes rápidos."""
    std_dev = float(np.sqrt(variance))
    std_error = float(np.sqrt(variance / n))
    return ConfidenceIntervalResult(
        n=n,
        mean=mean,
        variance=variance,
        std_dev=std_dev,
        std_error=std_error,
        t_critical=4.3027,
        margin_of_error=margin,
        ci_lower=mean - margin,
        ci_upper=mean + margin,
        confidence_level=0.95,
    )


def _make_scenario(
    regime: str,
    name: str,
    short_name: str,
    w_mean: float,
    rho_mean: float,
    diverging: bool = False,
    w_margin: float = 0.25,
    n_points: int = 120,
) -> ScenarioResult:
    """Constrói um ScenarioResult sintético leve (< 1 ms)."""
    k = np.arange(n_points, dtype=np.float64)
    if diverging:
        trace = 5.0 + 0.8 * k
    else:
        trace = w_mean + 0.3 * np.sin(k / 5.0)

    reps = [
        ReplicationMetrics(
            replication_id=i + 1,
            seed=100 + i,
            mean_waiting_time=w_mean + 0.05 * (i - 1),
            throughput=rho_mean + 0.0005 * (i - 1),
        )
        for i in range(3)
    ]
    return ScenarioResult(
        regime_name=regime,
        controller_name=name,
        controller_short_name=short_name,
        replications=reps,
        waiting_time_stats=_make_ci(mean=w_mean, margin=w_margin),
        throughput_stats=_make_ci(mean=rho_mean, margin=0.001, variance=1e-6),
        sample_waiting_trace=trace,
    )


@pytest.fixture
def synthetic_results() -> list[ScenarioResult]:
    """Gera os 4 cenários nos 2 regimes (Nominal e Perturbado), com casos estáveis e divergentes."""
    return [
        # Regime NOMINAL
        _make_scenario("NOMINAL", "Cenário 1 — Malha Aberta", "C1: Malha Aberta", 5500.0, 0.2500, diverging=True, w_margin=15.0),
        _make_scenario("NOMINAL", "Cenário 2 — Realimentação em z1", "C2: Realim. z1", 6.20, 0.2498),
        _make_scenario("NOMINAL", "Cenário 3 — Realimentação Causalizada (z1, z2)", "C3: Realim. (z1, z2)", 5.80, 0.2499),
        _make_scenario("NOMINAL", "Cenário 4 — Controle Dinâmico Recursivo (z2)", "C4: Dinâmico z2", 5.50, 0.2497),
        # Regime PERTURBED
        _make_scenario("PERTURBED", "Cenário 1 — Malha Aberta", "C1: Malha Aberta", 6600.0, 0.2381, diverging=True, w_margin=18.0),
        _make_scenario("PERTURBED", "Cenário 2 — Realimentação em z1", "C2: Realim. z1", 1100.0, 0.2380, diverging=True, w_margin=12.0),
        _make_scenario("PERTURBED", "Cenário 3 — Realimentação Causalizada (z1, z2)", "C3: Realim. (z1, z2)", 6.40, 0.2382),
        _make_scenario("PERTURBED", "Cenário 4 — Controle Dinâmico Recursivo (z2)", "C4: Dinâmico z2", 6.10, 0.2381),
    ]


# ---------------------------------------------------------------------------
# Testes de analysis/plotting.py
# ---------------------------------------------------------------------------


def test_plot_waiting_time_evolution_nominal_and_perturbed(
    synthetic_results: list[ScenarioResult],
    tmp_path: Path,
) -> None:
    """Valida geração de PDF e PNG não vazios para regimes Nominal e Perturbado."""
    out_dir = tmp_path / "figures"

    pdf_nom, png_nom = plot_waiting_time_evolution(
        synthetic_results,
        regime_name="NOMINAL",
        output_dir=out_dir,
        warmup=20,
    )
    assert pdf_nom == out_dir / "waiting_time_nominal.pdf"
    assert png_nom == out_dir / "waiting_time_nominal.png"
    assert pdf_nom.is_file() and pdf_nom.stat().st_size > 0
    assert png_nom.is_file() and png_nom.stat().st_size > 0

    pdf_pert, png_pert = plot_waiting_time_evolution(
        synthetic_results,
        regime_name="perturbed",
        output_dir=out_dir,
        warmup=20,
    )
    assert pdf_pert == out_dir / "waiting_time_perturbed.pdf"
    assert png_pert == out_dir / "waiting_time_perturbed.png"
    assert pdf_pert.is_file() and pdf_pert.stat().st_size > 0
    assert png_pert.is_file() and png_pert.stat().st_size > 0


def test_plot_waiting_time_evolution_fallback_all_divergent(tmp_path: Path) -> None:
    """Valida fallback do Painel B quando todos os cenários divergem (W >= 100)."""
    divergent_only = [
        _make_scenario("STRESS", "Cenário A", "CA", 500.0, 0.20, diverging=True),
        _make_scenario("STRESS", "Cenário B", "CB", 250.0, 0.21, diverging=True),
        _make_scenario("STRESS", "Cenário C", "CC", 900.0, 0.19, diverging=True),
    ]
    pdf_path, png_path = plot_waiting_time_evolution(
        divergent_only,
        regime_name="STRESS",
        output_dir=tmp_path / "fallback_figs",
        warmup=10,
    )
    assert pdf_path.is_file() and pdf_path.stat().st_size > 0
    assert png_path.is_file() and png_path.stat().st_size > 0


def test_plot_robustness_comparison_and_missing_pair(
    synthetic_results: list[ScenarioResult],
    tmp_path: Path,
) -> None:
    """Valida geração de robustness_comparison (.pdf/.png) inclusive com par ausente."""
    out_dir = tmp_path / "robustness"
    pdf_path, png_path = plot_robustness_comparison(synthetic_results, output_dir=out_dir)

    assert pdf_path == out_dir / "robustness_comparison.pdf"
    assert png_path == out_dir / "robustness_comparison.png"
    assert pdf_path.is_file() and pdf_path.stat().st_size > 0
    assert png_path.is_file() and png_path.stat().st_size > 0

    # Também cobre combinação incompleta (um cenário presente em apenas 1 regime)
    # e margem > média (saneamento seguro na escala logarítmica)
    partial = [
        synthetic_results[0],
        _make_scenario("PERTURBED", "Cenário 2 — Realimentação em z1", "C2: Realim. z1", 1.0, 0.24, w_margin=2.0),
    ]
    pdf_partial, png_partial = plot_robustness_comparison(partial, output_dir=tmp_path / "partial")
    assert pdf_partial.is_file() and pdf_partial.stat().st_size > 0
    assert png_partial.is_file() and png_partial.stat().st_size > 0


def test_plotting_validation_errors(
    synthetic_results: list[ScenarioResult],
    tmp_path: Path,
) -> None:
    """Valida ValueError para listas vazias, regime inexistente e warmup inválido."""
    with pytest.raises(ValueError):
        plot_waiting_time_evolution([], "NOMINAL", tmp_path)
    with pytest.raises(ValueError):
        plot_waiting_time_evolution(synthetic_results, "INEXISTENTE", tmp_path)
    for bad_warmup in (-1, True, 1.5):
        with pytest.raises(ValueError):
            plot_waiting_time_evolution(
                synthetic_results,
                "NOMINAL",
                tmp_path,
                warmup=bad_warmup,  # type: ignore[arg-type]
            )
    with pytest.raises(ValueError):
        plot_robustness_comparison([], tmp_path)


# ---------------------------------------------------------------------------
# Testes de analysis/latex_export.py
# ---------------------------------------------------------------------------


def test_results_to_dataframe_and_export_csv(
    synthetic_results: list[ScenarioResult],
    tmp_path: Path,
) -> None:
    """Valida schema do DataFrame e criação dos CSVs consolidado e detalhado."""
    df = results_to_dataframe(synthetic_results)

    expected_columns = [
        "Regime",
        "Cenario",
        "W_Medio",
        "W_Variancia",
        "W_IC_Inf",
        "W_IC_Sup",
        "Rho_Medio",
        "Rho_IC_Inf",
        "Rho_IC_Sup",
        "Estavel",
    ]
    assert list(df.columns) == expected_columns
    assert len(df) == 8
    assert df["Estavel"].tolist() == [False, True, True, True, False, False, True, True]

    data_dir = tmp_path / "data"
    summary_csv = export_results_csv(synthetic_results, output_dir=data_dir)
    details_csv = data_dir / "replication_details.csv"

    assert summary_csv == data_dir / "simulation_results.csv"
    assert summary_csv.is_file() and summary_csv.stat().st_size > 0
    assert details_csv.is_file() and details_csv.stat().st_size > 0

    loaded_summary = pd.read_csv(summary_csv)
    assert list(loaded_summary.columns) == expected_columns
    assert len(loaded_summary) == 8

    loaded_details = pd.read_csv(details_csv)
    assert list(loaded_details.columns) == [
        "Regime",
        "Cenario",
        "Cenario_Curto",
        "Replicacao",
        "Seed",
        "W_Medio",
        "Rho",
    ]
    # 8 cenários x 3 replicações sintéticas = 24 linhas
    assert len(loaded_details) == 24


def test_export_results_latex_structure_and_escaping(
    synthetic_results: list[ScenarioResult],
    tmp_path: Path,
) -> None:
    """Valida tabela LaTeX booktabs, formatação numérica e escape de caracteres especiais."""
    tables_dir = tmp_path / "tables"
    tex_path = export_results_latex(synthetic_results, output_dir=tables_dir)

    assert tex_path == tables_dir / "results_table.tex"
    assert tex_path.is_file() and tex_path.stat().st_size > 0

    content = tex_path.read_text(encoding="utf-8")
    for token in (
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{",
        r"\label{tab:resultados_simulacao}",
        r"\toprule",
        r"\midrule",
        r"\addlinespace",
        r"\bottomrule",
        r"\end{table}",
    ):
        assert token in content

    # Nomes dos cenários e formatação numérica (2 casas para W, 4 para rho)
    for res in synthetic_results:
        assert res.controller_name in content
    assert "5500.00" in content
    assert "0.2500" in content
    assert "[5.95, 6.45]" in content
    assert "Sim" in content and "Não" in content

    # Escape de caracteres especiais LaTeX (_, %, &)
    special = [
        _make_scenario("REGIME_A", "Cenário 100% & Teste_X", "CX", 7.0, 0.25),
    ]
    special_tex = export_results_latex(special, output_dir=tables_dir, filename="special.tex")
    special_content = special_tex.read_text(encoding="utf-8")
    assert r"REGIME\_A" in special_content
    assert r"Cenário 100\% \& Teste\_X" in special_content


def test_latex_export_validation_errors(tmp_path: Path) -> None:
    """Valida ValueError para lista vazia em todas as funções de exportação."""
    with pytest.raises(ValueError):
        results_to_dataframe([])
    with pytest.raises(ValueError):
        export_results_csv([], tmp_path)
    with pytest.raises(ValueError):
        export_results_latex([], tmp_path)
