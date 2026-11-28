"""Geração de gráficos e visualizações dos resultados experimentais."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from config import M, NOMINAL, PERTURBED
from simulation.runner import ScenarioResult

STABILITY_WAITING_THRESHOLD: float = 100.0

# Paleta amigável a daltonismo (Okabe-Ito adaptada)
_PALETTE: tuple[str, ...] = (
    "#0072B2",  # azul
    "#D55E00",  # laranja/vermelho
    "#009E73",  # verde
    "#CC79A7",  # magenta
    "#E69F00",  # âmbar
    "#56B4E9",  # ciano
)


def _slugify(text: str) -> str:
    """Normaliza rótulos de regime para nomes seguros de arquivos."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")
    return cleaned or "regime"


def _style_axis(ax: plt.Axes) -> None:
    """Aplica estilo científico limpo a um eixo Matplotlib."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.8)
    ax.tick_params(labelsize=9.5)


def plot_waiting_time_evolution(
    results: Sequence[ScenarioResult],
    regime_name: str,
    output_dir: Path,
    warmup: int = M,
) -> tuple[Path, Path]:
    """Plota a evolução amostral de ``W(k)`` com painel geral e painel de zoom estável.

    Gera uma figura de 2 painéis para o regime especificado:
    - **Painel A (Visão Geral):** Todas as curvas ``sample_waiting_trace`` com
      linha vertical tracejada em ``k = warmup``.
    - **Painel B (Zoom nos Controladores Estáveis):** Apenas controladores com
      ``waiting_time_stats.mean < 100.0`` (ou os menores tempos médios caso
      todos divirjam).

    Args:
        results: Sequência de ``ScenarioResult`` (pode conter um ou vários regimes).
        regime_name: Nome do regime a filtrar e exibir (ex.: ``"NOMINAL"``).
        output_dir: Diretório onde salvar os arquivos ``.pdf`` e ``.png``.
        warmup: Índice final do período de aquecimento ``M`` (``>= 0``).

    Returns:
        Tupla ``(pdf_path, png_path)`` com os caminhos gerados.

    Raises:
        ValueError: Se ``results`` estiver vazio, não houver resultados para
            ``regime_name`` ou ``warmup`` for inválido.
    """
    if not results:
        raise ValueError("A sequência de resultados não pode estar vazia.")
    if isinstance(warmup, bool) or not isinstance(warmup, (int, np.integer)) or warmup < 0:
        raise ValueError(f"warmup deve ser um inteiro >= 0; recebido {warmup!r}.")

    target = regime_name.strip().lower()
    regime_results = [
        res for res in results if res.regime_name.strip().lower() == target
    ]
    if not regime_results:
        raise ValueError(
            f"Nenhum resultado encontrado para o regime {regime_name!r}."
        )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    regime_label = regime_results[0].regime_name
    warmup_int = int(warmup)

    fig, (ax_all, ax_zoom) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)

    # Painel A: visão geral com todos os cenários do regime
    for idx, res in enumerate(regime_results):
        color = _PALETTE[idx % len(_PALETTE)]
        k_axis = np.arange(res.sample_waiting_trace.size)
        ax_all.plot(
            k_axis,
            res.sample_waiting_trace,
            label=res.controller_short_name,
            color=color,
            linewidth=1.3,
            alpha=0.9,
        )

    ax_all.axvline(
        warmup_int,
        color="#333333",
        linestyle="--",
        linewidth=1.2,
        label=f"Warm-up (M = {warmup_int})",
    )
    ax_all.set_title(f"(a) Visão Geral — Regime {regime_label}", fontsize=11, fontweight="bold")
    ax_all.set_xlabel("Índice da peça (k)", fontsize=10)
    ax_all.set_ylabel("Tempo de espera W(k)", fontsize=10)
    _style_axis(ax_all)
    ax_all.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=2,
        frameon=False,
        fontsize=8.8,
    )

    # Painel B: zoom nos controladores estáveis (ou fallback nos menores tempos médios)
    stable_items = [
        (idx, res)
        for idx, res in enumerate(regime_results)
        if res.waiting_time_stats.mean < STABILITY_WAITING_THRESHOLD
    ]
    if stable_items:
        zoom_items = stable_items
        zoom_title = f"(b) Zoom nos Controladores Estáveis — {regime_label}"
    else:
        ordered = sorted(
            enumerate(regime_results),
            key=lambda item: item[1].waiting_time_stats.mean,
        )
        zoom_items = ordered[: min(2, len(ordered))]
        zoom_title = f"(b) Zoom nos Menores Tempos Médios — {regime_label}"

    for idx, res in zoom_items:
        color = _PALETTE[idx % len(_PALETTE)]
        k_axis = np.arange(res.sample_waiting_trace.size)
        ax_zoom.plot(
            k_axis,
            res.sample_waiting_trace,
            label=res.controller_short_name,
            color=color,
            linewidth=1.3,
            alpha=0.9,
        )

    ax_zoom.axvline(
        warmup_int,
        color="#333333",
        linestyle="--",
        linewidth=1.2,
        label=f"Warm-up (M = {warmup_int})",
    )
    ax_zoom.set_title(zoom_title, fontsize=11, fontweight="bold")
    ax_zoom.set_xlabel("Índice da peça (k)", fontsize=10)
    ax_zoom.set_ylabel("Tempo de espera W(k)", fontsize=10)
    _style_axis(ax_zoom)
    ax_zoom.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=2,
        frameon=False,
        fontsize=8.8,
    )

    fig.suptitle(
        f"Evolução do Tempo de Espera no 2º Buffer — Regime {regime_label}",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.94))

    slug = _slugify(regime_name)
    pdf_path = out_dir / f"waiting_time_{slug}.pdf"
    png_path = out_dir / f"waiting_time_{slug}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return pdf_path, png_path


def plot_robustness_comparison(
    results: Sequence[ScenarioResult],
    output_dir: Path,
) -> tuple[Path, Path]:
    """Compara tempo de espera (escala log) e taxa de produção entre regimes com IC 95%.

    Gera uma figura com 2 subplots lado a lado:
    - **Subplot 1:** Tempo de espera médio ``W`` com barras de erro (IC 95%) em
      escala logarítmica no eixo Y.
    - **Subplot 2:** Taxa de produção média ``rho`` com barras de erro (IC 95%) e
      linhas horizontais de referência teórica (Nominal ``1/4 = 0,25`` e
      Perturbado ``1/4,2 ≈ 0,2381``).

    Args:
        results: Sequência não vazia de ``ScenarioResult``.
        output_dir: Diretório onde salvar ``robustness_comparison.pdf`` e ``.png``.

    Returns:
        Tupla ``(pdf_path, png_path)`` com os caminhos gerados.

    Raises:
        ValueError: Se ``results`` estiver vazio.
    """
    if not results:
        raise ValueError("A sequência de resultados não pode estar vazia.")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    regimes = list(dict.fromkeys(res.regime_name for res in results))
    controllers = list(dict.fromkeys(res.controller_short_name for res in results))
    lookup = {
        (res.regime_name, res.controller_short_name): res for res in results
    }

    n_regimes = len(regimes)
    n_controllers = len(controllers)
    x_positions = np.arange(n_controllers, dtype=np.float64)
    total_width = 0.72
    bar_width = total_width / max(n_regimes, 1)

    fig, (ax_w, ax_rho) = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=300)

    rho_lows: list[float] = []
    rho_highs: list[float] = []

    for r_idx, regime in enumerate(regimes):
        offset = (r_idx - (n_regimes - 1) / 2.0) * bar_width
        color = _PALETTE[r_idx % len(_PALETTE)]

        w_means: list[float] = []
        w_err_low: list[float] = []
        w_err_high: list[float] = []
        rho_means: list[float] = []
        rho_errs: list[float] = []
        valid_x: list[float] = []

        for c_idx, ctrl_label in enumerate(controllers):
            res = lookup.get((regime, ctrl_label))
            if res is None:
                continue
            valid_x.append(float(x_positions[c_idx] + offset))

            w_mean = max(res.waiting_time_stats.mean, 1e-6)
            w_me = res.waiting_time_stats.margin_of_error
            w_means.append(w_mean)
            # Evita limite inferior <= 0 na escala logarítmica
            w_err_low.append(min(w_me, 0.95 * w_mean))
            w_err_high.append(w_me)

            r_mean = res.throughput_stats.mean
            r_me = res.throughput_stats.margin_of_error
            rho_means.append(r_mean)
            rho_errs.append(r_me)
            rho_lows.append(r_mean - r_me)
            rho_highs.append(r_mean + r_me)

        ax_w.bar(
            valid_x,
            w_means,
            width=bar_width * 0.92,
            yerr=[w_err_low, w_err_high],
            capsize=4,
            color=color,
            alpha=0.88,
            edgecolor="#222222",
            linewidth=0.6,
            error_kw={"ecolor": "#222222", "elinewidth": 1.1},
            label=regime,
        )

        ax_rho.bar(
            valid_x,
            rho_means,
            width=bar_width * 0.92,
            yerr=rho_errs,
            capsize=4,
            color=color,
            alpha=0.88,
            edgecolor="#222222",
            linewidth=0.6,
            error_kw={"ecolor": "#222222", "elinewidth": 1.1},
            label=regime,
        )

    # Subplot 1: Tempo de espera em escala log
    ax_w.set_yscale("log")
    ax_w.set_xticks(x_positions)
    ax_w.set_xticklabels(controllers, rotation=15, ha="right")
    ax_w.set_ylabel(r"Tempo de espera médio $\hat{\theta}$ (escala log)", fontsize=10)
    ax_w.set_title("(a) Tempo de Espera Médio (IC 95%)", fontsize=11, fontweight="bold")
    _style_axis(ax_w)
    ax_w.grid(True, which="minor", axis="y", linestyle=":", alpha=0.25)
    ax_w.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=max(n_regimes, 1),
        frameon=False,
        fontsize=9.0,
    )

    # Subplot 2: Taxa de produção + referências teóricas
    rho_nominal_ref = 1.0 / NOMINAL.t2_mean
    rho_perturbed_ref = 1.0 / PERTURBED.t2_mean
    ax_rho.axhline(
        rho_nominal_ref,
        color="#0072B2",
        linestyle="--",
        linewidth=1.3,
        label=f"Ref. Nominal (1/4 = {rho_nominal_ref:.4f})",
    )
    ax_rho.axhline(
        rho_perturbed_ref,
        color="#D55E00",
        linestyle=":",
        linewidth=1.5,
        label=f"Ref. Perturbado (1/4,2 ≈ {rho_perturbed_ref:.4f})",
    )

    y_min = min(rho_lows + [rho_nominal_ref, rho_perturbed_ref])
    y_max = max(rho_highs + [rho_nominal_ref, rho_perturbed_ref])
    span = max(y_max - y_min, 0.02)
    ax_rho.set_ylim(max(0.0, y_min - 0.35 * span), y_max + 0.35 * span)

    ax_rho.set_xticks(x_positions)
    ax_rho.set_xticklabels(controllers, rotation=15, ha="right")
    ax_rho.set_ylabel(r"Taxa de produção média $\hat{\rho}$ (peças/u.t.)", fontsize=10)
    ax_rho.set_title("(b) Taxa de Produção Média (IC 95%)", fontsize=11, fontweight="bold")
    _style_axis(ax_rho)
    ax_rho.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=2,
        frameon=False,
        fontsize=8.6,
    )

    fig.suptitle(
        "Comparação de Robustez entre Regimes Nominal e Perturbado",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 0.94))

    pdf_path = out_dir / "robustness_comparison.pdf"
    png_path = out_dir / "robustness_comparison.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return pdf_path, png_path
