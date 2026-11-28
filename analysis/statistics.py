"""Cálculo de métricas estatísticas e indicadores de desempenho das simulações."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

from config import CONFIDENCE_LEVEL


@dataclass(frozen=True)
class ConfidenceIntervalResult:
    """Resumo estatístico e intervalo de confiança t-Student para replicações."""

    n: int
    mean: float
    variance: float
    std_dev: float
    std_error: float
    t_critical: float
    margin_of_error: float
    ci_lower: float
    ci_upper: float
    confidence_level: float


def compute_confidence_interval(
    samples: Sequence[float] | np.ndarray,
    confidence_level: float = CONFIDENCE_LEVEL,
) -> ConfidenceIntervalResult:
    """Calcula estimadores pontuais e intervalo de confiança t-Student bicaudal.

    Aplica o Método das Replicações Independentes sobre a amostra ``samples``
    com variância amostral não polarizada (``ddof=1``) e quantil bicaudal da
    distribuição t-Student com ``n - 1`` graus de liberdade.

    Args:
        samples: Sequência ou array 1D de valores finitos com ``n >= 2``.
        confidence_level: Nível de confiança no intervalo aberto ``(0, 1)``.

    Returns:
        ``ConfidenceIntervalResult`` com média, variância, desvio padrão, erro
        padrão, valor crítico t, margem de erro e limites inferior/superior do IC.

    Raises:
        ValueError: Se ``samples`` não for 1D, tiver ``n < 2``, contiver
            ``NaN``/``inf``, ou se ``confidence_level`` estiver fora de ``(0, 1)``.
    """
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(
            f"samples deve ser unidimensional (1D); recebido shape={arr.shape}."
        )
    if arr.size < 2:
        raise ValueError(
            f"São necessárias pelo menos 2 amostras (n >= 2); recebido n={arr.size}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("samples deve conter apenas valores finitos (sem NaN ou inf).")

    if (
        isinstance(confidence_level, bool)
        or not np.isfinite(confidence_level)
        or not (0.0 < float(confidence_level) < 1.0)
    ):
        raise ValueError(
            f"confidence_level deve estar no intervalo aberto (0, 1); "
            f"recebido {confidence_level!r}."
        )

    n = int(arr.size)
    conf = float(confidence_level)
    mean = float(np.mean(arr))
    variance = float(np.var(arr, ddof=1))
    std_dev = float(np.sqrt(variance))
    std_error = float(np.sqrt(variance / n))

    alpha = 1.0 - conf
    t_critical = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
    margin_of_error = float(t_critical * std_error)
    ci_lower = float(mean - margin_of_error)
    ci_upper = float(mean + margin_of_error)

    return ConfidenceIntervalResult(
        n=n,
        mean=mean,
        variance=variance,
        std_dev=std_dev,
        std_error=std_error,
        t_critical=t_critical,
        margin_of_error=margin_of_error,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        confidence_level=conf,
    )
