"""API pública do pacote de análise estatística, gráficos e exportação."""

from analysis.latex_export import (
    export_results_csv,
    export_results_latex,
    results_to_dataframe,
)
from analysis.plotting import (
    plot_robustness_comparison,
    plot_waiting_time_evolution,
)
from analysis.statistics import (
    ConfidenceIntervalResult,
    compute_confidence_interval,
)

__all__ = [
    "ConfidenceIntervalResult",
    "compute_confidence_interval",
    "plot_waiting_time_evolution",
    "plot_robustness_comparison",
    "results_to_dataframe",
    "export_results_csv",
    "export_results_latex",
]
