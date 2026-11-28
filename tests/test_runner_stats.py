"""Testes unitários para o motor de replicações (runner) e estatística."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from analysis.statistics import ConfidenceIntervalResult, compute_confidence_interval
from config import NOMINAL
from simulation import (
    OpenLoopController,
    ReplicationMetrics,
    ScenarioResult,
    SimulationTrace,
    Z1FeedbackController,
    compute_replication_metrics,
    run_scenario,
    simulate_plant,
)


# ---------------------------------------------------------------------------
# Testes de analysis/statistics.py
# ---------------------------------------------------------------------------


def test_compute_confidence_interval_known_sample() -> None:
    """Valida valores exatos para amostra conhecida [3.1, 2.8, 2.9, 3.0, 3.2, 3.1] (95%)."""
    samples = [3.1, 2.8, 2.9, 3.0, 3.2, 3.1]
    res = compute_confidence_interval(samples, confidence_level=0.95)

    assert isinstance(res, ConfidenceIntervalResult)
    assert res.n == 6
    assert res.confidence_level == pytest.approx(0.95)
    assert res.mean == pytest.approx(18.1 / 6.0, rel=1e-9)
    assert res.mean == pytest.approx(3.0167, abs=1e-4)
    assert res.variance == pytest.approx(13.0 / 600.0, rel=1e-9)
    assert res.variance == pytest.approx(0.02167, abs=1e-5)
    assert res.std_dev == pytest.approx(np.sqrt(13.0 / 600.0), rel=1e-9)
    assert res.std_error == pytest.approx(np.sqrt(13.0 / 3600.0), rel=1e-9)
    assert res.t_critical == pytest.approx(2.5705818366, rel=1e-6)
    assert res.margin_of_error == pytest.approx(res.t_critical * res.std_error, rel=1e-9)
    assert res.ci_lower == pytest.approx(2.862, abs=1e-3)
    assert res.ci_upper == pytest.approx(3.171, abs=1e-3)
    assert res.ci_lower < res.mean < res.ci_upper

    # Amostra constante (variância zero) deve produzir margem zero sem erro numérico
    const_res = compute_confidence_interval(np.array([5.0, 5.0, 5.0]))
    assert const_res.variance == 0.0
    assert const_res.margin_of_error == 0.0
    assert const_res.ci_lower == 5.0
    assert const_res.ci_upper == 5.0

    # Imutabilidade da dataclass
    with pytest.raises(FrozenInstanceError):
        res.mean = 0.0  # type: ignore[misc]


def test_compute_confidence_interval_validation_errors() -> None:
    """Valida erros para amostras inválidas (<2, NaN/inf, 2D) e confidence_level fora de (0,1)."""
    # Menos de 2 amostras
    with pytest.raises(ValueError):
        compute_confidence_interval([])
    with pytest.raises(ValueError):
        compute_confidence_interval([3.0])

    # Array 2D
    with pytest.raises(ValueError):
        compute_confidence_interval(np.array([[1.0, 2.0], [3.0, 4.0]]))

    # Valores não finitos
    with pytest.raises(ValueError):
        compute_confidence_interval([1.0, np.nan, 2.0])
    with pytest.raises(ValueError):
        compute_confidence_interval([1.0, np.inf, 2.0])

    # confidence_level inválido
    for bad_conf in (0.0, 1.0, -0.1, 1.2, np.nan, np.inf, True):
        with pytest.raises(ValueError):
            compute_confidence_interval([1.0, 2.0, 3.0], confidence_level=bad_conf)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Testes de compute_replication_metrics (simulation/runner.py)
# ---------------------------------------------------------------------------


def test_compute_replication_metrics_deterministic_slicing() -> None:
    """Confirma fatiamento exato W[M+1:] (N - M amostras) e throughput (N - M)/(z2(N) - z2(M))."""
    # Malha aberta com T1=3, T2=4, N=5 (6 pontos: k=0..5):
    # W  = [5, 6, 7, 8, 9, 10]
    # z2 = [16, 20, 24, 28, 32, 36]
    t1 = np.full(6, 3.0)
    t2 = np.full(6, 4.0)
    trace = simulate_plant(OpenLoopController(), t1, t2)

    # Com M = 2: k in {3, 4, 5} -> N - M = 3 peças; W[3:] = [8, 9, 10] -> média = 9.0
    # z2[5] - z2[2] = 36 - 24 = 12.0 -> rho = 3 / 12 = 0.25
    mean_w, rho = compute_replication_metrics(trace, warmup=2)
    assert mean_w == pytest.approx(9.0)
    assert rho == pytest.approx(0.25)

    # Com M = 0: k in {1, 2, 3, 4, 5} -> N - M = 5 peças; W[1:] = [6, 7, 8, 9, 10] -> média = 8.0
    # z2[5] - z2[0] = 36 - 16 = 20.0 -> rho = 5 / 20 = 0.25
    mean_w_0, rho_0 = compute_replication_metrics(trace, warmup=0)
    assert mean_w_0 == pytest.approx(8.0)
    assert rho_0 == pytest.approx(0.25)


def test_compute_replication_metrics_errors() -> None:
    """Valida erros para warmup inválido e z2(N) <= z2(M)."""
    t1 = np.full(6, 3.0)
    t2 = np.full(6, 4.0)
    trace = simulate_plant(OpenLoopController(), t1, t2)

    # N = 5; warmup deve satisfazer 0 <= warmup < 5
    for bad_warmup in (-1, 5, 6, True, 1.5):
        with pytest.raises(ValueError):
            compute_replication_metrics(trace, warmup=bad_warmup)  # type: ignore[arg-type]

    # Traço degenerado com z2(N) <= z2(M)
    bad_trace = SimulationTrace(
        x1=np.zeros(4),
        z1=np.zeros(4),
        x2=np.zeros(4),
        z2=np.array([10.0, 10.0, 10.0, 10.0]),
        u=np.zeros(4),
        T1=np.zeros(4),
        T2=np.zeros(4),
        W=np.zeros(4),
    )
    with pytest.raises(ValueError):
        compute_replication_metrics(bad_trace, warmup=1)


# ---------------------------------------------------------------------------
# Testes de run_scenario (simulation/runner.py)
# ---------------------------------------------------------------------------


def test_run_scenario_reproducibility() -> None:
    """Garante 100% de reprodutibilidade com o mesmo base_seed e resultados distintos com outra seed."""
    ctrl = Z1FeedbackController()
    res_a = run_scenario(
        controller=ctrl,
        regime_name=NOMINAL.name,
        t1_bounds=NOMINAL.T1,
        t2_bounds=NOMINAL.T2,
        n_replications=3,
        n_pieces=200,
        warmup=50,
        base_seed=42,
    )
    res_b = run_scenario(
        controller=ctrl,
        regime_name=NOMINAL.name,
        t1_bounds=NOMINAL.T1,
        t2_bounds=NOMINAL.T2,
        n_replications=3,
        n_pieces=200,
        warmup=50,
        base_seed=42,
    )
    res_c = run_scenario(
        controller=ctrl,
        regime_name=NOMINAL.name,
        t1_bounds=NOMINAL.T1,
        t2_bounds=NOMINAL.T2,
        n_replications=3,
        n_pieces=200,
        warmup=50,
        base_seed=99,
    )

    assert isinstance(res_a, ScenarioResult)
    assert res_a.regime_name == "NOMINAL"
    assert res_a.controller_name == ctrl.name
    assert res_a.controller_short_name == ctrl.short_name
    assert len(res_a.replications) == 3
    assert [r.replication_id for r in res_a.replications] == [1, 2, 3]
    assert len({r.seed for r in res_a.replications}) == 3
    assert res_a.sample_waiting_trace.shape == (201,)

    # Reprodutibilidade exata
    assert res_a.replications == res_b.replications
    assert res_a.waiting_time_stats == res_b.waiting_time_stats
    assert res_a.throughput_stats == res_b.throughput_stats
    np.testing.assert_array_equal(res_a.sample_waiting_trace, res_b.sample_waiting_trace)

    # Semente diferente gera trajetórias distintas
    assert not np.array_equal(res_a.sample_waiting_trace, res_c.sample_waiting_trace)

    # Imutabilidade de ScenarioResult e ReplicationMetrics
    with pytest.raises(FrozenInstanceError):
        res_a.regime_name = "OTHER"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        res_a.replications[0].throughput = 0.0  # type: ignore[misc]
    assert isinstance(res_a.replications[0], ReplicationMetrics)


def test_run_scenario_physical_behavior_open_loop_vs_z1_feedback() -> None:
    """Valida divergência de W em Malha Aberta e estabilidade com rho ~ 0.25 no Cenário 2."""
    res_c1 = run_scenario(
        controller=OpenLoopController(),
        regime_name=NOMINAL.name,
        t1_bounds=NOMINAL.T1,
        t2_bounds=NOMINAL.T2,
        n_replications=3,
        n_pieces=1000,
        warmup=100,
        base_seed=42,
    )
    res_c2 = run_scenario(
        controller=Z1FeedbackController(),
        regime_name=NOMINAL.name,
        t1_bounds=NOMINAL.T1,
        t2_bounds=NOMINAL.T2,
        n_replications=3,
        n_pieces=1000,
        warmup=100,
        base_seed=42,
    )

    # Em Malha Aberta (T1_med=3, T2_med=4), W cresce ~1 por peça -> média em [101..1000] ~ 555
    assert res_c1.waiting_time_stats.mean > 400.0
    assert res_c1.throughput_stats.mean == pytest.approx(0.25, abs=0.01)

    # No Cenário 2 (realimentação em z1), W permanece baixo e limitado e rho ~ 0.25
    assert res_c2.waiting_time_stats.mean < 20.0
    assert res_c2.throughput_stats.mean == pytest.approx(0.25, abs=0.01)
    assert res_c2.waiting_time_stats.ci_upper < res_c1.waiting_time_stats.ci_lower


def test_run_scenario_validation_errors() -> None:
    """Valida erros para parâmetros inválidos em run_scenario."""
    ctrl = OpenLoopController()

    for bad_reps in (0, 1, -2, True, 2.5):
        with pytest.raises(ValueError):
            run_scenario(
                ctrl, "NOMINAL", NOMINAL.T1, NOMINAL.T2,
                n_replications=bad_reps, n_pieces=10, warmup=2,  # type: ignore[arg-type]
            )

    for bad_pieces in (0, -5, True, 10.5):
        with pytest.raises(ValueError):
            run_scenario(
                ctrl, "NOMINAL", NOMINAL.T1, NOMINAL.T2,
                n_replications=2, n_pieces=bad_pieces, warmup=0,  # type: ignore[arg-type]
            )

    for bad_warmup in (-1, 10, 15, True, 2.5):
        with pytest.raises(ValueError):
            run_scenario(
                ctrl, "NOMINAL", NOMINAL.T1, NOMINAL.T2,
                n_replications=2, n_pieces=10, warmup=bad_warmup,  # type: ignore[arg-type]
            )

    for bad_seed in (-1, True, 1.5):
        with pytest.raises(ValueError):
            run_scenario(
                ctrl, "NOMINAL", NOMINAL.T1, NOMINAL.T2,
                n_replications=2, n_pieces=10, warmup=2, base_seed=bad_seed,  # type: ignore[arg-type]
            )
