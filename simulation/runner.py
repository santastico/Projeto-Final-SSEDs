"""Executor de simulações estocásticas (Monte Carlo) e coleta de trajetórias."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from analysis.statistics import ConfidenceIntervalResult, compute_confidence_interval
from config import BASE_SEED, CONFIDENCE_LEVEL, M, N, R
from maxplus.core import FloatArray
from simulation.controllers import Controller
from simulation.plant import (
    SimulationTrace,
    generate_processing_times,
    simulate_plant,
)


@dataclass(frozen=True)
class ReplicationMetrics:
    """Métricas agregadas de uma única replicação independente."""

    replication_id: int
    seed: int
    mean_waiting_time: float
    throughput: float


@dataclass(frozen=True)
class ScenarioResult:
    """Resultado consolidado de um cenário (regime x controlador) em R replicações."""

    regime_name: str
    controller_name: str
    controller_short_name: str
    replications: list[ReplicationMetrics]
    waiting_time_stats: ConfidenceIntervalResult
    throughput_stats: ConfidenceIntervalResult
    sample_waiting_trace: FloatArray


def compute_replication_metrics(
    trace: SimulationTrace,
    warmup: int,
) -> tuple[float, float]:
    """Calcula tempo médio de espera ``L_i`` e taxa de produção ``rho_i`` após warm-up.

    Considerando ``N = len(trace.W) - 1`` e ``M = warmup``:
        - ``L_i = (1 / (N - M)) * sum_{k=M+1}^{N} W(k)``
        - ``rho_i = (N - M) / (z2(N) - z2(M))``

    Args:
        trace: Trajetória completa retornada por ``simulate_plant``.
        warmup: Número de peças iniciais ``M`` descartadas como aquecimento.

    Returns:
        Tupla ``(mean_waiting_time, throughput)`` com ``(L_i, rho_i)``.

    Raises:
        ValueError: Se ``warmup`` não for inteiro no intervalo ``0 <= warmup < N``
            ou se ``z2(N) <= z2(M)``.
    """
    n_pieces = trace.W.size - 1
    if (
        isinstance(warmup, bool)
        or not isinstance(warmup, (int, np.integer))
        or warmup < 0
        or warmup >= n_pieces
    ):
        raise ValueError(
            f"warmup deve ser um inteiro satisfazendo 0 <= warmup < N "
            f"(N={n_pieces}); recebido {warmup!r}."
        )

    m = int(warmup)
    effective_pieces = n_pieces - m
    mean_waiting_time = float(np.mean(trace.W[m + 1 :]))

    elapsed_time = float(trace.z2[n_pieces] - trace.z2[m])
    if elapsed_time <= 0.0:
        raise ValueError(
            f"Tempo decorrido inválido após warm-up: z2(N) - z2(M) = {elapsed_time} <= 0."
        )

    throughput = float(effective_pieces / elapsed_time)
    return mean_waiting_time, throughput


def run_scenario(
    controller: Controller,
    regime_name: str,
    t1_bounds: tuple[float, float],
    t2_bounds: tuple[float, float],
    n_replications: int = R,
    n_pieces: int = N,
    warmup: int = M,
    base_seed: int = BASE_SEED,
    confidence_level: float = CONFIDENCE_LEVEL,
) -> ScenarioResult:
    """Executa ``R`` replicações independentes para um par (regime, controlador).

    Usa ``np.random.SeedSequence(base_seed).spawn(n_replications)`` para gerar
    fluxos pseudoaleatórios estatisticamente independentes e reprodutíveis.

    Args:
        controller: Controlador avaliado no cenário.
        regime_name: Rótulo do regime operacional (ex.: ``"NOMINAL"``).
        t1_bounds: Intervalo uniforme ``(low, high)`` de ``T1``.
        t2_bounds: Intervalo uniforme ``(low, high)`` de ``T2``.
        n_replications: Número de rodadas independentes ``R`` (``>= 2``).
        n_pieces: Número de peças por rodada ``N`` (``>= 1``).
        warmup: Quantidade de peças descartadas como aquecimento ``M`` (``0 <= M < N``).
        base_seed: Semente raiz não negativa para reprodutibilidade.
        confidence_level: Nível de confiança para os intervalos t-Student.

    Returns:
        ``ScenarioResult`` contendo métricas por rodada, intervalos de confiança
        de ``W`` e ``rho`` e a trajetória amostral ``W(k)`` da 1ª replicação.

    Raises:
        ValueError: Se ``n_replications < 2``, ``n_pieces < 1``, ``warmup`` fora
            de ``[0, n_pieces)`` ou ``base_seed < 0``.
    """
    if (
        isinstance(n_replications, bool)
        or not isinstance(n_replications, (int, np.integer))
        or n_replications < 2
    ):
        raise ValueError(
            f"n_replications deve ser um inteiro >= 2; recebido {n_replications!r}."
        )
    if (
        isinstance(n_pieces, bool)
        or not isinstance(n_pieces, (int, np.integer))
        or n_pieces < 1
    ):
        raise ValueError(
            f"n_pieces deve ser um inteiro >= 1; recebido {n_pieces!r}."
        )
    if (
        isinstance(warmup, bool)
        or not isinstance(warmup, (int, np.integer))
        or warmup < 0
        or warmup >= n_pieces
    ):
        raise ValueError(
            f"warmup deve ser um inteiro satisfazendo 0 <= warmup < n_pieces "
            f"(n_pieces={n_pieces}); recebido {warmup!r}."
        )
    if (
        isinstance(base_seed, bool)
        or not isinstance(base_seed, (int, np.integer))
        or base_seed < 0
    ):
        raise ValueError(
            f"base_seed deve ser um inteiro >= 0; recebido {base_seed!r}."
        )

    num_reps = int(n_replications)
    num_pieces = int(n_pieces)
    warmup_int = int(warmup)

    seed_seq = np.random.SeedSequence(int(base_seed))
    child_sequences = seed_seq.spawn(num_reps)

    replications: list[ReplicationMetrics] = []
    sample_waiting_trace: FloatArray = np.empty(0, dtype=np.float64)

    for rep_idx, child_seq in enumerate(child_sequences):
        rep_seed = int(child_seq.generate_state(1, dtype=np.uint64)[0])
        rng = np.random.default_rng(rep_seed)

        t1, t2 = generate_processing_times(
            n_pieces=num_pieces,
            t1_bounds=t1_bounds,
            t2_bounds=t2_bounds,
            rng=rng,
        )
        trace = simulate_plant(controller=controller, T1=t1, T2=t2)
        mean_w, rho = compute_replication_metrics(trace=trace, warmup=warmup_int)

        if rep_idx == 0:
            sample_waiting_trace = trace.W.copy()

        replications.append(
            ReplicationMetrics(
                replication_id=rep_idx + 1,
                seed=rep_seed,
                mean_waiting_time=mean_w,
                throughput=rho,
            )
        )

    waiting_samples = [rep.mean_waiting_time for rep in replications]
    throughput_samples = [rep.throughput for rep in replications]

    waiting_time_stats = compute_confidence_interval(
        waiting_samples,
        confidence_level=confidence_level,
    )
    throughput_stats = compute_confidence_interval(
        throughput_samples,
        confidence_level=confidence_level,
    )

    return ScenarioResult(
        regime_name=regime_name,
        controller_name=controller.name,
        controller_short_name=controller.short_name,
        replications=replications,
        waiting_time_stats=waiting_time_stats,
        throughput_stats=throughput_stats,
        sample_waiting_trace=sample_waiting_trace,
    )
