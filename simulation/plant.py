"""Modelagem da planta e dinâmica estocástica de Grafos de Eventos Temporizados (GET) incertos."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from config import NOMINAL, TRANSPORT_1, TRANSPORT_2
from maxplus.core import ONE, ZERO, FloatArray
from simulation.controllers import Controller


@dataclass(frozen=True)
class SimulationTrace:
    """Trajetórias resultantes da simulação da planta GET."""

    x1: FloatArray
    z1: FloatArray
    x2: FloatArray
    z2: FloatArray
    u: FloatArray
    T1: FloatArray
    T2: FloatArray
    W: FloatArray


def _validate_bounds(bounds: tuple[float, float], name: str) -> tuple[float, float]:
    """Valida um intervalo uniforme ``(low, high)`` com valores finitos e ``0 <= low <= high``."""
    if len(bounds) != 2:
        raise ValueError(
            f"O intervalo '{name}' deve conter exatamente 2 elementos (low, high); "
            f"recebido {bounds!r}."
        )
    low, high = bounds
    if (
        isinstance(low, bool)
        or isinstance(high, bool)
        or not (np.isfinite(low) and np.isfinite(high))
    ):
        raise ValueError(
            f"Os limites de '{name}' devem ser números finitos; recebido {bounds!r}."
        )
    low_f = float(low)
    high_f = float(high)
    if low_f < 0.0 or low_f > high_f:
        raise ValueError(
            f"O intervalo '{name}' deve satisfazer 0 <= low <= high; recebido {bounds!r}."
        )
    return low_f, high_f


def get_surrogate_matrices() -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Retorna as matrizes determinísticas ``(A, B, C1, C2)`` do modelo Surrogate.

    Usa as médias nominais ``T1 = 3.0``, ``T2 = 4.0`` e atrasos fixos de transporte
    ``TRANSPORT_1 = 4.0`` e ``TRANSPORT_2 = 5.0`` sobre o estado
    ``x = [x1, z1, x2, z2]^T``.
    """
    t1 = NOMINAL.t1_mean
    t2 = NOMINAL.t2_mean

    A = np.array(
        [
            [ZERO, ONE, ZERO, ZERO],
            [ZERO, t1, ZERO, ZERO],
            [ZERO, t1 + TRANSPORT_2, ZERO, ONE],
            [ZERO, t1 + TRANSPORT_2 + t2, ZERO, t2],
        ],
        dtype=np.float64,
    )
    B = np.array(
        [
            [TRANSPORT_1],
            [TRANSPORT_1 + t1],
            [TRANSPORT_1 + t1 + TRANSPORT_2],
            [TRANSPORT_1 + t1 + TRANSPORT_2 + t2],
        ],
        dtype=np.float64,
    )
    C1 = np.array([[ZERO, ONE, ZERO, ZERO]], dtype=np.float64)
    C2 = np.array([[ZERO, ZERO, ZERO, ONE]], dtype=np.float64)
    return A, B, C1, C2


def generate_processing_times(
    n_pieces: int,
    t1_bounds: tuple[float, float],
    t2_bounds: tuple[float, float],
    rng: np.random.Generator,
) -> tuple[FloatArray, FloatArray]:
    """Gera vetores ``T1`` e ``T2`` de tamanho ``n_pieces + 1`` via distribuição uniforme.

    Args:
        n_pieces: Número de peças ``N`` (``>= 1``); gera índices ``k = 0, ..., N``.
        t1_bounds: Intervalo uniforme ``(low, high)`` para o tempo de processamento ``T1``.
        t2_bounds: Intervalo uniforme ``(low, high)`` para o tempo de processamento ``T2``.
        rng: Gerador pseudoaleatório ``np.random.Generator`` para reprodutibilidade.

    Returns:
        Tupla ``(T1, T2)`` de vetores ``float64`` com tamanho ``n_pieces + 1``.

    Raises:
        ValueError: Se ``n_pieces < 1`` ou os intervalos forem inválidos.
    """
    if isinstance(n_pieces, bool) or not isinstance(n_pieces, (int, np.integer)) or n_pieces < 1:
        raise ValueError(
            f"n_pieces deve ser um inteiro >= 1; recebido {n_pieces!r}."
        )
    t1_low, t1_high = _validate_bounds(t1_bounds, "t1_bounds")
    t2_low, t2_high = _validate_bounds(t2_bounds, "t2_bounds")

    size = int(n_pieces) + 1
    t1 = rng.uniform(t1_low, t1_high, size=size).astype(np.float64, copy=False)
    t2 = rng.uniform(t2_low, t2_high, size=size).astype(np.float64, copy=False)
    return t1, t2


def simulate_plant(
    controller: Controller,
    T1: ArrayLike,
    T2: ArrayLike,
    transport_1: float = TRANSPORT_1,
    transport_2: float = TRANSPORT_2,
) -> SimulationTrace:
    """Simula a dinâmica temporal da planta GET sob uma lei de controle.

    Executa a recorrência para ``k = 0, ..., N`` (``N = len(T1) - 1``), com condições
    iniciais ``z1(-1) = 0.0`` e ``z2(-1) = 0.0``:
        - ``u[k] = controller.compute(k, z1, z2, u)``
        - ``x1[k] = max(transport_1 + u[k], z1_prev)``
        - ``z1[k] = T1[k] + x1[k]``
        - ``x2[k] = max(transport_2 + z1[k], z2_prev)``
        - ``z2[k] = T2[k] + x2[k]``

    Args:
        controller: Instância de controlador implementando ``Controller``.
        T1: Vetor 1D com tempos de processamento da máquina 1 (tamanho ``>= 1``).
        T2: Vetor 1D com tempos de processamento da máquina 2 (mesmo tamanho de ``T1``).
        transport_1: Atraso fixo de transporte na entrada da máquina 1.
        transport_2: Atraso fixo de transporte entre máquina 1 e máquina 2.

    Returns:
        ``SimulationTrace`` contendo ``x1``, ``z1``, ``x2``, ``z2``, ``u``,
        ``T1``, ``T2`` e o tempo de espera ``W = x2 - z1``.

    Raises:
        ValueError: Se ``T1``/``T2`` não forem 1D, tiverem tamanhos diferentes,
            forem vazios, contiverem valores não finitos ou atrasos forem inválidos.
    """
    t1 = np.asarray(T1, dtype=np.float64)
    t2 = np.asarray(T2, dtype=np.float64)

    if t1.ndim != 1 or t2.ndim != 1:
        raise ValueError(
            f"T1 e T2 devem ser vetores 1D; recebido shapes {t1.shape} e {t2.shape}."
        )
    if t1.shape != t2.shape:
        raise ValueError(
            f"T1 e T2 devem ter o mesmo tamanho; recebido {t1.shape} e {t2.shape}."
        )
    if t1.size < 1:
        raise ValueError("T1 e T2 devem conter pelo menos 1 elemento.")
    if not (np.all(np.isfinite(t1)) and np.all(np.isfinite(t2))):
        raise ValueError("T1 e T2 devem conter apenas valores finitos.")
    if (
        isinstance(transport_1, bool)
        or not np.isfinite(transport_1)
        or transport_1 < 0.0
    ):
        raise ValueError(
            f"transport_1 deve ser um número finito >= 0; recebido {transport_1!r}."
        )
    if (
        isinstance(transport_2, bool)
        or not np.isfinite(transport_2)
        or transport_2 < 0.0
    ):
        raise ValueError(
            f"transport_2 deve ser um número finito >= 0; recebido {transport_2!r}."
        )

    length = t1.size
    x1 = np.zeros(length, dtype=np.float64)
    z1 = np.zeros(length, dtype=np.float64)
    x2 = np.zeros(length, dtype=np.float64)
    z2 = np.zeros(length, dtype=np.float64)
    u = np.zeros(length, dtype=np.float64)

    t1_vals = t1.tolist()
    t2_vals = t2.tolist()
    tau1 = float(transport_1)
    tau2 = float(transport_2)

    z1_prev = 0.0
    z2_prev = 0.0

    for k in range(length):
        uk = float(controller.compute(k, z1, z2, u))
        u[k] = uk

        x1_k = max(tau1 + uk, z1_prev)
        z1_k = t1_vals[k] + x1_k
        x2_k = max(tau2 + z1_k, z2_prev)
        z2_k = t2_vals[k] + x2_k

        x1[k] = x1_k
        z1[k] = z1_k
        x2[k] = x2_k
        z2[k] = z2_k

        z1_prev = z1_k
        z2_prev = z2_k

    wait_times = x2 - z1
    return SimulationTrace(
        x1=x1,
        z1=z1,
        x2=x2,
        z2=z2,
        u=u,
        T1=t1.copy(),
        T2=t2.copy(),
        W=wait_times,
    )
