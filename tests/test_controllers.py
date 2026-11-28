"""Testes unitários para os controladores e simulação da planta GET."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from maxplus import ONE, ZERO, eigenvalue, otimes
from simulation import (
    Controller,
    DynamicZ2Controller,
    OpenLoopController,
    SimulationTrace,
    Z1FeedbackController,
    Z1Z2CausalFeedbackController,
    build_default_controllers,
    generate_processing_times,
    get_surrogate_matrices,
    simulate_plant,
)


def _deterministic_times(length: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Retorna vetores determinísticos (T1=3.0, T2=4.0) para k = 0 .. length-1."""
    return np.full(length, 3.0, dtype=np.float64), np.full(length, 4.0, dtype=np.float64)


def _assert_valid_monotonic_trace(trace: SimulationTrace) -> None:
    """Valida integridade numérica (sem NaN/-inf), W = x2 - z1 e monotonicidade."""
    for vec in (trace.x1, trace.z1, trace.x2, trace.z2, trace.u, trace.T1, trace.T2, trace.W):
        assert np.all(np.isfinite(vec))

    for date_vec in (trace.x1, trace.z1, trace.x2, trace.z2):
        assert np.all(np.diff(date_vec) >= 0.0)

    np.testing.assert_allclose(trace.W, trace.x2 - trace.z1)


# ---------------------------------------------------------------------------
# Testes das matrizes Surrogate e fábrica de controladores
# ---------------------------------------------------------------------------


def test_get_surrogate_matrices() -> None:
    """Valida dimensões, valores exatos e consistência espectral do modelo Surrogate."""
    A, B, C1, C2 = get_surrogate_matrices()

    assert A.shape == (4, 4)
    assert B.shape == (4, 1)
    assert C1.shape == (1, 4)
    assert C2.shape == (1, 4)

    expected_A = np.array(
        [
            [ZERO, ONE, ZERO, ZERO],
            [ZERO, 3.0, ZERO, ZERO],
            [ZERO, 8.0, ZERO, ONE],
            [ZERO, 12.0, ZERO, 4.0],
        ],
        dtype=np.float64,
    )
    expected_B = np.array([[4.0], [7.0], [12.0], [16.0]], dtype=np.float64)
    expected_C1 = np.array([[ZERO, ONE, ZERO, ZERO]], dtype=np.float64)
    expected_C2 = np.array([[ZERO, ZERO, ZERO, ONE]], dtype=np.float64)

    np.testing.assert_array_equal(A, expected_A)
    np.testing.assert_array_equal(B, expected_B)
    np.testing.assert_array_equal(C1, expected_C1)
    np.testing.assert_array_equal(C2, expected_C2)

    assert eigenvalue(A) == pytest.approx(4.0)
    assert eigenvalue(otimes(B, C2)) == pytest.approx(16.0)


def test_build_default_controllers() -> None:
    """Valida ordem, tipos, metadados e parâmetros padrão dos 4 controladores."""
    controllers = build_default_controllers()
    assert len(controllers) == 4
    assert all(isinstance(ctrl, Controller) for ctrl in controllers)

    c1, c2, c3, c4 = controllers
    assert isinstance(c1, OpenLoopController)
    assert isinstance(c2, Z1FeedbackController)
    assert isinstance(c3, Z1Z2CausalFeedbackController)
    assert isinstance(c4, DynamicZ2Controller)

    assert c2.f == pytest.approx(1.0) and c2.m == 2
    assert c3.f1 == pytest.approx(8.0) and c3.f2 == pytest.approx(0.0) and c3.m == 4
    assert c4.alpha == pytest.approx(4.0) and c4.m == 4

    names = [ctrl.name for ctrl in controllers]
    short_names = [ctrl.short_name for ctrl in controllers]
    assert all(isinstance(n, str) and len(n) > 0 for n in names)
    assert all(isinstance(s, str) and len(s) > 0 for s in short_names)
    assert len(set(names)) == 4
    assert len(set(short_names)) == 4


# ---------------------------------------------------------------------------
# Testes determinísticos passo a passo (k = 0 .. 5, T1 = 3.0, T2 = 4.0)
# ---------------------------------------------------------------------------


def test_scenario_1_open_loop_deterministic() -> None:
    """Valida Cenário 1 (Malha Aberta) passo a passo para k = 0 .. 5."""
    T1, T2 = _deterministic_times(6)
    trace = simulate_plant(OpenLoopController(), T1, T2)
    _assert_valid_monotonic_trace(trace)

    np.testing.assert_allclose(trace.u, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(trace.x1, [4.0, 7.0, 10.0, 13.0, 16.0, 19.0])
    np.testing.assert_allclose(trace.z1, [7.0, 10.0, 13.0, 16.0, 19.0, 22.0])
    np.testing.assert_allclose(trace.x2, [12.0, 16.0, 20.0, 24.0, 28.0, 32.0])
    np.testing.assert_allclose(trace.z2, [16.0, 20.0, 24.0, 28.0, 32.0, 36.0])
    np.testing.assert_allclose(trace.W, [5.0, 6.0, 7.0, 8.0, 9.0, 10.0])

    # Garante imutabilidade de SimulationTrace
    with pytest.raises(FrozenInstanceError):
        trace.u = np.zeros(6)  # type: ignore[misc]


def test_scenario_2_z1_feedback_deterministic() -> None:
    """Valida Cenário 2 (Realimentação em z1) e condições iniciais k < 2."""
    T1, T2 = _deterministic_times(6)
    trace = simulate_plant(Z1FeedbackController(), T1, T2)
    _assert_valid_monotonic_trace(trace)

    # Condições iniciais k=0,1: u(k) = f = 1.0; para k >= 2: u(k) = 1.0 + z1(k-2)
    np.testing.assert_allclose(trace.u, [1.0, 1.0, 9.0, 12.0, 17.0, 20.0])
    np.testing.assert_allclose(trace.x1, [5.0, 8.0, 13.0, 16.0, 21.0, 24.0])
    np.testing.assert_allclose(trace.z1, [8.0, 11.0, 16.0, 19.0, 24.0, 27.0])
    np.testing.assert_allclose(trace.x2, [13.0, 17.0, 21.0, 25.0, 29.0, 33.0])
    np.testing.assert_allclose(trace.z2, [17.0, 21.0, 25.0, 29.0, 33.0, 37.0])
    np.testing.assert_allclose(trace.W, [5.0, 6.0, 5.0, 6.0, 5.0, 6.0])


def test_scenario_3_z1_z2_causal_feedback_deterministic() -> None:
    """Valida Cenário 3 (Realimentação Causalizada em z1, z2) e condições iniciais k < 4."""
    T1, T2 = _deterministic_times(6)
    trace = simulate_plant(Z1Z2CausalFeedbackController(), T1, T2)
    _assert_valid_monotonic_trace(trace)

    # Condições iniciais k=0..3: u(k) = max(8.0, 0.0) = 8.0
    np.testing.assert_allclose(trace.u, [8.0, 8.0, 8.0, 8.0, 24.0, 28.0])
    np.testing.assert_allclose(trace.x1, [12.0, 15.0, 18.0, 21.0, 28.0, 32.0])
    np.testing.assert_allclose(trace.z1, [15.0, 18.0, 21.0, 24.0, 31.0, 35.0])
    np.testing.assert_allclose(trace.x2, [20.0, 24.0, 28.0, 32.0, 36.0, 40.0])
    np.testing.assert_allclose(trace.z2, [24.0, 28.0, 32.0, 36.0, 40.0, 44.0])
    np.testing.assert_allclose(trace.W, [5.0, 6.0, 7.0, 8.0, 5.0, 5.0])

    # Verifica max(f1, f2) quando f2 > f1 nas condições iniciais
    ctrl_custom = Z1Z2CausalFeedbackController(f1=1.0, f2=3.5, m=2)
    assert ctrl_custom.compute(0, np.zeros(3), np.zeros(3), np.zeros(3)) == pytest.approx(3.5)


def test_scenario_4_dynamic_z2_deterministic() -> None:
    """Valida Cenário 4 (Controle Dinâmico em z2) para k = 0, 1 <= k < 4 e k >= 4."""
    T1, T2 = _deterministic_times(6)
    trace = simulate_plant(DynamicZ2Controller(), T1, T2)
    _assert_valid_monotonic_trace(trace)

    # k=0 -> 0.0; k=1,2,3 -> alpha + u[k-1] = 4,8,12; k=4 -> 4 + max(12, 16) = 20; k=5 -> 24
    np.testing.assert_allclose(trace.u, [0.0, 4.0, 8.0, 12.0, 20.0, 24.0])
    np.testing.assert_allclose(trace.x1, [4.0, 8.0, 12.0, 16.0, 24.0, 28.0])
    np.testing.assert_allclose(trace.z1, [7.0, 11.0, 15.0, 19.0, 27.0, 31.0])
    np.testing.assert_allclose(trace.x2, [12.0, 16.0, 20.0, 24.0, 32.0, 36.0])
    np.testing.assert_allclose(trace.z2, [16.0, 20.0, 24.0, 28.0, 36.0, 40.0])
    np.testing.assert_allclose(trace.W, [5.0, 5.0, 5.0, 5.0, 5.0, 5.0])

    # Caso de borda m = 1 (nenhum passo intermediário 1 <= k < m)
    ctrl_m1 = DynamicZ2Controller(alpha=4.0, m=1)
    trace_m1 = simulate_plant(ctrl_m1, T1[:3], T2[:3])
    _assert_valid_monotonic_trace(trace_m1)
    # k=0: u=0, z2=16; k=1: u=4+max(0, 16)=20; k=2: z2[1]=36 -> u=4+max(20, 36)=40
    np.testing.assert_allclose(trace_m1.u, [0.0, 20.0, 40.0])


# ---------------------------------------------------------------------------
# Testes de geração estocástica e reprodutibilidade
# ---------------------------------------------------------------------------


def test_generate_processing_times_reproducibility_and_bounds() -> None:
    """Valida reprodutibilidade com seed fixa, tamanho N + 1 e respeito aos limites."""
    rng_a = np.random.default_rng(42)
    rng_b = np.random.default_rng(42)
    rng_c = np.random.default_rng(99)

    t1_a, t2_a = generate_processing_times(500, (2.6, 3.4), (3.7, 4.3), rng_a)
    t1_b, t2_b = generate_processing_times(500, (2.6, 3.4), (3.7, 4.3), rng_b)
    t1_c, t2_c = generate_processing_times(500, (2.6, 3.4), (3.7, 4.3), rng_c)

    assert t1_a.shape == (501,)
    assert t2_a.shape == (501,)
    np.testing.assert_array_equal(t1_a, t1_b)
    np.testing.assert_array_equal(t2_a, t2_b)
    assert not np.array_equal(t1_a, t1_c)
    assert not np.array_equal(t2_a, t2_c)

    assert np.all((t1_a >= 2.6) & (t1_a <= 3.4))
    assert np.all((t2_a >= 3.7) & (t2_a <= 4.3))

    # Intervalo degenerado low == high produz vetor constante
    t1_const, t2_const = generate_processing_times(5, (3.0, 3.0), (4.0, 4.0), np.random.default_rng(0))
    np.testing.assert_array_equal(t1_const, np.full(6, 3.0))
    np.testing.assert_array_equal(t2_const, np.full(6, 4.0))


# ---------------------------------------------------------------------------
# Testes de validação de erro (ValueError)
# ---------------------------------------------------------------------------


def test_controllers_validation_errors() -> None:
    """Valida exceções para parâmetros inválidos e índices k negativos nos controladores."""
    # m inválido (< 1, bool ou float)
    for bad_m in (0, -2, True, 2.5):
        with pytest.raises(ValueError):
            Z1FeedbackController(m=bad_m)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            Z1Z2CausalFeedbackController(m=bad_m)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            DynamicZ2Controller(m=bad_m)  # type: ignore[arg-type]

    # Parâmetros numéricos não finitos ou bool
    for bad_val in (np.nan, np.inf, -np.inf, True):
        with pytest.raises(ValueError):
            Z1FeedbackController(f=bad_val)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            Z1Z2CausalFeedbackController(f1=bad_val)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            Z1Z2CausalFeedbackController(f2=bad_val)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            DynamicZ2Controller(alpha=bad_val)  # type: ignore[arg-type]

    # k inválido (< 0, bool ou float) em todos os 4 controladores
    zeros = np.zeros(5)
    for ctrl in build_default_controllers():
        for bad_k in (-1, True, 1.5):
            with pytest.raises(ValueError):
                ctrl.compute(bad_k, zeros, zeros, zeros)  # type: ignore[arg-type]


def test_plant_validation_errors() -> None:
    """Valida exceções em generate_processing_times e simulate_plant."""
    rng = np.random.default_rng(0)

    # n_pieces inválido
    for bad_n in (0, -10, True, 3.5):
        with pytest.raises(ValueError):
            generate_processing_times(bad_n, (2.0, 3.0), (3.0, 4.0), rng)  # type: ignore[arg-type]

    # Limites inválidos em generate_processing_times
    for bad_bounds in ((4.0, 3.0), (-1.0, 2.0), (np.nan, 3.0), (1.0, np.inf), (True, 2.0), (1.0,)):
        with pytest.raises(ValueError):
            generate_processing_times(10, bad_bounds, (3.0, 4.0), rng)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            generate_processing_times(10, (2.0, 3.0), bad_bounds, rng)  # type: ignore[arg-type]

    ctrl = OpenLoopController()
    # T1/T2 não 1D, tamanhos divergentes, vazios ou com valores não finitos
    with pytest.raises(ValueError):
        simulate_plant(ctrl, np.ones((2, 2)), np.ones((2, 2)))
    with pytest.raises(ValueError):
        simulate_plant(ctrl, np.ones(5), np.ones(4))
    with pytest.raises(ValueError):
        simulate_plant(ctrl, np.empty(0), np.empty(0))
    with pytest.raises(ValueError):
        simulate_plant(ctrl, np.array([3.0, np.nan]), np.array([4.0, 4.0]))
    with pytest.raises(ValueError):
        simulate_plant(ctrl, np.array([3.0, 3.0]), np.array([4.0, np.inf]))

    # transport_1 / transport_2 inválidos
    t1, t2 = _deterministic_times(3)
    for bad_tau in (-1.0, np.nan, np.inf, True):
        with pytest.raises(ValueError):
            simulate_plant(ctrl, t1, t2, transport_1=bad_tau)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            simulate_plant(ctrl, t1, t2, transport_2=bad_tau)  # type: ignore[arg-type]
