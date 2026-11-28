"""Testes unitários para o pacote de Álgebra Max-Plus."""

from __future__ import annotations

import math

import numpy as np
import pytest

from maxplus import (
    ONE,
    ZERO,
    causalize_feedback,
    eigenvalue,
    eigenvectors,
    kleene_star,
    left_residuation,
    mp_eye,
    mp_power,
    oplus,
    otimes,
    right_residuation,
)


def _surrogate_model() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Retorna (A, B, v) do modelo Surrogate da planta com T1=3 e T2=4."""
    A = np.array(
        [
            [ZERO, 0.0, ZERO, ZERO],
            [ZERO, 3.0, ZERO, ZERO],
            [ZERO, 8.0, ZERO, 0.0],
            [ZERO, 12.0, ZERO, 4.0],
        ],
        dtype=np.float64,
    )
    B = np.array([[4.0], [7.0], [12.0], [16.0]], dtype=np.float64)
    v = np.asarray(otimes(B, ONE), dtype=np.float64)
    return A, B, v


# ---------------------------------------------------------------------------
# Testes de propriedades fundamentais (maxplus.core)
# ---------------------------------------------------------------------------


def test_core_constants_and_oplus() -> None:
    """Valida elementos neutros, comutatividade, associatividade, 1D/2D e broadcast de oplus."""
    assert ZERO == -np.inf
    assert ONE == 0.0

    # Escalares
    assert oplus(2.0, 5.0) == 5.0
    assert isinstance(oplus(2.0, 5.0), float)
    assert oplus(ZERO, -10.0) == -10.0
    assert oplus(ZERO, np.inf) == np.inf

    # Vetores 1D e combinação escalar-vetor
    u = np.array([1.0, ZERO, 4.0])
    v = np.array([3.0, -2.0, 2.0])
    np.testing.assert_array_equal(oplus(u, v), np.array([3.0, -2.0, 4.0]))
    np.testing.assert_array_equal(oplus(2.0, u), np.array([2.0, 2.0, 4.0]))

    # Matrizes 2D (idempotência, comutatividade, associatividade, neutro ZERO)
    A = np.array([[1.0, ZERO], [3.0, -2.0]])
    B = np.array([[ZERO, 4.0], [2.0, -5.0]])
    C = np.array([[0.0, 1.0], [5.0, ZERO]])

    np.testing.assert_array_equal(oplus(A, A), A)
    np.testing.assert_array_equal(oplus(A, B), oplus(B, A))
    np.testing.assert_array_equal(oplus(oplus(A, B), C), oplus(A, oplus(B, C)))
    np.testing.assert_array_equal(oplus(A, ZERO), A)

    # Erro de incompatibilidade de dimensões em oplus
    with pytest.raises(ValueError):
        oplus(np.zeros((2, 3)), np.zeros((3, 2)))


def test_core_otimes_all_modes_and_infinity_absorption() -> None:
    """Valida otimes em todos os modos (escalar, 1D, 2D, vazios) e (-inf) ⊗ (+inf) = -inf."""
    # Escalar x escalar + absorção de ZERO sobre +inf sem NaN
    assert otimes(3.0, 4.0) == 7.0
    assert isinstance(otimes(3.0, 4.0), float)
    assert otimes(ZERO, np.inf) == ZERO
    assert otimes(np.inf, ZERO) == ZERO
    assert otimes(np.inf, 5.0) == np.inf

    # Matriz x matriz com ZERO e +inf sem produzir NaN
    M = np.array([[ZERO, np.inf], [2.0, 3.0]])
    N = np.array([[np.inf, 1.0], [ZERO, 4.0]])
    prod = otimes(M, N)
    assert not np.isnan(prod).any()
    expected = np.array([[ZERO, np.inf], [np.inf, 7.0]])
    np.testing.assert_array_equal(prod, expected)

    # Escalar x matriz, matriz x escalar, escalar x vetor
    A = np.array([[ZERO, 2.0], [5.0, 0.0]])
    np.testing.assert_array_equal(otimes(3.0, A), np.array([[ZERO, 5.0], [8.0, 3.0]]))
    np.testing.assert_array_equal(otimes(A, ONE), A)
    np.testing.assert_array_equal(
        otimes(2.0, np.array([ZERO, 1.0, np.inf])), np.array([ZERO, 3.0, np.inf])
    )
    np.testing.assert_array_equal(
        otimes(ZERO, np.array([np.inf, 1.0])), np.array([ZERO, ZERO])
    )

    # Matriz x vetor 1D
    x = np.array([1.0, 4.0])
    np.testing.assert_array_equal(otimes(A, x), np.array([6.0, 6.0]))

    # Vetor 1D x matriz 2D
    row = np.array([2.0, ZERO])
    B = np.array([[1.0, 4.0, ZERO], [3.0, 0.0, 5.0]])
    np.testing.assert_array_equal(otimes(row, B), np.array([3.0, 6.0, ZERO]))

    # Vetor 1D x vetor 1D (produto interno Max-Plus)
    inner = otimes(np.array([1.0, ZERO, 4.0]), np.array([2.0, np.inf, 3.0]))
    assert inner == 7.0
    assert isinstance(inner, float)

    # Identidade multiplicativa e distributividade sobre oplus
    I2 = mp_eye(2)
    np.testing.assert_array_equal(otimes(A, I2), A)
    np.testing.assert_array_equal(otimes(I2, A), A)
    C = np.array([[1.0, ZERO], [0.0, 3.0]])
    D = np.array([[ZERO, 2.0], [4.0, 1.0]])
    np.testing.assert_array_equal(
        otimes(A, oplus(C, D)),
        oplus(otimes(A, C), otimes(A, D)),
    )

    # Dimensões internas vazias (máximo sobre conjunto vazio == ZERO)
    np.testing.assert_array_equal(
        otimes(np.empty((2, 0)), np.empty((0, 3))),
        np.full((2, 3), ZERO),
    )
    np.testing.assert_array_equal(
        otimes(np.empty((2, 0)), np.empty((0,))),
        np.full((2,), ZERO),
    )
    np.testing.assert_array_equal(
        otimes(np.empty((0,)), np.empty((0, 3))),
        np.full((3,), ZERO),
    )
    assert otimes(np.empty((0,)), np.empty((0,))) == ZERO


def test_core_otimes_errors() -> None:
    """Valida exceções de dimensões incompatíveis e rank > 2 em otimes."""
    with pytest.raises(ValueError):
        otimes(np.zeros((2, 2, 2)), np.zeros((2, 2)))
    with pytest.raises(ValueError):
        otimes(np.zeros((2, 2)), np.zeros((2, 2, 2)))
    with pytest.raises(ValueError):
        otimes(np.zeros((2, 3)), np.zeros((2, 2)))
    with pytest.raises(ValueError):
        otimes(np.zeros((2, 3)), np.zeros((2,)))
    with pytest.raises(ValueError):
        otimes(np.zeros((3,)), np.zeros((2, 3)))
    with pytest.raises(ValueError):
        otimes(np.zeros((2,)), np.zeros((3,)))


def test_core_mp_eye_mp_power_and_kleene_star() -> None:
    """Valida mp_eye, potências (0, 1, par, ímpar), estrela de Kleene e erros."""
    # mp_eye casos válidos e inválidos
    assert mp_eye(0).shape == (0, 0)
    np.testing.assert_array_equal(mp_eye(1), np.array([[ONE]]))
    for invalid_n in (-1, True, 2.5):
        with pytest.raises(ValueError):
            mp_eye(invalid_n)  # type: ignore[arg-type]

    # mp_power em matriz nilpotente e com expoentes 0, 1, 2, 3, 4
    A = np.array(
        [
            [ZERO, -1.0, ZERO],
            [ZERO, ZERO, -2.0],
            [ZERO, ZERO, ZERO],
        ]
    )
    np.testing.assert_array_equal(mp_power(A, 0), mp_eye(3))
    np.testing.assert_array_equal(mp_power(A, 1), A)
    np.testing.assert_array_equal(mp_power(A, 2), otimes(A, A))
    np.testing.assert_array_equal(mp_power(A, 3), np.full((3, 3), ZERO))

    # Matriz com ciclo nulo e ciclo negativo (lambda(G) == 0.0)
    G = np.array(
        [
            [0.0, -1.0, ZERO],
            [-2.0, -3.0, 0.0],
            [ZERO, 0.0, -1.0],
        ]
    )
    np.testing.assert_array_equal(
        mp_power(G, 4),
        otimes(otimes(otimes(G, G), G), G),
    )

    # Estrela de Kleene: matriz acíclica e matriz com ciclos negativos/nulos
    A_star = kleene_star(A)
    expected_star = np.array(
        [
            [0.0, -1.0, -3.0],
            [ZERO, 0.0, -2.0],
            [ZERO, ZERO, 0.0],
        ]
    )
    np.testing.assert_array_equal(A_star, expected_star)
    np.testing.assert_array_equal(A_star, oplus(mp_eye(3), otimes(A, A_star)))

    G_star = kleene_star(G)
    np.testing.assert_array_equal(G_star, oplus(mp_eye(3), otimes(G, G_star)))

    # Casos de borda de kleene_star: n == 0, n == 1, n == 2
    assert kleene_star(np.empty((0, 0))).shape == (0, 0)
    np.testing.assert_array_equal(kleene_star(np.array([[-2.0]])), np.array([[0.0]]))
    C2 = np.array([[ZERO, -1.0], [-2.0, ZERO]])
    np.testing.assert_array_equal(kleene_star(C2), np.array([[0.0, -1.0], [-2.0, 0.0]]))

    # Erros de validação em mp_power e kleene_star
    with pytest.raises(ValueError):
        mp_power(np.zeros((2, 3)), 2)
    with pytest.raises(ValueError):
        mp_power(np.zeros((3,)), 2)
    for invalid_k in (-1, True, 1.5):
        with pytest.raises(ValueError):
            mp_power(np.zeros((2, 2)), invalid_k)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        kleene_star(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        kleene_star(np.zeros((2,)))


# ---------------------------------------------------------------------------
# Testes de residuação (maxplus.residuation)
# ---------------------------------------------------------------------------


def test_residuation_galois_properties_and_duality() -> None:
    """Valida propriedades de adjunção, maximalidade e dualidade por transposição."""
    A = np.array([[1.0, ZERO], [3.0, 2.0], [ZERO, 5.0]])
    B = np.array([[4.0, 6.0], [7.0, 5.0], [8.0, 9.0]])

    X_left = left_residuation(A, B)
    assert X_left.shape == (2, 2)
    # A otimes (A \ B) <= B
    assert np.all(otimes(A, X_left) <= B + 1e-12)
    # Maximalidade: aumentar qualquer entrada finita viola A otimes X <= B
    for i in range(X_left.shape[0]):
        for j in range(X_left.shape[1]):
            if np.isfinite(X_left[i, j]):
                perturbed = X_left.copy()
                perturbed[i, j] += 1e-3
                assert np.any(otimes(A, perturbed) > B)

    # Dualidade: (B / C)^T == C^T \ B^T e (B / C) otimes C <= B
    C = np.array([[2.0, ZERO], [1.0, 4.0]])
    X_right = right_residuation(B, C)
    assert X_right.shape == (3, 2)
    assert np.all(otimes(X_right, C) <= B + 1e-12)
    np.testing.assert_allclose(X_right.T, left_residuation(C.T, B.T))


def test_residuation_all_shapes_and_empty_dimensions() -> None:
    """Valida left_residuation e right_residuation em escalar, 1D, 2D e dimensões vazias."""
    # Escalar \ escalar e escalar \ array
    assert left_residuation(3.0, 10.0) == 7.0
    assert isinstance(left_residuation(3.0, 10.0), float)
    np.testing.assert_array_equal(
        left_residuation(2.0, np.array([5.0, ZERO, np.inf])),
        np.array([3.0, ZERO, np.inf]),
    )
    np.testing.assert_array_equal(
        left_residuation(ZERO, np.array([[ZERO, 1.0]])),
        np.array([[np.inf, np.inf]]),
    )

    # 2D \ 1D: A otimes (A \ b) <= b
    A = np.array([[1.0, ZERO], [3.0, 2.0], [ZERO, 5.0]])
    b = np.array([4.0, 7.0, 8.0])
    x_left = left_residuation(A, b)
    assert x_left.shape == (2,)
    np.testing.assert_allclose(x_left, np.array([3.0, 3.0]))
    assert np.all(otimes(A, x_left) <= b + 1e-12)

    # 1D \ 1D: a otimes (a \ b) <= b
    a_vec = np.array([1.0, 3.0, ZERO])
    s_left = left_residuation(a_vec, b)
    assert isinstance(s_left, float)
    assert s_left == pytest.approx(3.0)
    assert np.all(otimes(a_vec, s_left) <= b + 1e-12)

    # Dimensões internas vazias em left_residuation
    np.testing.assert_array_equal(
        left_residuation(np.empty((0, 2)), np.empty((0, 3))),
        np.full((2, 3), np.inf),
    )
    np.testing.assert_array_equal(
        left_residuation(np.empty((0, 2)), np.empty((0,))),
        np.full((2,), np.inf),
    )
    assert left_residuation(np.empty((0,)), np.empty((0,))) == np.inf

    # Escalar / escalar e array / escalar
    assert right_residuation(10.0, 3.0) == 7.0
    assert isinstance(right_residuation(10.0, 3.0), float)
    np.testing.assert_array_equal(
        right_residuation(np.array([[5.0, ZERO]]), 2.0),
        np.array([[3.0, ZERO]]),
    )
    np.testing.assert_array_equal(
        right_residuation(np.array([ZERO, 4.0]), ZERO),
        np.array([np.inf, np.inf]),
    )

    # 1D / 2D: (b / A_row) otimes A_row <= b
    A_row = np.array([[1.0, 3.0, ZERO], [ZERO, 2.0, 5.0]])
    x_right = right_residuation(b, A_row)
    assert x_right.shape == (2,)
    np.testing.assert_allclose(x_right, np.array([3.0, 3.0]))
    assert np.all(otimes(x_right, A_row) <= b + 1e-12)

    # 1D / 1D: (b / a_vec) otimes a_vec <= b
    s_right = right_residuation(b, a_vec)
    assert isinstance(s_right, float)
    assert s_right == pytest.approx(3.0)
    assert np.all(otimes(s_right, a_vec) <= b + 1e-12)

    # Dimensões internas vazias em right_residuation
    np.testing.assert_array_equal(
        right_residuation(np.empty((2, 0)), np.empty((3, 0))),
        np.full((2, 3), np.inf),
    )
    np.testing.assert_array_equal(
        right_residuation(np.empty((0,)), np.empty((2, 0))),
        np.full((2,), np.inf),
    )
    assert right_residuation(np.empty((0,)), np.empty((0,))) == np.inf


def test_residuation_infinite_rules() -> None:
    """Valida regras de infinitos: den=ZERO -> +inf; num=ZERO com den finito -> ZERO."""
    # Denominador -inf -> +inf (mesmo se numerador for -inf); num=-inf com den finito -> -inf
    A = np.array([[ZERO, 2.0], [ZERO, ZERO]])
    B = np.array([[ZERO], [ZERO]])
    res_left = left_residuation(A, B)
    assert not np.isnan(res_left).any()
    np.testing.assert_array_equal(res_left, np.array([[np.inf], [ZERO]]))

    res_right = right_residuation(
        np.array([[ZERO, 5.0]]),
        np.array([[ZERO, ZERO], [2.0, ZERO]]),
    )
    assert not np.isnan(res_right).any()
    np.testing.assert_array_equal(res_right, np.array([[np.inf, ZERO]]))

    # (+inf) / (+inf) = +inf e finito / (+inf) = ZERO sem NaN
    assert left_residuation(np.inf, np.inf) == np.inf
    assert left_residuation(np.inf, 5.0) == ZERO
    assert right_residuation(np.inf, np.inf) == np.inf
    assert right_residuation(5.0, np.inf) == ZERO
    assert right_residuation(ZERO, 3.0) == ZERO
    assert left_residuation(3.0, ZERO) == ZERO


def test_residuation_errors() -> None:
    """Valida exceções de rank > 2 e dimensões incompatíveis na residuação."""
    # left_residuation
    with pytest.raises(ValueError):
        left_residuation(np.zeros((2, 2, 2)), np.zeros((2, 2)))
    with pytest.raises(ValueError):
        left_residuation(np.zeros((2, 2)), np.zeros((3, 2)))
    with pytest.raises(ValueError):
        left_residuation(np.zeros((3, 2)), np.zeros((2,)))
    with pytest.raises(ValueError):
        left_residuation(np.zeros((2,)), np.zeros((3,)))
    with pytest.raises(ValueError):
        left_residuation(np.zeros((2,)), np.zeros((2, 2)))
    with pytest.raises(ValueError):
        left_residuation(np.zeros((2, 2)), 1.0)

    # right_residuation
    with pytest.raises(ValueError):
        right_residuation(np.zeros((2, 2)), np.zeros((2, 2, 2)))
    with pytest.raises(ValueError):
        right_residuation(np.zeros((2, 3)), np.zeros((2, 2)))
    with pytest.raises(ValueError):
        right_residuation(np.zeros((2,)), np.zeros((2, 3)))
    with pytest.raises(ValueError):
        right_residuation(np.zeros((2,)), np.zeros((3,)))
    with pytest.raises(ValueError):
        right_residuation(np.zeros((2, 2)), np.zeros((2,)))
    with pytest.raises(ValueError):
        right_residuation(1.0, np.zeros((2, 2)))


# ---------------------------------------------------------------------------
# Testes espectrais gerais (maxplus.spectral)
# ---------------------------------------------------------------------------


def test_spectral_acyclic_empty_scalar_and_negative_cycle() -> None:
    """Valida eigenvalue e eigenvectors para matriz vazia, 1x1, acíclica e ciclo negativo."""
    # Matriz vazia (0 x 0)
    empty = np.empty((0, 0))
    assert eigenvalue(empty) == ZERO
    assert eigenvectors(empty).shape == (0, 0)

    # Matriz 1 x 1 com ciclo próprio
    scalar_mat = np.array([[5.0]])
    assert eigenvalue(scalar_mat) == pytest.approx(5.0)
    vecs_1x1 = eigenvectors(scalar_mat)
    assert vecs_1x1.shape == (1, 1)
    np.testing.assert_allclose(otimes(scalar_mat, vecs_1x1[:, 0]), otimes(5.0, vecs_1x1[:, 0]))

    # Matriz acíclica (sem ciclos) -> autovalor ZERO, sem autovetores finitos
    acyclic = np.array([[ZERO, 2.0], [ZERO, ZERO]])
    assert eigenvalue(acyclic) == ZERO
    assert eigenvectors(acyclic).shape == (2, 0)
    assert eigenvectors(acyclic, lam=ZERO).shape == (2, 0)

    # Ciclo com peso negativo (com lam=None e lam explícito)
    neg_cycle = np.array([[ZERO, -1.0], [-3.0, ZERO]])
    lam = eigenvalue(neg_cycle)
    assert lam == pytest.approx(-2.0)

    vecs_auto = eigenvectors(neg_cycle)
    vecs_explicit = eigenvectors(neg_cycle, lam=lam)
    np.testing.assert_allclose(vecs_auto, vecs_explicit)
    assert vecs_explicit.shape == (2, 2)
    for idx in range(vecs_explicit.shape[1]):
        v = vecs_explicit[:, idx]
        np.testing.assert_allclose(otimes(neg_cycle, v), otimes(lam, v))

    # Autovalor explícito maior que lambda(A) não gera nós críticos (diagonal < 0)
    assert eigenvectors(neg_cycle, lam=5.0).shape == (2, 0)


def test_causalize_feedback_already_causal_and_edge_cases() -> None:
    """Valida causalize_feedback em l = 0, ruído numérico próximo de zero e matriz ZERO."""
    A, B, _ = _surrogate_model()
    C_1 = np.array([[ZERO, 0.0, ZERO, ZERO]], dtype=np.float64)

    # Controlador já causal em l = 0
    l_zero, f_causal = causalize_feedback(A, B, C_1, np.array([[2.5]]))
    assert l_zero == 0
    np.testing.assert_allclose(f_causal, np.array([[ZERO, 2.5, ZERO, ZERO]]))

    # Pequeno ruído negativo de ponto flutuante (~ -1e-15) é saneado para 0.0 em l = 0
    l_snap, f_snap = causalize_feedback(A, B, C_1, np.array([[-1e-15]]))
    assert l_snap == 0
    np.testing.assert_array_equal(f_snap, np.array([[ZERO, 0.0, ZERO, ZERO]]))

    # Realimentação nula (toda ZERO) é trivialmente causal em l = 0
    l_null, f_null = causalize_feedback(A, B, C_1, np.array([[ZERO]]))
    assert l_null == 0
    np.testing.assert_array_equal(f_null, np.full((1, 4), ZERO))


def test_spectral_validation_errors() -> None:
    """Valida exceções de entrada inválida em eigenvalue, eigenvectors e causalize_feedback."""
    with pytest.raises(ValueError):
        eigenvalue(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        eigenvalue(np.zeros((3,)))
    with pytest.raises(ValueError):
        eigenvectors(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        eigenvectors(np.zeros((3,)))

    A, B, _ = _surrogate_model()
    C_2 = np.array([[ZERO, ZERO, ZERO, 0.0]])
    for invalid_max_l in (-1, True, 1.5):
        with pytest.raises(ValueError):
            causalize_feedback(A, B, C_2, np.array([[-12.0]]), max_l=invalid_max_l)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        causalize_feedback(np.zeros((2, 3)), B, C_2, np.array([[0.0]]))
    with pytest.raises(ValueError):
        causalize_feedback(A, B, C_2, np.array([[-12.0]]), max_l=2)
    with pytest.raises(ValueError):
        causalize_feedback(A, B, C_2, np.array([[-1.0]]), max_l=0)


# ---------------------------------------------------------------------------
# Testes do Modelo Surrogate da Planta (T1 = 3, T2 = 4)
# ---------------------------------------------------------------------------


def test_surrogate_eigenvalue_and_eigenvectors() -> None:
    """Teste 1: Valida eigenvalue(A) == 4.0 e autovetores associados."""
    A, _, _ = _surrogate_model()
    lam = eigenvalue(A)
    assert lam == pytest.approx(4.0)

    vecs = eigenvectors(A)
    assert vecs.shape == (4, 1)
    v = vecs[:, 0]
    np.testing.assert_allclose(otimes(A, v), otimes(lam, v))

    # Validação também com lam passado explicitamente
    np.testing.assert_allclose(eigenvectors(A, lam=lam), vecs)


def test_surrogate_scenario_2_feedback_z1() -> None:
    """Teste 2 (Cenário 2 — Realimentação em z1): F_max = [[-3.0]], l = 1."""
    A, B, v = _surrogate_model()
    lam = eigenvalue(A)
    C_1 = np.array([[ZERO, 0.0, ZERO, ZERO]], dtype=np.float64)

    # F_max = B \ (lambda otimes v) / (C_1 otimes v)
    left_part = left_residuation(B, otimes(lam, v))
    F_max = right_residuation(left_part, otimes(C_1, v))
    np.testing.assert_allclose(F_max, np.array([[-3.0]]))

    l_val, F_causal = causalize_feedback(A, B, C_1, F_max)
    assert l_val == 1
    expected_F_causal = np.array([[ZERO, 1.0, ZERO, ZERO]], dtype=np.float64)
    np.testing.assert_allclose(F_causal, expected_F_causal)


def test_surrogate_scenario_3_feedback_z2() -> None:
    """Teste 3 (Cenário 3 — Realimentação em z2): F_max = [[-12.0]], l = 3."""
    A, B, v = _surrogate_model()
    lam = eigenvalue(A)
    C_2 = np.array([[ZERO, ZERO, ZERO, 0.0]], dtype=np.float64)

    # F_max = B \ (lambda otimes v) / (C_2 otimes v)
    left_part = left_residuation(B, otimes(lam, v))
    F_max = right_residuation(left_part, otimes(C_2, v))
    np.testing.assert_allclose(F_max, np.array([[-12.0]]))

    l_val, F_causal = causalize_feedback(A, B, C_2, F_max)
    assert l_val == 3
    expected_F_causal = np.array([[ZERO, 8.0, ZERO, 0.0]], dtype=np.float64)
    np.testing.assert_allclose(F_causal, expected_F_causal)


def test_surrogate_scenario_4_dynamic_control() -> None:
    """Teste 4 (Cenário 4 — Controle Dinâmico): eigenvalue(B otimes C_2) == 16.0."""
    A, B, _ = _surrogate_model()
    lam = eigenvalue(A)
    C_2 = np.array([[ZERO, ZERO, ZERO, 0.0]], dtype=np.float64)

    bc_eig = eigenvalue(otimes(B, C_2))
    assert bc_eig == pytest.approx(16.0)
    assert math.ceil(bc_eig / lam) == 4


# ---------------------------------------------------------------------------
# Validação Cruzada — Benchmarks Analíticos da P2
# ---------------------------------------------------------------------------


def _assert_maxplus_proportional(v1: np.ndarray, v2: np.ndarray) -> None:
    """Verifica proporcionalidade em Álgebra Max-Plus (diferença constante entre coordenadas)."""
    diff = np.asarray(v1, dtype=np.float64) - np.asarray(v2, dtype=np.float64)
    np.testing.assert_allclose(diff, diff[0], atol=1e-12)


def test_p2_benchmark_1_sparse_3x3_spectral() -> None:
    """Benchmark 1 (Questão 2 da P2): autovalor 2.7 e autovetor proporcional a [-5.4, 0.0, -2.7]."""
    A = np.array(
        [
            [2.0, ZERO, 0.0],
            [2.01, 2.7, 0.01],
            [ZERO, 0.0, ZERO],
        ],
        dtype=np.float64,
    )

    lam = eigenvalue(A)
    assert lam == pytest.approx(2.7)

    vecs = eigenvectors(A)
    assert vecs.shape == (3, 1)
    v = vecs[:, 0]
    _assert_maxplus_proportional(v, np.array([-5.4, 0.0, -2.7]))
    _assert_maxplus_proportional(v, np.array([0.0, 5.4, 2.7]))
    np.testing.assert_allclose(otimes(A, v), otimes(lam, v), atol=1e-12)


def test_p2_benchmark_2_dense_3x3_spectral_and_residuation() -> None:
    """Benchmark 2 (Questão 4 da P2): autovalor 6.2, residuação e maior autovetor <= b."""
    A = np.array(
        [
            [3.2, 4.8, 7.5],
            [5.4, 2.4, 8.2],
            [3.4, 1.4, 6.2],
        ],
        dtype=np.float64,
    )
    b = np.array([9.8, 10.4, 5.6], dtype=np.float64)

    lam = eigenvalue(A)
    assert lam == pytest.approx(6.2)

    vecs = eigenvectors(A)
    assert vecs.shape == (3, 1)
    v_base = np.array([1.3, 2.0, 0.0], dtype=np.float64)
    _assert_maxplus_proportional(vecs[:, 0], v_base)
    np.testing.assert_allclose(otimes(A, vecs[:, 0]), otimes(lam, vecs[:, 0]))

    x_res = left_residuation(A, b)
    np.testing.assert_allclose(x_res, np.array([2.2, 4.2, -0.6]))

    # Maior escalar c = v_base \ (A \ b) e maior autovetor v = c otimes v_base tal que A otimes v <= b
    c = left_residuation(v_base, x_res)
    assert c == pytest.approx(-0.6)
    v_max = otimes(c, v_base)
    np.testing.assert_allclose(v_max, np.array([0.7, 1.4, -0.6]))
    np.testing.assert_allclose(otimes(A, v_max), otimes(lam, v_max))
    assert np.all(otimes(A, v_max) <= b + 1e-12)


def test_p2_benchmark_3_implicit_equation_kleene_star() -> None:
    """Benchmark 3: equação implícita x = A otimes x oplus b resolvida via estrela de Kleene."""
    A = np.array(
        [
            [ZERO, 3.1],
            [-4.3, ZERO],
        ],
        dtype=np.float64,
    )
    b = np.array([6.3, 7.5], dtype=np.float64)

    x = otimes(kleene_star(A), b)
    np.testing.assert_allclose(x, np.array([10.6, 7.5]))
    np.testing.assert_allclose(x, oplus(otimes(A, x), b))
