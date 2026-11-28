"""Teoria de residuação e solução de inequações lineares em Álgebra Max-Plus."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from maxplus.core import ZERO, FloatArray, MaxPlusValue


def _as_float_array(value: ArrayLike) -> FloatArray:
    """Converte uma entrada compatível com array em ``np.ndarray`` de float64."""
    return np.asarray(value, dtype=np.float64)


def _mp_residuation_diff(numerator: FloatArray, denominator: FloatArray) -> FloatArray:
    """Calcula a diferença elementar ``numerator - denominator`` na residuação.

    Regras de infinitos na álgebra Max-Plus completa:
    - Se ``denominator == -inf`` (ZERO), o resultado é ``+inf`` (não restringe o
      mínimo), inclusive quando ``numerator == -inf``.
    - Se ``numerator == +inf`` e ``denominator == +inf``, o resultado é ``+inf``
      pois ``(+inf) otimes x <= +inf`` é satisfeito para todo ``x``.
    """
    with np.errstate(invalid="ignore"):
        diff = numerator - denominator
    unconstrained = (denominator == ZERO) | (
        (numerator == np.inf) & (denominator == np.inf)
    )
    return np.where(unconstrained, np.inf, diff)


def left_residuation(A: ArrayLike, B: ArrayLike) -> MaxPlusValue:
    """Calcula a residuação à esquerda ``A \\ B`` (maior ``X`` tal que ``A otimes X <= B``).

    Para matrizes ``A`` (m x p) e ``B`` (m x n), o resultado tem formato (p x n) com:
    ``(A \\ B)_ij = min_k (B_kj - A_ki)``.

    Args:
        A: Escalar, vetor 1D ou matriz 2D no lado esquerdo da inequação.
        B: Escalar, vetor 1D ou matriz 2D no lado direito da inequação.

    Returns:
        Maior solução ``X`` de ``A otimes X <= B``.

    Raises:
        ValueError: Se as dimensões forem incompatíveis ou tiverem rank > 2.
    """
    a = _as_float_array(A)
    b = _as_float_array(B)

    if a.ndim > 2 or b.ndim > 2:
        raise ValueError(
            f"left_residuation suporta apenas escalares, vetores 1D e matrizes 2D; "
            f"recebido ndim={a.ndim} e ndim={b.ndim}."
        )

    if a.ndim == 0:
        result = _mp_residuation_diff(b, a)
        if result.ndim == 0:
            return float(result)
        return result

    if a.ndim == 2 and b.ndim == 2:
        if a.shape[0] != b.shape[0]:
            raise ValueError(
                f"Dimensões incompatíveis para left_residuation: {a.shape} e {b.shape}."
            )
        if a.shape[0] == 0:
            return np.full((a.shape[1], b.shape[1]), np.inf, dtype=np.float64)
        diffs = _mp_residuation_diff(b[:, np.newaxis, :], a[:, :, np.newaxis])
        return np.min(diffs, axis=0)

    if a.ndim == 2 and b.ndim == 1:
        if a.shape[0] != b.shape[0]:
            raise ValueError(
                f"Dimensões incompatíveis para left_residuation: {a.shape} e {b.shape}."
            )
        if a.shape[0] == 0:
            return np.full((a.shape[1],), np.inf, dtype=np.float64)
        diffs = _mp_residuation_diff(b[:, np.newaxis], a)
        return np.min(diffs, axis=0)

    if a.ndim == 1 and b.ndim == 1:
        if a.shape[0] != b.shape[0]:
            raise ValueError(
                f"Dimensões incompatíveis para left_residuation: {a.shape} e {b.shape}."
            )
        if a.shape[0] == 0:
            return float(np.inf)
        return float(np.min(_mp_residuation_diff(b, a)))

    raise ValueError(
        f"Combinação de dimensões não suportada em left_residuation: "
        f"{a.shape} e {b.shape}."
    )


def right_residuation(B: ArrayLike, A: ArrayLike) -> MaxPlusValue:
    """Calcula a residuação à direita ``B / A`` (maior ``X`` tal que ``X otimes A <= B``).

    Para matrizes ``B`` (m x n) e ``A`` (p x n), o resultado tem formato (m x p) com:
    ``(B / A)_ij = min_k (B_ik - A_jk)``.

    Args:
        B: Escalar, vetor 1D ou matriz 2D (numerador / limite superior).
        A: Escalar, vetor 1D ou matriz 2D (denominador à direita).

    Returns:
        Maior solução ``X`` de ``X otimes A <= B``.

    Raises:
        ValueError: Se as dimensões forem incompatíveis ou tiverem rank > 2.
    """
    b = _as_float_array(B)
    a = _as_float_array(A)

    if a.ndim > 2 or b.ndim > 2:
        raise ValueError(
            f"right_residuation suporta apenas escalares, vetores 1D e matrizes 2D; "
            f"recebido ndim={b.ndim} e ndim={a.ndim}."
        )

    if a.ndim == 0:
        result = _mp_residuation_diff(b, a)
        if result.ndim == 0:
            return float(result)
        return result

    if b.ndim == 2 and a.ndim == 2:
        if b.shape[1] != a.shape[1]:
            raise ValueError(
                f"Dimensões incompatíveis para right_residuation: {b.shape} e {a.shape}."
            )
        if b.shape[1] == 0:
            return np.full((b.shape[0], a.shape[0]), np.inf, dtype=np.float64)
        diffs = _mp_residuation_diff(b[:, np.newaxis, :], a[np.newaxis, :, :])
        return np.min(diffs, axis=2)

    if b.ndim == 1 and a.ndim == 2:
        if b.shape[0] != a.shape[1]:
            raise ValueError(
                f"Dimensões incompatíveis para right_residuation: {b.shape} e {a.shape}."
            )
        if b.shape[0] == 0:
            return np.full((a.shape[0],), np.inf, dtype=np.float64)
        diffs = _mp_residuation_diff(b[np.newaxis, :], a)
        return np.min(diffs, axis=1)

    if b.ndim == 1 and a.ndim == 1:
        if b.shape[0] != a.shape[0]:
            raise ValueError(
                f"Dimensões incompatíveis para right_residuation: {b.shape} e {a.shape}."
            )
        if b.shape[0] == 0:
            return float(np.inf)
        return float(np.min(_mp_residuation_diff(b, a)))

    raise ValueError(
        f"Combinação de dimensões não suportada em right_residuation: "
        f"{b.shape} e {a.shape}."
    )
