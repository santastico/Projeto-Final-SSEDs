"""Operações fundamentais e aritmética matricial em Álgebra Max-Plus."""

from __future__ import annotations

from typing import Union

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
MaxPlusValue = Union[float, FloatArray]

ZERO: float = -np.inf
ONE: float = 0.0


def _as_float_array(value: ArrayLike) -> FloatArray:
    """Converte uma entrada compatível com array em ``np.ndarray`` de float64."""
    return np.asarray(value, dtype=np.float64)


def _mp_elementwise_otimes(x: FloatArray, y: FloatArray) -> FloatArray:
    """Calcula a multiplicação escalar Max-Plus (adição usual) tratando ZERO.

    Na álgebra Max-Plus completa, o elemento neutro aditivo ``ZERO`` (-inf) é
    absorvente para ``otimes``, garantindo ``(-inf) otimes (+inf) = -inf`` sem
    gerar ``NaN``.
    """
    with np.errstate(invalid="ignore"):
        result = x + y
    zero_mask = (x == ZERO) | (y == ZERO)
    return np.where(zero_mask, ZERO, result)


def oplus(A: ArrayLike, B: ArrayLike) -> MaxPlusValue:
    """Adição Max-Plus elemento a elemento: ``(A oplus B)_ij = max(A_ij, B_ij)``.

    Args:
        A: Escalar, vetor ou matriz em Álgebra Max-Plus.
        B: Escalar, vetor ou matriz com formato compatível para broadcast com ``A``.

    Returns:
        Máximo elemento a elemento entre ``A`` e ``B`` (``float`` se ambos forem
        escalares; ``np.ndarray`` caso contrário).
    """
    a = _as_float_array(A)
    b = _as_float_array(B)
    result = np.maximum(a, b)
    if result.ndim == 0:
        return float(result)
    return result


def otimes(A: ArrayLike, B: ArrayLike) -> MaxPlusValue:
    """Multiplicação Max-Plus suportando escalares, vetores e matrizes.

    Para matrizes ``A`` (m x k) e ``B`` (k x n), calcula:
    ``(A otimes B)_ij = max_p (A_ip + B_pj)``.

    Args:
        A: Escalar, vetor 1D ou matriz 2D.
        B: Escalar, vetor 1D ou matriz 2D.

    Returns:
        Produto Max-Plus entre ``A`` e ``B``.

    Raises:
        ValueError: Se as dimensões forem incompatíveis ou tiverem rank > 2.
    """
    a = _as_float_array(A)
    b = _as_float_array(B)

    if a.ndim > 2 or b.ndim > 2:
        raise ValueError(
            f"otimes suporta apenas escalares, vetores 1D e matrizes 2D; "
            f"recebido ndim={a.ndim} e ndim={b.ndim}."
        )

    # Escalar com escalar, vetor ou matriz
    if a.ndim == 0 or b.ndim == 0:
        result = _mp_elementwise_otimes(a, b)
        if result.ndim == 0:
            return float(result)
        return result

    # Matriz x Matriz
    if a.ndim == 2 and b.ndim == 2:
        if a.shape[1] != b.shape[0]:
            raise ValueError(
                f"Dimensões incompatíveis para otimes: {a.shape} e {b.shape}."
            )
        if a.shape[1] == 0:
            return np.full((a.shape[0], b.shape[1]), ZERO, dtype=np.float64)
        terms = _mp_elementwise_otimes(a[:, :, np.newaxis], b[np.newaxis, :, :])
        return np.max(terms, axis=1)

    # Matriz x Vetor
    if a.ndim == 2 and b.ndim == 1:
        if a.shape[1] != b.shape[0]:
            raise ValueError(
                f"Dimensões incompatíveis para otimes: {a.shape} e {b.shape}."
            )
        if a.shape[1] == 0:
            return np.full((a.shape[0],), ZERO, dtype=np.float64)
        terms = _mp_elementwise_otimes(a, b[np.newaxis, :])
        return np.max(terms, axis=1)

    # Vetor x Matriz
    if a.ndim == 1 and b.ndim == 2:
        if a.shape[0] != b.shape[0]:
            raise ValueError(
                f"Dimensões incompatíveis para otimes: {a.shape} e {b.shape}."
            )
        if a.shape[0] == 0:
            return np.full((b.shape[1],), ZERO, dtype=np.float64)
        terms = _mp_elementwise_otimes(a[:, np.newaxis], b)
        return np.max(terms, axis=0)

    # Vetor x Vetor (produto interno Max-Plus)
    if a.shape[0] != b.shape[0]:
        raise ValueError(
            f"Dimensões incompatíveis para otimes: {a.shape} e {b.shape}."
        )
    if a.shape[0] == 0:
        return ZERO
    return float(np.max(_mp_elementwise_otimes(a, b)))


def mp_eye(n: int) -> FloatArray:
    """Cria a matriz identidade Max-Plus de ordem ``n x n``.

    Possui ``ONE`` (0.0) na diagonal principal e ``ZERO`` (-inf) fora dela.

    Args:
        n: Dimensão da matriz quadrada (``n >= 0``).

    Returns:
        Matriz identidade Max-Plus de formato ``(n, n)``.

    Raises:
        ValueError: Se ``n`` não for um inteiro não negativo.
    """
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0:
        raise ValueError(f"A dimensão n deve ser um inteiro >= 0; recebido {n!r}.")
    size = int(n)
    identity = np.full((size, size), ZERO, dtype=np.float64)
    np.fill_diagonal(identity, ONE)
    return identity


def mp_power(A: ArrayLike, k: int) -> FloatArray:
    """Calcula a potência matricial Max-Plus ``A^{otimes k}``.

    Args:
        A: Matriz quadrada ``(n, n)``.
        k: Expoente inteiro não negativo. Para ``k == 0``, retorna ``mp_eye(n)``.

    Returns:
        Matriz ``A`` elevada à potência Max-Plus ``k``.

    Raises:
        ValueError: Se ``A`` não for matriz 2D quadrada ou se ``k < 0``.
    """
    a = _as_float_array(A)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"A matriz deve ser 2D quadrada; recebido shape={a.shape}.")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 0:
        raise ValueError(f"O expoente k deve ser um inteiro >= 0; recebido {k!r}.")

    exp = int(k)
    n = a.shape[0]
    if exp == 0:
        return mp_eye(n)
    if exp == 1:
        return a.copy()

    result: FloatArray = mp_eye(n)
    base: FloatArray = a.copy()
    while exp > 0:
        if exp & 1:
            result = np.asarray(otimes(result, base), dtype=np.float64)
        exp >>= 1
        if exp > 0:
            base = np.asarray(otimes(base, base), dtype=np.float64)
    return result


def kleene_star(A: ArrayLike) -> FloatArray:
    """Calcula a estrela de Kleene ``A* = I oplus A oplus A^2 oplus ... oplus A^{n-1}``.

    Args:
        A: Matriz quadrada ``(n, n)``.

    Returns:
        Matriz estrela de Kleene truncada até a potência ``n - 1``.

    Raises:
        ValueError: Se ``A`` não for matriz 2D quadrada.
    """
    a = _as_float_array(A)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"A matriz deve ser 2D quadrada; recebido shape={a.shape}.")

    n = a.shape[0]
    result = mp_eye(n)
    if n <= 1:
        return result

    power = a.copy()
    result = np.asarray(oplus(result, power), dtype=np.float64)
    for _ in range(2, n):
        power = np.asarray(otimes(power, a), dtype=np.float64)
        result = np.asarray(oplus(result, power), dtype=np.float64)
    return result
