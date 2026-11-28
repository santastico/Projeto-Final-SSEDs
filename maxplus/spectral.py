"""Análise espectral, autovalores e ciclos críticos em Álgebra Max-Plus."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from maxplus.core import ONE, ZERO, FloatArray, oplus, otimes


def eigenvalue(A: ArrayLike) -> float:
    """Calcula o maior autovalor Max-Plus ``lambda(A)`` (máximo ciclo médio).

    Usa a caracterização exata via traço das potências matriciais:
    ``lambda(A) = max_{k=1..n} (max_i (A^{otimes k})_ii / k)``.

    Args:
        A: Matriz quadrada ``(n, n)``.

    Returns:
        Maior peso médio de circuito do grafo de precedência associado a ``A``,
        ou ``ZERO`` (-inf) caso o grafo seja acíclico.

    Raises:
        ValueError: Se ``A`` não for uma matriz 2D quadrada.
    """
    a = np.asarray(A, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"A matriz deve ser 2D quadrada; recebido shape={a.shape}.")

    n = a.shape[0]
    if n == 0:
        return ZERO

    lam = ZERO
    power = a.copy()
    for k in range(1, n + 1):
        diag_max = float(np.max(np.diag(power)))
        if diag_max > ZERO:
            lam = max(lam, diag_max / k)
        if k < n:
            power = np.asarray(otimes(power, a), dtype=np.float64)
    return float(lam)


def eigenvectors(A: ArrayLike, lam: float | None = None) -> FloatArray:
    """Calcula os autovetores fundamentais associados ao autovalor ``lam``.

    Constrói ``M = (-lam) otimes A`` e ``M_v = M oplus M^2 oplus ... oplus M^n``,
    retornando as colunas ``i`` de ``M_v`` tais que ``np.isclose(M_v[i, i], 0.0)``.

    Args:
        A: Matriz quadrada ``(n, n)``.
        lam: Autovalor de referência. Se ``None``, calcula ``eigenvalue(A)``.

    Returns:
        Matriz 2D de formato ``(n, k)`` cujas colunas são os autovetores
        correspondentes aos nós críticos. Retorna array de formato ``(n, 0)``
        quando ``lam`` não é finito (ex.: grafo acíclico) ou nenhum nó satisfaz
        o critério diagonal.

    Raises:
        ValueError: Se ``A`` não for uma matriz 2D quadrada.
    """
    a = np.asarray(A, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"A matriz deve ser 2D quadrada; recebido shape={a.shape}.")

    n = a.shape[0]
    eigval = eigenvalue(a) if lam is None else float(lam)
    if n == 0 or not np.isfinite(eigval):
        return np.empty((n, 0), dtype=np.float64)

    m_mat = np.asarray(otimes(-eigval, a), dtype=np.float64)
    m_v = m_mat.copy()
    power = m_mat.copy()
    for _ in range(2, n + 1):
        power = np.asarray(otimes(power, m_mat), dtype=np.float64)
        m_v = np.asarray(oplus(m_v, power), dtype=np.float64)

    critical_mask = np.isclose(np.diag(m_v), ONE)
    return m_v[:, critical_mask]


def causalize_feedback(
    A: ArrayLike,
    B: ArrayLike,
    C: ArrayLike,
    F: ArrayLike,
    max_l: int = 20,
) -> tuple[int, FloatArray]:
    """Causaliza a matriz de realimentação via substituição sucessiva do estado.

    Determina o menor inteiro ``l >= 0`` tal que:
    ``F_causal = F otimes C otimes (A oplus B otimes F otimes C)^{otimes l}``
    seja causal, isto é, todas as entradas diferentes de ``ZERO`` (-inf) sejam
    maiores ou iguais a zero.

    Args:
        A: Matriz de dinâmica da planta ``(n, n)``.
        B: Matriz de entrada ``(n, m)``.
        C: Matriz de saída ``(p, n)``.
        F: Matriz de ganho de realimentação ``(m, p)``.
        max_l: Número máximo de substituições ``l`` a testar (padrão: 20).

    Returns:
        Tupla ``(l, F_causal)`` com o menor deslocamento ``l`` e a matriz
        causalizada correspondente de formato ``(m, n)``.

    Raises:
        ValueError: Se ``max_l < 0``, dimensões forem inválidas ou nenhuma
            solução causal for encontrada em até ``max_l`` iterações.
    """
    if isinstance(max_l, bool) or not isinstance(max_l, (int, np.integer)) or max_l < 0:
        raise ValueError(f"max_l deve ser um inteiro >= 0; recebido {max_l!r}.")

    a = np.asarray(A, dtype=np.float64)
    b = np.asarray(B, dtype=np.float64)
    c = np.asarray(C, dtype=np.float64)
    f = np.asarray(F, dtype=np.float64)

    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"A deve ser matriz 2D quadrada; recebido shape={a.shape}.")

    fc = np.asarray(otimes(f, c), dtype=np.float64)
    a_cl = np.asarray(oplus(a, otimes(b, fc)), dtype=np.float64)

    tol = 1e-12
    f_causal = fc.copy()
    for step in range(int(max_l) + 1):
        active = f_causal != ZERO
        if np.all(f_causal[active] >= -tol):
            cleaned = f_causal.copy()
            cleaned[active & (cleaned < 0.0)] = 0.0
            return step, cleaned
        if step < max_l:
            f_causal = np.asarray(otimes(f_causal, a_cl), dtype=np.float64)

    raise ValueError(
        f"Não foi possível obter realimentação causal em até max_l={max_l} passos."
    )
