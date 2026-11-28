"""Implementação dos controladores e leis de controle em Álgebra Max-Plus."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Controller(ABC):
    """Interface abstrata padronizada para controladores do GET."""

    name: str
    short_name: str

    @staticmethod
    def _validate_step(k: int) -> None:
        """Valida se o índice da peça ``k`` é um inteiro não negativo."""
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 0:
            raise ValueError(
                f"O índice de passo k deve ser um inteiro >= 0; recebido {k!r}."
            )

    @staticmethod
    def _validate_m(m: int) -> int:
        """Valida se o parâmetro de atraso ``m`` é um inteiro >= 1."""
        if isinstance(m, bool) or not isinstance(m, (int, np.integer)) or m < 1:
            raise ValueError(
                f"O parâmetro m deve ser um inteiro >= 1; recebido {m!r}."
            )
        return int(m)

    @staticmethod
    def _validate_finite_float(value: float, param_name: str) -> float:
        """Valida se um ganho/parâmetro numérico é finito."""
        if isinstance(value, bool) or not np.isfinite(value):
            raise ValueError(
                f"O parâmetro '{param_name}' deve ser um número finito; recebido {value!r}."
            )
        return float(value)

    @abstractmethod
    def compute(
        self,
        k: int,
        z1: np.ndarray,
        z2: np.ndarray,
        u: np.ndarray,
    ) -> float:
        """Calcula o instante de liberação ``u(k)`` da k-ésima peça."""


class OpenLoopController(Controller):
    """Cenário 1 — Controle em malha aberta: ``u(k) = 0.0`` para todo ``k >= 0``."""

    def __init__(
        self,
        name: str = "Cenário 1 — Malha Aberta",
        short_name: str = "C1: Malha Aberta",
    ) -> None:
        self.name = name
        self.short_name = short_name

    def compute(
        self,
        k: int,
        z1: np.ndarray,
        z2: np.ndarray,
        u: np.ndarray,
    ) -> float:
        """Retorna ``0.0`` para todo ``k >= 0``."""
        self._validate_step(k)
        return 0.0


class Z1FeedbackController(Controller):
    """Cenário 2 — Realimentação em ``z1``: ``u(k) = f + z1(k - m)``."""

    def __init__(
        self,
        f: float = 1.0,
        m: int = 2,
        name: str = "Cenário 2 — Realimentação em z1",
        short_name: str = "C2: Realim. z1",
    ) -> None:
        self.f = self._validate_finite_float(f, "f")
        self.m = self._validate_m(m)
        self.name = name
        self.short_name = short_name

    def compute(
        self,
        k: int,
        z1: np.ndarray,
        z2: np.ndarray,
        u: np.ndarray,
    ) -> float:
        """Calcula ``f + z1(k - m)``, assumindo ``z1(k - m) = 0.0`` para ``k < m``."""
        self._validate_step(k)
        if k < self.m:
            return self.f
        return self.f + float(z1[k - self.m])


class Z1Z2CausalFeedbackController(Controller):
    """Cenário 3 — Realimentação causalizada em ``z1`` e ``z2``."""

    def __init__(
        self,
        f1: float = 8.0,
        f2: float = 0.0,
        m: int = 4,
        name: str = "Cenário 3 — Realimentação Causalizada (z1, z2)",
        short_name: str = "C3: Realim. (z1, z2)",
    ) -> None:
        self.f1 = self._validate_finite_float(f1, "f1")
        self.f2 = self._validate_finite_float(f2, "f2")
        self.m = self._validate_m(m)
        self.name = name
        self.short_name = short_name

    def compute(
        self,
        k: int,
        z1: np.ndarray,
        z2: np.ndarray,
        u: np.ndarray,
    ) -> float:
        """Calcula ``max(f1 + z1(k - m), f2 + z2(k - m))``, com nulos iniciais em ``k < m``."""
        self._validate_step(k)
        if k < self.m:
            return max(self.f1, self.f2)
        return max(
            self.f1 + float(z1[k - self.m]),
            self.f2 + float(z2[k - self.m]),
        )


class DynamicZ2Controller(Controller):
    """Cenário 4 — Controle dinâmico recursivo em ``y = z2``."""

    def __init__(
        self,
        alpha: float = 4.0,
        m: int = 4,
        name: str = "Cenário 4 — Controle Dinâmico Recursivo (z2)",
        short_name: str = "C4: Dinâmico z2",
    ) -> None:
        self.alpha = self._validate_finite_float(alpha, "alpha")
        self.m = self._validate_m(m)
        self.name = name
        self.short_name = short_name

    def compute(
        self,
        k: int,
        z1: np.ndarray,
        z2: np.ndarray,
        u: np.ndarray,
    ) -> float:
        """Calcula ``alpha + max(u(k - 1), z2(k - m))`` com condições iniciais causais."""
        self._validate_step(k)
        if k == 0:
            return 0.0
        if k < self.m:
            return self.alpha + float(u[k - 1])
        return self.alpha + max(float(u[k - 1]), float(z2[k - self.m]))


def build_default_controllers() -> list[Controller]:
    """Cria e retorna as 4 instâncias padrão de controladores (Cenários 1 a 4)."""
    return [
        OpenLoopController(),
        Z1FeedbackController(),
        Z1Z2CausalFeedbackController(),
        DynamicZ2Controller(),
    ]
