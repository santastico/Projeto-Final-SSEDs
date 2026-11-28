"""Configurações globais, parâmetros de simulação e caminhos de saída."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SimulationConfig:
    """Parâmetros globais das simulações estocásticas (Monte Carlo)."""

    R: int = 10
    N: int = 10000
    M: int = 1000
    CONFIDENCE_LEVEL: float = 0.95
    BASE_SEED: int = 42


@dataclass(frozen=True)
class PlantDelaysConfig:
    """Atrasos fixos de transporte da planta GET."""

    TRANSPORT_1: float = 4.0
    TRANSPORT_2: float = 5.0


@dataclass(frozen=True)
class OperationRegime:
    """Regime de operação com intervalos uniformes para T1 e T2."""

    name: str
    T1: tuple[float, float]
    T2: tuple[float, float]

    @property
    def t1_mean(self) -> float:
        """Retorna a média teórica de T1 no intervalo uniforme."""
        return 0.5 * (self.T1[0] + self.T1[1])

    @property
    def t2_mean(self) -> float:
        """Retorna a média teórica de T2 no intervalo uniforme."""
        return 0.5 * (self.T2[0] + self.T2[1])


@dataclass(frozen=True)
class OutputPaths:
    """Caminhos de saída padronizados para dados, figuras e tabelas."""

    root: Path
    outputs: Path
    data: Path
    figures: Path
    tables: Path


# Instâncias de configuração centralizadas
SIMULATION = SimulationConfig()
PLANT_DELAYS = PlantDelaysConfig()

# Aliases de conveniência para constantes globais
R: int = SIMULATION.R
N: int = SIMULATION.N
M: int = SIMULATION.M
CONFIDENCE_LEVEL: float = SIMULATION.CONFIDENCE_LEVEL
BASE_SEED: int = SIMULATION.BASE_SEED

TRANSPORT_1: float = PLANT_DELAYS.TRANSPORT_1
TRANSPORT_2: float = PLANT_DELAYS.TRANSPORT_2

# Regimes de operação (intervalos uniformes para T1 e T2)
NOMINAL = OperationRegime(
    name="NOMINAL",
    T1=(2.6, 3.4),
    T2=(3.7, 4.3),
)
PERTURBED = OperationRegime(
    name="PERTURBED",
    T1=(2.6, 3.4),
    T2=(3.9, 4.5),
)
REGIMES: dict[str, OperationRegime] = {
    "NOMINAL": NOMINAL,
    "PERTURBED": PERTURBED,
}

# Caminhos de saída baseados na raiz do projeto
PROJECT_ROOT: Path = Path(__file__).resolve().parent
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
DATA_DIR: Path = OUTPUTS_DIR / "data"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"
TABLES_DIR: Path = OUTPUTS_DIR / "tables"

PATHS = OutputPaths(
    root=PROJECT_ROOT,
    outputs=OUTPUTS_DIR,
    data=DATA_DIR,
    figures=FIGURES_DIR,
    tables=TABLES_DIR,
)
