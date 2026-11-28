"""Testes unitários de validação para as configurações globais em config.py."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

import config


def test_simulation_parameters() -> None:
    """Valida parâmetros globais de simulação Monte Carlo e consistência com aliases."""
    assert config.R == config.SIMULATION.R == 10
    assert config.N == config.SIMULATION.N == 10000
    assert config.M == config.SIMULATION.M == 1000
    assert config.CONFIDENCE_LEVEL == config.SIMULATION.CONFIDENCE_LEVEL == pytest.approx(0.95)
    assert config.BASE_SEED == config.SIMULATION.BASE_SEED == 42

    assert config.R > 0
    assert config.N > 0
    assert 0 <= config.M < config.N
    assert 0.0 < config.CONFIDENCE_LEVEL < 1.0


def test_plant_delays() -> None:
    """Valida atrasos fixos de transporte da planta."""
    assert config.TRANSPORT_1 == config.PLANT_DELAYS.TRANSPORT_1 == pytest.approx(4.0)
    assert config.TRANSPORT_2 == config.PLANT_DELAYS.TRANSPORT_2 == pytest.approx(5.0)
    assert config.TRANSPORT_1 > 0.0
    assert config.TRANSPORT_2 > 0.0


def test_operation_regimes() -> None:
    """Valida intervalos uniformes (low < high) e médias teóricas dos regimes."""
    assert set(config.REGIMES.keys()) == {"NOMINAL", "PERTURBED"}
    assert config.REGIMES["NOMINAL"] is config.NOMINAL
    assert config.REGIMES["PERTURBED"] is config.PERTURBED

    for regime in config.REGIMES.values():
        assert len(regime.T1) == 2
        assert len(regime.T2) == 2
        assert 0.0 < regime.T1[0] < regime.T1[1]
        assert 0.0 < regime.T2[0] < regime.T2[1]

    assert config.NOMINAL.T1 == (2.6, 3.4)
    assert config.NOMINAL.T2 == (3.7, 4.3)
    assert config.NOMINAL.t1_mean == pytest.approx(3.0)
    assert config.NOMINAL.t2_mean == pytest.approx(4.0)

    assert config.PERTURBED.T1 == (2.6, 3.4)
    assert config.PERTURBED.T2 == (3.9, 4.5)
    assert config.PERTURBED.t1_mean == pytest.approx(3.0)
    assert config.PERTURBED.t2_mean == pytest.approx(4.2)


def test_output_paths_structure() -> None:
    """Valida estrutura, tipos Path e existência dos diretórios de saída."""
    for path_attr in (
        config.PROJECT_ROOT,
        config.OUTPUTS_DIR,
        config.DATA_DIR,
        config.FIGURES_DIR,
        config.TABLES_DIR,
    ):
        assert isinstance(path_attr, Path)

    assert config.PATHS.root == config.PROJECT_ROOT
    assert config.PATHS.outputs == config.OUTPUTS_DIR
    assert config.PATHS.data == config.DATA_DIR
    assert config.PATHS.figures == config.FIGURES_DIR
    assert config.PATHS.tables == config.TABLES_DIR

    assert config.OUTPUTS_DIR == config.PROJECT_ROOT / "outputs"
    assert config.DATA_DIR == config.OUTPUTS_DIR / "data"
    assert config.FIGURES_DIR == config.OUTPUTS_DIR / "figures"
    assert config.TABLES_DIR == config.OUTPUTS_DIR / "tables"

    for directory in (config.DATA_DIR, config.FIGURES_DIR, config.TABLES_DIR):
        assert directory.is_dir()
        assert (directory / ".gitkeep").is_file()


def test_config_dataclasses_are_immutable() -> None:
    """Garante que as dataclasses de configuração sejam imutáveis (frozen=True)."""
    with pytest.raises(FrozenInstanceError):
        config.SIMULATION.R = 20  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        config.PLANT_DELAYS.TRANSPORT_1 = 9.0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        config.NOMINAL.T1 = (1.0, 2.0)  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        config.PATHS.data = Path(".")  # type: ignore[misc]
