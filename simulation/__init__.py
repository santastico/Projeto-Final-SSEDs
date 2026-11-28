"""API pública do pacote de simulação da planta GET e controladores."""

from simulation.controllers import (
    Controller,
    DynamicZ2Controller,
    OpenLoopController,
    Z1FeedbackController,
    Z1Z2CausalFeedbackController,
    build_default_controllers,
)
from simulation.plant import (
    SimulationTrace,
    generate_processing_times,
    get_surrogate_matrices,
    simulate_plant,
)
from simulation.runner import (
    ReplicationMetrics,
    ScenarioResult,
    compute_replication_metrics,
    run_scenario,
)

__all__ = [
    "Controller",
    "OpenLoopController",
    "Z1FeedbackController",
    "Z1Z2CausalFeedbackController",
    "DynamicZ2Controller",
    "build_default_controllers",
    "SimulationTrace",
    "get_surrogate_matrices",
    "generate_processing_times",
    "simulate_plant",
    "ReplicationMetrics",
    "ScenarioResult",
    "compute_replication_metrics",
    "run_scenario",
]
