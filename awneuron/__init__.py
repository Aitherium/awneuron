"""awneuron — parallel auto-firing cognitive neuron swarms."""

from __future__ import annotations

from awneuron.adversarial import (
    DEFAULT_FUZZ_CASES,
    AdversarialFuzzNeuron,
    FuzzCase,
    FuzzProbeResult,
    run_adversarial_fuzz,
)
from awneuron.bricks import (
    CodeGraphNeuron,
    GitContextNeuron,
    MemoryNeuron,
    MicroSecNeuron,
    RecurseNeuron,
    ReplProbeNeuron,
    RoutineNeuron,
    WorldModelNeuron,
    default_brick_neurons,
)
from awneuron.swarm import BaseNeuron, NeuronResult, NeuronSwarm, SwarmReport
from awneuron.verify import (
    NeuronVerificationResult,
    verify_candidate_with_neurons,
    verify_candidate_with_neurons_sync,
)

__version__ = "0.3.0"

__all__ = [
    "AdversarialFuzzNeuron",
    "BaseNeuron",
    "CodeGraphNeuron",
    "DEFAULT_FUZZ_CASES",
    "FuzzCase",
    "FuzzProbeResult",
    "GitContextNeuron",
    "MemoryNeuron",
    "MicroSecNeuron",
    "NeuronResult",
    "NeuronSwarm",
    "NeuronVerificationResult",
    "RecurseNeuron",
    "ReplProbeNeuron",
    "RoutineNeuron",
    "SwarmReport",
    "WorldModelNeuron",
    "__version__",
    "default_brick_neurons",
    "run_adversarial_fuzz",
    "verify_candidate_with_neurons",
    "verify_candidate_with_neurons_sync",
]
