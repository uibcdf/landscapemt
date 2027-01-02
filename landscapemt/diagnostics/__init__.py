"""Reusable time-series and statistical-mechanics diagnostic utilities."""

from .conditional import ConditionalPopulations, conditional_populations
from .convergence import BasinConvergence, basin_convergence
from .discovery import (
    BasinDiscovery,
    DiscoveryProbability,
    basin_discovery,
    campaign_discovery,
    discovery_probability,
)
from .lineage import CampaignLineage, trace_campaign_lineage
from .npt import (
    NPTBlockDrift,
    NPTStabilityWindow,
    npt_block_drift,
    npt_stability_window,
)
from .power import DiscoveryPower, discovery_power
from .quality import SamplingQuality, sampling_quality
from .restarts import RestartCandidates, restart_candidates
from .sampling import (
    DiscoveryComparison,
    SamplingComparison,
    compare_discovery_strategies,
    compare_sampling_strategies,
)
from .throughput import SimulationThroughput, simulation_throughput
from .timeseries import (
    autocorrelation,
    estimate_natural_period,
    kinetic_temperature,
    mean_squared_displacement,
)

__all__ = [
    "SamplingQuality",
    "RestartCandidates",
    "restart_candidates",
    "sampling_quality",
    "BasinConvergence",
    "BasinDiscovery",
    "CampaignLineage",
    "ConditionalPopulations",
    "DiscoveryComparison",
    "DiscoveryPower",
    "DiscoveryProbability",
    "NPTBlockDrift",
    "NPTStabilityWindow",
    "SamplingComparison",
    "SimulationThroughput",
    "autocorrelation",
    "basin_convergence",
    "basin_discovery",
    "campaign_discovery",
    "compare_discovery_strategies",
    "compare_sampling_strategies",
    "conditional_populations",
    "discovery_power",
    "discovery_probability",
    "estimate_natural_period",
    "kinetic_temperature",
    "mean_squared_displacement",
    "npt_block_drift",
    "npt_stability_window",
    "simulation_throughput",
    "trace_campaign_lineage",
]
