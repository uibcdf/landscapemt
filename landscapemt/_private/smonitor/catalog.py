"""Single source of truth for LandscapeMT SMonitor diagnostic codes and signals."""

CODES = {
    "LMT-E001": {
        "title": "Invalid Argument",
        "user_message": "Argument '{argument}' requires {requirement}.",
        "user_hint": "Check the operation's documented argument contract.",
    },
    "LMT-E002": {
        "title": "Incompatible Unit Contract",
        "user_message": "Incompatible unit contract for '{argument}': {reason}.",
        "user_hint": "Provide explicit PyUnitWizard quantities for all physical inputs or use reduced units consistently.",
    },
    "LMT-E010": {
        "title": "Numerical Divergence",
        "user_message": "Numerical integration diverged: {reason}.",
        "user_hint": "Reduce the time step dt, check the potential bounds, or inspect initial conditions.",
    },
    "LMT-E020": {
        "title": "Missing Optional Dependency",
        "user_message": "Optional dependency '{library}' is required for this operation.",
        "user_hint": "Install the required package in the active environment and retry.",
    },
    "LMT-E030": {
        "title": "Insufficient Ensemble Overlap",
        "user_message": "MBAR overlap {overlap} must exceed {min_overlap}.",
        "user_hint": "Check the reduced potentials and sample intermediate windows.",
    },
    "LMT-W010": {
        "title": "Undersampled Landscape Region",
        "user_message": "{n_undersampled} of {n_total} bins have fewer than {min_count} effective observations.",
        "user_hint": "Undersampled bins are flagged in the result mask; collect additional sampling or coarsen the binning.",
    },
    "LMT-W011": {
        "title": "Insufficient Resampling Support",
        "user_message": "Standard errors unavailable for {method}. Of {n_resamples} resamples, {n_invalid} have zero weight.",
        "user_hint": "Check sample coverage and use at least two independent trajectories or blocks with positive weight.",
    },
    "LMT-W020": {
        "title": "Attribution Capture Failed",
        "user_message": "Ackredit capture failed ({exception_type}); the result retains its offline bibliography.",
        "user_hint": "Check the Ackredit installation and active application session.",
    },
}

SIGNALS = {
    "landscapemt.bias.torsion_log_weights": {
        "description": "Compute pre-deposition periodic log weights.",
        "level": "INFO",
    },
    "landscapemt.rare_events.recycling_ensemble": {
        "description": "Estimate uncertainty by resampling entire independent recycling runs.",
        "level": "INFO",
    },
    "landscapemt.equilibrium.hairpin_features": {
        "description": "Measure hairpin geometry and alternative strand registries.",
        "level": "INFO",
    },
    "landscapemt.reweighting.exchange_jackknife": {
        "description": "Estimate uncertainty with synchronized replica exchange omissions.",
        "level": "INFO",
    },
    "landscapemt.kinetics.basin_traffic": {
        "description": "Trace Metabasis basin exits to source structures.",
        "level": "INFO",
    },
    "landscapemt.kinetics.check_propagation": {
        "description": "Compare Metabasis predictions with held-out paths.",
        "level": "INFO",
    },
    "landscapemt.bias.pulling_work": {
        "description": "Compute protocol work at fixed configuration.",
        "level": "INFO",
    },
    "landscapemt.bias.pulling_profile": {
        "description": "Reconstruct a profile from independent complete pulls.",
        "level": "INFO",
    },
    "landscapemt.bias.well_tempered_history": {
        "description": "Replay a single-walker physical hill schedule.",
        "level": "INFO",
    },
    "landscapemt.reweighting.join_multistate_segments": {
        "description": "Verify and assemble restart segments in global frame order.",
        "level": "INFO",
    },
    "landscapemt.reweighting.mbar_jackknife": {
        "description": "Refit MBAR under paired block omissions.",
        "level": "INFO",
    },
    "landscapemt.sampling.select_frontier_frames": {
        "description": "Select parents by neighborhood imbalance or adaptive coordinate rewards.",
        "level": "INFO",
    },
    "landscapemt.rare_events.recycling_flux": {
        "description": "Measure probability arriving in the target per unit time.",
        "level": "INFO",
    },
    "landscapemt.rare_events.read_westpa": {
        "description": "Read validated WESTPA recycling histories.",
        "level": "INFO",
    },
    "landscapemt.kinetics.ssd_basins": {
        "description": "Project Metabasis SSD minima onto source frames.",
        "level": "INFO",
    },
    "landscapemt.sampling.plan_adaptive_round": {
        "description": "Freeze one replayable launch batch.",
        "level": "INFO",
    },
    "landscapemt.sampling.load_adaptive_round": {
        "description": "Validate a saved campaign round.",
        "level": "INFO",
    },
    "landscapemt.diagnostics.sampling_quality": {
        "description": "Measure basin coverage and error against an optional reference.",
        "level": "INFO",
    },
    "landscapemt.bias.harmonic_restraint": {
        "description": "Evaluate a molecular harmonic restraint and its Cartesian forces on fixed coordinates.",
        "level": "INFO",
    },
    "landscapemt.benchlab.integrate_langevin": {
        "description": "Langevin trajectory integration in LandscapeMT's Rust benchlab.",
        "level": "INFO",
    },
    "landscapemt.equilibrium.free_energy_profile": {
        "description": "Equilibrium probability density and relative free-energy profile estimation.",
        "level": "INFO",
    },
    "landscapemt.equilibrium.basin_populations": {
        "description": "Explicit-basin conformational population and relative free-energy estimation.",
        "level": "INFO",
    },
    "landscapemt.equilibrium.extract_backbone_dihedrals": {
        "description": "Periodic backbone dihedral extraction via MolSysMT.",
        "level": "INFO",
    },
    "landscapemt.diagnostics.autocorrelation": {
        "description": "FFT time autocorrelation estimation on trajectory series.",
        "level": "INFO",
    },
    "landscapemt.diagnostics.simulation_throughput": {
        "description": "Measure simulation rates per run and over a timed campaign.",
        "level": "INFO",
    },
    "landscapemt.diagnostics.npt_block_drift": {
        "description": "Compare temperature, volume and potential energy across adjacent NPT blocks.",
        "level": "INFO",
    },
    "landscapemt.diagnostics.npt_stability_window": {
        "description": "Locate final NPT blocks meeting the supplied drift limits on every path.",
        "level": "INFO",
    },
    "landscapemt.diagnostics.basin_convergence": {
        "description": "Cumulative basin populations and block sensitivity per trajectory.",
        "level": "INFO",
    },
    "landscapemt.diagnostics.basin_discovery": {
        "description": "Measure first visits and revisits within separate simulation segments.",
        "level": "INFO",
    },
    "landscapemt.diagnostics.campaign_discovery": {
        "description": "Track discovery across synchronized restarts or continuous extensions.",
        "level": "INFO",
    },
    "landscapemt.diagnostics.trace_campaign_lineage": {
        "description": "Trace confirmed visits through copied parent frames.",
        "level": "INFO",
    },
    "landscapemt.diagnostics.discovery_probability": {
        "description": "Estimate first discovery probability by budget across independent paths.",
        "level": "INFO",
    },
    "landscapemt.diagnostics.conditional_populations": {
        "description": "Compare basin populations within shared conditioning regions.",
        "level": "INFO",
    },
    "landscapemt.diagnostics.compare_discovery_strategies": {
        "description": "Compare matched binary outcomes at a common integration cost.",
        "level": "INFO",
    },
    "landscapemt.diagnostics.discovery_power": {
        "description": "Plan matched discovery comparisons under assumed discordance and gain.",
        "level": "INFO",
    },
    "landscapemt.diagnostics.compare_sampling_strategies": {
        "description": "Compare population errors across matched sampling campaigns.",
        "level": "INFO",
    },
    "landscapemt.sampling.assign_angular_cells": {
        "description": "Assign periodic angular observations to a fixed sampling grid.",
        "level": "INFO",
    },
    "landscapemt.sampling.select_starting_frames": {
        "description": "Select distinct parent frames for new trajectory segments.",
        "level": "INFO",
    },
    "landscapemt.sampling.select_adaptive_frames": {
        "description": "Select trajectory parents from observed cells for an adaptive round.",
        "level": "INFO",
    },
    "landscapemt.kinetics.extract_passages": {
        "description": "Trace observed passages between sustained visits on molecular trajectories.",
        "level": "INFO",
    },
    "landscapemt.kinetics.state_trajectories_from_basins": {
        "description": "Map named basins to ordered molecular state trajectories.",
        "level": "INFO",
    },
    "landscapemt.kinetics.build_transition_network": {
        "description": "Build a Metabasis network with source structure mappings.",
        "level": "INFO",
    },
    "landscapemt.reweighting.mbar_weights": {
        "description": "Estimate target weights from saved reduced potentials using PyMBAR.",
        "level": "INFO",
    },
    "landscapemt.reweighting.multistate_weights": {
        "description": "Fit PyMBAR by sampled state and restore weights to their source frames.",
        "level": "INFO",
    },
    "landscapemt.reweighting.read_openmmtools": {
        "description": "Read saved OpenMMTools multistate energies and checkpoint references.",
        "level": "INFO",
    },
    "landscapemt.diagnostics.mean_squared_displacement": {
        "description": "FFT mean-squared displacement estimation on trajectory coordinates.",
        "level": "INFO",
    },
    "landscapemt.diagnostics.kinetic_temperature": {
        "description": "Equipartition kinetic temperature estimation from velocities.",
        "level": "INFO",
    },
    "landscapemt.diagnostics.estimate_natural_period": {
        "description": "Natural harmonic period estimation for integration step guidance.",
        "level": "INFO",
    },
}
