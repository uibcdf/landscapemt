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
    "LMT-W010": {
        "title": "Undersampled Landscape Region",
        "user_message": "{n_undersampled} of {n_total} bins have fewer than {min_count} effective observations.",
        "user_hint": "Undersampled bins are flagged in the result mask; collect additional sampling or coarsen the binning.",
    },
    "LMT-W020": {
        "title": "Attribution Capture Failed",
        "user_message": "Ackredit capture failed ({exception_type}); the result retains its offline bibliography.",
        "user_hint": "Check the Ackredit installation and active application session.",
    },
}

SIGNALS = {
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
