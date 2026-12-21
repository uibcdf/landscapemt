//! Multi-integrator Langevin dynamics engine (inertial and overdamped regimes).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::potentials::CompositePotential;
use crate::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntegratorKind {
    /// Inertial BAOAB splitting (Leimkuhler & Matthews 2013).
    Baoab,
    /// Inertial ABOBA splitting.
    Aboba,
    /// Inertial OBABO splitting (Bussi & Parrinello 2007).
    Obabo,
    /// Inertial Grønbech-Jensen–Farago integrator (GJF 2013).
    Gjf,
    /// Symplectic Velocity Verlet (microcanonical NVE, requires damping == 0).
    VelocityVerlet,
    /// Overdamped (Brownian) Euler–Maruyama integrator (requires damping > 0).
    EulerMaruyama,
    /// Overdamped Leimkuhler–Matthews (BAOAB high-friction limit, requires damping > 0).
    LeimkuhlerMatthews,
}

impl IntegratorKind {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "baoab" => Ok(Self::Baoab),
            "aboba" => Ok(Self::Aboba),
            "obabo" | "bussi_parrinello" | "bussi-parrinello" => Ok(Self::Obabo),
            "gjf" | "gronbech_jensen_farago" => Ok(Self::Gjf),
            "velocity_verlet" | "velocity-verlet" | "verlet" => Ok(Self::VelocityVerlet),
            "euler_maruyama" | "euler-maruyama" | "brownian" => Ok(Self::EulerMaruyama),
            "leimkuhler_matthews" | "leimkuhler-matthews" | "lm" | "overdamped_baoab" => {
                Ok(Self::LeimkuhlerMatthews)
            }
            other => Err(format!(
                "unknown integrator '{other}'; expected one of: \
                 baoab, aboba, obabo, gjf, velocity_verlet, euler_maruyama, leimkuhler_matthews"
            )),
        }
    }

    pub fn is_overdamped(self) -> bool {
        matches!(self, Self::EulerMaruyama | Self::LeimkuhlerMatthews)
    }
}

#[derive(Clone, Debug)]
pub struct LangevinConfig {
    pub integrator: IntegratorKind,
    pub dt: f64,
    pub k_t: f64,
    pub mass: Vec<f64>,
    pub damping: Vec<f64>,
    pub n_steps: usize,
    pub save_every: usize,
    pub include_initial: bool,
    pub save_velocities: bool,
    pub save_energies: bool,
    pub wrap_output: bool,
    pub seed: u64,
    pub n_threads: usize,
}

impl LangevinConfig {
    pub fn validate(&self, dim: usize) -> Result<(), String> {
        if !self.dt.is_finite() || self.dt <= 0.0 {
            return Err(format!("dt must be finite and > 0, got {}", self.dt));
        }
        if !self.k_t.is_finite() || self.k_t < 0.0 {
            return Err(format!("kT must be finite and >= 0, got {}", self.k_t));
        }
        if self.mass.len() != dim {
            return Err(format!(
                "mass length ({}) must match dimension ({dim})",
                self.mass.len()
            ));
        }
        if self.damping.len() != dim {
            return Err(format!(
                "damping length ({}) must match dimension ({dim})",
                self.damping.len()
            ));
        }
        if self.mass.iter().any(|&m| !m.is_finite() || m <= 0.0) {
            return Err("all mass entries must be finite and > 0".to_string());
        }
        if self.damping.iter().any(|&g| !g.is_finite() || g < 0.0) {
            return Err("all damping entries must be finite and >= 0".to_string());
        }
        if self.integrator == IntegratorKind::VelocityVerlet
            && self.damping.iter().any(|&g| g != 0.0)
        {
            return Err("velocity_verlet requires damping == 0 on every axis".to_string());
        }
        if self.integrator.is_overdamped() && self.damping.iter().any(|&g| g <= 0.0) {
            return Err("overdamped integrators require damping > 0 on every axis".to_string());
        }
        if self.save_every == 0 {
            return Err("save_every must be >= 1".to_string());
        }
        if self.n_threads == 0 {
            return Err("n_threads must be >= 1".to_string());
        }
        Ok(())
    }

    pub fn n_frames(&self) -> usize {
        let saved_steps = self.n_steps / self.save_every;
        if self.include_initial {
            1 + saved_steps
        } else {
            saved_steps
        }
    }
}

pub struct SimulationOutput {
    pub n_trajectories: usize,
    pub n_frames: usize,
    pub dim: usize,
    /// Flattened `(n_trajectories, n_frames, dim)`.
    pub positions: Vec<f64>,
    /// Flattened `(n_trajectories, n_frames, dim)` for inertial runs when requested.
    pub velocities: Option<Vec<f64>>,
    /// Flattened `(n_trajectories, n_frames)`.
    pub potential_energies: Option<Vec<f64>>,
    /// Flattened `(n_trajectories, n_frames)` for inertial runs when requested.
    pub kinetic_energies: Option<Vec<f64>>,
    /// Length `n_frames`.
    pub times: Vec<f64>,
}

struct TrajectoryResult {
    positions: Vec<f64>,
    velocities: Option<Vec<f64>>,
    potential_energies: Option<Vec<f64>>,
    kinetic_energies: Option<Vec<f64>>,
}

/// Integrate one or more independent trajectories in parallel using bounded threads.
pub fn run_trajectories(
    potential: &CompositePotential,
    config: &LangevinConfig,
    initial_positions: &[f64],
    initial_velocities: Option<&[f64]>,
    n_trajectories: usize,
) -> Result<SimulationOutput, String> {
    let dim = potential.dim;
    config.validate(dim)?;
    if initial_positions.len() != n_trajectories * dim {
        return Err(format!(
            "initial_positions length ({}) must equal n_trajectories * dim ({})",
            initial_positions.len(),
            n_trajectories * dim
        ));
    }
    if initial_positions.iter().any(|v| !v.is_finite()) {
        return Err("initial_positions must be finite".to_string());
    }
    if let Some(v0) = initial_velocities {
        if config.integrator.is_overdamped() {
            return Err("initial_velocities cannot be supplied for overdamped integrators".into());
        }
        if v0.len() != n_trajectories * dim {
            return Err(format!(
                "initial_velocities length ({}) must equal n_trajectories * dim ({})",
                v0.len(),
                n_trajectories * dim
            ));
        }
        if v0.iter().any(|v| !v.is_finite()) {
            return Err("initial_velocities must be finite".to_string());
        }
    }

    let n_frames = config.n_frames();
    let mut times = Vec::with_capacity(n_frames);
    if config.include_initial {
        times.push(0.0);
    }
    for k in 1..=(config.n_steps / config.save_every) {
        times.push((k * config.save_every) as f64 * config.dt);
    }

    let save_v = config.save_velocities && !config.integrator.is_overdamped();
    let save_u = config.save_energies;
    let save_k = config.save_energies && !config.integrator.is_overdamped();

    if n_trajectories == 0 {
        return Ok(SimulationOutput {
            n_trajectories: 0,
            n_frames,
            dim,
            positions: Vec::new(),
            velocities: save_v.then(Vec::new),
            potential_energies: save_u.then(Vec::new),
            kinetic_energies: save_k.then(Vec::new),
            times,
        });
    }

    let results: Vec<Mutex<Option<Result<TrajectoryResult, String>>>> =
        (0..n_trajectories).map(|_| Mutex::new(None)).collect();

    let n_workers = config.n_threads.min(n_trajectories);
    if n_workers == 1 {
        for traj_idx in 0..n_trajectories {
            let x0 = &initial_positions[traj_idx * dim..(traj_idx + 1) * dim];
            let v0 = initial_velocities.map(|all| &all[traj_idx * dim..(traj_idx + 1) * dim]);
            let res = run_single_trajectory(potential, config, x0, v0, traj_idx as u64);
            *results[traj_idx].lock().unwrap() = Some(res);
        }
    } else {
        let next_idx = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..n_workers {
                let next_idx = &next_idx;
                let results = &results;
                scope.spawn(move || loop {
                    let traj_idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if traj_idx >= n_trajectories {
                        break;
                    }
                    let x0 = &initial_positions[traj_idx * dim..(traj_idx + 1) * dim];
                    let v0 =
                        initial_velocities.map(|all| &all[traj_idx * dim..(traj_idx + 1) * dim]);
                    let res = run_single_trajectory(potential, config, x0, v0, traj_idx as u64);
                    *results[traj_idx].lock().unwrap() = Some(res);
                });
            }
        });
    }

    let total_pos = n_trajectories
        .checked_mul(n_frames)
        .and_then(|v| v.checked_mul(dim))
        .ok_or_else(|| "trajectory buffer size overflow".to_string())?;
    let total_e = n_trajectories
        .checked_mul(n_frames)
        .ok_or_else(|| "energy buffer size overflow".to_string())?;

    let mut positions = Vec::with_capacity(total_pos);
    let mut velocities = save_v.then(|| Vec::with_capacity(total_pos));
    let mut potential_energies = save_u.then(|| Vec::with_capacity(total_e));
    let mut kinetic_energies = save_k.then(|| Vec::with_capacity(total_e));

    for slot in results {
        let res = slot.into_inner().unwrap().unwrap()?;
        positions.extend_from_slice(&res.positions);
        if let (Some(dst), Some(src)) = (&mut velocities, &res.velocities) {
            dst.extend_from_slice(src);
        }
        if let (Some(dst), Some(src)) = (&mut potential_energies, &res.potential_energies) {
            dst.extend_from_slice(src);
        }
        if let (Some(dst), Some(src)) = (&mut kinetic_energies, &res.kinetic_energies) {
            dst.extend_from_slice(src);
        }
    }

    Ok(SimulationOutput {
        n_trajectories,
        n_frames,
        dim,
        positions,
        velocities,
        potential_energies,
        kinetic_energies,
        times,
    })
}

fn kinetic_energy(v: &[f64], mass: &[f64]) -> f64 {
    let mut ke = 0.0;
    for d in 0..v.len() {
        ke += 0.5 * mass[d] * v[d] * v[d];
    }
    ke
}

fn run_single_trajectory(
    potential: &CompositePotential,
    config: &LangevinConfig,
    x0: &[f64],
    v0: Option<&[f64]>,
    traj_idx: u64,
) -> Result<TrajectoryResult, String> {
    let dim = potential.dim;
    let dt = config.dt;
    let k_t = config.k_t;
    let mass = &config.mass;
    let damping = &config.damping;
    let n_frames = config.n_frames();
    let overdamped = config.integrator.is_overdamped();

    let mut rng = Rng::from_seed_and_stream(config.seed, traj_idx);
    let mut x = x0.to_vec();
    if config.wrap_output {
        potential.wrap_in_place(&mut x);
    }

    let mut v = if overdamped {
        Vec::new()
    } else if let Some(v_init) = v0 {
        v_init.to_vec()
    } else {
        (0..dim)
            .map(|d| (k_t / mass[d]).sqrt() * rng.normal())
            .collect()
    };

    let inv_m: Vec<f64> = mass.iter().map(|&m| 1.0 / m).collect();
    let mut grad = vec![0.0; dim];
    let mut u = potential.energy_and_grad(&x, &mut grad);
    if !u.is_finite() || grad.iter().any(|g| !g.is_finite()) {
        return Err(format!(
            "non-finite initial energy/gradient in trajectory {traj_idx}"
        ));
    }

    let save_v = config.save_velocities && !overdamped;
    let save_u = config.save_energies;
    let save_k = config.save_energies && !overdamped;

    let mut positions = Vec::with_capacity(n_frames * dim);
    let mut velocities = save_v.then(|| Vec::with_capacity(n_frames * dim));
    let mut potential_energies = save_u.then(|| Vec::with_capacity(n_frames));
    let mut kinetic_energies = save_k.then(|| Vec::with_capacity(n_frames));

    if config.include_initial {
        positions.extend_from_slice(&x);
        if let Some(dst) = &mut velocities {
            dst.extend_from_slice(&v);
        }
        if let Some(dst) = &mut potential_energies {
            dst.push(u);
        }
        if let Some(dst) = &mut kinetic_energies {
            dst.push(kinetic_energy(&v, mass));
        }
    }

    // Precompute per-axis integrator coefficients outside the hot loop.
    match config.integrator {
        IntegratorKind::Baoab => {
            let c1: Vec<f64> = damping.iter().map(|&g| (-g * dt).exp()).collect();
            let c2: Vec<f64> = c1
                .iter()
                .zip(inv_m.iter())
                .map(|(&c, &im)| ((1.0 - c * c).max(0.0) * k_t * im).sqrt())
                .collect();
            let half_dt = 0.5 * dt;

            for step in 1..=config.n_steps {
                for d in 0..dim {
                    v[d] -= half_dt * inv_m[d] * grad[d];
                    x[d] += half_dt * v[d];
                    v[d] = c1[d] * v[d] + c2[d] * rng.normal();
                    x[d] += half_dt * v[d];
                }
                if config.wrap_output {
                    potential.wrap_in_place(&mut x);
                }
                u = potential.energy_and_grad(&x, &mut grad);
                for d in 0..dim {
                    v[d] -= half_dt * inv_m[d] * grad[d];
                }
                check_finite(&x, &v, u, traj_idx, step)?;
                if step % config.save_every == 0 {
                    record_frame(
                        &x,
                        &v,
                        u,
                        mass,
                        &mut positions,
                        &mut velocities,
                        &mut potential_energies,
                        &mut kinetic_energies,
                    );
                }
            }
        }
        IntegratorKind::Aboba => {
            let c1: Vec<f64> = damping.iter().map(|&g| (-g * dt).exp()).collect();
            let c2: Vec<f64> = c1
                .iter()
                .zip(inv_m.iter())
                .map(|(&c, &im)| ((1.0 - c * c).max(0.0) * k_t * im).sqrt())
                .collect();
            let half_dt = 0.5 * dt;

            for step in 1..=config.n_steps {
                for d in 0..dim {
                    x[d] += half_dt * v[d];
                }
                let _ = potential.energy_and_grad(&x, &mut grad);
                for d in 0..dim {
                    let kick = half_dt * inv_m[d] * grad[d];
                    v[d] -= kick;
                    v[d] = c1[d] * v[d] + c2[d] * rng.normal();
                    v[d] -= kick;
                    x[d] += half_dt * v[d];
                }
                if config.wrap_output {
                    potential.wrap_in_place(&mut x);
                }
                let need_save = step % config.save_every == 0;
                if need_save && save_u {
                    u = potential.energy_and_grad(&x, &mut grad);
                }
                check_finite(&x, &v, u, traj_idx, step)?;
                if need_save {
                    record_frame(
                        &x,
                        &v,
                        u,
                        mass,
                        &mut positions,
                        &mut velocities,
                        &mut potential_energies,
                        &mut kinetic_energies,
                    );
                }
            }
        }
        IntegratorKind::Obabo => {
            let half_dt = 0.5 * dt;
            let c1: Vec<f64> = damping.iter().map(|&g| (-g * half_dt).exp()).collect();
            let c2: Vec<f64> = c1
                .iter()
                .zip(inv_m.iter())
                .map(|(&c, &im)| ((1.0 - c * c).max(0.0) * k_t * im).sqrt())
                .collect();

            for step in 1..=config.n_steps {
                for d in 0..dim {
                    v[d] = c1[d] * v[d] + c2[d] * rng.normal();
                    v[d] -= half_dt * inv_m[d] * grad[d];
                    x[d] += dt * v[d];
                }
                if config.wrap_output {
                    potential.wrap_in_place(&mut x);
                }
                u = potential.energy_and_grad(&x, &mut grad);
                for d in 0..dim {
                    v[d] -= half_dt * inv_m[d] * grad[d];
                    v[d] = c1[d] * v[d] + c2[d] * rng.normal();
                }
                check_finite(&x, &v, u, traj_idx, step)?;
                if step % config.save_every == 0 {
                    record_frame(
                        &x,
                        &v,
                        u,
                        mass,
                        &mut positions,
                        &mut velocities,
                        &mut potential_energies,
                        &mut kinetic_energies,
                    );
                }
            }
        }
        IntegratorKind::Gjf => {
            let mut b = Vec::with_capacity(dim);
            let mut a = Vec::with_capacity(dim);
            let mut beta_std = Vec::with_capacity(dim);
            for d in 0..dim {
                let alpha = 0.5 * damping[d] * dt;
                let bd = 1.0 / (1.0 + alpha);
                b.push(bd);
                a.push((1.0 - alpha) * bd);
                beta_std.push((2.0 * mass[d] * damping[d] * k_t * dt).sqrt());
            }
            let mut f_old = vec![0.0; dim];
            let mut beta_buf = vec![0.0; dim];
            let half_dt = 0.5 * dt;

            for step in 1..=config.n_steps {
                for d in 0..dim {
                    let beta = beta_std[d] * rng.normal();
                    let f = -grad[d];
                    f_old[d] = f;
                    beta_buf[d] = beta;
                    x[d] += b[d] * dt * v[d]
                        + b[d] * half_dt * dt * inv_m[d] * f
                        + b[d] * half_dt * inv_m[d] * beta;
                }
                if config.wrap_output {
                    potential.wrap_in_place(&mut x);
                }
                u = potential.energy_and_grad(&x, &mut grad);
                for d in 0..dim {
                    let f_new = -grad[d];
                    v[d] = a[d] * v[d]
                        + half_dt * inv_m[d] * (a[d] * f_old[d] + f_new)
                        + b[d] * inv_m[d] * beta_buf[d];
                }
                check_finite(&x, &v, u, traj_idx, step)?;
                if step % config.save_every == 0 {
                    record_frame(
                        &x,
                        &v,
                        u,
                        mass,
                        &mut positions,
                        &mut velocities,
                        &mut potential_energies,
                        &mut kinetic_energies,
                    );
                }
            }
        }
        IntegratorKind::VelocityVerlet => {
            let half_dt = 0.5 * dt;
            for step in 1..=config.n_steps {
                for d in 0..dim {
                    v[d] -= half_dt * inv_m[d] * grad[d];
                    x[d] += dt * v[d];
                }
                if config.wrap_output {
                    potential.wrap_in_place(&mut x);
                }
                u = potential.energy_and_grad(&x, &mut grad);
                for d in 0..dim {
                    v[d] -= half_dt * inv_m[d] * grad[d];
                }
                check_finite(&x, &v, u, traj_idx, step)?;
                if step % config.save_every == 0 {
                    record_frame(
                        &x,
                        &v,
                        u,
                        mass,
                        &mut positions,
                        &mut velocities,
                        &mut potential_energies,
                        &mut kinetic_energies,
                    );
                }
            }
        }
        IntegratorKind::EulerMaruyama => {
            let mob_dt: Vec<f64> = (0..dim).map(|d| dt / (mass[d] * damping[d])).collect();
            let noise_std: Vec<f64> = (0..dim)
                .map(|d| (2.0 * k_t * dt / (mass[d] * damping[d])).sqrt())
                .collect();

            for step in 1..=config.n_steps {
                for d in 0..dim {
                    x[d] += -mob_dt[d] * grad[d] + noise_std[d] * rng.normal();
                }
                if config.wrap_output {
                    potential.wrap_in_place(&mut x);
                }
                u = potential.energy_and_grad(&x, &mut grad);
                check_finite(&x, &v, u, traj_idx, step)?;
                if step % config.save_every == 0 {
                    record_frame(
                        &x,
                        &v,
                        u,
                        mass,
                        &mut positions,
                        &mut velocities,
                        &mut potential_energies,
                        &mut kinetic_energies,
                    );
                }
            }
        }
        IntegratorKind::LeimkuhlerMatthews => {
            let mob_dt: Vec<f64> = (0..dim).map(|d| dt / (mass[d] * damping[d])).collect();
            let half_noise_std: Vec<f64> = (0..dim)
                .map(|d| 0.5 * (2.0 * k_t * dt / (mass[d] * damping[d])).sqrt())
                .collect();
            let mut r_prev: Vec<f64> = (0..dim).map(|_| rng.normal()).collect();

            for step in 1..=config.n_steps {
                for d in 0..dim {
                    let r_curr = rng.normal();
                    x[d] += -mob_dt[d] * grad[d] + half_noise_std[d] * (r_curr + r_prev[d]);
                    r_prev[d] = r_curr;
                }
                if config.wrap_output {
                    potential.wrap_in_place(&mut x);
                }
                u = potential.energy_and_grad(&x, &mut grad);
                check_finite(&x, &v, u, traj_idx, step)?;
                if step % config.save_every == 0 {
                    record_frame(
                        &x,
                        &v,
                        u,
                        mass,
                        &mut positions,
                        &mut velocities,
                        &mut potential_energies,
                        &mut kinetic_energies,
                    );
                }
            }
        }
    }

    Ok(TrajectoryResult {
        positions,
        velocities,
        potential_energies,
        kinetic_energies,
    })
}

#[inline]
fn check_finite(x: &[f64], v: &[f64], u: f64, traj_idx: u64, step: usize) -> Result<(), String> {
    if !u.is_finite() || x.iter().any(|val| !val.is_finite()) || v.iter().any(|val| !val.is_finite())
    {
        return Err(format!(
            "numerical divergence (non-finite state) in trajectory {traj_idx} at step {step}"
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn record_frame(
    x: &[f64],
    v: &[f64],
    u: f64,
    mass: &[f64],
    positions: &mut Vec<f64>,
    velocities: &mut Option<Vec<f64>>,
    potential_energies: &mut Option<Vec<f64>>,
    kinetic_energies: &mut Option<Vec<f64>>,
) {
    positions.extend_from_slice(x);
    if let Some(dst) = velocities {
        dst.extend_from_slice(v);
    }
    if let Some(dst) = potential_energies {
        dst.push(u);
    }
    if let Some(dst) = kinetic_energies {
        dst.push(kinetic_energy(v, mass));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::potentials::PotentialTerm;

    fn harmonic_1d(k: f64) -> CompositePotential {
        CompositePotential::new(
            1,
            vec![None],
            vec![PotentialTerm::Harmonic {
                centers: vec![0.0],
                stiffness: vec![k],
            }],
        )
        .unwrap()
    }

    #[test]
    fn velocity_verlet_conserves_energy() {
        let pot = harmonic_1d(2.0);
        let cfg = LangevinConfig {
            integrator: IntegratorKind::VelocityVerlet,
            dt: 0.005,
            k_t: 0.0,
            mass: vec![1.0],
            damping: vec![0.0],
            n_steps: 5000,
            save_every: 10,
            include_initial: true,
            save_velocities: true,
            save_energies: true,
            wrap_output: true,
            seed: 1,
            n_threads: 1,
        };
        let out = run_trajectories(&pot, &cfg, &[1.5], Some(&[0.5]), 1).unwrap();
        let u = out.potential_energies.unwrap();
        let k = out.kinetic_energies.unwrap();
        let e0 = u[0] + k[0];
        for i in 0..u.len() {
            assert!(((u[i] + k[i]) - e0).abs() < 1e-4);
        }
    }

    #[test]
    fn harmonic_equipartition_for_all_thermostatted_integrators() {
        let k = 2.0;
        let k_t = 1.5;
        let expected_var = k_t / k;
        let pot = harmonic_1d(k);

        for (integrator, damping, dt, n_steps) in [
            (IntegratorKind::Baoab, 1.0, 0.05, 80_000),
            (IntegratorKind::Aboba, 1.0, 0.05, 80_000),
            (IntegratorKind::Obabo, 1.0, 0.05, 80_000),
            (IntegratorKind::Gjf, 1.0, 0.05, 80_000),
            (IntegratorKind::EulerMaruyama, 5.0, 0.02, 200_000),
            (IntegratorKind::LeimkuhlerMatthews, 5.0, 0.05, 160_000),
        ] {
            let cfg = LangevinConfig {
                integrator,
                dt,
                k_t,
                mass: vec![1.0],
                damping: vec![damping],
                n_steps,
                save_every: 5,
                include_initial: false,
                save_velocities: !integrator.is_overdamped(),
                save_energies: false,
                wrap_output: true,
                seed: 123,
                n_threads: 2,
            };
            let x0 = [0.0, 0.5, -0.5, 0.2];
            let out = run_trajectories(&pot, &cfg, &x0, None, 4).unwrap();
            let burn = out.n_frames / 10;
            let mut sum_x = 0.0;
            let mut sum_x2 = 0.0;
            let mut count = 0usize;
            for tr in 0..4 {
                for fr in burn..out.n_frames {
                    let val = out.positions[tr * out.n_frames + fr];
                    sum_x += val;
                    sum_x2 += val * val;
                    count += 1;
                }
            }
            let mean = sum_x / (count as f64);
            let var = sum_x2 / (count as f64) - mean * mean;
            assert!(
                mean.abs() < 0.06,
                "{integrator:?}: mean={mean} expected ~0"
            );
            assert!(
                (var - expected_var).abs() / expected_var < 0.06,
                "{integrator:?}: var={var} expected {expected_var}"
            );
        }
    }

    #[test]
    fn parallel_matches_serial_bit_for_bit() {
        let pot = harmonic_1d(1.5);
        let x0 = [0.1, -0.2, 0.3, -0.4];
        let mut cfg = LangevinConfig {
            integrator: IntegratorKind::Baoab,
            dt: 0.02,
            k_t: 1.0,
            mass: vec![1.0],
            damping: vec![1.0],
            n_steps: 500,
            save_every: 5,
            include_initial: true,
            save_velocities: true,
            save_energies: true,
            wrap_output: true,
            seed: 99,
            n_threads: 1,
        };
        let serial = run_trajectories(&pot, &cfg, &x0, None, 4).unwrap();
        cfg.n_threads = 4;
        let parallel = run_trajectories(&pot, &cfg, &x0, None, 4).unwrap();
        assert_eq!(serial.positions, parallel.positions);
        assert_eq!(serial.velocities, parallel.velocities);
        assert_eq!(serial.potential_energies, parallel.potential_energies);
        assert_eq!(serial.kinetic_energies, parallel.kinetic_energies);
    }
}
