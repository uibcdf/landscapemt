//! Native analytical and composable potential energy surfaces for LandscapeMT.

use crate::expr::CompiledExpression;
use crate::spline::{Spline1D, Spline2D};

pub type Period = Option<(f64, f64)>;

#[inline]
pub fn wrap_scalar(x: f64, low: f64, high: f64) -> f64 {
    let length = high - low;
    let mut r = (x - low) % length;
    if r < 0.0 {
        r += length;
    }
    let wrapped = low + r;
    if wrapped >= high {
        low
    } else {
        wrapped
    }
}

#[inline]
pub fn minimum_image(dx: f64, period: Period) -> f64 {
    match period {
        None => dx,
        Some((low, high)) => {
            let length = high - low;
            dx - length * (dx / length).round()
        }
    }
}

#[derive(Clone, Debug)]
pub enum PotentialTerm {
    /// Identically zero potential energy surface (free particle in any dimension).
    Zero,
    /// Multidimensional harmonic well or umbrella restraint:
    /// `U(x) = 0.5 * sum_i k_i * (dx_i)^2` (using minimum-image on periodic axes).
    Harmonic {
        centers: Vec<f64>,
        stiffness: Vec<f64>,
    },
    /// 1D symmetric or asymmetric double well:
    /// `u = (x - center) / x0`, `U(x) = barrier * (u^2 - 1)^2 + asymmetry * u`.
    DoubleWell1D {
        barrier: f64,
        x0: f64,
        asymmetry: f64,
        center: f64,
    },
    /// 1D polynomial potential: `U(x) = sum_p coeffs[p] * (x - center)^p`.
    Polynomial1D {
        coeffs: Vec<f64>,
        center: f64,
    },
    /// 1D periodic torsion-like cosine series:
    /// `U(theta) = sum_k amplitudes[k] * (1 - cos(multiplicities[k] * theta - phases[k]))`.
    PeriodicCosine1D {
        amplitudes: Vec<f64>,
        multiplicities: Vec<f64>,
        phases: Vec<f64>,
    },
    /// Classic 2D Müller–Brown potential with optional overall energy scale.
    MullerBrown2D {
        scale: f64,
    },
    /// 2D hierarchical funnel-like potential from Prada-Gracia et al.
    /// (PLoS Comput Biol 2009, 5(6): e1000415):
    /// `V(x, y) = 0.5*(x^2 + y^2) - (a0 + a1*sin(b1*x) + a2*sin(b2*x) + a3*sin(b3*y)) * exp(-0.5*(x^2 + y^2)^2)`.
    HierarchicalFunnel2D {
        a0: f64,
        a1: f64,
        a2: f64,
        a3: f64,
        b1: f64,
        b2: f64,
        b3: f64,
    },
    /// 2D double well with optional harmonic coupling and axis rotation:
    /// `(u, w) = R(rotation) * (x, y)`,
    /// `U = barrier_x * ((u/x0)^2 - 1)^2 + asymmetry_x * (u/x0) + 0.5 * k_y * (w - coupling * u)^2`.
    DoubleWell2D {
        barrier_x: f64,
        x0: f64,
        asymmetry_x: f64,
        k_y: f64,
        coupling: f64,
        rotation: f64,
    },
    /// N-dimensional sum of axis-aligned Gaussians (negative weights for wells,
    /// positive weights for barriers or metadynamics hills), honoring axis periodicity.
    GaussianMix {
        weights: Vec<f64>,
        centers: Vec<f64>, // flattened (n_gaussians * dim)
        widths: Vec<f64>,  // flattened (n_gaussians * dim)
    },
    /// User-supplied analytical expression compiled to bytecode with reverse-mode AD.
    CustomExpression(CompiledExpression),
    /// 1D uniform-grid C^2 cubic spline potential.
    Tabulated1D(Spline1D),
    /// 2D uniform-grid C^2 bicubic spline potential.
    Tabulated2D(Spline2D),
}

#[derive(Clone, Debug)]
pub struct CompositePotential {
    pub dim: usize,
    pub periods: Vec<Period>,
    pub terms: Vec<PotentialTerm>,
}

impl CompositePotential {
    pub fn new(dim: usize, periods: Vec<Period>, terms: Vec<PotentialTerm>) -> Result<Self, String> {
        if dim == 0 {
            return Err("potential dimension must be >= 1".to_string());
        }
        if periods.len() != dim {
            return Err(format!(
                "periods length ({}) must match potential dimension ({dim})",
                periods.len()
            ));
        }
        for (axis, period) in periods.iter().enumerate() {
            if let Some((low, high)) = *period {
                if !low.is_finite() || !high.is_finite() || high <= low {
                    return Err(format!(
                        "invalid periodic bounds ({low}, {high}) on axis {axis}"
                    ));
                }
            }
        }
        for term in &terms {
            validate_term(term, dim)?;
        }
        Ok(Self {
            dim,
            periods,
            terms,
        })
    }

    /// Evaluate total energy `U(x)` and write `grad U(x)` into `grad`.
    #[inline]
    pub fn energy_and_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        debug_assert_eq!(x.len(), self.dim);
        debug_assert_eq!(grad.len(), self.dim);
        for g in grad.iter_mut() {
            *g = 0.0;
        }
        let mut energy = 0.0;
        for term in &self.terms {
            energy += accumulate_term(term, x, &self.periods, grad);
        }
        energy
    }

    #[inline]
    pub fn wrap_in_place(&self, x: &mut [f64]) {
        for (xi, period) in x.iter_mut().zip(self.periods.iter()) {
            if let Some((low, high)) = *period {
                *xi = wrap_scalar(*xi, low, high);
            }
        }
    }
}

fn validate_term(term: &PotentialTerm, dim: usize) -> Result<(), String> {
    match term {
        PotentialTerm::Zero => {}
        PotentialTerm::Harmonic { centers, stiffness } => {
            if centers.len() != dim || stiffness.len() != dim {
                return Err(format!(
                    "Harmonic centers ({}) and stiffness ({}) must match dim ({dim})",
                    centers.len(),
                    stiffness.len()
                ));
            }
            if centers.iter().chain(stiffness.iter()).any(|v| !v.is_finite()) {
                return Err("Harmonic parameters must be finite".to_string());
            }
        }
        PotentialTerm::DoubleWell1D {
            barrier,
            x0,
            asymmetry,
            center,
        } => {
            if dim != 1 {
                return Err(format!("DoubleWell1D requires dim == 1, got {dim}"));
            }
            if !barrier.is_finite()
                || !x0.is_finite()
                || !asymmetry.is_finite()
                || !center.is_finite()
                || *x0 <= 0.0
            {
                return Err("DoubleWell1D requires finite parameters and x0 > 0".to_string());
            }
        }
        PotentialTerm::Polynomial1D { coeffs, center } => {
            if dim != 1 {
                return Err(format!("Polynomial1D requires dim == 1, got {dim}"));
            }
            if !center.is_finite() || coeffs.iter().any(|v| !v.is_finite()) {
                return Err("Polynomial1D parameters must be finite".to_string());
            }
        }
        PotentialTerm::PeriodicCosine1D {
            amplitudes,
            multiplicities,
            phases,
        } => {
            if dim != 1 {
                return Err(format!("PeriodicCosine1D requires dim == 1, got {dim}"));
            }
            if amplitudes.len() != multiplicities.len() || amplitudes.len() != phases.len() {
                return Err(
                    "PeriodicCosine1D amplitudes, multiplicities, and phases must have equal length"
                        .to_string(),
                );
            }
            if amplitudes
                .iter()
                .chain(multiplicities.iter())
                .chain(phases.iter())
                .any(|v| !v.is_finite())
            {
                return Err("PeriodicCosine1D parameters must be finite".to_string());
            }
        }
        PotentialTerm::MullerBrown2D { scale } => {
            if dim != 2 {
                return Err(format!("MullerBrown2D requires dim == 2, got {dim}"));
            }
            if !scale.is_finite() {
                return Err("MullerBrown2D scale must be finite".to_string());
            }
        }
        PotentialTerm::HierarchicalFunnel2D {
            a0,
            a1,
            a2,
            a3,
            b1,
            b2,
            b3,
        } => {
            if dim != 2 {
                return Err(format!("HierarchicalFunnel2D requires dim == 2, got {dim}"));
            }
            if ![a0, a1, a2, a3, b1, b2, b3].iter().all(|v| v.is_finite()) {
                return Err("HierarchicalFunnel2D parameters must be finite".to_string());
            }
        }
        PotentialTerm::DoubleWell2D {
            barrier_x,
            x0,
            asymmetry_x,
            k_y,
            coupling,
            rotation,
        } => {
            if dim != 2 {
                return Err(format!("DoubleWell2D requires dim == 2, got {dim}"));
            }
            if !barrier_x.is_finite()
                || !x0.is_finite()
                || !asymmetry_x.is_finite()
                || !k_y.is_finite()
                || !coupling.is_finite()
                || !rotation.is_finite()
                || *x0 <= 0.0
            {
                return Err("DoubleWell2D requires finite parameters and x0 > 0".to_string());
            }
        }
        PotentialTerm::GaussianMix {
            weights,
            centers,
            widths,
        } => {
            let n = weights.len();
            if centers.len() != n * dim || widths.len() != n * dim {
                return Err(format!(
                    "GaussianMix centers/widths must have length n_gaussians * dim ({})",
                    n * dim
                ));
            }
            if weights
                .iter()
                .chain(centers.iter())
                .chain(widths.iter())
                .any(|v| !v.is_finite())
            {
                return Err("GaussianMix parameters must be finite".to_string());
            }
            if widths.iter().any(|&w| w <= 0.0) {
                return Err("GaussianMix widths must be strictly positive".to_string());
            }
        }
        PotentialTerm::CustomExpression(expr) => {
            if expr.dim() != dim {
                return Err(format!(
                    "CustomExpression variable count ({}) must match dim ({dim})",
                    expr.dim()
                ));
            }
        }
        PotentialTerm::Tabulated1D(_) => {
            if dim != 1 {
                return Err(format!("Tabulated1D requires dim == 1, got {dim}"));
            }
        }
        PotentialTerm::Tabulated2D(_) => {
            if dim != 2 {
                return Err(format!("Tabulated2D requires dim == 2, got {dim}"));
            }
        }
    }
    Ok(())
}

#[inline]
fn accumulate_term(term: &PotentialTerm, x: &[f64], periods: &[Period], grad: &mut [f64]) -> f64 {
    match term {
        PotentialTerm::Zero => 0.0,
        PotentialTerm::Harmonic { centers, stiffness } => {
            let mut u = 0.0;
            for d in 0..x.len() {
                let dx = minimum_image(x[d] - centers[d], periods[d]);
                let k = stiffness[d];
                u += 0.5 * k * dx * dx;
                grad[d] += k * dx;
            }
            u
        }
        PotentialTerm::DoubleWell1D {
            barrier,
            x0,
            asymmetry,
            center,
        } => {
            let inv_x0 = 1.0 / *x0;
            let u_coord = (x[0] - *center) * inv_x0;
            let u2_minus_1 = u_coord * u_coord - 1.0;
            let energy = *barrier * u2_minus_1 * u2_minus_1 + *asymmetry * u_coord;
            grad[0] += (4.0 * *barrier * u_coord * u2_minus_1 + *asymmetry) * inv_x0;
            energy
        }
        PotentialTerm::Polynomial1D { coeffs, center } => {
            if coeffs.is_empty() {
                return 0.0;
            }
            let dx = x[0] - *center;
            let mut energy = *coeffs.last().unwrap();
            let mut deriv = 0.0;
            for &c in coeffs[..coeffs.len() - 1].iter().rev() {
                deriv = deriv * dx + energy;
                energy = energy * dx + c;
            }
            grad[0] += deriv;
            energy
        }
        PotentialTerm::PeriodicCosine1D {
            amplitudes,
            multiplicities,
            phases,
        } => {
            let theta = x[0];
            let mut energy = 0.0;
            let mut deriv = 0.0;
            for k in 0..amplitudes.len() {
                let amp = amplitudes[k];
                let mult = multiplicities[k];
                let arg = mult * theta - phases[k];
                energy += amp * (1.0 - arg.cos());
                deriv += amp * mult * arg.sin();
            }
            grad[0] += deriv;
            energy
        }
        PotentialTerm::MullerBrown2D { scale } => {
            const AA: [f64; 4] = [-200.0, -100.0, -170.0, 15.0];
            const A: [f64; 4] = [-1.0, -1.0, -6.5, 0.7];
            const B: [f64; 4] = [0.0, 0.0, 11.0, 0.6];
            const C: [f64; 4] = [-10.0, -10.0, -6.5, 0.7];
            const X0: [f64; 4] = [1.0, 0.0, -0.5, -1.0];
            const Y0: [f64; 4] = [0.0, 0.5, 1.5, 1.0];

            let mut energy = 0.0;
            let mut gx = 0.0;
            let mut gy = 0.0;
            for i in 0..4 {
                let dx = x[0] - X0[i];
                let dy = x[1] - Y0[i];
                let exponent = A[i] * dx * dx + B[i] * dx * dy + C[i] * dy * dy;
                let term_e = (*scale) * AA[i] * exponent.exp();
                energy += term_e;
                gx += term_e * (2.0 * A[i] * dx + B[i] * dy);
                gy += term_e * (B[i] * dx + 2.0 * C[i] * dy);
            }
            grad[0] += gx;
            grad[1] += gy;
            energy
        }
        PotentialTerm::HierarchicalFunnel2D {
            a0,
            a1,
            a2,
            a3,
            b1,
            b2,
            b3,
        } => {
            let px = x[0];
            let py = x[1];
            let r2 = px * px + py * py;
            let (s1, c1) = (*b1 * px).sin_cos();
            let (s2, c2) = (*b2 * px).sin_cos();
            let (s3, c3) = (*b3 * py).sin_cos();
            let s = *a0 + (*a1) * s1 + (*a2) * s2 + (*a3) * s3;
            let ds_dx = (*a1) * (*b1) * c1 + (*a2) * (*b2) * c2;
            let ds_dy = (*a3) * (*b3) * c3;
            let env = (-0.5 * r2 * r2).exp();
            let two_r2_s = 2.0 * r2 * s;
            grad[0] += px + (two_r2_s * px - ds_dx) * env;
            grad[1] += py + (two_r2_s * py - ds_dy) * env;
            0.5 * r2 - s * env
        }
        PotentialTerm::DoubleWell2D {
            barrier_x,
            x0,
            asymmetry_x,
            k_y,
            coupling,
            rotation,
        } => {
            let (sin_t, cos_t) = rotation.sin_cos();
            let u = x[0] * cos_t + x[1] * sin_t;
            let w = -x[0] * sin_t + x[1] * cos_t;

            let inv_x0 = 1.0 / *x0;
            let s = u * inv_x0;
            let s2_m1 = s * s - 1.0;
            let dw = w - (*coupling) * u;

            let energy =
                (*barrier_x) * s2_m1 * s2_m1 + (*asymmetry_x) * s + 0.5 * (*k_y) * dw * dw;
            let du = (4.0 * (*barrier_x) * s * s2_m1 + (*asymmetry_x)) * inv_x0
                - (*k_y) * (*coupling) * dw;
            let dw_grad = (*k_y) * dw;

            grad[0] += du * cos_t - dw_grad * sin_t;
            grad[1] += du * sin_t + dw_grad * cos_t;
            energy
        }
        PotentialTerm::GaussianMix {
            weights,
            centers,
            widths,
        } => {
            let dim = x.len();
            let mut energy = 0.0;
            for (m, &amp) in weights.iter().enumerate() {
                let base = m * dim;
                let mut quad = 0.0;
                for d in 0..dim {
                    let dx = minimum_image(x[d] - centers[base + d], periods[d]);
                    let inv_w = 1.0 / widths[base + d];
                    let z = dx * inv_w;
                    quad += z * z;
                }
                let g_val = amp * (-0.5 * quad).exp();
                energy += g_val;
                for d in 0..dim {
                    let dx = minimum_image(x[d] - centers[base + d], periods[d]);
                    let w = widths[base + d];
                    grad[d] -= g_val * dx / (w * w);
                }
            }
            energy
        }
        PotentialTerm::CustomExpression(expr) => expr.accumulate_energy_and_grad(x, grad),
        PotentialTerm::Tabulated1D(spline) => {
            let (e, gx) = spline.energy_and_deriv(x[0]);
            grad[0] += gx;
            e
        }
        PotentialTerm::Tabulated2D(spline) => {
            let (e, gx, gy) = spline.energy_and_grad(x[0], x[1]);
            grad[0] += gx;
            grad[1] += gy;
            e
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_gradient_matches_fd(pot: &CompositePotential, point: &[f64], eps: f64, tol: f64) {
        let mut grad = vec![0.0; pot.dim];
        let _ = pot.energy_and_grad(point, &mut grad);
        let mut x_plus = point.to_vec();
        let mut x_minus = point.to_vec();
        let mut scratch = vec![0.0; pot.dim];
        for d in 0..pot.dim {
            x_plus[d] = point[d] + eps;
            x_minus[d] = point[d] - eps;
            let e_plus = pot.energy_and_grad(&x_plus, &mut scratch);
            let e_minus = pot.energy_and_grad(&x_minus, &mut scratch);
            let fd = (e_plus - e_minus) / (2.0 * eps);
            assert!(
                (grad[d] - fd).abs() < tol,
                "dim={d}: analytical={} fd={} diff={}",
                grad[d],
                fd,
                (grad[d] - fd).abs()
            );
            x_plus[d] = point[d];
            x_minus[d] = point[d];
        }
    }

    #[test]
    fn analytical_gradients_match_finite_differences() {
        let dw1 = CompositePotential::new(
            1,
            vec![None],
            vec![PotentialTerm::DoubleWell1D {
                barrier: 3.5,
                x0: 1.2,
                asymmetry: 0.7,
                center: -0.3,
            }],
        )
        .unwrap();
        assert_gradient_matches_fd(&dw1, &[0.45], 1e-6, 1e-7);

        let poly = CompositePotential::new(
            1,
            vec![None],
            vec![PotentialTerm::Polynomial1D {
                coeffs: vec![0.5, -1.2, 2.0, -0.3, 0.8],
                center: 0.25,
            }],
        )
        .unwrap();
        assert_gradient_matches_fd(&poly, &[1.1], 1e-6, 1e-6);

        let per1 = CompositePotential::new(
            1,
            vec![Some((-std::f64::consts::PI, std::f64::consts::PI))],
            vec![PotentialTerm::PeriodicCosine1D {
                amplitudes: vec![1.5, 0.6],
                multiplicities: vec![1.0, 3.0],
                phases: vec![0.2, -0.5],
            }],
        )
        .unwrap();
        assert_gradient_matches_fd(&per1, &[0.8], 1e-6, 1e-7);

        let mb = CompositePotential::new(
            2,
            vec![None, None],
            vec![PotentialTerm::MullerBrown2D { scale: 0.05 }],
        )
        .unwrap();
        assert_gradient_matches_fd(&mb, &[-0.4, 0.7], 1e-6, 1e-6);

        let dw2 = CompositePotential::new(
            2,
            vec![None, None],
            vec![PotentialTerm::DoubleWell2D {
                barrier_x: 4.0,
                x0: 1.0,
                asymmetry_x: 0.5,
                k_y: 8.0,
                coupling: 0.35,
                rotation: 0.6,
            }],
        )
        .unwrap();
        assert_gradient_matches_fd(&dw2, &[0.3, -0.5], 1e-6, 1e-6);

        let gmix = CompositePotential::new(
            2,
            vec![
                Some((-std::f64::consts::PI, std::f64::consts::PI)),
                Some((-std::f64::consts::PI, std::f64::consts::PI)),
            ],
            vec![
                PotentialTerm::GaussianMix {
                    weights: vec![-3.0, -2.2, 1.1],
                    centers: vec![-1.0, 1.0, 1.2, -0.8, 0.0, 0.0],
                    widths: vec![0.7, 0.8, 0.6, 0.9, 1.1, 1.0],
                },
                PotentialTerm::Harmonic {
                    centers: vec![0.1, -0.2],
                    stiffness: vec![2.0, 1.5],
                },
            ],
        )
        .unwrap();
        assert_gradient_matches_fd(&gmix, &[0.4, -0.6], 1e-6, 1e-6);
    }
}
