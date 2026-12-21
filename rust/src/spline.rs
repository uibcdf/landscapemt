//! Exact C^2 cubic (1D) and bicubic (2D) uniform-grid spline potentials.
//!
//! Supports both natural non-periodic boundaries (with smooth linear tangent
//! continuation or explicit out-of-bounds rejection) and exact C^2 periodic
//! boundaries on each axis independently.

use crate::potentials::wrap_scalar;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutOfBoundsMode {
    /// Smooth C^1 tangent continuation outside non-periodic grid bounds.
    Linear,
    /// Return NaN outside non-periodic grid bounds (triggers numerical error).
    Error,
}

impl OutOfBoundsMode {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "linear" => Ok(Self::Linear),
            "error" | "raise" => Ok(Self::Error),
            other => Err(format!(
                "unknown out_of_bounds mode '{other}'; expected 'linear' or 'error'"
            )),
        }
    }
}

/// Solve tridiagonal system `a[i]*x[i-1] + b[i]*x[i] + c[i]*x[i+1] = rhs[i]`.
fn solve_tridiagonal(a: &[f64], b: &[f64], c: &[f64], rhs: &[f64]) -> Vec<f64> {
    let n = rhs.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![rhs[0] / b[0]];
    }
    let mut c_prime = vec![0.0; n];
    let mut d_prime = vec![0.0; n];

    c_prime[0] = c[0] / b[0];
    d_prime[0] = rhs[0] / b[0];
    for i in 1..n {
        let denom = b[i] - a[i] * c_prime[i - 1];
        c_prime[i] = if i + 1 < n { c[i] / denom } else { 0.0 };
        d_prime[i] = (rhs[i] - a[i] * d_prime[i - 1]) / denom;
    }

    let mut x = vec![0.0; n];
    x[n - 1] = d_prime[n - 1];
    for i in (0..n - 1).rev() {
        x[i] = d_prime[i] - c_prime[i] * x[i + 1];
    }
    x
}

/// Solve periodic cyclic system `m[i-1] + 4*m[i] + m[i+1] = rhs[i]` (mod n)
/// via Sherman–Morrison rank-1 update on a Thomas solver.
fn solve_cyclic_1_4_1(rhs: &[f64]) -> Vec<f64> {
    let n = rhs.len();
    if n == 1 {
        return vec![rhs[0] / 6.0];
    }
    if n == 2 {
        // 4*m0 + 2*m1 = r0, 2*m0 + 4*m1 = r1
        let m0 = (2.0 * rhs[0] - rhs[1]) / 6.0;
        let m1 = (2.0 * rhs[1] - rhs[0]) / 6.0;
        return vec![m0, m1];
    }

    // Split A = A_tilde + u * v^T with gamma = -4.0:
    // u = [gamma, 0, ..., 0, 1], v = [1, 0, ..., 0, 1/gamma].
    let gamma = -4.0;
    let a = vec![1.0; n];
    let c = vec![1.0; n];
    let mut b = vec![4.0; n];
    b[0] -= gamma;
    b[n - 1] -= 1.0 / gamma;

    let mut u = vec![0.0; n];
    u[0] = gamma;
    u[n - 1] = 1.0;

    let y = solve_tridiagonal(&a, &b, &c, rhs);
    let z = solve_tridiagonal(&a, &b, &c, &u);

    let v_dot_y = y[0] + y[n - 1] / gamma;
    let v_dot_z = z[0] + z[n - 1] / gamma;
    let factor = v_dot_y / (1.0 + v_dot_z);

    (0..n).map(|i| y[i] - factor * z[i]).collect()
}

/// Compute exact 1D cubic spline first derivatives at every grid node.
///
/// For `periodic == false`, `values` has `n >= 3` nodes on `[x_min, x_max]` with
/// spacing `h = (x_max - x_min) / (n - 1)` and natural boundary conditions `m[0] = m[n-1] = 0`.
/// For `periodic == true`, `values` has `n >= 3` unique periodic nodes on `[x_min, x_max)`
/// with spacing `h = (x_max - x_min) / n`.
fn compute_1d_second_and_first_derivs(
    values: &[f64],
    h: f64,
    periodic: bool,
) -> (Vec<f64>, Vec<f64>) {
    let n = values.len();
    let inv_h = 1.0 / h;
    let scale = 6.0 * inv_h * inv_h;

    if periodic {
        let mut rhs = vec![0.0; n];
        for i in 0..n {
            let im = (i + n - 1) % n;
            let ip = (i + 1) % n;
            rhs[i] = scale * (values[im] - 2.0 * values[i] + values[ip]);
        }
        let m = solve_cyclic_1_4_1(&rhs);
        let mut derivs = vec![0.0; n];
        for i in 0..n {
            let ip = (i + 1) % n;
            derivs[i] = (values[ip] - values[i]) * inv_h - (h / 6.0) * (2.0 * m[i] + m[ip]);
        }
        (m, derivs)
    } else {
        let mut m = vec![0.0; n];
        if n > 2 {
            let interior = n - 2;
            let a = vec![1.0; interior];
            let b = vec![4.0; interior];
            let c = vec![1.0; interior];
            let mut rhs = vec![0.0; interior];
            for i in 0..interior {
                rhs[i] = scale * (values[i] - 2.0 * values[i + 1] + values[i + 2]);
            }
            let m_int = solve_tridiagonal(&a, &b, &c, &rhs);
            m[1..n - 1].copy_from_slice(&m_int);
        }
        let mut derivs = vec![0.0; n];
        for i in 0..n - 1 {
            derivs[i] = (values[i + 1] - values[i]) * inv_h - (h / 6.0) * (2.0 * m[i] + m[i + 1]);
        }
        // Derivative at right endpoint x_{n-1} from the last segment:
        derivs[n - 1] =
            (values[n - 1] - values[n - 2]) * inv_h + (h / 6.0) * (m[n - 2] + 2.0 * m[n - 1]);
        (m, derivs)
    }
}

#[derive(Clone, Debug)]
pub struct Spline1D {
    x_min: f64,
    x_max: f64,
    h: f64,
    inv_h: f64,
    periodic: bool,
    out_of_bounds: OutOfBoundsMode,
    // Per-cell polynomial coefficients on t in [0, h]: a + b*t + c*t^2 + d*t^3
    a: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
    d: Vec<f64>,
    right_val: f64,
    right_deriv: f64,
}

impl Spline1D {
    pub fn new(
        x_min: f64,
        x_max: f64,
        values: &[f64],
        periodic: bool,
        out_of_bounds: OutOfBoundsMode,
    ) -> Result<Self, String> {
        if !x_min.is_finite() || !x_max.is_finite() || x_max <= x_min {
            return Err(format!("invalid 1D spline range ({x_min}, {x_max})"));
        }
        if values.len() < 3 {
            return Err(format!(
                "Tabulated1D requires at least 3 grid values, got {}",
                values.len()
            ));
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err("Tabulated1D values must be finite".to_string());
        }

        let n = values.len();
        let n_cells = if periodic { n } else { n - 1 };
        let h = (x_max - x_min) / (n_cells as f64);
        let inv_h = 1.0 / h;
        let (m, derivs) = compute_1d_second_and_first_derivs(values, h, periodic);

        let mut a = Vec::with_capacity(n_cells);
        let mut b = Vec::with_capacity(n_cells);
        let mut c = Vec::with_capacity(n_cells);
        let mut d = Vec::with_capacity(n_cells);

        for i in 0..n_cells {
            let ip = if periodic { (i + 1) % n } else { i + 1 };
            a.push(values[i]);
            b.push(derivs[i]);
            c.push(0.5 * m[i]);
            d.push((m[ip] - m[i]) / (6.0 * h));
        }

        let right_val = if periodic { values[0] } else { values[n - 1] };
        let right_deriv = if periodic { derivs[0] } else { derivs[n - 1] };

        Ok(Self {
            x_min,
            x_max,
            h,
            inv_h,
            periodic,
            out_of_bounds,
            a,
            b,
            c,
            d,
            right_val,
            right_deriv,
        })
    }

    #[inline]
    pub fn energy_and_deriv(&self, x: f64) -> (f64, f64) {
        let n_cells = self.a.len();
        if self.periodic {
            let xw = wrap_scalar(x, self.x_min, self.x_max);
            let s = (xw - self.x_min) * self.inv_h;
            let idx = (s.floor() as isize).clamp(0, (n_cells - 1) as isize) as usize;
            let t = xw - (self.x_min + (idx as f64) * self.h);
            let e = ((self.d[idx] * t + self.c[idx]) * t + self.b[idx]) * t + self.a[idx];
            let g = (3.0 * self.d[idx] * t + 2.0 * self.c[idx]) * t + self.b[idx];
            return (e, g);
        }

        if x < self.x_min {
            return match self.out_of_bounds {
                OutOfBoundsMode::Error => (f64::NAN, f64::NAN),
                OutOfBoundsMode::Linear => {
                    let dx = x - self.x_min;
                    (self.a[0] + self.b[0] * dx, self.b[0])
                }
            };
        }
        if x > self.x_max {
            return match self.out_of_bounds {
                OutOfBoundsMode::Error => (f64::NAN, f64::NAN),
                OutOfBoundsMode::Linear => {
                    let dx = x - self.x_max;
                    (self.right_val + self.right_deriv * dx, self.right_deriv)
                }
            };
        }
        if x == self.x_max {
            return (self.right_val, self.right_deriv);
        }

        let s = (x - self.x_min) * self.inv_h;
        let idx = (s.floor() as isize).clamp(0, (n_cells - 1) as isize) as usize;
        let t = x - (self.x_min + (idx as f64) * self.h);
        let e = ((self.d[idx] * t + self.c[idx]) * t + self.b[idx]) * t + self.a[idx];
        let g = (3.0 * self.d[idx] * t + 2.0 * self.c[idx]) * t + self.b[idx];
        (e, g)
    }
}

#[derive(Clone, Debug)]
pub struct Spline2D {
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
    hx: f64,
    hy: f64,
    inv_hx: f64,
    inv_hy: f64,
    nx: usize,
    ny: usize,
    periodic_x: bool,
    periodic_y: bool,
    out_of_bounds: OutOfBoundsMode,
    // Row-major (nx * ny) node tables: value, df/dx, df/dy, d2f/dxdy
    f: Vec<f64>,
    fx: Vec<f64>,
    fy: Vec<f64>,
    fxy: Vec<f64>,
}

impl Spline2D {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        x_min: f64,
        x_max: f64,
        y_min: f64,
        y_max: f64,
        nx: usize,
        ny: usize,
        values: &[f64],
        periodic_x: bool,
        periodic_y: bool,
        out_of_bounds: OutOfBoundsMode,
    ) -> Result<Self, String> {
        if !x_min.is_finite() || !x_max.is_finite() || x_max <= x_min {
            return Err(format!("invalid 2D spline x range ({x_min}, {x_max})"));
        }
        if !y_min.is_finite() || !y_max.is_finite() || y_max <= y_min {
            return Err(format!("invalid 2D spline y range ({y_min}, {y_max})"));
        }
        if nx < 3 || ny < 3 {
            return Err(format!(
                "Tabulated2D requires at least 3x3 grid values, got ({nx}, {ny})"
            ));
        }
        if values.len() != nx * ny {
            return Err(format!(
                "Tabulated2D values length ({}) must equal nx * ny ({})",
                values.len(),
                nx * ny
            ));
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err("Tabulated2D values must be finite".to_string());
        }

        let n_cells_x = if periodic_x { nx } else { nx - 1 };
        let n_cells_y = if periodic_y { ny } else { ny - 1 };
        let hx = (x_max - x_min) / (n_cells_x as f64);
        let hy = (y_max - y_min) / (n_cells_y as f64);

        let f = values.to_vec();
        let mut fx = vec![0.0; nx * ny];
        let mut fy = vec![0.0; nx * ny];
        let mut fxy = vec![0.0; nx * ny];

        // Compute df/dy along each fixed x row.
        for i in 0..nx {
            let row = &f[i * ny..(i + 1) * ny];
            let (_, dy) = compute_1d_second_and_first_derivs(row, hy, periodic_y);
            fy[i * ny..(i + 1) * ny].copy_from_slice(&dy);
        }

        // Compute df/dx along each fixed y column.
        let mut col = vec![0.0; nx];
        for j in 0..ny {
            for i in 0..nx {
                col[i] = f[i * ny + j];
            }
            let (_, dx) = compute_1d_second_and_first_derivs(&col, hx, periodic_x);
            for i in 0..nx {
                fx[i * ny + j] = dx[i];
            }
        }

        // Compute mixed derivative d2f/dxdy by differentiating fx along y.
        for i in 0..nx {
            let row = &fx[i * ny..(i + 1) * ny];
            let (_, dxy) = compute_1d_second_and_first_derivs(row, hy, periodic_y);
            fxy[i * ny..(i + 1) * ny].copy_from_slice(&dxy);
        }

        Ok(Self {
            x_min,
            x_max,
            y_min,
            y_max,
            hx,
            hy,
            inv_hx: 1.0 / hx,
            inv_hy: 1.0 / hy,
            nx,
            ny,
            periodic_x,
            periodic_y,
            out_of_bounds,
            f,
            fx,
            fy,
            fxy,
        })
    }

    #[inline]
    fn locate_axis(
        val: f64,
        low: f64,
        high: f64,
        h: f64,
        inv_h: f64,
        n: usize,
        periodic: bool,
    ) -> (usize, usize, f64, f64) {
        if periodic {
            let vw = wrap_scalar(val, low, high);
            let s = (vw - low) * inv_h;
            let i0 = (s.floor() as isize).clamp(0, (n - 1) as isize) as usize;
            let i1 = (i0 + 1) % n;
            let u = (vw - (low + (i0 as f64) * h)) * inv_h;
            (i0, i1, u, 0.0)
        } else {
            let n_cells = n - 1;
            let (clamped, delta) = if val < low {
                (low, val - low)
            } else if val > high {
                (high, val - high)
            } else {
                (val, 0.0)
            };
            if clamped == high {
                (n_cells - 1, n_cells, 1.0, delta)
            } else {
                let s = (clamped - low) * inv_h;
                let i0 = (s.floor() as isize).clamp(0, (n_cells - 1) as isize) as usize;
                let i1 = i0 + 1;
                let u = (clamped - (low + (i0 as f64) * h)) * inv_h;
                (i0, i1, u, delta)
            }
        }
    }

    #[inline]
    pub fn energy_and_grad(&self, x: f64, y: f64) -> (f64, f64, f64) {
        let (i0, i1, u, dx_oob) = Self::locate_axis(
            x,
            self.x_min,
            self.x_max,
            self.hx,
            self.inv_hx,
            self.nx,
            self.periodic_x,
        );
        let (j0, j1, v, dy_oob) = Self::locate_axis(
            y,
            self.y_min,
            self.y_max,
            self.hy,
            self.inv_hy,
            self.ny,
            self.periodic_y,
        );

        if (dx_oob != 0.0 || dy_oob != 0.0) && self.out_of_bounds == OutOfBoundsMode::Error {
            return (f64::NAN, f64::NAN, f64::NAN);
        }

        let u2 = u * u;
        let u3 = u2 * u;
        let hu = [
            2.0 * u3 - 3.0 * u2 + 1.0,
            -2.0 * u3 + 3.0 * u2,
            u3 - 2.0 * u2 + u,
            u3 - u2,
        ];
        let dhu = [
            6.0 * u2 - 6.0 * u,
            -6.0 * u2 + 6.0 * u,
            3.0 * u2 - 4.0 * u + 1.0,
            3.0 * u2 - 2.0 * u,
        ];

        let v2 = v * v;
        let v3 = v2 * v;
        let hv = [
            2.0 * v3 - 3.0 * v2 + 1.0,
            -2.0 * v3 + 3.0 * v2,
            v3 - 2.0 * v2 + v,
            v3 - v2,
        ];
        let dhv = [
            6.0 * v2 - 6.0 * v,
            -6.0 * v2 + 6.0 * v,
            3.0 * v2 - 4.0 * v + 1.0,
            3.0 * v2 - 2.0 * v,
        ];

        let ny = self.ny;
        let k00 = i0 * ny + j0;
        let k01 = i0 * ny + j1;
        let k10 = i1 * ny + j0;
        let k11 = i1 * ny + j1;

        let hx = self.hx;
        let hy = self.hy;
        let hxhy = hx * hy;

        let m = [
            [self.f[k00], self.f[k01], hy * self.fy[k00], hy * self.fy[k01]],
            [self.f[k10], self.f[k11], hy * self.fy[k10], hy * self.fy[k11]],
            [
                hx * self.fx[k00],
                hx * self.fx[k01],
                hxhy * self.fxy[k00],
                hxhy * self.fxy[k01],
            ],
            [
                hx * self.fx[k10],
                hx * self.fx[k11],
                hxhy * self.fxy[k10],
                hxhy * self.fxy[k11],
            ],
        ];

        // Compute mv = M * hv and mdv = M * dhv
        let mut mv = [0.0; 4];
        let mut mdv = [0.0; 4];
        for r in 0..4 {
            mv[r] = m[r][0] * hv[0] + m[r][1] * hv[1] + m[r][2] * hv[2] + m[r][3] * hv[3];
            mdv[r] = m[r][0] * dhv[0] + m[r][1] * dhv[1] + m[r][2] * dhv[2] + m[r][3] * dhv[3];
        }

        let val = hu[0] * mv[0] + hu[1] * mv[1] + hu[2] * mv[2] + hu[3] * mv[3];
        let gx_edge =
            (dhu[0] * mv[0] + dhu[1] * mv[1] + dhu[2] * mv[2] + dhu[3] * mv[3]) * self.inv_hx;
        let gy_edge =
            (hu[0] * mdv[0] + hu[1] * mdv[1] + hu[2] * mdv[2] + hu[3] * mdv[3]) * self.inv_hy;

        if dx_oob == 0.0 && dy_oob == 0.0 {
            return (val, gx_edge, gy_edge);
        }

        let energy = val + gx_edge * dx_oob + gy_edge * dy_oob;
        // Exact gradient of the clamped linear continuation:
        // when only one axis is out of bounds, the other axis still varies smoothly
        // along the boundary, contributing the mixed derivative term.
        let mut gx = gx_edge;
        let mut gy = gy_edge;
        if dx_oob != 0.0 && dy_oob == 0.0 {
            let gxy = (dhu[0] * mdv[0] + dhu[1] * mdv[1] + dhu[2] * mdv[2] + dhu[3] * mdv[3])
                * self.inv_hx
                * self.inv_hy;
            gy += gxy * dx_oob;
        } else if dy_oob != 0.0 && dx_oob == 0.0 {
            let gxy = (dhu[0] * mdv[0] + dhu[1] * mdv[1] + dhu[2] * mdv[2] + dhu[3] * mdv[3])
                * self.inv_hx
                * self.inv_hy;
            gx += gxy * dy_oob;
        }
        (energy, gx, gy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn spline_1d_periodic_matches_cosine_and_derivative() {
        let n = 64;
        let vals: Vec<f64> = (0..n)
            .map(|i| {
                let th = -PI + (2.0 * PI) * (i as f64) / (n as f64);
                1.5 * (1.0 - th.cos()) + 0.4 * (2.0 * th - 0.3).sin()
            })
            .collect();
        let sp = Spline1D::new(-PI, PI, &vals, true, OutOfBoundsMode::Linear).unwrap();

        for &th in &[-PI, -2.1, -0.05, 0.77, PI - 1e-4, PI + 0.5] {
            let (e, g) = sp.energy_and_deriv(th);
            let exact_e = 1.5 * (1.0 - th.cos()) + 0.4 * (2.0 * th - 0.3).sin();
            let exact_g = 1.5 * th.sin() + 0.8 * (2.0 * th - 0.3).cos();
            assert!((e - exact_e).abs() < 1e-4, "th={th}: e={e} exact={exact_e}");
            assert!((g - exact_g).abs() < 1e-3, "th={th}: g={g} exact={exact_g}");
        }
    }

    #[test]
    fn spline_2d_exact_gradient_inside_and_outside_bounds() {
        let nx = 25;
        let ny = 21;
        let mut vals = vec![0.0; nx * ny];
        for i in 0..nx {
            let x = -2.0 + 4.0 * (i as f64) / ((nx - 1) as f64);
            for j in 0..ny {
                let y = -1.5 + 3.0 * (j as f64) / ((ny - 1) as f64);
                vals[i * ny + j] = 0.5 * x * x + (x * y).sin() + 0.8 * y * y;
            }
        }
        let sp = Spline2D::new(
            -2.0,
            2.0,
            -1.5,
            1.5,
            nx,
            ny,
            &vals,
            false,
            false,
            OutOfBoundsMode::Linear,
        )
        .unwrap();

        let eps = 1e-6;
        // Test interior, x-oob, y-oob, and corner-oob points
        for &(x, y) in &[(0.37, -0.42), (2.4, 0.2), (-0.3, -1.9), (2.5, 2.0)] {
            let (_, gx, gy) = sp.energy_and_grad(x, y);
            let fdx = (sp.energy_and_grad(x + eps, y).0 - sp.energy_and_grad(x - eps, y).0)
                / (2.0 * eps);
            let fdy = (sp.energy_and_grad(x, y + eps).0 - sp.energy_and_grad(x, y - eps).0)
                / (2.0 * eps);
            assert!(
                (gx - fdx).abs() < 1e-6,
                "({x},{y}): gx={gx} fdx={fdx}"
            );
            assert!(
                (gy - fdy).abs() < 1e-6,
                "({x},{y}): gy={gy} fdy={fdy}"
            );
        }
    }
}
