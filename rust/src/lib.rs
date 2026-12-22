//! PyO3 bindings for LandscapeMT's owned Rust numerical kernels.

mod expr;
mod integrators;
mod potentials;
mod rng;
mod spline;

use std::collections::HashMap;

use numpy::ndarray::{Array1, Array2, Array3};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::expr::CompiledExpression;
use crate::integrators::{run_trajectories, IntegratorKind, LangevinConfig};
use crate::potentials::{CompositePotential, Period, PotentialTerm};
use crate::spline::{OutOfBoundsMode, Spline1D, Spline2D};

type EvaluateOutput<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>);

type IntegrateOutput<'py> = (
    Bound<'py, PyArray3<f64>>,
    Option<Bound<'py, PyArray3<f64>>>,
    Option<Bound<'py, PyArray2<f64>>>,
    Option<Bound<'py, PyArray2<f64>>>,
    Bound<'py, PyArray1<f64>>,
);

fn parse_term(dict: &Bound<'_, PyDict>) -> PyResult<PotentialTerm> {
    let kind: String = dict
        .get_item("kind")?
        .ok_or_else(|| PyValueError::new_err("potential term dict requires 'kind'"))?
        .extract()?;

    match kind.as_str() {
        "zero" => Ok(PotentialTerm::Zero),
        "harmonic" => Ok(PotentialTerm::Harmonic {
            centers: get_vec_f64(dict, "centers")?,
            stiffness: get_vec_f64(dict, "stiffness")?,
        }),
        "double_well_1d" => Ok(PotentialTerm::DoubleWell1D {
            barrier: get_f64(dict, "barrier")?,
            x0: get_f64(dict, "x0")?,
            asymmetry: get_f64(dict, "asymmetry")?,
            center: get_f64(dict, "center")?,
        }),
        "polynomial_1d" => Ok(PotentialTerm::Polynomial1D {
            coeffs: get_vec_f64(dict, "coeffs")?,
            center: get_f64(dict, "center")?,
        }),
        "periodic_cosine_1d" => Ok(PotentialTerm::PeriodicCosine1D {
            amplitudes: get_vec_f64(dict, "amplitudes")?,
            multiplicities: get_vec_f64(dict, "multiplicities")?,
            phases: get_vec_f64(dict, "phases")?,
        }),
        "muller_brown_2d" => Ok(PotentialTerm::MullerBrown2D {
            scale: get_f64(dict, "scale")?,
        }),
        "hierarchical_funnel_2d" => Ok(PotentialTerm::HierarchicalFunnel2D {
            a0: get_f64(dict, "a0")?,
            a1: get_f64(dict, "a1")?,
            a2: get_f64(dict, "a2")?,
            a3: get_f64(dict, "a3")?,
            b1: get_f64(dict, "b1")?,
            b2: get_f64(dict, "b2")?,
            b3: get_f64(dict, "b3")?,
        }),
        "double_well_2d" => Ok(PotentialTerm::DoubleWell2D {
            barrier_x: get_f64(dict, "barrier_x")?,
            x0: get_f64(dict, "x0")?,
            asymmetry_x: get_f64(dict, "asymmetry_x")?,
            k_y: get_f64(dict, "k_y")?,
            coupling: get_f64(dict, "coupling")?,
            rotation: get_f64(dict, "rotation")?,
        }),
        "gaussian_mix" => Ok(PotentialTerm::GaussianMix {
            weights: get_vec_f64(dict, "weights")?,
            centers: get_vec_f64(dict, "centers")?,
            widths: get_vec_f64(dict, "widths")?,
        }),
        "custom_expression" => {
            let expression = get_string(dict, "expression")?;
            let variables = get_vec_string(dict, "variables")?;
            let parameters = get_params_map(dict, "parameters")?;
            let compiled = CompiledExpression::compile(&expression, &variables, &parameters)
                .map_err(PyValueError::new_err)?;
            Ok(PotentialTerm::CustomExpression(compiled))
        }
        "tabulated_1d" => {
            let x_min = get_f64(dict, "x_min")?;
            let x_max = get_f64(dict, "x_max")?;
            let values = get_vec_f64(dict, "values")?;
            let periodic = get_bool(dict, "periodic")?;
            let oob_str = get_string(dict, "out_of_bounds")?;
            let oob = OutOfBoundsMode::parse(&oob_str).map_err(PyValueError::new_err)?;
            let spline =
                Spline1D::new(x_min, x_max, &values, periodic, oob).map_err(PyValueError::new_err)?;
            Ok(PotentialTerm::Tabulated1D(spline))
        }
        "tabulated_2d" => {
            let x_min = get_f64(dict, "x_min")?;
            let x_max = get_f64(dict, "x_max")?;
            let y_min = get_f64(dict, "y_min")?;
            let y_max = get_f64(dict, "y_max")?;
            let nx = get_usize(dict, "nx")?;
            let ny = get_usize(dict, "ny")?;
            let values = get_vec_f64(dict, "values")?;
            let periodic_x = get_bool(dict, "periodic_x")?;
            let periodic_y = get_bool(dict, "periodic_y")?;
            let oob_str = get_string(dict, "out_of_bounds")?;
            let oob = OutOfBoundsMode::parse(&oob_str).map_err(PyValueError::new_err)?;
            let spline = Spline2D::new(
                x_min,
                x_max,
                y_min,
                y_max,
                nx,
                ny,
                &values,
                periodic_x,
                periodic_y,
                oob,
            )
            .map_err(PyValueError::new_err)?;
            Ok(PotentialTerm::Tabulated2D(spline))
        }
        other => Err(PyValueError::new_err(format!(
            "unknown potential term kind '{other}'"
        ))),
    }
}

fn get_f64(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<f64> {
    let item = dict
        .get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("missing required key '{key}'")))?;
    item.extract::<f64>()
}

fn get_vec_f64(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<f64>> {
    let item = dict
        .get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("missing required key '{key}'")))?;
    item.extract::<Vec<f64>>()
}

fn get_string(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<String> {
    let item = dict
        .get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("missing required key '{key}'")))?;
    item.extract::<String>()
}

fn get_vec_string(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<String>> {
    let item = dict
        .get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("missing required key '{key}'")))?;
    item.extract::<Vec<String>>()
}

fn get_bool(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<bool> {
    let item = dict
        .get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("missing required key '{key}'")))?;
    item.extract::<bool>()
}

fn get_usize(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<usize> {
    let item = dict
        .get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("missing required key '{key}'")))?;
    item.extract::<usize>()
}

fn get_params_map(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<HashMap<String, f64>> {
    let item = dict
        .get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("missing required key '{key}'")))?;
    item.extract::<HashMap<String, f64>>()
}

fn parse_potential(
    dim: usize,
    periods: Vec<Period>,
    terms: &Bound<'_, PyList>,
) -> PyResult<CompositePotential> {
    let mut parsed = Vec::with_capacity(terms.len());
    for item in terms.iter() {
        let dict = item.cast::<PyDict>()?;
        parsed.push(parse_term(dict)?);
    }
    CompositePotential::new(dim, periods, parsed).map_err(PyValueError::new_err)
}

#[pyfunction]
fn evaluate_potential<'py>(
    py: Python<'py>,
    dim: usize,
    periods: Vec<Period>,
    terms: &Bound<'py, PyList>,
    positions: PyReadonlyArray2<'py, f64>,
) -> PyResult<EvaluateOutput<'py>> {
    let potential = parse_potential(dim, periods, terms)?;
    let arr = positions.as_array();
    let n_points = arr.shape()[0];
    if arr.shape()[1] != dim {
        return Err(PyValueError::new_err(format!(
            "positions shape[1] ({}) must match potential dimension ({dim})",
            arr.shape()[1]
        )));
    }
    let pos_flat: Vec<f64> = arr.iter().copied().collect();

    let (energies, grads) = py.detach(move || {
        let mut energies = Vec::with_capacity(n_points);
        let mut grads = vec![0.0; n_points * dim];
        for i in 0..n_points {
            let x = &pos_flat[i * dim..(i + 1) * dim];
            let g = &mut grads[i * dim..(i + 1) * dim];
            energies.push(potential.energy_and_grad(x, g));
        }
        (energies, grads)
    });

    let e_arr = Array1::from_vec(energies).into_pyarray(py);
    let g_arr = Array2::from_shape_vec((n_points, dim), grads)
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .into_pyarray(py);
    Ok((e_arr, g_arr))
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    dim,
    periods,
    terms,
    integrator,
    dt,
    k_t,
    mass,
    damping,
    n_steps,
    save_every,
    include_initial,
    save_velocities,
    save_energies,
    wrap_output,
    seed,
    n_threads,
    initial_positions,
    initial_velocities=None,
))]
fn integrate_langevin<'py>(
    py: Python<'py>,
    dim: usize,
    periods: Vec<Period>,
    terms: &Bound<'py, PyList>,
    integrator: &str,
    dt: f64,
    k_t: f64,
    mass: Vec<f64>,
    damping: Vec<f64>,
    n_steps: usize,
    save_every: usize,
    include_initial: bool,
    save_velocities: bool,
    save_energies: bool,
    wrap_output: bool,
    seed: u64,
    n_threads: usize,
    initial_positions: PyReadonlyArray2<'py, f64>,
    initial_velocities: Option<PyReadonlyArray2<'py, f64>>,
) -> PyResult<IntegrateOutput<'py>> {
    let potential = parse_potential(dim, periods, terms)?;
    let kind = IntegratorKind::parse(integrator).map_err(PyValueError::new_err)?;

    let pos_view = initial_positions.as_array();
    let n_trajectories = pos_view.shape()[0];
    if pos_view.shape()[1] != dim {
        return Err(PyValueError::new_err(format!(
            "initial_positions shape[1] ({}) must match potential dimension ({dim})",
            pos_view.shape()[1]
        )));
    }
    let pos_snapshot: Vec<f64> = pos_view.iter().copied().collect();

    let vel_snapshot: Option<Vec<f64>> = match initial_velocities {
        None => None,
        Some(v_arr) => {
            let v_view = v_arr.as_array();
            if v_view.shape() != [n_trajectories, dim] {
                return Err(PyValueError::new_err(format!(
                    "initial_velocities shape ({:?}) must match initial_positions shape ({:?})",
                    v_view.shape(),
                    pos_view.shape()
                )));
            }
            Some(v_view.iter().copied().collect())
        }
    };

    let config = LangevinConfig {
        integrator: kind,
        dt,
        k_t,
        mass,
        damping,
        n_steps,
        save_every,
        include_initial,
        save_velocities,
        save_energies,
        wrap_output,
        seed,
        n_threads,
    };

    let output = py
        .detach(move || {
            run_trajectories(
                &potential,
                &config,
                &pos_snapshot,
                vel_snapshot.as_deref(),
                n_trajectories,
            )
        })
        .map_err(PyValueError::new_err)?;

    let n_tr = output.n_trajectories;
    let n_fr = output.n_frames;
    let out_dim = output.dim;

    let pos_py = Array3::from_shape_vec((n_tr, n_fr, out_dim), output.positions)
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .into_pyarray(py);

    let vel_py = match output.velocities {
        Some(v) => Some(
            Array3::from_shape_vec((n_tr, n_fr, out_dim), v)
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .into_pyarray(py),
        ),
        None => None,
    };

    let u_py = match output.potential_energies {
        Some(u) => Some(
            Array2::from_shape_vec((n_tr, n_fr), u)
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .into_pyarray(py),
        ),
        None => None,
    };

    let k_py = match output.kinetic_energies {
        Some(k) => Some(
            Array2::from_shape_vec((n_tr, n_fr), k)
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .into_pyarray(py),
        ),
        None => None,
    };

    let t_py = Array1::from_vec(output.times).into_pyarray(py);

    Ok((pos_py, vel_py, u_py, k_py, t_py))
}

#[pymodule]
fn _rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(evaluate_potential, m)?)?;
    m.add_function(wrap_pyfunction!(integrate_langevin, m)?)?;
    m.add(
        "SUPPORTED_INTEGRATORS",
        vec![
            "baoab",
            "aboba",
            "obabo",
            "gjf",
            "velocity_verlet",
            "euler_maruyama",
            "leimkuhler_matthews",
        ],
    )?;
    Ok(())
}
