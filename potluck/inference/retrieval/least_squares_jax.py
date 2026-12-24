import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import jax
import numpy as np
from jax import Array
from jax import numpy as jnp
from jaxtyping import Bool, Complex, Float, Int
from scipy.optimize import OptimizeResult, least_squares

from potluck.inference.model_statistics.flux_calibration_jax import (
    BandFluxCalibrationInputs,
)
from potluck.inference.retrieval.likelihood_jax import (
    FAILED_NEGATIVE_LOG_LIKELIHOOD,
    DynamicInputs,
    LikelihoodFunctions,
    calculate_number_of_error_inflation_parameters,
    compile_likelihood_functions,
    minimize_negative_log_likelihood,
)
from potluck.inference.retrieval.parameters import (
    ParameterSpecification,
    calculate_gaussian_prior_residuals,
    find_normal_prior_indices,
    from_unit_cube,
    make_arrays,
    to_unit_cube,
)
from potluck.physics.radiative_transfer.calculate_RT_jax import (
    JAXCloudStaticInputs,
    JAXStaticInputs,
)

FAILED_RESIDUAL: Final[float] = 1.0e12
UNIT_CUBE_BOUND_TOLERANCE: Final[float] = 1.0e-4


# TODO: docstring (no description yet).
def generate_forward_mode_jacobian_function(
    function_of_parameters: Callable[
        [Float[Array, " parameter"]], Float[Array, " output"]
    ],
    number_of_parameters: int,
    batch_size: int = 1,
) -> Callable[[Float[Array, " parameter"]], Float[Array, "output parameter"]]:
    parameter_directions: Float[Array, "parameter parameter"] = jnp.eye(
        number_of_parameters
    )

    def calculate_jacobian(
        parameters: Float[Array, " parameter"],
    ) -> Float[Array, "output parameter"]:
        def calculate_directional_derivative(
            parameter_direction: Float[Array, " parameter"],
        ) -> Float[Array, " output"]:
            _, directional_derivative = jax.jvp(
                function_of_parameters, (parameters,), (parameter_direction,)
            )

            return directional_derivative

        jacobian_by_parameter: Float[Array, "parameter output"] = jax.lax.map(
            calculate_directional_derivative,
            parameter_directions,
            batch_size=batch_size,
        )
        jacobian: Float[Array, "output parameter"] = jacobian_by_parameter.T

        return jacobian

    return calculate_jacobian


# TODO: docstring (no description yet).
def calculate_covariance_from_curvature(
    curvature: Float[np.ndarray, "parameter parameter"],
) -> tuple[Float[np.ndarray, "parameter parameter"], float]:

    parameter_is_constrained: Bool[np.ndarray, " parameter"] = np.diag(curvature) > 0
    constrained_curvature: Float[
        np.ndarray, "constrained_parameter constrained_parameter"
    ] = curvature[np.ix_(parameter_is_constrained, parameter_is_constrained)]

    diagonal_scales: Float[np.ndarray, " constrained_parameter"] = np.sqrt(
        np.diag(constrained_curvature)
    )
    normalized_curvature: Float[
        np.ndarray, "constrained_parameter constrained_parameter"
    ] = constrained_curvature / (diagonal_scales[:, None] * diagonal_scales[None, :])
    condition_number: float = float(np.linalg.cond(normalized_curvature))

    normalized_covariance: Float[
        np.ndarray, "constrained_parameter constrained_parameter"
    ] = np.linalg.inv(normalized_curvature)
    constrained_covariance: Float[
        np.ndarray, "constrained_parameter constrained_parameter"
    ] = normalized_covariance / (diagonal_scales[:, None] * diagonal_scales[None, :])

    covariance: Float[np.ndarray, "parameter parameter"] = np.zeros_like(curvature)
    covariance[np.ix_(parameter_is_constrained, parameter_is_constrained)] = (
        constrained_covariance
    )
    unconstrained_parameter_indices: Int[np.ndarray, " unconstrained_parameter"] = (
        np.flatnonzero(~parameter_is_constrained)
    )
    covariance[unconstrained_parameter_indices, unconstrained_parameter_indices] = (
        np.inf
    )

    return covariance, condition_number


# TODO: docstring (no description yet).
def convert_covariance_to_correlation(
    covariance: Float[np.ndarray, "parameter parameter"],
) -> Float[np.ndarray, "parameter parameter"]:
    standard_deviations: Float[np.ndarray, " parameter"] = np.sqrt(np.diag(covariance))
    correlation: Float[np.ndarray, "parameter parameter"] = covariance / (
        standard_deviations[:, None] * standard_deviations[None, :]
    )

    return correlation


@dataclass
class LeastSquaresProblem:
    # TODO: docstring
    parameter_specifications: list[ParameterSpecification]
    flux_function: Callable[[Float[Array, " parameter"]], Float[Array, " data_point"]]
    data_fluxes: Float[np.ndarray, " data_point"]
    data_errors: Float[np.ndarray, " data_point"]
    fixed_parameter_names: Sequence[str] = ()
    fixed_parameter_values_by_name: Mapping[str, float] = field(default_factory=dict)
    include_normal_priors: bool = True
    derived_quantity_function: (
        Callable[[Float[Array, " parameter"]], Float[Array, " derived_quantity"]] | None
    ) = None
    derived_quantity_names: Sequence[str] = ()
    jacobian_batch_size: int = 1

    names: list[str] = field(init=False)
    initial_values: Float[np.ndarray, " parameter"] = field(init=False)
    fixed_physical_parameters: Float[np.ndarray, " parameter"] = field(init=False)
    lower_bounds: Float[np.ndarray, " parameter"] = field(init=False)
    upper_bounds: Float[np.ndarray, " parameter"] = field(init=False)
    fitted_parameter_indices: list[int] = field(init=False)
    fitted_parameter_names: list[str] = field(init=False)
    fitted_parameter_ranges: Float[np.ndarray, " fitted_parameter"] = field(init=False)
    prior_indices: list[int] = field(init=False)
    number_of_fitted_parameters: int = field(init=False)
    number_of_priors: int = field(init=False)
    number_of_data_points: int = field(init=False)
    fitted_flux_function: Callable = field(init=False)
    fitted_flux_jacobian_function: Callable = field(init=False)
    derived_quantity_jacobian_function: Callable | None = field(init=False)

    def __post_init__(self) -> None:
        self.names, self.initial_values, self.lower_bounds, self.upper_bounds = (
            make_arrays(self.parameter_specifications)
        )

        unknown_fixed_parameter_names: list[str] = [
            fixed_parameter_name
            for fixed_parameter_name in self.fixed_parameter_names
            if fixed_parameter_name not in self.names
        ]
        if unknown_fixed_parameter_names:
            raise ValueError(
                f"Fixed parameters {unknown_fixed_parameter_names} are not among the "
                "model parameters."
            )

        unfixed_parameter_names_with_values: list[str] = [
            parameter_name
            for parameter_name in self.fixed_parameter_values_by_name
            if parameter_name not in self.fixed_parameter_names
        ]
        if unfixed_parameter_names_with_values:
            raise ValueError(
                f"Values were given for {unfixed_parameter_names_with_values}, which "
                "are not fixed parameters."
            )

        self.fixed_physical_parameters: Float[np.ndarray, " parameter"] = np.array(
            [
                self.fixed_parameter_values_by_name.get(parameter_name, initial_value)
                for parameter_name, initial_value in zip(
                    self.names, self.initial_values
                )
            ]
        )

        self.fitted_parameter_indices: list[int] = [
            parameter_index
            for parameter_index, parameter_name in enumerate(self.names)
            if parameter_name not in self.fixed_parameter_names
        ]
        self.fitted_parameter_names: list[str] = [
            self.names[parameter_index]
            for parameter_index in self.fitted_parameter_indices
        ]
        self.fitted_parameter_ranges: Float[np.ndarray, " fitted_parameter"] = (
            self.upper_bounds - self.lower_bounds
        )[self.fitted_parameter_indices]
        self.number_of_fitted_parameters: int = len(self.fitted_parameter_indices)

        self.prior_indices: list[int] = (
            [
                prior_index
                for prior_index in find_normal_prior_indices(
                    self.parameter_specifications
                )
                if prior_index in self.fitted_parameter_indices
            ]
            if self.include_normal_priors
            else []
        )
        self.number_of_priors: int = len(self.prior_indices)
        self.number_of_data_points: int = len(self.data_fluxes)

        fixed_physical_parameters: Float[Array, " parameter"] = jnp.array(
            self.fixed_physical_parameters
        )
        fitted_parameter_indices_as_array: Int[Array, " fitted_parameter"] = jnp.array(
            self.fitted_parameter_indices
        )

        def calculate_flux_from_fitted_parameters(
            fitted_physical_parameters: Float[Array, " fitted_parameter"],
        ) -> Float[Array, " data_point"]:
            physical_parameters: Float[Array, " parameter"] = (
                fixed_physical_parameters.at[fitted_parameter_indices_as_array].set(
                    fitted_physical_parameters
                )
            )
            model_fluxes: Float[Array, " data_point"] = self.flux_function(
                physical_parameters
            )

            return model_fluxes

        self.fitted_flux_function: Callable = jax.jit(
            calculate_flux_from_fitted_parameters
        )
        self.fitted_flux_jacobian_function: Callable = jax.jit(
            generate_forward_mode_jacobian_function(
                calculate_flux_from_fitted_parameters,
                self.number_of_fitted_parameters,
                batch_size=self.jacobian_batch_size,
            )
        )

        if self.derived_quantity_function is not None:

            def calculate_derived_quantities_from_fitted_parameters(
                fitted_physical_parameters: Float[Array, " fitted_parameter"],
            ) -> Float[Array, " derived_quantity"]:
                physical_parameters: Float[Array, " parameter"] = (
                    fixed_physical_parameters.at[fitted_parameter_indices_as_array].set(
                        fitted_physical_parameters
                    )
                )
                derived_quantities: Float[Array, " derived_quantity"] = (
                    self.derived_quantity_function(physical_parameters)
                )

                return derived_quantities

            self.derived_quantity_jacobian_function: Callable | None = jax.jit(
                generate_forward_mode_jacobian_function(
                    calculate_derived_quantities_from_fitted_parameters,
                    self.number_of_fitted_parameters,
                    batch_size=self.jacobian_batch_size,
                )
            )
        else:
            self.derived_quantity_jacobian_function: Callable | None = None

        fitted_initial_values: Float[Array, " fitted_parameter"] = jnp.array(
            self.initial_values[self.fitted_parameter_indices]
        )

        print("  Warming up JIT flux...", end=" ", flush=True)
        np.array(self.fitted_flux_function(fitted_initial_values))
        print("done.")

        print("  Warming up JIT flux Jacobian...", end=" ", flush=True)
        np.array(self.fitted_flux_jacobian_function(fitted_initial_values))
        print("done.")

    def convert_fitted_unit_cube_to_physical_parameters(
        self, fitted_unit_cube_values: Float[np.ndarray, " fitted_parameter"]
    ) -> Float[np.ndarray, " parameter"]:
        physical_parameters: Float[np.ndarray, " parameter"] = (
            self.fixed_physical_parameters.copy()
        )
        physical_parameters[self.fitted_parameter_indices] = from_unit_cube(
            fitted_unit_cube_values,
            self.lower_bounds[self.fitted_parameter_indices],
            self.upper_bounds[self.fitted_parameter_indices],
        )

        return physical_parameters

    def calculate_residuals(
        self, fitted_unit_cube_values: Float[np.ndarray, " fitted_parameter"]
    ) -> Float[np.ndarray, " residual"]:
        physical_parameters: Float[np.ndarray, " parameter"] = (
            self.convert_fitted_unit_cube_to_physical_parameters(
                fitted_unit_cube_values
            )
        )

        model_fluxes: Float[np.ndarray, " data_point"] = np.array(
            self.fitted_flux_function(
                jnp.array(physical_parameters[self.fitted_parameter_indices])
            )
        )

        if not np.all(np.isfinite(model_fluxes)):
            print("  MODEL_FAILURE: the model flux has non-finite values.", flush=True)

            failed_residuals: Float[np.ndarray, " residual"] = np.full(
                self.number_of_data_points + self.number_of_priors, FAILED_RESIDUAL
            )

            return failed_residuals

        data_residuals: Float[np.ndarray, " data_point"] = (
            model_fluxes - self.data_fluxes
        ) / self.data_errors

        prior_residuals: Float[np.ndarray, " prior"] = (
            calculate_gaussian_prior_residuals(
                physical_parameters, self.parameter_specifications, self.prior_indices
            )
        )

        residuals: Float[np.ndarray, " residual"] = np.concatenate(
            [data_residuals, prior_residuals]
        )

        return residuals

    def calculate_residual_jacobian_in_physical_parameters(
        self, physical_parameters: Float[np.ndarray, " parameter"]
    ) -> Float[np.ndarray, "residual fitted_parameter"]:
        flux_jacobian: Float[np.ndarray, "data_point fitted_parameter"] = np.array(
            self.fitted_flux_jacobian_function(
                jnp.array(physical_parameters[self.fitted_parameter_indices])
            )
        )
        data_jacobian: Float[np.ndarray, "data_point fitted_parameter"] = (
            flux_jacobian / self.data_errors[:, None]
        )

        prior_jacobian: Float[np.ndarray, "prior fitted_parameter"] = np.zeros(
            (self.number_of_priors, self.number_of_fitted_parameters)
        )
        for prior_row, prior_index in enumerate(self.prior_indices):
            prior_jacobian[
                prior_row, self.fitted_parameter_indices.index(prior_index)
            ] = (
                1.0
                / self.parameter_specifications[prior_index].prior_standard_deviation
            )

        residual_jacobian: Float[np.ndarray, "residual fitted_parameter"] = np.vstack(
            [data_jacobian, prior_jacobian]
        )

        return residual_jacobian

    def calculate_residual_jacobian(
        self, fitted_unit_cube_values: Float[np.ndarray, " fitted_parameter"]
    ) -> Float[np.ndarray, "residual fitted_parameter"]:
        physical_parameters: Float[np.ndarray, " parameter"] = (
            self.convert_fitted_unit_cube_to_physical_parameters(
                fitted_unit_cube_values
            )
        )

        residual_jacobian_in_unit_cube: Float[
            np.ndarray, "residual fitted_parameter"
        ] = (
            self.calculate_residual_jacobian_in_physical_parameters(physical_parameters)
            * self.fitted_parameter_ranges[None, :]
        )

        if not np.all(np.isfinite(residual_jacobian_in_unit_cube)):
            print("  MODEL_FAILURE: the Jacobian has non-finite values.", flush=True)

            return np.zeros_like(residual_jacobian_in_unit_cube)

        return residual_jacobian_in_unit_cube

    def minimize_chi_squared(
        self,
        start_physical_parameters: Float[np.ndarray, " parameter"] | None = None,
        max_nfev: int = 200,
        ftol: float = 1e-8,
        xtol: float = 5e-6,
        gtol: float = 2e-5,
        verbose: int = 1,
        best_parameters_filepath: Path | None = None,
    ) -> OptimizeResult:
        if start_physical_parameters is None:
            start_physical_parameters: Float[np.ndarray, " parameter"] = (
                self.initial_values
            )

        lowest_objective: float = np.inf

        def calculate_residuals_and_save_best_parameters(
            fitted_unit_cube_values: Float[np.ndarray, " fitted_parameter"],
        ) -> Float[np.ndarray, " residual"]:
            nonlocal lowest_objective

            residuals: Float[np.ndarray, " residual"] = self.calculate_residuals(
                fitted_unit_cube_values
            )
            objective: float = float(np.sum(residuals**2))

            if best_parameters_filepath is not None and objective < lowest_objective:
                lowest_objective = objective

                best_physical_parameters: Float[np.ndarray, " parameter"] = (
                    self.convert_fitted_unit_cube_to_physical_parameters(
                        fitted_unit_cube_values
                    )
                )

                temporary_filepath: Path = best_parameters_filepath.with_suffix(".tmp")
                temporary_filepath.write_text(
                    json.dumps(
                        dict(zip(self.names, map(float, best_physical_parameters))),
                        indent=2,
                    )
                )
                temporary_filepath.replace(best_parameters_filepath)

            return residuals

        start_fitted_unit_cube_values: Float[np.ndarray, " fitted_parameter"] = np.clip(
            to_unit_cube(
                start_physical_parameters, self.lower_bounds, self.upper_bounds
            )[self.fitted_parameter_indices],
            0.0,
            1.0,
        )

        optimization_result: OptimizeResult = least_squares(
            calculate_residuals_and_save_best_parameters,
            start_fitted_unit_cube_values,
            jac=self.calculate_residual_jacobian,
            bounds=(
                np.zeros(self.number_of_fitted_parameters),
                np.ones(self.number_of_fitted_parameters),
            ),
            method="trf",
            x_scale="jac",
            ftol=ftol,
            xtol=xtol,
            gtol=gtol,
            max_nfev=max_nfev,
            verbose=verbose,
        )

        return optimization_result

    def build_fit_summary(
        self, best_fit_parameters: Float[np.ndarray, " parameter"]
    ) -> dict:
        fitted_unit_cube_values: Float[np.ndarray, " fitted_parameter"] = to_unit_cube(
            best_fit_parameters, self.lower_bounds, self.upper_bounds
        )[self.fitted_parameter_indices]

        residuals: Float[np.ndarray, " residual"] = self.calculate_residuals(
            fitted_unit_cube_values
        )
        data_chi_squared: float = float(
            np.sum(residuals[: self.number_of_data_points] ** 2)
        )
        prior_chi_squared: float = float(
            np.sum(residuals[self.number_of_data_points :] ** 2)
        )
        degrees_of_freedom: int = max(
            1, self.number_of_data_points - self.number_of_fitted_parameters
        )
        reduced_data_chi_squared: float = data_chi_squared / degrees_of_freedom

        parameters_at_bounds: list[str] = [
            self.fitted_parameter_names[fitted_index]
            for fitted_index, unit_cube_value in enumerate(fitted_unit_cube_values)
            if unit_cube_value <= UNIT_CUBE_BOUND_TOLERANCE
            or unit_cube_value >= 1.0 - UNIT_CUBE_BOUND_TOLERANCE
        ]

        residual_jacobian: Float[np.ndarray, "residual fitted_parameter"] = (
            self.calculate_residual_jacobian_in_physical_parameters(best_fit_parameters)
        )
        data_jacobian: Float[np.ndarray, "data_point fitted_parameter"] = (
            residual_jacobian[: self.number_of_data_points]
        )
        prior_jacobian: Float[np.ndarray, "prior fitted_parameter"] = residual_jacobian[
            self.number_of_data_points :
        ]
        data_curvature: Float[np.ndarray, "fitted_parameter fitted_parameter"] = (
            data_jacobian.T @ data_jacobian
        )
        normal_prior_curvature: Float[
            np.ndarray, "fitted_parameter fitted_parameter"
        ] = prior_jacobian.T @ prior_jacobian

        uniform_prior_precisions: Float[np.ndarray, " fitted_parameter"] = np.array(
            [
                0.0
                if parameter_index in self.prior_indices
                else 12.0 / parameter_range**2
                for parameter_index, parameter_range in zip(
                    self.fitted_parameter_indices, self.fitted_parameter_ranges
                )
            ]
        )
        uniform_prior_curvature: Float[
            np.ndarray, "fitted_parameter fitted_parameter"
        ] = np.diag(uniform_prior_precisions)

        curvatures_by_variant: dict[
            str, Float[np.ndarray, "fitted_parameter fitted_parameter"]
        ] = {
            "unscaled": data_curvature + normal_prior_curvature,
            "scaled": data_curvature / reduced_data_chi_squared
            + normal_prior_curvature,
            "unscaled_with_uniform_priors": data_curvature
            + normal_prior_curvature
            + uniform_prior_curvature,
            "scaled_with_uniform_priors": data_curvature / reduced_data_chi_squared
            + normal_prior_curvature
            + uniform_prior_curvature,
        }

        fitted_best_fit_parameters: Float[Array, " fitted_parameter"] = jnp.array(
            best_fit_parameters[self.fitted_parameter_indices]
        )
        derived_quantity_jacobian: (
            Float[np.ndarray, "derived_quantity fitted_parameter"] | None
        ) = (
            np.array(
                self.derived_quantity_jacobian_function(fitted_best_fit_parameters)
            )
            if self.derived_quantity_jacobian_function is not None
            else None
        )

        covariance_variants: dict[str, dict] = {}
        for variant_name, curvature in curvatures_by_variant.items():
            covariance, condition_number = calculate_covariance_from_curvature(
                curvature
            )
            covariance_variant: dict = {
                "condition_number": condition_number,
                "standard_errors": dict(
                    zip(
                        self.fitted_parameter_names,
                        map(float, np.sqrt(np.diag(covariance))),
                    )
                ),
                "covariance": covariance.tolist(),
                "correlation": convert_covariance_to_correlation(covariance).tolist(),
            }

            if derived_quantity_jacobian is not None:
                parameter_is_unconstrained: Bool[np.ndarray, " fitted_parameter"] = (
                    np.isinf(np.diag(covariance))
                )
                finite_covariance: Float[
                    np.ndarray, "fitted_parameter fitted_parameter"
                ] = np.where(np.isinf(covariance), 0.0, covariance)
                derived_quantity_covariance: Float[
                    np.ndarray, "derived_quantity derived_quantity"
                ] = (
                    derived_quantity_jacobian
                    @ finite_covariance
                    @ derived_quantity_jacobian.T
                )
                unbounded_derived_quantity_indices: Int[
                    np.ndarray, " unbounded_derived_quantity"
                ] = np.flatnonzero(
                    np.any(
                        derived_quantity_jacobian[:, parameter_is_unconstrained] != 0,
                        axis=1,
                    )
                )
                derived_quantity_covariance[
                    unbounded_derived_quantity_indices,
                    unbounded_derived_quantity_indices,
                ] = np.inf
                covariance_variant["derived_quantity_standard_errors"] = dict(
                    zip(
                        self.derived_quantity_names,
                        map(float, np.sqrt(np.diag(derived_quantity_covariance))),
                    )
                )

            covariance_variants[variant_name] = covariance_variant

        summary: dict = {
            "objective": data_chi_squared + prior_chi_squared,
            "data_chi_squared": data_chi_squared,
            "prior_chi_squared": prior_chi_squared,
            "number_of_data_points": self.number_of_data_points,
            "number_of_fitted_parameters": self.number_of_fitted_parameters,
            "reduced_data_chi_squared": reduced_data_chi_squared,
            "best_parameters": dict(zip(self.names, map(float, best_fit_parameters))),
            "fixed_parameter_names": list(self.fixed_parameter_names),
            "fitted_parameter_names": self.fitted_parameter_names,
            "parameters_at_bounds": parameters_at_bounds,
            "covariance_variants": covariance_variants,
            "data_curvature": data_curvature.tolist(),
            "normal_prior_curvature": normal_prior_curvature.tolist(),
            "uniform_prior_precisions": uniform_prior_precisions.tolist(),
            "best_fit_model_fluxes": np.array(
                self.fitted_flux_function(fitted_best_fit_parameters)
            ).tolist(),
        }

        if derived_quantity_jacobian is not None:
            derived_quantities: Float[np.ndarray, " derived_quantity"] = np.array(
                self.derived_quantity_function(jnp.array(best_fit_parameters))
            )
            summary["derived_quantities"] = dict(
                zip(self.derived_quantity_names, map(float, derived_quantities))
            )
            summary["derived_quantity_jacobian"] = derived_quantity_jacobian.tolist()

        return summary

    def build_optimization_summary(self, optimization_result: OptimizeResult) -> dict:
        best_fit_parameters: Float[np.ndarray, " parameter"] = (
            self.convert_fitted_unit_cube_to_physical_parameters(optimization_result.x)
        )

        optimization_summary: dict = {
            "success": bool(optimization_result.success),
            "status": int(optimization_result.status),
            "message": str(optimization_result.message),
            "nfev": int(optimization_result.nfev),
            "njev": (
                int(optimization_result.njev)
                if optimization_result.njev is not None
                else None
            ),
            **self.build_fit_summary(best_fit_parameters),
        }

        return optimization_summary


@dataclass
class MaximumLikelihoodProblem:
    parameter_specifications: list[ParameterSpecification]
    vertical_structure_model: Callable[
        [Float[Array, " atmospheric_parameter"]], DynamicInputs
    ]
    static_inputs: JAXStaticInputs
    data_fluxes: Float[np.ndarray, " data_point"]
    data_errors: Float[np.ndarray, " data_point"]
    pressures_by_level: Float[Array, " level"]
    pressures_by_layer: Float[Array, " layer"]
    distance_to_system_in_cm: Float[Array, ""]
    number_of_atmospheric_parameters: int
    resampling_matrix: Float[Array, "data_point wavelength"] | None = None
    resampling_kernel: Complex[Array, " wavelength"] | None = None
    cloud_static_inputs: JAXCloudStaticInputs | None = None
    band_flux_calibration_inputs: list[BandFluxCalibrationInputs] | None = None
    include_error_inflation: bool = True

    names: list[str] = field(init=False)
    initial_values: Float[np.ndarray, " parameter"] = field(init=False)
    lower_bounds: Float[np.ndarray, " parameter"] = field(init=False)
    upper_bounds: Float[np.ndarray, " parameter"] = field(init=False)
    number_of_parameters: int = field(init=False)
    prior_indices: list[int] = field(init=False)
    number_of_data_points: int = field(init=False)
    negative_log_likelihood_function: Callable = field(init=False)
    negative_log_likelihood_gradient_function: Callable = field(init=False)
    flux_function: Callable = field(init=False)

    def __post_init__(self) -> None:
        self.names, self.initial_values, self.lower_bounds, self.upper_bounds = (
            make_arrays(self.parameter_specifications)
        )
        self.number_of_parameters: int = len(self.parameter_specifications)
        self.prior_indices: list[int] = find_normal_prior_indices(
            self.parameter_specifications
        )
        self.number_of_data_points: int = len(self.data_fluxes)

        likelihood_functions: LikelihoodFunctions = compile_likelihood_functions(
            parameter_specifications=self.parameter_specifications,
            vertical_structure_model=self.vertical_structure_model,
            static_inputs=self.static_inputs,
            data_fluxes=self.data_fluxes,
            data_errors=self.data_errors,
            pressures_by_level=self.pressures_by_level,
            pressures_by_layer=self.pressures_by_layer,
            distance_to_system_in_cm=self.distance_to_system_in_cm,
            number_of_atmospheric_parameters=self.number_of_atmospheric_parameters,
            resampling_matrix=self.resampling_matrix,
            resampling_kernel=self.resampling_kernel,
            cloud_static_inputs=self.cloud_static_inputs,
            band_flux_calibration_inputs=self.band_flux_calibration_inputs,
            include_error_inflation=self.include_error_inflation,
        )

        self.flux_function: Callable = jax.jit(
            likelihood_functions.binned_calibrated_flux
        )
        self.negative_log_likelihood_function: Callable = jax.jit(
            likelihood_functions.negative_log_likelihood_with_priors
        )
        self.negative_log_likelihood_gradient_function: Callable = jax.jit(
            jax.grad(likelihood_functions.negative_log_likelihood_with_priors)
        )

        initial_values: Float[Array, " parameter"] = jnp.array(self.initial_values)

        print("  Warming up JIT native flux...", end=" ", flush=True)
        np.array(self.flux_function(initial_values))
        print("done.")

        print("  Warming up JIT NLL...", end=" ", flush=True)
        float(self.negative_log_likelihood_function(initial_values))
        print("done.")

        print("  Warming up JIT NLL gradient...", end=" ", flush=True)
        np.array(self.negative_log_likelihood_gradient_function(initial_values))
        print("done.")

    def calculate_negative_log_likelihood_and_gradient(
        self, unit_cube_values: Float[np.ndarray, " parameter"]
    ) -> tuple[float, Float[np.ndarray, " parameter"]]:
        physical_parameters: Float[np.ndarray, " parameter"] = from_unit_cube(
            unit_cube_values, self.lower_bounds, self.upper_bounds
        )

        try:
            negative_log_likelihood: float = float(
                self.negative_log_likelihood_function(jnp.array(physical_parameters))
            )
            gradient_in_physical_parameters: Float[np.ndarray, " parameter"] = np.array(
                self.negative_log_likelihood_gradient_function(
                    jnp.array(physical_parameters)
                )
            )
        except Exception as model_failure:
            print(
                f"  MODEL_FAILURE: {type(model_failure).__name__}: {model_failure}",
                flush=True,
            )

            return FAILED_NEGATIVE_LOG_LIKELIHOOD, np.zeros(self.number_of_parameters)

        if not np.isfinite(negative_log_likelihood):
            return FAILED_NEGATIVE_LOG_LIKELIHOOD, np.zeros(self.number_of_parameters)

        gradient_in_unit_cube: Float[np.ndarray, " parameter"] = (
            gradient_in_physical_parameters * (self.upper_bounds - self.lower_bounds)
        )

        return negative_log_likelihood, gradient_in_unit_cube

    def minimize_negative_log_likelihood(
        self,
        start_unit_cube_values: Float[np.ndarray, " parameter"] | None = None,
        maxiter: int = 200,
        ftol: float = 1e-8,
        gtol: float = 1e-6,
        verbose: int = 1,
    ) -> OptimizeResult:
        if start_unit_cube_values is None:
            start_unit_cube_values: Float[np.ndarray, " parameter"] = to_unit_cube(
                self.initial_values, self.lower_bounds, self.upper_bounds
            )

        optimization_result: OptimizeResult = minimize_negative_log_likelihood(
            self.calculate_negative_log_likelihood_and_gradient,
            start_unit_cube_values,
            self.number_of_parameters,
            maxiter=maxiter,
            ftol=ftol,
            gtol=gtol,
            verbose=verbose,
        )

        return optimization_result

    def inflate_errors_by_flux_scaling(
        self,
        flux_scaled_error_inflation_factor: float,
        log10_constant_error_inflation_term: float,
    ) -> Float[np.ndarray, " data_point"]:
        inflated_errors: Float[np.ndarray, " data_point"] = np.sqrt(
            self.data_errors**2
            + (flux_scaled_error_inflation_factor * self.data_fluxes) ** 2
            + 10.0**log10_constant_error_inflation_term
        )

        return inflated_errors

    def evaluate_flux(
        self, physical_parameters: Float[np.ndarray, " parameter"]
    ) -> Float[np.ndarray, " data_point"]:
        model_fluxes: Float[np.ndarray, " data_point"] = np.array(
            self.flux_function(jnp.array(physical_parameters))
        )

        return model_fluxes

    def evaluate_negative_log_likelihood(
        self, physical_parameters: Float[np.ndarray, " parameter"]
    ) -> float:
        negative_log_likelihood: float = float(
            self.negative_log_likelihood_function(jnp.array(physical_parameters))
        )

        return negative_log_likelihood

    def build_optimization_summary(self, optimization_result: OptimizeResult) -> dict:
        best_fit_parameters: Float[np.ndarray, " parameter"] = from_unit_cube(
            optimization_result.x, self.lower_bounds, self.upper_bounds
        )

        best_fit_flux: Float[np.ndarray, " data_point"] = self.evaluate_flux(
            best_fit_parameters
        )

        inflated_errors: Float[np.ndarray, " data_point"] = (
            self.inflate_errors_by_flux_scaling(
                best_fit_parameters[self.number_of_atmospheric_parameters],
                best_fit_parameters[self.number_of_atmospheric_parameters + 1],
            )
            if self.include_error_inflation
            else self.data_errors
        )

        chi_squared: float = float(
            np.sum(((best_fit_flux - self.data_fluxes) / inflated_errors) ** 2)
        )

        flux_calibration_factors: dict[str, float] = {}
        if self.band_flux_calibration_inputs is not None:
            flux_calibration_start_index: int = (
                self.number_of_atmospheric_parameters
                + calculate_number_of_error_inflation_parameters(
                    self.include_error_inflation
                )
            )

            flux_calibration_factors: dict[str, float] = dict(
                zip(
                    self.names[flux_calibration_start_index:],
                    map(float, best_fit_parameters[flux_calibration_start_index:]),
                )
            )

        negative_log_likelihood: float = self.evaluate_negative_log_likelihood(
            best_fit_parameters
        )

        parameters_at_bounds: list[str] = [
            self.names[parameter_index]
            for parameter_index, unit_cube_value in enumerate(optimization_result.x)
            if unit_cube_value <= 1e-4 or unit_cube_value >= 1.0 - 1e-4
        ]

        summary: dict = {
            "success": bool(optimization_result.success),
            "message": str(optimization_result.message),
            "negative_log_likelihood": negative_log_likelihood,
            "chi_squared": chi_squared,
            "reduced_chi_squared": chi_squared
            / max(1, self.number_of_data_points - self.number_of_parameters),
            "nfev": int(optimization_result.nfev),
            "nit": int(optimization_result.nit),
            "best_parameters": dict(zip(self.names, map(float, best_fit_parameters))),
            "active_bounds": parameters_at_bounds,
            "flux_calibration_factors": flux_calibration_factors,
        }

        return summary
