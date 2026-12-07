from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import jax
import numpy as np
from jax import Array
from jax import numpy as jnp
from jaxtyping import Complex, Float
from scipy.optimize import minimize

from potluck.material.gases.molecular_metrics_jax import (
    generate_C_to_O_ratio_and_metallicity_function,
)
from potluck.model_statistics.calculate_statistics_jax import (
    calculate_gaussian_prior_log_probability,
    calculate_log_likelihood,
)
from potluck.model_statistics.error_inflation_jax import (
    inflate_errors_by_flux_scaling_by_instrument,
)
from potluck.model_statistics.flux_calibration_jax import (
    adjust_model_for_flux_calibration,
)
from potluck.radiative_transfer.calculate_RT_jax import (
    EMISSION_SOLVERS,
    JAXCloudStaticInputs,
    JAXDynamicInputs,
    JAXDynamicInputsWithClouds,
    JAXStaticInputs,
    calculate_observed_fluxes_with_full_and_patchy_material_clouds_via_two_stream,
    calculate_observed_fluxes_without_clouds_via_two_stream,
)
from potluck.retrieval.parameters import (
    ParameterSpecification,
    find_normal_prior_indices,
    from_unit_cube,
    make_arrays,
    to_unit_cube,
)
from potluck.spectrum.bin_jax import resample_spectral_quantity_to_new_wavelengths
from potluck.temperature.effective_temperature_jax import (
    calculate_effective_temperature,
)

FAILED_NEGATIVE_LOG_LIKELIHOOD: float = 1e30

DynamicInputs = JAXDynamicInputs | JAXDynamicInputsWithClouds


# TODO: docstring (no description yet).
@dataclass(frozen=True)
class LikelihoodFunctions:
    binned_calibrated_flux: Callable[
        [Float[Array, " parameter"]], Float[Array, " data_point"]
    ]
    log_likelihood_with_blobs: Callable[
        [Float[Array, " parameter"]],
        tuple[Float[Array, ""], Float[Array, ""], Float[Array, ""], Float[Array, ""]],
    ]
    log_likelihood: Callable[[Float[Array, " parameter"]], Float[Array, ""]]
    negative_log_likelihood_with_priors: Callable[
        [Float[Array, " parameter"]], Float[Array, ""]
    ]


# TODO: docstring (no description yet).
def calculate_number_of_error_inflation_parameters(
    include_error_inflation: bool,
) -> int:
    number_of_error_inflation_parameters: int = 2 if include_error_inflation else 0

    return number_of_error_inflation_parameters


def compile_likelihood_functions(
    parameter_specifications: Sequence[ParameterSpecification],
    vertical_structure_model: Callable[
        [Float[Array, " atmospheric_parameter"]], DynamicInputs
    ],
    static_inputs: JAXStaticInputs,
    data_fluxes: Float[np.ndarray, " data_point"],
    data_errors: Float[np.ndarray, " data_point"],
    pressures_by_level: Float[Array, " level"],
    pressures_by_layer: Float[Array, " layer"],
    distance_to_system_in_cm: Float[Array, ""],
    number_of_atmospheric_parameters: int,
    resampling_matrix: Float[Array, "data_point wavelength"] | None = None,
    resampling_kernel: Complex[Array, " wavelength"] | None = None,
    cloud_static_inputs: JAXCloudStaticInputs | None = None,
    flux_calibration_masks: Sequence[Float[Array, " data_point"]] | None = None,
    calculate_C_to_O_ratio_and_metallicity: Callable | None = None,
    include_error_inflation: bool = True,
) -> LikelihoodFunctions:
    data_fluxes_as_array: Float[Array, " data_point"] = jnp.array(data_fluxes)
    data_errors_as_array: Float[Array, " data_point"] = jnp.array(data_errors)

    error_inflation_index: int = number_of_atmospheric_parameters
    flux_calibration_start_index: int = (
        number_of_atmospheric_parameters
        + calculate_number_of_error_inflation_parameters(include_error_inflation)
    )

    prior_indices: list[int] = find_normal_prior_indices(parameter_specifications)
    prior_means: list[float] = [
        parameter_specifications[prior_index].prior_mean
        for prior_index in prior_indices
    ]
    prior_standard_deviations: list[float] = [
        parameter_specifications[prior_index].prior_standard_deviation
        for prior_index in prior_indices
    ]

    wavelength_differences: Float[Array, " wavelength_interval"] = jnp.diff(
        static_inputs.wavelengths_in_cm
    )

    def calculate_high_resolution_flux(
        physical_parameters: Float[Array, " parameter"],
    ) -> tuple[Float[Array, " wavelength"], Float[Array, ""], DynamicInputs]:
        dynamic_inputs: DynamicInputs = vertical_structure_model(
            physical_parameters[:number_of_atmospheric_parameters]
        )

        dilution_factor: Float[Array, ""] = (
            dynamic_inputs.planet_radius_in_cm / distance_to_system_in_cm
        ) ** 2

        if cloud_static_inputs is not None:
            high_resolution_flux: Float[Array, " wavelength"] = (
                calculate_observed_fluxes_with_full_and_patchy_material_clouds_via_two_stream(
                    static_inputs.crosssection_catalog,
                    static_inputs.catalog_temperatures,
                    static_inputs.catalog_pressures,
                    static_inputs.wavelengths_in_cm,
                    static_inputs.stream_cosine_angles,
                    static_inputs.stream_weights,
                    static_inputs.h2_filler_fraction,
                    cloud_static_inputs.cloud_wavelengths_in_cm,
                    cloud_static_inputs.particle_radii,
                    cloud_static_inputs.particle_radius_bin_widths,
                    cloud_static_inputs.cloud_absorption_opacities,
                    cloud_static_inputs.cloud_scattering_opacities,
                    cloud_static_inputs.cloud_scattering_asymmetry_parameters,
                    dynamic_inputs.temperatures_by_level,
                    pressures_by_level,
                    dynamic_inputs.temperatures_by_layer,
                    pressures_by_layer,
                    dynamic_inputs.number_densities,
                    dynamic_inputs.filler_number_densities_by_layer,
                    dynamic_inputs.h_minus_number_densities,
                    dynamic_inputs.path_lengths,
                    dynamic_inputs.planet_radius_in_cm,
                    distance_to_system_in_cm,
                    dynamic_inputs.cloud_number_densities,
                    dynamic_inputs.cloud_mean_particle_radii,
                    dynamic_inputs.cloud_log10_particle_distribution_standard_deviations,
                    dynamic_inputs.areal_filling_fraction,
                    dynamic_inputs.patchy_cloud_species_mask,
                    static_inputs.H2_collision_induced_absorption_tables,
                    emission_solver=EMISSION_SOLVERS[
                        static_inputs.emission_solver_name
                    ],
                )
            )
        else:
            high_resolution_flux: Float[Array, " wavelength"] = (
                calculate_observed_fluxes_without_clouds_via_two_stream(
                    static_inputs.crosssection_catalog,
                    static_inputs.catalog_temperatures,
                    static_inputs.catalog_pressures,
                    static_inputs.wavelengths_in_cm,
                    static_inputs.stream_cosine_angles,
                    static_inputs.stream_weights,
                    static_inputs.h2_filler_fraction,
                    dynamic_inputs.temperatures_by_level,
                    pressures_by_level,
                    dynamic_inputs.temperatures_by_layer,
                    pressures_by_layer,
                    dynamic_inputs.number_densities,
                    dynamic_inputs.filler_number_densities_by_layer,
                    dynamic_inputs.h_minus_number_densities,
                    dynamic_inputs.path_lengths,
                    dynamic_inputs.planet_radius_in_cm,
                    distance_to_system_in_cm,
                    static_inputs.H2_collision_induced_absorption_tables,
                    emission_solver=EMISSION_SOLVERS[
                        static_inputs.emission_solver_name
                    ],
                )
            )

        return high_resolution_flux, dilution_factor, dynamic_inputs

    def resample_and_calibrate_flux(
        high_resolution_flux: Float[Array, " wavelength"],
        physical_parameters: Float[Array, " parameter"],
    ) -> Float[Array, " data_point"]:
        model_fluxes: Float[Array, " data_point"] = (
            resample_spectral_quantity_to_new_wavelengths(
                high_resolution_flux, resampling_kernel, resampling_matrix
            )
            if resampling_matrix is not None
            else high_resolution_flux
        )

        if flux_calibration_masks is not None:
            model_fluxes: Float[Array, " data_point"] = (
                adjust_model_for_flux_calibration(
                    model_fluxes,
                    physical_parameters[flux_calibration_start_index:],
                    flux_calibration_masks,
                )
            )

        return model_fluxes

    def binned_calibrated_flux(
        physical_parameters: Float[Array, " parameter"],
    ) -> Float[Array, " data_point"]:
        high_resolution_flux, _, _ = calculate_high_resolution_flux(physical_parameters)

        model_fluxes: Float[Array, " data_point"] = resample_and_calibrate_flux(
            high_resolution_flux, physical_parameters
        )

        return model_fluxes

    def log_likelihood_with_blobs(
        physical_parameters: Float[Array, " parameter"],
    ) -> tuple[Float[Array, ""], Float[Array, ""], Float[Array, ""], Float[Array, ""]]:
        high_resolution_flux, dilution_factor, dynamic_inputs = (
            calculate_high_resolution_flux(physical_parameters)
        )

        effective_temperature: Float[Array, ""] = calculate_effective_temperature(
            high_resolution_flux / dilution_factor, wavelength_differences
        )

        model_fluxes: Float[Array, " data_point"] = resample_and_calibrate_flux(
            high_resolution_flux, physical_parameters
        )

        inflated_errors: Float[Array, " data_point"] = (
            inflate_errors_by_flux_scaling_by_instrument(
                data_fluxes_as_array,
                data_errors_as_array,
                physical_parameters[error_inflation_index],
                physical_parameters[error_inflation_index + 1],
            )
            if include_error_inflation
            else data_errors_as_array
        )

        log_likelihood: Float[Array, ""] = calculate_log_likelihood(
            model_fluxes, data_fluxes_as_array, inflated_errors
        )

        if calculate_C_to_O_ratio_and_metallicity is not None:
            C_to_O_ratio, metallicity = calculate_C_to_O_ratio_and_metallicity(
                dynamic_inputs.number_densities, dynamic_inputs.h_minus_number_densities
            )
        else:
            C_to_O_ratio: Float[Array, ""] = jnp.array(-1.0)
            metallicity: Float[Array, ""] = jnp.array(-99.0)

        return log_likelihood, effective_temperature, C_to_O_ratio, metallicity

    def log_likelihood_without_blobs(
        physical_parameters: Float[Array, " parameter"],
    ) -> Float[Array, ""]:
        log_likelihood, _, _, _ = log_likelihood_with_blobs(physical_parameters)

        return log_likelihood

    def negative_log_likelihood_with_priors(
        physical_parameters: Float[Array, " parameter"],
    ) -> Float[Array, ""]:
        negative_log_likelihood: Float[Array, ""] = -(
            log_likelihood_without_blobs(physical_parameters)
            + calculate_gaussian_prior_log_probability(
                physical_parameters,
                prior_indices,
                prior_means,
                prior_standard_deviations,
            )
        )

        return negative_log_likelihood

    likelihood_functions: LikelihoodFunctions = LikelihoodFunctions(
        binned_calibrated_flux=binned_calibrated_flux,
        log_likelihood_with_blobs=log_likelihood_with_blobs,
        log_likelihood=log_likelihood_without_blobs,
        negative_log_likelihood_with_priors=negative_log_likelihood_with_priors,
    )

    return likelihood_functions


def minimize_negative_log_likelihood(
    objective_and_gradient: Callable[
        [Float[np.ndarray, " parameter"]], tuple[float, Float[np.ndarray, " parameter"]]
    ],
    start_unit_cube_values: Float[np.ndarray, " parameter"],
    number_of_parameters: int,
    maxiter: int = 200,
    ftol: float = 1e-8,
    gtol: float = 1e-6,
    verbose: int = 1,
):
    optimization_result = minimize(
        objective_and_gradient,
        start_unit_cube_values,
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, 1.0) for _ in range(number_of_parameters)],
        options={"maxiter": maxiter, "ftol": ftol, "gtol": gtol, "disp": verbose > 0},
    )

    return optimization_result


@dataclass
class JAXLikelihood:
    """
    Jits those functions and warms them up. Samplers apply the normal priors through
    their prior transforms, so the log-likelihood leaves them out.
    """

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
    flux_calibration_masks: list[Float[Array, " data_point"]] | None = None
    include_error_inflation: bool = True
    gas_parameter_names: list[str] | None = None
    gas_species_order: list[str] | None = None

    names: list[str] = field(init=False)
    initial_values: Float[np.ndarray, " parameter"] = field(init=False)
    lower_bounds: Float[np.ndarray, " parameter"] = field(init=False)
    upper_bounds: Float[np.ndarray, " parameter"] = field(init=False)
    number_of_parameters: int = field(init=False)
    number_of_data_points: int = field(init=False)
    prior_indices: list[int] = field(init=False)
    compute_derived: Callable | None = field(init=False)
    flux_function: Callable = field(init=False)
    custom_model_metrics_function: Callable = field(init=False)
    log_likelihood_function: Callable = field(init=False)
    log_likelihood_gradient_function: Callable = field(init=False)
    negative_log_likelihood_function: Callable = field(init=False)
    negative_log_likelihood_gradient_function: Callable = field(init=False)

    def __post_init__(self):
        self.names, self.initial_values, self.lower_bounds, self.upper_bounds = (
            make_arrays(self.parameter_specifications)
        )
        self.number_of_parameters: int = len(self.parameter_specifications)
        self.prior_indices: list[int] = find_normal_prior_indices(
            self.parameter_specifications
        )
        self.number_of_data_points: int = len(self.data_fluxes)

        self.compute_derived: Callable | None = (
            generate_C_to_O_ratio_and_metallicity_function(
                self.gas_species_order,
                filler_species=self.static_inputs.filler_species,
                h2_filler_fraction=self.static_inputs.h2_filler_fraction,
            )
            if self.gas_parameter_names is not None
            and self.gas_species_order is not None
            else None
        )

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
            flux_calibration_masks=self.flux_calibration_masks,
            calculate_C_to_O_ratio_and_metallicity=self.compute_derived,
            include_error_inflation=self.include_error_inflation,
        )

        self.flux_function: Callable = jax.jit(
            likelihood_functions.binned_calibrated_flux
        )
        self.custom_model_metrics_function: Callable = jax.jit(
            likelihood_functions.log_likelihood_with_blobs
        )
        self.log_likelihood_function: Callable = jax.jit(
            likelihood_functions.log_likelihood
        )
        self.log_likelihood_gradient_function: Callable = jax.jit(
            jax.grad(likelihood_functions.log_likelihood)
        )
        self.negative_log_likelihood_function: Callable = jax.jit(
            likelihood_functions.negative_log_likelihood_with_priors
        )
        self.negative_log_likelihood_gradient_function: Callable = jax.jit(
            jax.grad(likelihood_functions.negative_log_likelihood_with_priors)
        )

        initial_values: Float[Array, " parameter"] = jnp.array(self.initial_values)

        print("  Warming up JIT flux...", end=" ", flush=True)
        np.array(self.flux_function(initial_values))
        print("done.")
        print("  Warming up JIT likelihood+blobs...", end=" ", flush=True)
        self.custom_model_metrics_function(initial_values)
        print("done.")
        print("  Warming up JIT likelihood gradient...", end=" ", flush=True)
        np.array(self.log_likelihood_gradient_function(initial_values))
        print("done.")

    def evaluate_log_likelihood(
        self, physical_parameters: Float[np.ndarray, " parameter"]
    ) -> float:
        return float(self.log_likelihood_function(jnp.array(physical_parameters)))

    def evaluate_log_likelihood_with_blobs(
        self, physical_parameters: Float[np.ndarray, " parameter"]
    ) -> tuple[float, float, float, float]:
        log_likelihood, effective_temperature, C_to_O_ratio, metallicity = (
            self.custom_model_metrics_function(jnp.array(physical_parameters))
        )

        return (
            float(log_likelihood),
            float(effective_temperature),
            float(C_to_O_ratio),
            float(metallicity),
        )

    def evaluate_negative_log_likelihood(
        self, physical_parameters: Float[np.ndarray, " parameter"]
    ) -> float:
        return float(
            self.negative_log_likelihood_function(jnp.array(physical_parameters))
        )

    def evaluate_negative_log_likelihood_gradient(
        self, physical_parameters: Float[np.ndarray, " parameter"]
    ) -> Float[np.ndarray, " parameter"]:
        return np.array(
            self.negative_log_likelihood_gradient_function(
                jnp.array(physical_parameters)
            )
        )

    def evaluate_flux(
        self, physical_parameters: Float[np.ndarray, " parameter"]
    ) -> Float[np.ndarray, " data_point"]:
        return np.array(self.flux_function(jnp.array(physical_parameters)))

    def evaluate_custom_model_metrics(
        self, physical_parameters: Float[np.ndarray, " parameter"]
    ) -> tuple[float, float, float]:
        _, effective_temperature, C_to_O_ratio, metallicity = (
            self.evaluate_log_likelihood_with_blobs(physical_parameters)
        )

        return effective_temperature, C_to_O_ratio, metallicity

    def inflate_errors_by_flux_scaling(
        self, flux_scaled_error_inflation_factor, log10_constant_error_inflation_term
    ) -> Float[np.ndarray, " data_point"]:
        inflated_errors: Float[np.ndarray, " data_point"] = np.sqrt(
            self.data_errors**2
            + (flux_scaled_error_inflation_factor * self.data_fluxes) ** 2
            + 10.0**log10_constant_error_inflation_term
        )

        return inflated_errors

    def calculate_negative_log_likelihood_and_gradient(
        self, unit_cube_values: Float[np.ndarray, " parameter"]
    ) -> tuple[float, Float[np.ndarray, " parameter"]]:
        physical_parameters: Float[np.ndarray, " parameter"] = from_unit_cube(
            unit_cube_values, self.lower_bounds, self.upper_bounds
        )

        try:
            negative_log_likelihood: float = self.evaluate_negative_log_likelihood(
                physical_parameters
            )
            gradient_in_physical_parameters: Float[np.ndarray, " parameter"] = (
                self.evaluate_negative_log_likelihood_gradient(physical_parameters)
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
    ):
        if start_unit_cube_values is None:
            start_unit_cube_values: Float[np.ndarray, " parameter"] = to_unit_cube(
                self.initial_values, self.lower_bounds, self.upper_bounds
            )

        optimization_result = minimize_negative_log_likelihood(
            self.calculate_negative_log_likelihood_and_gradient,
            start_unit_cube_values,
            self.number_of_parameters,
            maxiter=maxiter,
            ftol=ftol,
            gtol=gtol,
            verbose=verbose,
        )

        return optimization_result

    def build_optimization_summary(self, result) -> dict:
        best_fit_parameters: Float[np.ndarray, " parameter"] = from_unit_cube(
            result.x, self.lower_bounds, self.upper_bounds
        )

        negative_log_likelihood: float = self.evaluate_negative_log_likelihood(
            best_fit_parameters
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

        parameters_at_bounds: list[str] = [
            self.names[parameter_index]
            for parameter_index, unit_cube_value in enumerate(result.x)
            if unit_cube_value <= 1e-4 or unit_cube_value >= 1.0 - 1e-4
        ]

        flux_calibration_factors: dict[str, float] = {}
        if self.flux_calibration_masks is not None:
            flux_calibration_start_index: int = (
                self.number_of_atmospheric_parameters
                + calculate_number_of_error_inflation_parameters(
                    self.include_error_inflation
                )
            )

            for calibration_index, calibration_name in enumerate(
                self.names[
                    flux_calibration_start_index : flux_calibration_start_index
                    + len(self.flux_calibration_masks)
                ]
            ):
                flux_calibration_factors[calibration_name] = float(
                    best_fit_parameters[
                        flux_calibration_start_index + calibration_index
                    ]
                )

        effective_temperature, C_to_O_ratio, metallicity = (
            self.evaluate_custom_model_metrics(best_fit_parameters)
        )

        summary: dict = {
            "success": bool(result.success),
            "message": str(result.message),
            "negative_log_likelihood": negative_log_likelihood,
            "log_likelihood": -negative_log_likelihood,
            "chi_squared": chi_squared,
            "reduced_chi_squared": chi_squared
            / max(1, self.number_of_data_points - self.number_of_parameters),
            "nfev": int(result.nfev),
            "nit": int(result.nit),
            "best_parameters": dict(zip(self.names, map(float, best_fit_parameters))),
            "active_bounds": parameters_at_bounds,
            "flux_calibration_factors": flux_calibration_factors,
            "effective_temperature_in_K": effective_temperature,
            "C_to_O_ratio": C_to_O_ratio,
            "metallicity": metallicity,
        }

        return summary
