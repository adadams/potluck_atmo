from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Final

import jax
import numpy as np
from jax import Array
from jax import numpy as jnp
from jaxtyping import Complex, Float
from scipy.optimize import OptimizeResult, least_squares

from potluck.radiative_transfer.calculate_RT_jax import (
    EMISSION_SOLVERS,
    JAXCloudStaticInputs,
    JAXDynamicInputs,
    JAXStaticInputs,
    calculate_observed_fluxes_without_clouds_via_two_stream,
)
from potluck.material.gases.molecular_metrics_jax import H_MINUS_SPECIES_ORDER
from potluck.retrieval.likelihood_jax import (
    FAILED_NEGATIVE_LOG_LIKELIHOOD,
    DynamicInputs,
    LikelihoodFunctions,
    compile_likelihood_functions,
    minimize_negative_log_likelihood,
)
from potluck.retrieval.parameters import (
    ParameterSpecification,
    calculate_gaussian_prior_residuals,
    find_normal_prior_indices,
    from_unit_cube,
    make_arrays,
    to_unit_cube,
)

FAILED_RESIDUAL: Final[float] = 1.0e12


# TODO: docstring (no description yet).
@dataclass
class DynamicInputSizes:
    number_of_temperature_levels: int
    number_of_temperature_layers: int
    number_of_species: int
    number_of_layers: int
    number_of_packed_inputs: int


# TODO: docstring (no description yet).
def calculate_dynamic_input_sizes(
    dynamic_inputs: JAXDynamicInputs,
) -> DynamicInputSizes:
    number_of_temperature_levels: int = dynamic_inputs.temperatures_by_level.shape[0]
    number_of_temperature_layers: int = dynamic_inputs.temperatures_by_layer.shape[0]
    number_of_species: int = dynamic_inputs.number_densities.shape[0]
    number_of_layers: int = dynamic_inputs.number_densities.shape[1]

    number_of_packed_inputs: int = (
        number_of_temperature_levels
        + number_of_temperature_layers
        + number_of_species * number_of_layers
        + number_of_layers
        + len(H_MINUS_SPECIES_ORDER) * number_of_layers
        + number_of_layers
        + 1
    )

    dynamic_input_sizes: DynamicInputSizes = DynamicInputSizes(
        number_of_temperature_levels=number_of_temperature_levels,
        number_of_temperature_layers=number_of_temperature_layers,
        number_of_species=number_of_species,
        number_of_layers=number_of_layers,
        number_of_packed_inputs=number_of_packed_inputs,
    )

    return dynamic_input_sizes


# TODO: docstring (no description yet).
def pack_dynamic_inputs(
    dynamic_inputs: JAXDynamicInputs,
) -> Float[np.ndarray, " packed_input"]:
    packed_dynamic_inputs: Float[np.ndarray, " packed_input"] = np.concatenate(
        [
            np.array(dynamic_inputs.temperatures_by_level, dtype=float).ravel(),
            np.array(dynamic_inputs.temperatures_by_layer, dtype=float).ravel(),
            np.array(dynamic_inputs.number_densities, dtype=float).ravel(),
            np.array(
                dynamic_inputs.filler_number_densities_by_layer, dtype=float
            ).ravel(),
            np.array(dynamic_inputs.h_minus_number_densities, dtype=float).ravel(),
            np.array(dynamic_inputs.path_lengths, dtype=float).ravel(),
            np.array(dynamic_inputs.planet_radius_in_cm, dtype=float).ravel(),
        ]
    )

    return packed_dynamic_inputs


# TODO: docstring (no description yet).
def generate_flux_and_jacobian_vector_product_functions(
    static_inputs: JAXStaticInputs,
    pressures_by_level: Float[Array, " level"],
    pressures_by_layer: Float[Array, " layer"],
    distance_to_system_in_cm: Float[Array, ""],
    dynamic_input_sizes: DynamicInputSizes,
) -> tuple[Callable, Callable]:
    end_of_temperatures_by_level: int = dynamic_input_sizes.number_of_temperature_levels
    end_of_temperatures_by_layer: int = (
        end_of_temperatures_by_level + dynamic_input_sizes.number_of_temperature_layers
    )
    end_of_number_densities: int = (
        end_of_temperatures_by_layer
        + dynamic_input_sizes.number_of_species * dynamic_input_sizes.number_of_layers
    )
    end_of_filler_number_densities: int = (
        end_of_number_densities + dynamic_input_sizes.number_of_layers
    )
    end_of_h_minus_number_densities: int = (
        end_of_filler_number_densities
        + len(H_MINUS_SPECIES_ORDER) * dynamic_input_sizes.number_of_layers
    )
    end_of_path_lengths: int = (
        end_of_h_minus_number_densities + dynamic_input_sizes.number_of_layers
    )

    def calculate_flux_from_packed_dynamic_inputs(
        packed_dynamic_inputs: Float[Array, " packed_input"],
    ) -> Float[Array, " wavelength"]:
        observed_fluxes: Float[Array, " wavelength"] = (
            calculate_observed_fluxes_without_clouds_via_two_stream(
                static_inputs.crosssection_catalog,
                static_inputs.catalog_temperatures,
                static_inputs.catalog_pressures,
                static_inputs.wavelengths_in_cm,
                static_inputs.stream_cosine_angles,
                static_inputs.stream_weights,
                static_inputs.h2_filler_fraction,
                packed_dynamic_inputs[:end_of_temperatures_by_level],
                pressures_by_level,
                packed_dynamic_inputs[
                    end_of_temperatures_by_level:end_of_temperatures_by_layer
                ],
                pressures_by_layer,
                packed_dynamic_inputs[
                    end_of_temperatures_by_layer:end_of_number_densities
                ].reshape(
                    dynamic_input_sizes.number_of_species,
                    dynamic_input_sizes.number_of_layers,
                ),
                packed_dynamic_inputs[
                    end_of_number_densities:end_of_filler_number_densities
                ],
                packed_dynamic_inputs[
                    end_of_filler_number_densities:end_of_h_minus_number_densities
                ].reshape(
                    len(H_MINUS_SPECIES_ORDER),
                    dynamic_input_sizes.number_of_layers,
                ),
                packed_dynamic_inputs[
                    end_of_h_minus_number_densities:end_of_path_lengths
                ],
                packed_dynamic_inputs[end_of_path_lengths],
                distance_to_system_in_cm,
                static_inputs.H2_collision_induced_absorption_tables,
                emission_solver=EMISSION_SOLVERS[static_inputs.emission_solver_name],
            )
        )

        return observed_fluxes

    def calculate_flux_jacobian_vector_product(
        packed_dynamic_inputs: Float[Array, " packed_input"],
        tangent: Float[Array, " packed_input"],
    ) -> Float[Array, " wavelength"]:
        _, jacobian_vector_product = jax.jvp(
            calculate_flux_from_packed_dynamic_inputs,
            (packed_dynamic_inputs,),
            (tangent,),
        )

        return jacobian_vector_product

    jitted_flux_function: Callable = jax.jit(calculate_flux_from_packed_dynamic_inputs)
    jitted_jacobian_vector_product_function: Callable = jax.jit(
        calculate_flux_jacobian_vector_product
    )

    return jitted_flux_function, jitted_jacobian_vector_product_function


# TODO: docstring (no description yet).
@dataclass(frozen=True)
class FiniteDifferenceStencil:
    kind: str
    first_point_index: int
    second_point_index: int | None
    denominator: float


# TODO: docstring (no description yet).
def build_finite_difference_points_and_stencils(
    central_unit_cube_values: Float[np.ndarray, " parameter"],
    finite_difference_step: float,
) -> tuple[list[Float[np.ndarray, " parameter"]], list[FiniteDifferenceStencil]]:
    perturbed_points: list[Float[np.ndarray, " parameter"]] = []
    stencils: list[FiniteDifferenceStencil] = []

    for parameter_index in range(central_unit_cube_values.size):
        if (
            central_unit_cube_values[parameter_index] - finite_difference_step >= 0.0
            and central_unit_cube_values[parameter_index] + finite_difference_step
            <= 1.0
        ):
            point_below: Float[np.ndarray, " parameter"] = (
                central_unit_cube_values.copy()
            )
            point_below[parameter_index] -= finite_difference_step

            point_above: Float[np.ndarray, " parameter"] = (
                central_unit_cube_values.copy()
            )
            point_above[parameter_index] += finite_difference_step

            first_point_index: int = len(perturbed_points)
            perturbed_points.extend((point_below, point_above))

            stencils.append(
                FiniteDifferenceStencil(
                    kind="central",
                    first_point_index=first_point_index,
                    second_point_index=first_point_index + 1,
                    denominator=2.0 * finite_difference_step,
                )
            )

        else:
            room_below: float = central_unit_cube_values[parameter_index]
            room_above: float = 1.0 - central_unit_cube_values[parameter_index]

            signed_step: float = (
                min(finite_difference_step, room_above)
                if room_above >= room_below
                else -min(finite_difference_step, room_below)
            )

            offset_point: Float[np.ndarray, " parameter"] = (
                central_unit_cube_values.copy()
            )
            offset_point[parameter_index] += signed_step

            first_point_index: int = len(perturbed_points)
            perturbed_points.append(offset_point)

            stencils.append(
                FiniteDifferenceStencil(
                    kind="one-sided",
                    first_point_index=first_point_index,
                    second_point_index=None,
                    denominator=signed_step,
                )
            )

    return perturbed_points, stencils


@dataclass
class LeastSquaresProblem:
    """
    TRF least squares. In hybrid mode, it takes finite differences through a
    parameter-to-inputs function that need not be traceable, combined with a JVP through
    the RT. In JAX-native mode it uses `jax.jacfwd` through everything.
    """

    parameter_specifications: list[ParameterSpecification]
    vertical_structure_model: Callable[
        [Float[np.ndarray, " parameter"]], JAXDynamicInputs
    ]
    static_inputs: JAXStaticInputs
    data_fluxes: Float[np.ndarray, " data_point"]
    data_errors: Float[np.ndarray, " data_point"]
    pressures_by_level: Float[Array, " level"]
    pressures_by_layer: Float[Array, " layer"]
    distance_to_system_in_cm: Float[Array, ""]
    finite_difference_step: float = 1e-4
    use_jax_native: bool = False

    names: list[str] = field(init=False)
    initial_values: Float[np.ndarray, " parameter"] = field(init=False)
    lower_bounds: Float[np.ndarray, " parameter"] = field(init=False)
    upper_bounds: Float[np.ndarray, " parameter"] = field(init=False)
    number_of_parameters: int = field(init=False)
    prior_indices: list[int] = field(init=False)
    number_of_priors: int = field(init=False)
    dynamic_input_sizes: DynamicInputSizes = field(init=False)
    flux_function: Callable = field(init=False)
    jacobian_vector_product_function: Callable = field(init=False)
    number_of_data_points: int = field(init=False)
    native_flux_function: Callable = field(init=False)
    native_jacobian_function: Callable = field(init=False)

    def __post_init__(self) -> None:
        self.names, self.initial_values, self.lower_bounds, self.upper_bounds = (
            make_arrays(self.parameter_specifications)
        )
        self.number_of_parameters: int = len(self.parameter_specifications)
        self.prior_indices: list[int] = find_normal_prior_indices(
            self.parameter_specifications
        )
        self.number_of_priors: int = len(self.prior_indices)
        self.number_of_data_points: int = len(self.data_fluxes)

        reference_dynamic_inputs: JAXDynamicInputs = self.vertical_structure_model(
            self.initial_values
        )
        self.dynamic_input_sizes: DynamicInputSizes = calculate_dynamic_input_sizes(
            reference_dynamic_inputs
        )

        if self.use_jax_native:
            self.initialize_jax_native_mode()
        else:
            self.initialize_hybrid_mode(reference_dynamic_inputs)

    def initialize_hybrid_mode(
        self, reference_dynamic_inputs: JAXDynamicInputs
    ) -> None:
        self.flux_function, self.jacobian_vector_product_function = (
            generate_flux_and_jacobian_vector_product_functions(
                static_inputs=self.static_inputs,
                pressures_by_level=self.pressures_by_level,
                pressures_by_layer=self.pressures_by_layer,
                distance_to_system_in_cm=self.distance_to_system_in_cm,
                dynamic_input_sizes=self.dynamic_input_sizes,
            )
        )

        reference_packed_inputs: Float[Array, " packed_input"] = jnp.array(
            pack_dynamic_inputs(reference_dynamic_inputs)
        )

        print("  Warming up JIT flux...", end=" ", flush=True)
        np.array(self.flux_function(reference_packed_inputs))
        print("done.")

        print("  Warming up JIT JVP...", end=" ", flush=True)
        np.array(
            self.jacobian_vector_product_function(
                reference_packed_inputs, jnp.zeros_like(reference_packed_inputs)
            )
        )
        print("done.")

    def initialize_jax_native_mode(self) -> None:
        def calculate_flux_from_physical_parameters(
            physical_parameters: Float[Array, " parameter"],
        ) -> Float[Array, " wavelength"]:
            dynamic_inputs: JAXDynamicInputs = self.vertical_structure_model(
                physical_parameters
            )

            observed_fluxes: Float[Array, " wavelength"] = (
                calculate_observed_fluxes_without_clouds_via_two_stream(
                    self.static_inputs.crosssection_catalog,
                    self.static_inputs.catalog_temperatures,
                    self.static_inputs.catalog_pressures,
                    self.static_inputs.wavelengths_in_cm,
                    self.static_inputs.stream_cosine_angles,
                    self.static_inputs.stream_weights,
                    self.static_inputs.h2_filler_fraction,
                    dynamic_inputs.temperatures_by_level,
                    self.pressures_by_level,
                    dynamic_inputs.temperatures_by_layer,
                    self.pressures_by_layer,
                    dynamic_inputs.number_densities,
                    dynamic_inputs.filler_number_densities_by_layer,
                    dynamic_inputs.h_minus_number_densities,
                    dynamic_inputs.path_lengths,
                    dynamic_inputs.planet_radius_in_cm,
                    self.distance_to_system_in_cm,
                    self.static_inputs.H2_collision_induced_absorption_tables,
                    emission_solver=EMISSION_SOLVERS[
                        self.static_inputs.emission_solver_name
                    ],
                )
            )

            return observed_fluxes

        self.native_flux_function: Callable = jax.jit(
            calculate_flux_from_physical_parameters
        )
        self.native_jacobian_function: Callable = jax.jit(
            jax.jacfwd(calculate_flux_from_physical_parameters)
        )

        initial_values: Float[Array, " parameter"] = jnp.array(self.initial_values)

        print("  Warming up JIT native flux...", end=" ", flush=True)
        np.array(self.native_flux_function(initial_values))
        print("done.")

        print("  Warming up JIT native Jacobian...", end=" ", flush=True)
        np.array(self.native_jacobian_function(initial_values))
        print("done.")

    def calculate_residuals(
        self, unit_cube_values: Float[np.ndarray, " parameter"]
    ) -> Float[np.ndarray, " data_point+prior"]:
        physical_parameters: Float[np.ndarray, " parameter"] = from_unit_cube(
            unit_cube_values, self.lower_bounds, self.upper_bounds
        )

        try:
            if self.use_jax_native:
                model_fluxes: Float[np.ndarray, " data_point"] = np.array(
                    self.native_flux_function(jnp.array(physical_parameters))
                )
            else:
                model_fluxes: Float[np.ndarray, " data_point"] = np.array(
                    self.flux_function(
                        jnp.array(
                            pack_dynamic_inputs(
                                self.vertical_structure_model(physical_parameters)
                            )
                        )
                    )
                )

            if not np.all(np.isfinite(model_fluxes)):
                raise ValueError("The model flux has non-finite values.")

        except Exception as model_failure:
            print(
                f"  MODEL_FAILURE: {type(model_failure).__name__}: {model_failure}",
                flush=True,
            )

            failed_residuals: Float[np.ndarray, " data_point+prior"] = np.full(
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

        residuals: Float[np.ndarray, " data_point+prior"] = np.concatenate(
            [data_residuals, prior_residuals]
        )

        return residuals

    def calculate_residual_jacobian(
        self, unit_cube_values: Float[np.ndarray, " parameter"]
    ) -> Float[np.ndarray, "data_point+prior parameter"]:
        physical_parameters: Float[np.ndarray, " parameter"] = from_unit_cube(
            unit_cube_values, self.lower_bounds, self.upper_bounds
        )

        if self.use_jax_native:
            try:
                flux_derivatives_in_physical_parameters: Float[
                    np.ndarray, "data_point parameter"
                ] = np.array(
                    self.native_jacobian_function(jnp.array(physical_parameters))
                )
            except Exception:
                failed_residual_jacobian: Float[
                    np.ndarray, "data_point+prior parameter"
                ] = np.zeros(
                    (
                        self.number_of_data_points + self.number_of_priors,
                        self.number_of_parameters,
                    )
                )

                return failed_residual_jacobian

            flux_derivatives_in_unit_cube: Float[np.ndarray, "data_point parameter"] = (
                flux_derivatives_in_physical_parameters
                * (self.upper_bounds - self.lower_bounds)[None, :]
            )

        else:
            try:
                central_packed_inputs: Float[np.ndarray, " packed_input"] = (
                    pack_dynamic_inputs(
                        self.vertical_structure_model(physical_parameters)
                    )
                )
            except Exception:
                failed_residual_jacobian: Float[
                    np.ndarray, "data_point+prior parameter"
                ] = np.zeros(
                    (
                        self.number_of_data_points + self.number_of_priors,
                        self.number_of_parameters,
                    )
                )

                return failed_residual_jacobian

            perturbed_points, stencils = build_finite_difference_points_and_stencils(
                np.asarray(unit_cube_values, dtype=float), self.finite_difference_step
            )

            perturbed_packed_inputs: list[Float[np.ndarray, " packed_input"]] = []
            for perturbed_point in perturbed_points:
                try:
                    perturbed_packed_inputs.append(
                        pack_dynamic_inputs(
                            self.vertical_structure_model(
                                from_unit_cube(
                                    perturbed_point,
                                    self.lower_bounds,
                                    self.upper_bounds,
                                )
                            )
                        )
                    )
                except Exception:
                    perturbed_packed_inputs.append(central_packed_inputs)

            flux_derivatives_in_unit_cube: Float[np.ndarray, "data_point parameter"] = (
                np.zeros((self.number_of_data_points, self.number_of_parameters))
            )

            for parameter_index, stencil in enumerate(stencils):
                tangent: Float[np.ndarray, " packed_input"] = (
                    (
                        perturbed_packed_inputs[stencil.second_point_index]
                        - perturbed_packed_inputs[stencil.first_point_index]
                    )
                    / stencil.denominator
                    if stencil.kind == "central"
                    else (
                        perturbed_packed_inputs[stencil.first_point_index]
                        - central_packed_inputs
                    )
                    / stencil.denominator
                )

                flux_derivatives_in_unit_cube[:, parameter_index] = np.array(
                    self.jacobian_vector_product_function(
                        jnp.array(central_packed_inputs), jnp.array(tangent)
                    )
                )

        data_jacobian: Float[np.ndarray, "data_point parameter"] = (
            1.0 / self.data_errors
        )[:, None] * flux_derivatives_in_unit_cube

        prior_jacobian: Float[np.ndarray, "prior parameter"] = np.zeros(
            (self.number_of_priors, self.number_of_parameters)
        )
        for prior_row, prior_index in enumerate(self.prior_indices):
            prior_jacobian[prior_row, prior_index] = (
                self.upper_bounds[prior_index] - self.lower_bounds[prior_index]
            ) / self.parameter_specifications[prior_index].prior_standard_deviation

        residual_jacobian: Float[np.ndarray, "data_point+prior parameter"] = np.vstack(
            [data_jacobian, prior_jacobian]
        )

        return residual_jacobian

    def minimize_squared_residuals(
        self,
        start_unit_cube_values: Float[np.ndarray, " parameter"] | None = None,
        max_nfev: int = 200,
        ftol: float = 1e-8,
        xtol: float = 5e-6,
        gtol: float = 2e-5,
        verbose: int = 1,
    ) -> OptimizeResult:
        if start_unit_cube_values is None:
            start_unit_cube_values: Float[np.ndarray, " parameter"] = to_unit_cube(
                self.initial_values, self.lower_bounds, self.upper_bounds
            )

        optimization_result: OptimizeResult = least_squares(
            self.calculate_residuals,
            start_unit_cube_values,
            jac=self.calculate_residual_jacobian,
            bounds=(
                np.zeros(self.number_of_parameters),
                np.ones(self.number_of_parameters),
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

    def calculate_jacobian_diagnostics(
        self, residual_jacobian: Float[np.ndarray, "data_point+prior parameter"]
    ) -> dict:
        singular_values: Float[np.ndarray, " parameter"] = np.linalg.svd(
            np.asarray(residual_jacobian), compute_uv=False
        )

        rank_tolerance: float = (
            np.finfo(float).eps * max(residual_jacobian.shape) * singular_values[0]
        )

        jacobian_diagnostics: dict = {
            "rank": int(np.sum(singular_values > rank_tolerance)),
            "parameter_count": self.number_of_parameters,
            "condition_number": (
                float(singular_values[0] / singular_values[-1])
                if singular_values[-1] > 0
                else float("inf")
            ),
            "singular_values": singular_values.tolist(),
        }

        return jacobian_diagnostics

    def build_optimization_summary(self, optimization_result: OptimizeResult) -> dict:
        best_fit_parameters: Float[np.ndarray, " parameter"] = from_unit_cube(
            optimization_result.x, self.lower_bounds, self.upper_bounds
        )

        residuals: Float[np.ndarray, " data_point+prior"] = self.calculate_residuals(
            optimization_result.x
        )

        data_chi_squared: float = float(
            np.sum(residuals[: self.number_of_data_points] ** 2)
        )
        prior_chi_squared: float = (
            float(np.sum(residuals[self.number_of_data_points :] ** 2))
            if self.number_of_priors > 0
            else 0.0
        )

        parameters_at_bounds: list[str] = [
            self.names[parameter_index]
            for parameter_index, unit_cube_value in enumerate(optimization_result.x)
            if unit_cube_value <= 1e-4 or unit_cube_value >= 1.0 - 1e-4
        ]

        jacobian_diagnostics: dict = self.calculate_jacobian_diagnostics(
            np.asarray(optimization_result.jac)
        )

        summary: dict = {
            "success": bool(optimization_result.success),
            "status": int(optimization_result.status),
            "message": str(optimization_result.message),
            "objective": data_chi_squared + prior_chi_squared,
            "data_chi_squared": data_chi_squared,
            "prior_chi_squared": prior_chi_squared,
            "reduced_data_chi_squared": data_chi_squared
            / max(1, self.number_of_data_points - self.number_of_parameters),
            "nfev": int(optimization_result.nfev),
            "njev": (
                int(optimization_result.njev)
                if optimization_result.njev is not None
                else None
            ),
            "best_parameters": dict(zip(self.names, map(float, best_fit_parameters))),
            "active_bounds": parameters_at_bounds,
            "jacobian": jacobian_diagnostics,
        }

        return summary


@dataclass
class MaximumLikelihoodProblem:
    """
    L-BFGS-B on the full negative log-likelihood (the log sigma term rules out least
    squares), with `jax.grad`.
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
            flux_calibration_masks=self.flux_calibration_masks,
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
        )

        chi_squared: float = float(
            np.sum(((best_fit_flux - self.data_fluxes) / inflated_errors) ** 2)
        )

        flux_calibration_factors: dict[str, float] = {}
        if self.flux_calibration_masks is not None:
            flux_calibration_start_index: int = (
                self.number_of_atmospheric_parameters + 2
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
