from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Final, Literal

import jax
import numpy as np
from jax import Array
from jax import numpy as jnp
from jaxtyping import Float

from potluck.common.constants_and_conversions import MICRONS_TO_CM
from potluck.opacities.compile_crosssection_data_jax import (
    curate_gas_crosssection_catalog,
)
from potluck.physics.material.absorbing.collision_induced_absorption_jax import (
    H2CollisionInducedAbsorptionTables,
    calculate_H2_collision_induced_absorption_coefficients,
)
from potluck.physics.material.absorbing.Hminus_functions_jax import (
    HMinusOpacityFactors,
    calculate_h_minus_opacity_factors,
    compile_anionic_opacity_crosssections,
)
from potluck.physics.material.clouds.cloud_metrics import (
    compute_cloud_log_normal_particle_distribution_opacities,
)
from potluck.physics.material.scattering.rayleigh_jax import (
    calculate_two_stream_scattering_components,
)
from potluck.physics.material.two_stream_jax import (
    compile_two_stream_parameters,
    crosssections_to_total_absorption_coefficients,
)
from potluck.physics.radiative_transfer.RT_Rooney2024_jax import (
    RT_Rooney2024_SH2 as decorated_RT_Rooney2024_SH2,
)
from potluck.physics.radiative_transfer.RT_Rooney2024_jax import (
    RT_Rooney2024_SH4 as decorated_RT_Rooney2024_SH4,
)
from potluck.physics.radiative_transfer.RT_Toon1989_jax import (
    RT_Toon1989 as decorated_RT_Toon1989,
)
from potluck.physics.temperature.thermal_intensity_jax import (
    calculate_thermal_intensity_by_layer,
)

RT_Toon1989: Callable[..., Float[Array, " wavelength"]] = (
    decorated_RT_Toon1989.__wrapped__.__wrapped__
)
RT_Rooney2024_SH2: Callable[..., Float[Array, " wavelength"]] = (
    decorated_RT_Rooney2024_SH2.__wrapped__.__wrapped__
)
RT_Rooney2024_SH4: Callable[..., Float[Array, " wavelength"]] = (
    decorated_RT_Rooney2024_SH4.__wrapped__.__wrapped__
)

EmissionSolverName = Literal["Toon1989", "Rooney2024_SH2", "Rooney2024_SH4"]

EMISSION_SOLVERS: Final[
    dict[EmissionSolverName, Callable[..., Float[Array, " wavelength"]]]
] = {
    "Toon1989": RT_Toon1989,
    "Rooney2024_SH2": RT_Rooney2024_SH2,
    "Rooney2024_SH4": RT_Rooney2024_SH4,
}


@dataclass
class JAXStaticInputs:
    crosssection_catalog: Float[
        Array, "species wavelength catalog_temperature catalog_pressure"
    ]
    catalog_temperatures: Float[Array, " catalog_temperature"]
    catalog_pressures: Float[Array, " catalog_pressure"]
    wavelengths_in_cm: Float[Array, " wavelength"]
    stream_cosine_angles: Float[Array, " cosine_angle"]
    stream_weights: Float[Array, " cosine_angle"]
    species_order: list[str]
    filler_species: str
    h2_filler_fraction: float
    filler_species_mask: Float[Array, " species"]
    H2_collision_induced_absorption_tables: (
        H2CollisionInducedAbsorptionTables | None
    ) = None
    emission_solver_name: EmissionSolverName = "Toon1989"


@dataclass
class JAXDynamicInputs:
    temperatures_by_level: Float[Array, " level"]
    pressures_by_level: Float[Array, " level"]  # [barye]
    temperatures_by_layer: Float[Array, " layer"]
    pressures_by_layer: Float[Array, " layer"]  # [barye]
    number_densities: Float[Array, "species layer"]
    filler_number_densities_by_layer: Float[Array, " layer"]
    path_lengths: Float[Array, " layer"]  # [cm]
    planet_radius_in_cm: Float[Array, ""]
    distance_to_system_in_cm: Float[Array, ""]
    h_minus_number_densities: Float[Array, "3 layer"] | None = None  # [h, h-, e-]


@dataclass
class JAXCloudStaticInputs:
    cloud_wavelengths_in_cm: Float[Array, " cloud_wavelength"]
    particle_radii: Float[Array, " particle_radius"]
    particle_radius_bin_widths: Float[Array, " particle_radius"]
    cloud_absorption_opacities: Float[
        Array, "cloud_species particle_radius cloud_wavelength"
    ]
    cloud_scattering_opacities: Float[
        Array, "cloud_species particle_radius cloud_wavelength"
    ]
    cloud_scattering_asymmetry_parameters: Float[
        Array, "cloud_species particle_radius cloud_wavelength"
    ]
    cloud_species_order: list[str]


@dataclass
class JAXDynamicInputsWithClouds:
    temperatures_by_level: Float[Array, " level"]
    pressures_by_level: Float[Array, " level"]
    temperatures_by_layer: Float[Array, " layer"]
    pressures_by_layer: Float[Array, " layer"]
    number_densities: Float[Array, "species layer"]
    filler_number_densities_by_layer: Float[Array, " layer"]
    path_lengths: Float[Array, " layer"]
    planet_radius_in_cm: Float[Array, ""]
    distance_to_system_in_cm: Float[Array, ""]
    cloud_number_densities: Float[Array, "cloud_species layer"]
    cloud_mean_particle_radii: Float[Array, " cloud_species"]
    cloud_log10_particle_distribution_standard_deviations: Float[
        Array, " cloud_species"
    ]
    areal_filling_fraction: Float[Array, ""]
    patchy_cloud_species_mask: Float[Array, " cloud_species"] | None = None
    h_minus_number_densities: Float[Array, "3 layer"] | None = None


@partial(jax.jit, static_argnames=("emission_solver",))
def calculate_observed_fluxes_without_clouds_via_two_stream(
    crosssection_catalog: Float[
        Array, "species wavelength catalog_temperature catalog_pressure"
    ],
    catalog_temperatures: Float[Array, " catalog_temperature"],
    catalog_pressures: Float[Array, " catalog_pressure"],
    wavelengths_in_cm: Float[Array, " wavelength"],
    stream_cosine_angles: Float[Array, " cosine_angle"],
    stream_weights: Float[Array, " cosine_angle"],
    h2_filler_fraction: float,
    temperatures_by_level: Float[Array, " level"],
    pressures_by_level: Float[Array, " level"],
    temperatures_by_layer: Float[Array, " layer"],
    pressures_by_layer: Float[Array, " layer"],
    number_densities_by_layer: Float[Array, "species layer"],
    filler_number_densities_by_layer: Float[Array, " layer"],
    h_minus_number_densities_by_layer: Float[Array, "3 layer"],
    path_lengths: Float[Array, " layer"],
    planet_radius_in_cm: Float[Array, ""],
    distance_to_system_in_cm: Float[Array, ""],
    H2_collision_induced_absorption_tables: H2CollisionInducedAbsorptionTables
    | None = None,
    emission_solver: Callable[..., Float[Array, " wavelength"]] = RT_Toon1989,
) -> Float[Array, " wavelength"]:
    crosssections_by_layer_interpolated_to_model: Float[
        Array, "species wavelength layer"
    ] = curate_gas_crosssection_catalog(
        crosssection_catalog,
        catalog_temperatures,
        catalog_pressures,
        temperatures_by_layer,
        pressures_by_layer,
    )

    thermal_intensity, delta_thermal_intensity = calculate_thermal_intensity_by_layer(
        wavelengths_in_cm, temperatures_by_level, pressures_by_level
    )

    forward_scattering_coefficients, backward_scattering_coefficients = (
        calculate_two_stream_scattering_components(
            wavelengths_in_cm, filler_number_densities_by_layer, h2_filler_fraction
        )
    )

    h_minus_opacity_factors: HMinusOpacityFactors = calculate_h_minus_opacity_factors(
        h_minus_number_densities_by_layer,
        filler_number_densities_by_layer,
        h2_filler_fraction,
    )

    anionic_crosssections_by_layer: Float[Array, "wavelength layer"] = (
        compile_anionic_opacity_crosssections(
            h_minus_opacity_factors,
            temperatures_by_layer,
            wavelengths_in_cm / MICRONS_TO_CM,
        )
    )

    anionic_absorption_coefficients: Float[Array, "wavelength layer"] = (
        anionic_crosssections_by_layer * filler_number_densities_by_layer[None, :]
    )

    absorption_coefficients: Float[Array, "wavelength layer"] = (
        crosssections_to_total_absorption_coefficients(
            crosssections_by_layer_interpolated_to_model, number_densities_by_layer
        )
        + anionic_absorption_coefficients
    )
    if H2_collision_induced_absorption_tables is not None:
        absorption_coefficients: Float[Array, "wavelength layer"] = (
            absorption_coefficients
            + calculate_H2_collision_induced_absorption_coefficients(
                H2_collision_induced_absorption_tables,
                temperatures_by_layer,
                filler_number_densities_by_layer,
                h2_filler_fraction,
            )
        )

    optical_depth, single_scattering_albedo, scattering_asymmetry_parameter = (
        compile_two_stream_parameters(
            forward_scattering_coefficients,
            backward_scattering_coefficients,
            absorption_coefficients,
            path_lengths,
        )
    )

    emitted_fluxes: Float[Array, " wavelength"] = emission_solver(
        thermal_intensity,
        delta_thermal_intensity,
        scattering_asymmetry_parameter,
        single_scattering_albedo,
        optical_depth,
        stream_cosine_angles,
        stream_weights,
    )

    observed_fluxes: Float[Array, " wavelength"] = (
        emitted_fluxes * (planet_radius_in_cm / distance_to_system_in_cm) ** 2
    )

    return observed_fluxes


@partial(jax.jit, static_argnames=("emission_solver",))
def calculate_observed_fluxes_with_full_and_patchy_material_clouds_via_two_stream(
    crosssection_catalog: Float[
        Array, "species wavelength catalog_temperature catalog_pressure"
    ],
    catalog_temperatures: Float[Array, " catalog_temperature"],
    catalog_pressures: Float[Array, " catalog_pressure"],
    wavelengths_in_cm: Float[Array, " wavelength"],
    stream_cosine_angles: Float[Array, " cosine_angle"],
    stream_weights: Float[Array, " cosine_angle"],
    h2_filler_fraction: float,
    cloud_wavelengths_in_cm: Float[Array, " cloud_wavelength"],
    particle_radii: Float[Array, " particle_radius"],
    particle_radius_bin_widths: Float[Array, " particle_radius"],
    cloud_absorption_opacities: Float[
        Array, "cloud_species particle_radius cloud_wavelength"
    ],
    cloud_scattering_opacities: Float[
        Array, "cloud_species particle_radius cloud_wavelength"
    ],
    cloud_scattering_asymmetry_parameters: Float[
        Array, "cloud_species particle_radius cloud_wavelength"
    ],
    temperatures_by_level: Float[Array, " level"],
    pressures_by_level: Float[Array, " level"],
    temperatures_by_layer: Float[Array, " layer"],
    pressures_by_layer: Float[Array, " layer"],
    number_densities_by_layer: Float[Array, "species layer"],
    filler_number_densities_by_layer: Float[Array, " layer"],
    h_minus_number_densities_by_layer: Float[Array, "3 layer"],
    path_lengths: Float[Array, " layer"],
    planet_radius_in_cm: Float[Array, ""],
    distance_to_system_in_cm: Float[Array, ""],
    cloud_number_densities_by_layer: Float[Array, "cloud_species layer"],
    cloud_mean_particle_radii: Float[Array, " cloud_species"],
    cloud_log10_particle_distribution_standard_deviations: Float[
        Array, " cloud_species"
    ],
    areal_filling_fraction: Float[Array, ""],
    patchy_cloud_species_mask: Array | None = None,
    H2_collision_induced_absorption_tables: H2CollisionInducedAbsorptionTables
    | None = None,
    emission_solver: Callable[..., Float[Array, " wavelength"]] = RT_Toon1989,
) -> Float[Array, " wavelength"]:
    crosssections_by_layer_interpolated_to_model: Float[
        Array, "species wavelength layer"
    ] = curate_gas_crosssection_catalog(
        crosssection_catalog,
        catalog_temperatures,
        catalog_pressures,
        temperatures_by_layer,
        pressures_by_layer,
    )

    thermal_intensity, delta_thermal_intensity = calculate_thermal_intensity_by_layer(
        wavelengths_in_cm, temperatures_by_level, pressures_by_level
    )

    (
        rayleigh_forward_scattering_coefficients,
        rayleigh_backward_scattering_coefficients,
    ) = calculate_two_stream_scattering_components(
        wavelengths_in_cm, filler_number_densities_by_layer, h2_filler_fraction
    )

    h_minus_opacity_factors: HMinusOpacityFactors = calculate_h_minus_opacity_factors(
        h_minus_number_densities_by_layer,
        filler_number_densities_by_layer,
        h2_filler_fraction,
    )

    anionic_crosssections_by_layer: Float[Array, "wavelength layer"] = (
        compile_anionic_opacity_crosssections(
            h_minus_opacity_factors,
            temperatures_by_layer,
            wavelengths_in_cm / MICRONS_TO_CM,
        )
    )

    anionic_absorption_coefficients: Float[Array, "wavelength layer"] = (
        anionic_crosssections_by_layer * filler_number_densities_by_layer[None, :]
    )

    gas_absorption_coefficients: Float[Array, "wavelength layer"] = (
        crosssections_to_total_absorption_coefficients(
            crosssections_by_layer_interpolated_to_model, number_densities_by_layer
        )
        + anionic_absorption_coefficients
    )
    if H2_collision_induced_absorption_tables is not None:
        gas_absorption_coefficients: Float[Array, "wavelength layer"] = (
            gas_absorption_coefficients
            + calculate_H2_collision_induced_absorption_coefficients(
                H2_collision_induced_absorption_tables,
                temperatures_by_layer,
                filler_number_densities_by_layer,
                h2_filler_fraction,
            )
        )

    (
        cloud_forward_scattering_coefficients_by_species,
        cloud_backward_scattering_coefficients_by_species,
        cloud_absorption_coefficients_by_species,
    ) = jax.vmap(
        compute_cloud_log_normal_particle_distribution_opacities,
        in_axes=(0, 0, 0, None, None, 0, 0, 0),
    )(
        cloud_number_densities_by_layer,
        cloud_mean_particle_radii,
        cloud_log10_particle_distribution_standard_deviations,
        particle_radius_bin_widths,
        particle_radii,
        cloud_absorption_opacities,
        cloud_scattering_opacities,
        cloud_scattering_asymmetry_parameters,
    )

    if patchy_cloud_species_mask is None:
        patchy_cloud_species_mask: Float[Array, " cloud_species"] = jnp.ones(
            cloud_number_densities_by_layer.shape[0]
        )

    full_coverage_weights: Float[Array, "cloud_species 1 1"] = (
        1.0 - patchy_cloud_species_mask
    )[:, None, None]
    patchy_weights: Float[Array, "cloud_species 1 1"] = patchy_cloud_species_mask[
        :, None, None
    ]

    baseline_cloud_forward_scattering_coefficients: Float[
        Array, "cloud_wavelength layer"
    ] = jnp.sum(
        cloud_forward_scattering_coefficients_by_species * full_coverage_weights, axis=0
    ).T
    baseline_cloud_backward_scattering_coefficients: Float[
        Array, "cloud_wavelength layer"
    ] = jnp.sum(
        cloud_backward_scattering_coefficients_by_species * full_coverage_weights,
        axis=0,
    ).T
    baseline_cloud_absorption_coefficients: Float[Array, "cloud_wavelength layer"] = (
        jnp.sum(
            cloud_absorption_coefficients_by_species * full_coverage_weights, axis=0
        ).T
    )

    cloudy_cloud_forward_scattering_coefficients: Float[
        Array, "cloud_wavelength layer"
    ] = (
        baseline_cloud_forward_scattering_coefficients
        + jnp.sum(
            cloud_forward_scattering_coefficients_by_species * patchy_weights, axis=0
        ).T
    )
    cloudy_cloud_backward_scattering_coefficients: Float[
        Array, "cloud_wavelength layer"
    ] = (
        baseline_cloud_backward_scattering_coefficients
        + jnp.sum(
            cloud_backward_scattering_coefficients_by_species * patchy_weights, axis=0
        ).T
    )
    cloudy_cloud_absorption_coefficients: Float[Array, "cloud_wavelength layer"] = (
        baseline_cloud_absorption_coefficients
        + jnp.sum(cloud_absorption_coefficients_by_species * patchy_weights, axis=0).T
    )

    interpolate_to_model_wavelengths: Callable[
        [Float[Array, "cloud_wavelength layer"]], Float[Array, "wavelength layer"]
    ] = jax.vmap(
        lambda coefficients_at_layer: jnp.interp(
            wavelengths_in_cm, cloud_wavelengths_in_cm, coefficients_at_layer
        ),
        in_axes=1,
        out_axes=1,
    )

    cloudy_column_cloud_forward_scattering: Float[Array, "wavelength layer"] = (
        interpolate_to_model_wavelengths(cloudy_cloud_forward_scattering_coefficients)
    )
    cloudy_column_cloud_backward_scattering: Float[Array, "wavelength layer"] = (
        interpolate_to_model_wavelengths(cloudy_cloud_backward_scattering_coefficients)
    )
    cloudy_column_cloud_absorption: Float[Array, "wavelength layer"] = (
        interpolate_to_model_wavelengths(cloudy_cloud_absorption_coefficients)
    )
    baseline_column_cloud_forward_scattering: Float[Array, "wavelength layer"] = (
        interpolate_to_model_wavelengths(baseline_cloud_forward_scattering_coefficients)
    )
    baseline_column_cloud_backward_scattering: Float[Array, "wavelength layer"] = (
        interpolate_to_model_wavelengths(
            baseline_cloud_backward_scattering_coefficients
        )
    )
    baseline_column_cloud_absorption: Float[Array, "wavelength layer"] = (
        interpolate_to_model_wavelengths(baseline_cloud_absorption_coefficients)
    )

    (
        baseline_optical_depth,
        baseline_single_scattering_albedo,
        baseline_scattering_asymmetry_parameter,
    ) = compile_two_stream_parameters(
        rayleigh_forward_scattering_coefficients
        + baseline_column_cloud_forward_scattering,
        rayleigh_backward_scattering_coefficients
        + baseline_column_cloud_backward_scattering,
        gas_absorption_coefficients + baseline_column_cloud_absorption,
        path_lengths,
    )

    (
        cloudy_optical_depth,
        cloudy_single_scattering_albedo,
        cloudy_scattering_asymmetry_parameter,
    ) = compile_two_stream_parameters(
        rayleigh_forward_scattering_coefficients
        + cloudy_column_cloud_forward_scattering,
        rayleigh_backward_scattering_coefficients
        + cloudy_column_cloud_backward_scattering,
        gas_absorption_coefficients + cloudy_column_cloud_absorption,
        path_lengths,
    )

    baseline_emitted_fluxes: Float[Array, " wavelength"] = emission_solver(
        thermal_intensity,
        delta_thermal_intensity,
        baseline_scattering_asymmetry_parameter,
        baseline_single_scattering_albedo,
        baseline_optical_depth,
        stream_cosine_angles,
        stream_weights,
    )

    cloudy_emitted_fluxes: Float[Array, " wavelength"] = emission_solver(
        thermal_intensity,
        delta_thermal_intensity,
        cloudy_scattering_asymmetry_parameter,
        cloudy_single_scattering_albedo,
        cloudy_optical_depth,
        stream_cosine_angles,
        stream_weights,
    )

    emitted_fluxes: Float[Array, " wavelength"] = (
        1.0 - areal_filling_fraction
    ) * baseline_emitted_fluxes + areal_filling_fraction * cloudy_emitted_fluxes

    observed_fluxes: Float[Array, " wavelength"] = (
        emitted_fluxes * (planet_radius_in_cm / distance_to_system_in_cm) ** 2
    )

    return observed_fluxes


def evaluate_observed_fluxes_without_clouds(
    static_inputs: JAXStaticInputs, dynamic_inputs: JAXDynamicInputs
) -> Float[np.ndarray, " wavelength"]:
    """The cloud-free flux from the input dataclasses, as a NumPy array."""
    observed_fluxes: Float[Array, " wavelength"] = (
        calculate_observed_fluxes_without_clouds_via_two_stream(
            static_inputs.crosssection_catalog,
            static_inputs.catalog_temperatures,
            static_inputs.catalog_pressures,
            static_inputs.wavelengths_in_cm,
            static_inputs.stream_cosine_angles,
            static_inputs.stream_weights,
            static_inputs.h2_filler_fraction,
            dynamic_inputs.temperatures_by_level,
            dynamic_inputs.pressures_by_level,
            dynamic_inputs.temperatures_by_layer,
            dynamic_inputs.pressures_by_layer,
            dynamic_inputs.number_densities,
            dynamic_inputs.filler_number_densities_by_layer,
            dynamic_inputs.h_minus_number_densities,
            dynamic_inputs.path_lengths,
            dynamic_inputs.planet_radius_in_cm,
            dynamic_inputs.distance_to_system_in_cm,
            static_inputs.H2_collision_induced_absorption_tables,
            emission_solver=EMISSION_SOLVERS[static_inputs.emission_solver_name],
        )
    )

    return np.array(observed_fluxes)
