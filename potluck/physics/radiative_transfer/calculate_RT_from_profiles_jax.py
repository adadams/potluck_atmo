from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import jax
import numpy as np
import xarray as xr
from jax import Array
from jax import numpy as jnp
from jaxtyping import Float, Int

from potluck.common.basic_types import DatasetWithDimensions
from potluck.common.constants_and_conversions import (
    AMU_IN_GRAMS,
    BOLTZMANN_CONSTANT_IN_CGS,
    MICRONS_TO_CM,
)
from potluck.inference.retrieval.compile_jax_inputs_from_forward_model import (
    extract_static_inputs_from_catalog,
)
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
from potluck.physics.material.gases.molecular_metrics import (
    calculate_filler_molecular_weight_in_amu,
)
from potluck.physics.material.scattering.rayleigh_jax import (
    calculate_two_stream_scattering_components,
)
from potluck.physics.material.two_stream_jax import (
    compile_two_stream_parameters,
    crosssections_to_total_absorption_coefficients,
)
from potluck.physics.radiative_transfer.calculate_RT_jax import (
    JAXCloudStaticInputs,
    JAXStaticInputs,
    RT_Toon1989,
)
from potluck.physics.temperature.thermal_intensity_jax import (
    blackbody_intensity_by_wavelength,
)


@dataclass(frozen=True)
class ProfileAtmosphere:
    pressures_by_level_in_cgs: Float[np.ndarray, " level"]
    temperatures_by_level_in_K: Float[np.ndarray, " level"]
    gas_volume_mixing_ratios_by_level: Float[np.ndarray, "species_without_filler level"]
    gas_molecular_weights_in_amu: Float[np.ndarray, " species_without_filler"]
    cloud_mass_mixing_ratios_by_level: Float[np.ndarray, "cloud_species level"]
    cloud_particle_radii_by_level_in_cm: Float[np.ndarray, "cloud_species level"]
    cloud_log_particle_distribution_widths: Float[np.ndarray, " cloud_species"]
    planet_gravity_in_cgs: float


@dataclass(frozen=True)
class LayerAtmosphere:
    pressures_by_layer_in_cgs: Float[np.ndarray, " layer"]
    temperatures_by_layer_in_K: Float[np.ndarray, " layer"]
    gas_number_densities_by_layer: Float[np.ndarray, "species_without_filler layer"]
    filler_number_densities_by_layer: Float[np.ndarray, " layer"]
    path_lengths_in_cm: Float[np.ndarray, " layer"]
    cloud_number_densities_by_layer: Float[np.ndarray, "cloud_species layer"]
    cloud_particle_radii_by_layer_in_cm: Float[np.ndarray, "cloud_species layer"]


@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "optical_depths",
        "single_scattering_albedos",
        "scattering_asymmetry_parameters",
    ],
    meta_fields=[],
)
@dataclass(frozen=True)
class TwoStreamParameters:
    optical_depths: Float[Array, "wavelength layer"]
    single_scattering_albedos: Float[Array, "wavelength layer"]
    scattering_asymmetry_parameters: Float[Array, "wavelength layer"]


# TODO: docstring (no description yet).
def convert_level_profile_to_layers(
    values_by_level: Float[np.ndarray, "*batch level"],
) -> Float[np.ndarray, "*batch level-1"]:
    values_by_layer: Float[np.ndarray, "*batch level-1"] = 0.5 * (
        values_by_level[..., 1:] + values_by_level[..., :-1]
    )

    return values_by_layer


def calculate_mean_molecular_weights_by_level(
    gas_volume_mixing_ratios_by_level: Float[
        np.ndarray, "species_without_filler level"
    ],
    gas_molecular_weights_in_amu: Float[np.ndarray, " species_without_filler"],
    filler_molecular_weight_in_amu: float,
) -> Float[np.ndarray, " level"]:
    """
    Mixing-ratio-weighted molecular weight, with the filler (H2/He at the catalog's
    H2 fraction) filling the remainder.
    """
    filler_volume_mixing_ratios_by_level: Float[np.ndarray, " level"] = 1.0 - np.sum(
        gas_volume_mixing_ratios_by_level, axis=0
    )

    mean_molecular_weights_by_level: Float[np.ndarray, " level"] = (
        filler_volume_mixing_ratios_by_level * filler_molecular_weight_in_amu
        + np.sum(
            gas_volume_mixing_ratios_by_level * gas_molecular_weights_in_amu[:, None],
            axis=0,
        )
    )

    return mean_molecular_weights_by_level


def calculate_hydrostatic_path_lengths(
    pressures_by_level_in_cgs: Float[np.ndarray, " level"],
    temperatures_by_layer_in_K: Float[np.ndarray, " layer"],
    mean_molecular_weights_by_layer_in_amu: Float[np.ndarray, " layer"],
    planet_gravity_in_cgs: float,
) -> Float[np.ndarray, " layer"]:
    """Layer thicknesses kT / (mu m_u g) * delta ln P at constant gravity."""
    scale_heights_in_cm: Float[np.ndarray, " layer"] = (
        BOLTZMANN_CONSTANT_IN_CGS
        * temperatures_by_layer_in_K
        / (
            mean_molecular_weights_by_layer_in_amu
            * AMU_IN_GRAMS
            * planet_gravity_in_cgs
        )
    )

    path_lengths_in_cm: Float[np.ndarray, " layer"] = scale_heights_in_cm * np.abs(
        np.diff(np.log(pressures_by_level_in_cgs))
    )

    return path_lengths_in_cm


def calculate_log_normal_mean_particle_masses_in_g(
    geometric_mean_radii_in_cm: Float[np.ndarray, "cloud_species layer"],
    log_particle_distribution_widths: Float[np.ndarray, " cloud_species"],
    particle_material_densities_in_g_per_cm3: Float[np.ndarray, " cloud_species"],
) -> Float[np.ndarray, "cloud_species layer"]:
    """
    (4/3) pi rho r_g^3 exp(9 sigma^2 / 2), to turn condensate mass densities into
    particle number densities.
    """
    mean_particle_masses_in_g: Float[np.ndarray, "cloud_species layer"] = (
        4.0
        / 3.0
        * np.pi
        * particle_material_densities_in_g_per_cm3[:, None]
        * geometric_mean_radii_in_cm**3
        * np.exp(4.5 * log_particle_distribution_widths[:, None] ** 2)
    )

    return mean_particle_masses_in_g


def build_layer_atmosphere(
    profile_atmosphere: ProfileAtmosphere,
    h2_filler_fraction: float,
    particle_material_densities_in_g_per_cm3: Float[np.ndarray, " cloud_species"],
) -> LayerAtmosphere:
    pressures_by_level_in_cgs: Float[np.ndarray, " level"] = (
        profile_atmosphere.pressures_by_level_in_cgs
    )

    pressures_by_layer_in_cgs: Float[np.ndarray, " layer"] = np.sqrt(
        pressures_by_level_in_cgs[1:] * pressures_by_level_in_cgs[:-1]
    )
    temperatures_by_layer_in_K: Float[np.ndarray, " layer"] = (
        convert_level_profile_to_layers(profile_atmosphere.temperatures_by_level_in_K)
    )
    gas_volume_mixing_ratios_by_layer: Float[
        np.ndarray, "species_without_filler layer"
    ] = convert_level_profile_to_layers(
        profile_atmosphere.gas_volume_mixing_ratios_by_level
    )

    mean_molecular_weights_by_layer_in_amu: Float[np.ndarray, " layer"] = (
        convert_level_profile_to_layers(
            calculate_mean_molecular_weights_by_level(
                profile_atmosphere.gas_volume_mixing_ratios_by_level,
                profile_atmosphere.gas_molecular_weights_in_amu,
                calculate_filler_molecular_weight_in_amu(h2_filler_fraction),
            )
        )
    )

    total_number_densities_by_layer: Float[np.ndarray, " layer"] = (
        pressures_by_layer_in_cgs
        / (BOLTZMANN_CONSTANT_IN_CGS * temperatures_by_layer_in_K)
    )
    gas_number_densities_by_layer: Float[np.ndarray, "species_without_filler layer"] = (
        gas_volume_mixing_ratios_by_layer * total_number_densities_by_layer
    )
    filler_number_densities_by_layer: Float[np.ndarray, " layer"] = (
        1.0 - np.sum(gas_volume_mixing_ratios_by_layer, axis=0)
    ) * total_number_densities_by_layer

    path_lengths_in_cm: Float[np.ndarray, " layer"] = (
        calculate_hydrostatic_path_lengths(
            pressures_by_level_in_cgs,
            temperatures_by_layer_in_K,
            mean_molecular_weights_by_layer_in_amu,
            profile_atmosphere.planet_gravity_in_cgs,
        )
    )

    gas_mass_densities_by_layer_in_g_per_cm3: Float[np.ndarray, " layer"] = (
        total_number_densities_by_layer
        * mean_molecular_weights_by_layer_in_amu
        * AMU_IN_GRAMS
    )
    cloud_mass_densities_by_layer_in_g_per_cm3: Float[
        np.ndarray, "cloud_species layer"
    ] = (
        convert_level_profile_to_layers(
            profile_atmosphere.cloud_mass_mixing_ratios_by_level
        )
        * gas_mass_densities_by_layer_in_g_per_cm3
    )
    cloud_particle_radii_by_layer_in_cm: Float[np.ndarray, "cloud_species layer"] = (
        np.sqrt(
            profile_atmosphere.cloud_particle_radii_by_level_in_cm[:, 1:]
            * profile_atmosphere.cloud_particle_radii_by_level_in_cm[:, :-1]
        )
    )
    cloud_number_densities_by_layer: Float[np.ndarray, "cloud_species layer"] = (
        cloud_mass_densities_by_layer_in_g_per_cm3
        / calculate_log_normal_mean_particle_masses_in_g(
            cloud_particle_radii_by_layer_in_cm,
            profile_atmosphere.cloud_log_particle_distribution_widths,
            particle_material_densities_in_g_per_cm3,
        )
    )

    layer_atmosphere: LayerAtmosphere = LayerAtmosphere(
        pressures_by_layer_in_cgs=pressures_by_layer_in_cgs,
        temperatures_by_layer_in_K=temperatures_by_layer_in_K,
        gas_number_densities_by_layer=gas_number_densities_by_layer,
        filler_number_densities_by_layer=filler_number_densities_by_layer,
        path_lengths_in_cm=path_lengths_in_cm,
        cloud_number_densities_by_layer=cloud_number_densities_by_layer,
        cloud_particle_radii_by_layer_in_cm=cloud_particle_radii_by_layer_in_cm,
    )

    return layer_atmosphere


def load_cloud_static_inputs(
    cloud_crosssection_catalog_filepath: Path, cloud_species_names: Sequence[str]
) -> tuple[JAXCloudStaticInputs, Float[np.ndarray, " cloud_species"]]:
    cloud_reference_data: xr.DataTree = xr.open_datatree(
        cloud_crosssection_catalog_filepath
    )
    first_cloud_species_data: DatasetWithDimensions["particle_radius wavelength"] = (
        cloud_reference_data[cloud_species_names[0]].to_dataset()
    )

    def stack_over_cloud_species(
        variable_name: str,
    ) -> Float[Array, "cloud_species particle_radius cloud_wavelength"]:
        stacked_values: Float[
            Array, "cloud_species particle_radius cloud_wavelength"
        ] = jnp.array(
            np.stack(
                [
                    cloud_reference_data[cloud_species_name][variable_name].to_numpy()
                    for cloud_species_name in cloud_species_names
                ]
            )
        )

        return stacked_values

    cloud_static_inputs: JAXCloudStaticInputs = JAXCloudStaticInputs(
        cloud_wavelengths_in_cm=jnp.array(
            first_cloud_species_data.wavelength.to_numpy() * MICRONS_TO_CM
        ),
        particle_radii=jnp.array(first_cloud_species_data.particle_radius.to_numpy()),
        particle_radius_bin_widths=jnp.array(
            first_cloud_species_data.particle_radius_bin_widths.to_numpy()
        ),
        cloud_absorption_opacities=stack_over_cloud_species(
            "cloud_absorption_opacities"
        ),
        cloud_scattering_opacities=stack_over_cloud_species(
            "cloud_scattering_opacities"
        ),
        cloud_scattering_asymmetry_parameters=stack_over_cloud_species(
            "cloud_scattering_asymmetry_parameters"
        ),
        cloud_species_order=list(cloud_species_names),
    )
    particle_material_densities_in_g_per_cm3: Float[np.ndarray, " cloud_species"] = (
        np.array(
            [
                float(
                    cloud_reference_data[cloud_species_name]["cloud_material_density"]
                )
                for cloud_species_name in cloud_species_names
            ]
        )
    )

    return cloud_static_inputs, particle_material_densities_in_g_per_cm3


def load_gas_static_inputs(
    gas_crosssection_catalog_filepath: Path,
    species_order: Sequence[str],
    minimum_wavelength_in_microns: float,
    maximum_wavelength_in_microns: float,
    filler_species: str = "h2he",
) -> JAXStaticInputs:
    gas_opacity_catalog: DatasetWithDimensions["pressure temperature wavelength"] = (
        xr.open_dataset(gas_crosssection_catalog_filepath)[
            list(species_order) + [filler_species]
        ]
        .sel(
            wavelength=slice(
                minimum_wavelength_in_microns, maximum_wavelength_in_microns
            )
        )
        .load()
    )

    gas_static_inputs: JAXStaticInputs = extract_static_inputs_from_catalog(
        gas_opacity_catalog,
        list(species_order) + [filler_species],
        filler_species=filler_species,
    )

    return gas_static_inputs


@jax.jit
def calculate_two_stream_parameters_with_clouds(
    crosssection_catalog: Float[
        Array, "species wavelength catalog_temperature catalog_pressure"
    ],
    catalog_temperatures: Float[Array, " catalog_temperature"],
    catalog_pressures: Float[Array, " catalog_pressure"],
    wavelengths_in_cm: Float[Array, " wavelength"],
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
    temperatures_by_layer: Float[Array, " layer"],
    pressures_by_layer: Float[Array, " layer"],
    number_densities_by_layer: Float[Array, "species layer"],
    filler_number_densities_by_layer: Float[Array, " layer"],
    h_minus_number_densities_by_layer: Float[Array, "3 layer"],
    path_lengths: Float[Array, " layer"],
    cloud_number_densities_by_layer: Float[Array, "cloud_species layer"],
    cloud_mean_particle_radii_by_layer_in_cm: Float[Array, "cloud_species layer"],
    cloud_log_particle_distribution_widths: Float[Array, " cloud_species"],
    H2_collision_induced_absorption_tables: H2CollisionInducedAbsorptionTables
    | None = None,
) -> TwoStreamParameters:
    crosssections_by_layer_interpolated_to_model: Float[
        Array, "species wavelength layer"
    ] = curate_gas_crosssection_catalog(
        crosssection_catalog,
        catalog_temperatures,
        catalog_pressures,
        temperatures_by_layer,
        pressures_by_layer,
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
    anionic_absorption_coefficients: Float[Array, "wavelength layer"] = (
        compile_anionic_opacity_crosssections(
            h_minus_opacity_factors,
            temperatures_by_layer,
            wavelengths_in_cm / MICRONS_TO_CM,
        )
        * filler_number_densities_by_layer[None, :]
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
        cloud_mean_particle_radii_by_layer_in_cm[:, :, None],
        cloud_log_particle_distribution_widths,
        particle_radius_bin_widths,
        particle_radii,
        cloud_absorption_opacities,
        cloud_scattering_opacities,
        cloud_scattering_asymmetry_parameters,
    )

    def interpolate_to_model_wavelengths(
        coefficients_by_layer: Float[Array, "layer cloud_wavelength"],
    ) -> Float[Array, "wavelength layer"]:
        interpolated_coefficients: Float[Array, "wavelength layer"] = jax.vmap(
            lambda coefficients_at_layer: jnp.interp(
                wavelengths_in_cm, cloud_wavelengths_in_cm, coefficients_at_layer
            ),
            in_axes=0,
            out_axes=1,
        )(coefficients_by_layer)

        return interpolated_coefficients

    cloud_forward_scattering_coefficients: Float[Array, "wavelength layer"] = (
        interpolate_to_model_wavelengths(
            jnp.sum(cloud_forward_scattering_coefficients_by_species, axis=0)
        )
    )
    cloud_backward_scattering_coefficients: Float[Array, "wavelength layer"] = (
        interpolate_to_model_wavelengths(
            jnp.sum(cloud_backward_scattering_coefficients_by_species, axis=0)
        )
    )
    cloud_absorption_coefficients: Float[Array, "wavelength layer"] = (
        interpolate_to_model_wavelengths(
            jnp.sum(cloud_absorption_coefficients_by_species, axis=0)
        )
    )

    optical_depths, single_scattering_albedos, scattering_asymmetry_parameters = (
        compile_two_stream_parameters(
            rayleigh_forward_scattering_coefficients
            + cloud_forward_scattering_coefficients,
            rayleigh_backward_scattering_coefficients
            + cloud_backward_scattering_coefficients,
            gas_absorption_coefficients + cloud_absorption_coefficients,
            path_lengths,
        )
    )

    two_stream_parameters: TwoStreamParameters = TwoStreamParameters(
        optical_depths=optical_depths,
        single_scattering_albedos=single_scattering_albedos,
        scattering_asymmetry_parameters=scattering_asymmetry_parameters,
    )

    return two_stream_parameters


@jax.jit
def convert_level_intensities_to_layer_intensities(
    intensities_by_level: Float[Array, "wavelength level"],
    pressures_by_level: Float[Array, " level"],
) -> tuple[Float[Array, "wavelength level-1"], Float[Array, "wavelength level-1"]]:
    midlayer_pressures: Float[Array, " level-1"] = jnp.sqrt(
        pressures_by_level[1:] * pressures_by_level[:-1]
    )
    fractional_positions: Float[Array, " level-1"] = (
        midlayer_pressures - pressures_by_level[:-1]
    ) / (pressures_by_level[1:] - pressures_by_level[:-1])

    intensities_by_layer: Float[Array, "wavelength level-1"] = (
        intensities_by_level[:, :-1] * (1.0 - fractional_positions)
        + intensities_by_level[:, 1:] * fractional_positions
    )
    delta_thermal_intensity_by_layer: Float[Array, "wavelength level-1"] = (
        intensities_by_level[:, 1:] - intensities_by_level[:, :-1]
    )

    return intensities_by_layer, delta_thermal_intensity_by_layer


@partial(jax.jit, static_argnames=["emission_solver"])
def calculate_emitted_fluxes_from_level_intensities(
    intensities_by_level: Float[Array, "wavelength level"],
    pressures_by_level: Float[Array, " level"],
    two_stream_parameters: TwoStreamParameters,
    stream_cosine_angles: Float[Array, " cosine_angle"],
    stream_weights: Float[Array, " cosine_angle"],
    emission_solver: Callable = RT_Toon1989,
) -> Float[Array, " wavelength"]:
    intensities_by_layer, delta_thermal_intensity_by_layer = (
        convert_level_intensities_to_layer_intensities(
            intensities_by_level, pressures_by_level
        )
    )

    emitted_fluxes: Float[Array, " wavelength"] = emission_solver(
        intensities_by_layer,
        delta_thermal_intensity_by_layer,
        two_stream_parameters.scattering_asymmetry_parameters,
        two_stream_parameters.single_scattering_albedos,
        two_stream_parameters.optical_depths,
        stream_cosine_angles,
        stream_weights,
    )

    return emitted_fluxes


def calculate_level_contributions_to_emitted_fluxes(
    intensities_by_level: Float[Array, "wavelength level"],
    pressures_by_level: Float[Array, " level"],
    two_stream_parameters: TwoStreamParameters,
    stream_cosine_angles: Float[Array, " cosine_angle"],
    stream_weights: Float[Array, " cosine_angle"],
    emission_solver: Callable = RT_Toon1989,
) -> Float[Array, "level wavelength"]:
    number_of_levels: int = intensities_by_level.shape[1]

    def calculate_single_level_contribution(
        level_index: Int[Array, ""],
    ) -> Float[Array, " wavelength"]:
        single_level_intensities: Float[Array, "wavelength level"] = (
            intensities_by_level * (jnp.arange(number_of_levels) == level_index)
        )
        single_level_contribution: Float[Array, " wavelength"] = (
            calculate_emitted_fluxes_from_level_intensities(
                single_level_intensities,
                pressures_by_level,
                two_stream_parameters,
                stream_cosine_angles,
                stream_weights,
                emission_solver,
            )
        )

        return single_level_contribution

    level_contributions: Float[Array, "level wavelength"] = jax.lax.map(
        calculate_single_level_contribution, jnp.arange(number_of_levels)
    )

    return level_contributions


# TODO: docstring (no description yet).
def calculate_two_stream_parameters_for_profile_atmosphere(
    layer_atmosphere: LayerAtmosphere,
    profile_atmosphere: ProfileAtmosphere,
    gas_static_inputs: JAXStaticInputs,
    cloud_static_inputs: JAXCloudStaticInputs,
    h_minus_number_densities_by_layer: Float[np.ndarray, "3 layer"] | None = None,
) -> TwoStreamParameters:
    number_of_layers: int = len(layer_atmosphere.pressures_by_layer_in_cgs)
    if h_minus_number_densities_by_layer is None:
        h_minus_number_densities_by_layer: Float[np.ndarray, "3 layer"] = np.zeros(
            (3, number_of_layers)
        )

    number_densities_by_layer: Float[np.ndarray, "species layer"] = np.concatenate(
        (
            layer_atmosphere.gas_number_densities_by_layer,
            layer_atmosphere.filler_number_densities_by_layer[None, :],
        )
    )

    two_stream_parameters: TwoStreamParameters = (
        calculate_two_stream_parameters_with_clouds(
            gas_static_inputs.crosssection_catalog,
            gas_static_inputs.catalog_temperatures,
            gas_static_inputs.catalog_pressures,
            gas_static_inputs.wavelengths_in_cm,
            gas_static_inputs.h2_filler_fraction,
            cloud_static_inputs.cloud_wavelengths_in_cm,
            cloud_static_inputs.particle_radii,
            cloud_static_inputs.particle_radius_bin_widths,
            cloud_static_inputs.cloud_absorption_opacities,
            cloud_static_inputs.cloud_scattering_opacities,
            cloud_static_inputs.cloud_scattering_asymmetry_parameters,
            jnp.array(layer_atmosphere.temperatures_by_layer_in_K),
            jnp.array(layer_atmosphere.pressures_by_layer_in_cgs),
            jnp.array(number_densities_by_layer),
            jnp.array(layer_atmosphere.filler_number_densities_by_layer),
            jnp.array(h_minus_number_densities_by_layer),
            jnp.array(layer_atmosphere.path_lengths_in_cm),
            jnp.array(layer_atmosphere.cloud_number_densities_by_layer),
            jnp.array(layer_atmosphere.cloud_particle_radii_by_layer_in_cm),
            jnp.array(profile_atmosphere.cloud_log_particle_distribution_widths),
            gas_static_inputs.H2_collision_induced_absorption_tables,
        )
    )

    return two_stream_parameters


# TODO: docstring (no description yet).
def calculate_level_intensities(
    gas_static_inputs: JAXStaticInputs, profile_atmosphere: ProfileAtmosphere
) -> Float[Array, "wavelength level"]:
    intensities_by_level: Float[Array, "wavelength level"] = (
        blackbody_intensity_by_wavelength(
            gas_static_inputs.wavelengths_in_cm,
            jnp.array(profile_atmosphere.temperatures_by_level_in_K),
        )
    )

    return intensities_by_level
