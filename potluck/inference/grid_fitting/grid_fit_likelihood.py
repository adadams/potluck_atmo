from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

import numpy as np
import xarray as xr
from jaxtyping import Float, Shaped
from scipy.interpolate import RegularGridInterpolator

from potluck.common.basic_types import DatasetWithDimensions
from potluck.common.constants_and_conversions import JUPITER_RADIUS_IN_CM, PARSEC_TO_CM
from potluck.inference.grid_fitting.grid_fit_specification import GridFitSpecification
from potluck.inference.retrieval.parameters import ParameterSpecification

FAILED_LOG_LIKELIHOOD: Final[float] = -1e30

GRAVITY_AXIS_NAME: Final[str] = "log10_planet_gravity"
RADIUS_PARAMETER_NAME: Final[str] = "planet_radius_relative_to_jupiter"


@dataclass(frozen=True)
class GridFitData:
    wavelengths_in_microns: Float[np.ndarray, " data_point"]
    spectral_groups: Shaped[np.ndarray, " data_point"]
    fluxes_in_cgs: Float[np.ndarray, " data_point"]
    flux_uncertainties_in_cgs: Float[np.ndarray, " data_point"]


@dataclass(frozen=True)
class GridFitParameterLayout:
    parameter_specifications: list[ParameterSpecification]
    number_of_grid_axes: int
    radius_index: int
    error_inflation_start_index: int | None
    flux_calibration_start_index: int | None


def load_grid_fit_data(binned_grid: xr.Dataset, data_name: str) -> GridFitData:
    data_names: list[str] = list(np.atleast_1d(binned_grid.attrs["data_names"]))
    data_filepaths: list[str] = list(np.atleast_1d(binned_grid.attrs["data_filepaths"]))
    if data_name not in data_names:
        raise ValueError(
            f"The binned grid holds data sets {data_names}, not {data_name}."
        )

    data: DatasetWithDimensions[" wavelength"] = xr.open_dataset(
        data_filepaths[data_names.index(data_name)]
    ).load()

    grid_wavelengths_in_microns: Float[np.ndarray, " data_point"] = binned_grid[
        f"{data_name}_wavelength"
    ].to_numpy()
    if not np.allclose(data.wavelength.to_numpy(), grid_wavelengths_in_microns):
        raise ValueError(
            f"The data file for {data_name} no longer matches the wavelengths the "
            "grid was binned onto; prepare the binned grid again."
        )

    grid_fit_data: GridFitData = GridFitData(
        wavelengths_in_microns=grid_wavelengths_in_microns,
        spectral_groups=data.spectral_group.to_numpy().astype(str),
        fluxes_in_cgs=data.emission_flux.to_numpy(),
        flux_uncertainties_in_cgs=data.emission_flux_uncertainty.to_numpy(),
    )

    return grid_fit_data


def build_binned_flux_interpolator(
    binned_grid: xr.Dataset, target_name: str
) -> RegularGridInterpolator:
    binned_fluxes: xr.DataArray = binned_grid[f"binned_surface_flux_{target_name}"]
    grid_axis_names: list[str] = list(binned_fluxes.dims[:-1])

    binned_flux_interpolator: RegularGridInterpolator = RegularGridInterpolator(
        [binned_grid[axis_name].to_numpy() for axis_name in grid_axis_names],
        binned_fluxes.to_numpy().astype(np.float64),
        method="linear",
        bounds_error=False,
        fill_value=np.nan,
    )

    return binned_flux_interpolator


def build_grid_fit_parameter_layout(
    grid_fit_specification: GridFitSpecification, binned_grid: xr.Dataset
) -> GridFitParameterLayout:
    priors = grid_fit_specification.priors
    data_name: str = grid_fit_specification.data_name
    grid_axis_names: list[str] = list(
        binned_grid[f"binned_surface_flux_{data_name}"].dims[:-1]
    )

    unknown_bound_names: set[str] = set(priors.grid_parameter_bounds) - set(
        grid_axis_names
    )
    if unknown_bound_names:
        raise ValueError(
            f"Bounds were given for {sorted(unknown_bound_names)}, which are not "
            f"axes of this grid ({grid_axis_names})."
        )

    parameter_specifications: list[ParameterSpecification] = []
    for axis_name in grid_axis_names:
        axis_values: Float[np.ndarray, " grid_axis_value"] = binned_grid[
            axis_name
        ].to_numpy()
        grid_lower_bound: float = float(axis_values.min())
        grid_upper_bound: float = float(axis_values.max())

        lower_bound, upper_bound = priors.grid_parameter_bounds.get(
            axis_name, [grid_lower_bound, grid_upper_bound]
        )

        if axis_name == GRAVITY_AXIS_NAME:
            truncation: float = (
                priors.gravity_truncation_in_standard_deviations
                * priors.log10_planet_gravity_standard_deviation
            )
            lower_bound: float = max(
                lower_bound, priors.log10_planet_gravity_mean - truncation
            )
            upper_bound: float = min(
                upper_bound, priors.log10_planet_gravity_mean + truncation
            )
            parameter_specifications.append(
                ParameterSpecification(
                    axis_name,
                    priors.log10_planet_gravity_mean,
                    lower_bound,
                    upper_bound,
                    prior_kind="normal",
                    prior_mean=priors.log10_planet_gravity_mean,
                    prior_standard_deviation=priors.log10_planet_gravity_standard_deviation,
                )
            )
        else:
            if lower_bound < grid_lower_bound or upper_bound > grid_upper_bound:
                raise ValueError(
                    f"The bounds on {axis_name} ({lower_bound}, {upper_bound}) reach "
                    f"outside the grid ({grid_lower_bound}, {grid_upper_bound})."
                )
            parameter_specifications.append(
                ParameterSpecification(
                    axis_name,
                    0.5 * (lower_bound + upper_bound),
                    lower_bound,
                    upper_bound,
                )
            )

    radius_index: int = len(parameter_specifications)
    parameter_specifications.append(
        ParameterSpecification(
            RADIUS_PARAMETER_NAME,
            1.69,
            priors.planet_radius_relative_to_jupiter_lower_bound,
            priors.planet_radius_relative_to_jupiter_upper_bound,
        )
    )

    error_inflation_start_index: int | None = None
    if priors.include_error_inflation:
        error_inflation_start_index: int | None = len(parameter_specifications)
        parameter_specifications += [
            ParameterSpecification("flux_scaled_error_inflation_factor", 0.0, 0.0, 1.0),
            ParameterSpecification(
                "log10_constant_error_inflation_term", -22.0, -26.0, -18.0
            ),
        ]

    flux_calibration_start_index: int | None = None
    if grid_fit_specification.flux_calibration_spectral_groups:
        flux_calibration_start_index: int | None = len(parameter_specifications)
        for spectral_group in grid_fit_specification.flux_calibration_spectral_groups:
            if spectral_group in priors.uniform_flux_calibration_bounds:
                lower_bound, upper_bound = priors.uniform_flux_calibration_bounds[
                    spectral_group
                ]
                parameter_specifications.append(
                    ParameterSpecification(
                        f"flux_calibration_{spectral_group}_band",
                        0.0,
                        lower_bound,
                        upper_bound,
                    )
                )
                continue

            calibration_standard_deviation: float = (
                priors.flux_calibration_standard_deviations[spectral_group]
            )
            parameter_specifications.append(
                ParameterSpecification(
                    f"flux_calibration_{spectral_group}_band",
                    0.0,
                    -3 * calibration_standard_deviation,
                    priors.flux_calibration_upper_bounds_in_standard_deviations[
                        spectral_group
                    ]
                    * calibration_standard_deviation,
                    prior_kind="normal",
                    prior_mean=0.0,
                    prior_standard_deviation=calibration_standard_deviation,
                )
            )

    grid_fit_parameter_layout: GridFitParameterLayout = GridFitParameterLayout(
        parameter_specifications=parameter_specifications,
        number_of_grid_axes=len(grid_axis_names),
        radius_index=radius_index,
        error_inflation_start_index=error_inflation_start_index,
        flux_calibration_start_index=flux_calibration_start_index,
    )

    return grid_fit_parameter_layout


def build_flux_calibration_masks(
    spectral_groups: Shaped[np.ndarray, " data_point"],
    flux_calibration_spectral_groups: list[str],
) -> Float[np.ndarray, "calibrated_spectral_group data_point"]:
    flux_calibration_masks: Float[
        np.ndarray, "calibrated_spectral_group data_point"
    ] = np.array(
        [
            spectral_groups == spectral_group
            for spectral_group in flux_calibration_spectral_groups
        ],
        dtype=float,
    ).reshape(len(flux_calibration_spectral_groups), len(spectral_groups))

    return flux_calibration_masks


def calculate_observed_model_fluxes(
    parameter_samples: Float[np.ndarray, "sample parameter"],
    binned_flux_interpolator: RegularGridInterpolator,
    grid_fit_parameter_layout: GridFitParameterLayout,
    distance_to_system_in_parsecs: float,
) -> Float[np.ndarray, "sample bin"]:
    surface_fluxes_in_cgs: Float[np.ndarray, "sample bin"] = binned_flux_interpolator(
        parameter_samples[:, : grid_fit_parameter_layout.number_of_grid_axes]
    )

    dilution_factors: Float[np.ndarray, " sample"] = (
        parameter_samples[:, grid_fit_parameter_layout.radius_index]
        * JUPITER_RADIUS_IN_CM
        / (distance_to_system_in_parsecs * PARSEC_TO_CM)
    ) ** 2

    observed_model_fluxes_in_cgs: Float[np.ndarray, "sample bin"] = (
        surface_fluxes_in_cgs * dilution_factors[:, None]
    )

    return observed_model_fluxes_in_cgs


def apply_flux_calibration(
    model_fluxes_in_cgs: Float[np.ndarray, "sample data_point"],
    parameter_samples: Float[np.ndarray, "sample parameter"],
    grid_fit_parameter_layout: GridFitParameterLayout,
    flux_calibration_masks: Float[np.ndarray, "calibrated_spectral_group data_point"],
) -> Float[np.ndarray, "sample data_point"]:
    if grid_fit_parameter_layout.flux_calibration_start_index is None:
        return model_fluxes_in_cgs

    start_index: int = grid_fit_parameter_layout.flux_calibration_start_index
    flux_calibration_factors: Float[np.ndarray, "sample calibrated_spectral_group"] = (
        parameter_samples[:, start_index : start_index + len(flux_calibration_masks)]
    )

    calibrated_model_fluxes_in_cgs: Float[np.ndarray, "sample data_point"] = (
        model_fluxes_in_cgs * (1.0 + flux_calibration_factors @ flux_calibration_masks)
    )

    return calibrated_model_fluxes_in_cgs


def calculate_inflated_uncertainties(
    parameter_samples: Float[np.ndarray, "sample parameter"],
    grid_fit_data: GridFitData,
    grid_fit_parameter_layout: GridFitParameterLayout,
) -> Float[np.ndarray, "sample data_point"]:
    if grid_fit_parameter_layout.error_inflation_start_index is None:
        inflated_uncertainties_in_cgs: Float[np.ndarray, "sample data_point"] = (
            np.broadcast_to(
                grid_fit_data.flux_uncertainties_in_cgs,
                (len(parameter_samples), len(grid_fit_data.flux_uncertainties_in_cgs)),
            )
        )

        return inflated_uncertainties_in_cgs

    start_index: int = grid_fit_parameter_layout.error_inflation_start_index
    flux_scaled_error_inflation_factors: Float[np.ndarray, " sample"] = (
        parameter_samples[:, start_index]
    )
    log10_constant_error_inflation_terms: Float[np.ndarray, " sample"] = (
        parameter_samples[:, start_index + 1]
    )

    inflated_uncertainties_in_cgs: Float[np.ndarray, "sample data_point"] = np.sqrt(
        grid_fit_data.flux_uncertainties_in_cgs[None, :] ** 2
        + (
            flux_scaled_error_inflation_factors[:, None]
            * grid_fit_data.fluxes_in_cgs[None, :]
        )
        ** 2
        + 10.0 ** log10_constant_error_inflation_terms[:, None]
    )

    return inflated_uncertainties_in_cgs


def generate_vectorized_grid_log_likelihood(
    binned_flux_interpolator: RegularGridInterpolator,
    grid_fit_data: GridFitData,
    grid_fit_parameter_layout: GridFitParameterLayout,
    flux_calibration_masks: Float[np.ndarray, "calibrated_spectral_group data_point"],
    distance_to_system_in_parsecs: float,
) -> Callable[[Float[np.ndarray, "*sample parameter"]], Float[np.ndarray, " sample"]]:
    def calculate_grid_log_likelihoods(
        parameter_samples: Float[np.ndarray, "*sample parameter"],
    ) -> Float[np.ndarray, " sample"]:
        parameter_samples: Float[np.ndarray, "sample parameter"] = np.atleast_2d(
            parameter_samples
        )

        calibrated_model_fluxes_in_cgs: Float[np.ndarray, "sample data_point"] = (
            apply_flux_calibration(
                calculate_observed_model_fluxes(
                    parameter_samples,
                    binned_flux_interpolator,
                    grid_fit_parameter_layout,
                    distance_to_system_in_parsecs,
                ),
                parameter_samples,
                grid_fit_parameter_layout,
                flux_calibration_masks,
            )
        )

        inflated_uncertainties_in_cgs: Float[np.ndarray, "sample data_point"] = (
            calculate_inflated_uncertainties(
                parameter_samples, grid_fit_data, grid_fit_parameter_layout
            )
        )

        log_likelihoods: Float[np.ndarray, " sample"] = -0.5 * np.sum(
            (
                (calibrated_model_fluxes_in_cgs - grid_fit_data.fluxes_in_cgs[None, :])
                / inflated_uncertainties_in_cgs
            )
            ** 2
            + np.log(2 * np.pi * inflated_uncertainties_in_cgs**2),
            axis=1,
        )

        valid_log_likelihoods: Float[np.ndarray, " sample"] = np.where(
            np.isfinite(log_likelihoods), log_likelihoods, FAILED_LOG_LIKELIHOOD
        )

        return valid_log_likelihoods

    return calculate_grid_log_likelihoods
