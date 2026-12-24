import argparse
import time
from pathlib import Path
from typing import Final

import msgspec
import numpy as np
import xarray as xr
from jaxtyping import Float, Int
from nautilus import Prior, Sampler

from potluck.common.constants_and_conversions import (
    GRAVITATIONAL_CONSTANT_IN_CGS,
    JUPITER_MASS_IN_G,
)
from potluck.inference.grid_fitting.grid_fit_likelihood import (
    GRAVITY_AXIS_NAME,
    JUPITER_RADIUS_IN_CM,
    GridFitData,
    GridFitParameterLayout,
    apply_flux_calibration,
    build_binned_flux_interpolator,
    build_flux_calibration_masks,
    build_grid_fit_parameter_layout,
    calculate_inflated_uncertainties,
    calculate_observed_model_fluxes,
    generate_vectorized_grid_log_likelihood,
    load_grid_fit_data,
)
from potluck.inference.grid_fitting.grid_fit_specification import (
    GridFitSpecification,
    load_grid_fit_specifications,
)
from potluck.inference.retrieval.case_setup_jax import (
    build_prior_from_parameter_specifications,
)

PREDICTION_PERCENTILES: Final[list[float]] = [2.5, 16.0, 50.0, 84.0, 97.5]
NUMBER_OF_PREDICTION_SAMPLES: Final[int] = 500


def calculate_planet_masses_in_jupiter_masses(
    log10_gravities_in_cgs: Float[np.ndarray, " sample"],
    radii_relative_to_jupiter: Float[np.ndarray, " sample"],
) -> Float[np.ndarray, " sample"]:
    planet_masses_in_jupiter_masses: Float[np.ndarray, " sample"] = (
        10.0**log10_gravities_in_cgs
        * (radii_relative_to_jupiter * JUPITER_RADIUS_IN_CM) ** 2
        / GRAVITATIONAL_CONSTANT_IN_CGS
        / JUPITER_MASS_IN_G
    )

    return planet_masses_in_jupiter_masses


def draw_equally_weighted_samples(
    posterior_samples: Float[np.ndarray, "sample parameter"],
    log_weights: Float[np.ndarray, " sample"],
    number_of_draws: int,
    random_generator: np.random.Generator,
) -> Float[np.ndarray, "drawn_sample parameter"]:
    weights: Float[np.ndarray, " sample"] = np.exp(log_weights - np.max(log_weights))

    drawn_indices: Int[np.ndarray, " drawn_sample"] = random_generator.choice(
        len(posterior_samples), size=number_of_draws, p=weights / np.sum(weights)
    )

    drawn_samples: Float[np.ndarray, "drawn_sample parameter"] = posterior_samples[
        drawn_indices
    ]

    return drawn_samples


def calculate_reduced_chi_squared_by_spectral_group(
    model_fluxes_in_cgs: Float[np.ndarray, " data_point"],
    grid_fit_data: GridFitData,
    uncertainties_in_cgs: Float[np.ndarray, " data_point"],
    number_of_free_parameters: int,
) -> dict[str, float]:
    squared_residuals: Float[np.ndarray, " data_point"] = (
        (model_fluxes_in_cgs - grid_fit_data.fluxes_in_cgs) / uncertainties_in_cgs
    ) ** 2

    reduced_chi_squared_by_spectral_group: dict[str, float] = {
        spectral_group: float(
            np.mean(squared_residuals[grid_fit_data.spectral_groups == spectral_group])
        )
        for spectral_group in np.unique(grid_fit_data.spectral_groups)
    }
    reduced_chi_squared_by_spectral_group["total"] = float(
        np.sum(squared_residuals) / (len(squared_residuals) - number_of_free_parameters)
    )

    return reduced_chi_squared_by_spectral_group


def compile_grid_fit_results(
    grid_fit_specification: GridFitSpecification,
    binned_grid: xr.Dataset,
    grid_fit_data: GridFitData,
    grid_fit_parameter_layout: GridFitParameterLayout,
    flux_calibration_masks: Float[np.ndarray, "calibrated_spectral_group data_point"],
    posterior_samples: Float[np.ndarray, "sample parameter"],
    log_weights: Float[np.ndarray, " sample"],
    log_likelihoods: Float[np.ndarray, " sample"],
    log_evidence: float,
    effective_sample_size: float,
) -> xr.Dataset:
    parameter_names: list[str] = [
        parameter_specification.name
        for parameter_specification in grid_fit_parameter_layout.parameter_specifications
    ]
    distance_to_system_in_parsecs: float = (
        grid_fit_specification.distance_to_system_in_parsecs
    )

    maximum_likelihood_index: int = int(np.argmax(log_likelihoods))
    maximum_likelihood_parameters: Float[np.ndarray, "1 parameter"] = posterior_samples[
        maximum_likelihood_index
    ][None, :]

    random_generator: np.random.Generator = np.random.default_rng(
        grid_fit_specification.random_seed
    )
    prediction_samples: Float[np.ndarray, "drawn_sample parameter"] = (
        draw_equally_weighted_samples(
            posterior_samples,
            log_weights,
            NUMBER_OF_PREDICTION_SAMPLES,
            random_generator,
        )
    )

    gravity_index: int = parameter_names.index(GRAVITY_AXIS_NAME)
    planet_masses_in_jupiter_masses: Float[np.ndarray, " sample"] = (
        calculate_planet_masses_in_jupiter_masses(
            posterior_samples[:, gravity_index],
            posterior_samples[:, grid_fit_parameter_layout.radius_index],
        )
    )

    data_variables: dict[str, tuple] = {
        parameter_name: ("sample", posterior_samples[:, parameter_index])
        for parameter_index, parameter_name in enumerate(parameter_names)
    }
    data_variables["planet_mass_in_jupiter_masses"] = (
        "sample",
        planet_masses_in_jupiter_masses,
    )
    data_variables["log_weight"] = ("sample", log_weights)
    data_variables["log_likelihood"] = ("sample", log_likelihoods)
    data_variables["maximum_likelihood_parameters"] = (
        "parameter",
        maximum_likelihood_parameters[0],
    )

    coordinates: dict[str, tuple] = {
        "parameter": ("parameter", parameter_names),
        "percentile": ("percentile", PREDICTION_PERCENTILES),
    }

    target_names: list[str] = list(np.atleast_1d(binned_grid.attrs["data_names"])) + [
        "photometry",
        "display",
    ]
    for target_name in target_names:
        if f"binned_surface_flux_{target_name}" not in binned_grid:
            continue

        target_interpolator = build_binned_flux_interpolator(binned_grid, target_name)
        point_coordinate_name: str = binned_grid[
            f"binned_surface_flux_{target_name}"
        ].dims[-1]

        maximum_likelihood_model_fluxes: Float[np.ndarray, " bin"] = (
            calculate_observed_model_fluxes(
                maximum_likelihood_parameters,
                target_interpolator,
                grid_fit_parameter_layout,
                distance_to_system_in_parsecs,
            )[0]
        )
        predicted_model_fluxes: Float[np.ndarray, "drawn_sample bin"] = (
            calculate_observed_model_fluxes(
                prediction_samples,
                target_interpolator,
                grid_fit_parameter_layout,
                distance_to_system_in_parsecs,
            )
        )

        data_variables[f"maximum_likelihood_model_{target_name}"] = (
            point_coordinate_name,
            maximum_likelihood_model_fluxes,
            {"units": "erg s^-1 cm^-2 cm^-1", "description": "uncalibrated"},
        )
        data_variables[f"predicted_model_{target_name}"] = (
            ("percentile", point_coordinate_name),
            np.nanpercentile(predicted_model_fluxes, PREDICTION_PERCENTILES, axis=0),
            {"units": "erg s^-1 cm^-2 cm^-1", "description": "uncalibrated"},
        )
        coordinates[point_coordinate_name] = (
            point_coordinate_name,
            binned_grid[point_coordinate_name].to_numpy(),
        )

    fitted_point_coordinate_name: str = f"{grid_fit_specification.data_name}_wavelength"
    maximum_likelihood_calibrated_model_fluxes: Float[np.ndarray, " data_point"] = (
        apply_flux_calibration(
            calculate_observed_model_fluxes(
                maximum_likelihood_parameters,
                build_binned_flux_interpolator(
                    binned_grid, grid_fit_specification.data_name
                ),
                grid_fit_parameter_layout,
                distance_to_system_in_parsecs,
            ),
            maximum_likelihood_parameters,
            grid_fit_parameter_layout,
            flux_calibration_masks,
        )[0]
    )
    maximum_likelihood_inflated_uncertainties: Float[np.ndarray, " data_point"] = (
        calculate_inflated_uncertainties(
            maximum_likelihood_parameters, grid_fit_data, grid_fit_parameter_layout
        )[0]
    )

    data_variables["data_flux"] = (
        fitted_point_coordinate_name,
        grid_fit_data.fluxes_in_cgs,
    )
    data_variables["data_flux_uncertainty"] = (
        fitted_point_coordinate_name,
        grid_fit_data.flux_uncertainties_in_cgs,
    )
    data_variables["maximum_likelihood_calibrated_model"] = (
        fitted_point_coordinate_name,
        maximum_likelihood_calibrated_model_fluxes,
    )
    data_variables["maximum_likelihood_inflated_uncertainty"] = (
        fitted_point_coordinate_name,
        maximum_likelihood_inflated_uncertainties,
    )

    number_of_free_parameters: int = len(parameter_names)
    raw_reduced_chi_squared: dict[str, float] = (
        calculate_reduced_chi_squared_by_spectral_group(
            maximum_likelihood_calibrated_model_fluxes,
            grid_fit_data,
            grid_fit_data.flux_uncertainties_in_cgs,
            number_of_free_parameters,
        )
    )
    inflated_reduced_chi_squared: dict[str, float] = (
        calculate_reduced_chi_squared_by_spectral_group(
            maximum_likelihood_calibrated_model_fluxes,
            grid_fit_data,
            maximum_likelihood_inflated_uncertainties,
            number_of_free_parameters,
        )
    )
    data_variables["reduced_chi_squared_raw"] = (
        "chi_squared_group",
        list(raw_reduced_chi_squared.values()),
    )
    data_variables["reduced_chi_squared_inflated"] = (
        "chi_squared_group",
        list(inflated_reduced_chi_squared.values()),
    )
    coordinates["chi_squared_group"] = (
        "chi_squared_group",
        list(raw_reduced_chi_squared),
    )

    grid_fit_results: xr.Dataset = xr.Dataset(
        data_variables,
        coords=coordinates,
        attrs={
            "name": grid_fit_specification.name,
            "description": grid_fit_specification.description,
            "grid_kind": binned_grid.attrs["grid_kind"],
            "data_name": grid_fit_specification.data_name,
            "log_evidence": log_evidence,
            "effective_sample_size": effective_sample_size,
            "maximum_log_likelihood": float(log_likelihoods[maximum_likelihood_index]),
            "number_of_data_points": len(grid_fit_data.fluxes_in_cgs),
            "number_of_free_parameters": number_of_free_parameters,
            "specification": msgspec.toml.encode(grid_fit_specification).decode(),
            "created": time.strftime("%Y-%m-%d %H:%M"),
        },
    )

    return grid_fit_results


def run_grid_fit(grid_fit_specification: GridFitSpecification) -> xr.Dataset:
    print(f"Grid fit {grid_fit_specification.name}", flush=True)

    output_directory: Path = (
        Path(grid_fit_specification.output_directory) / grid_fit_specification.name
    )
    output_directory.mkdir(parents=True, exist_ok=True)

    binned_grid: xr.Dataset = xr.open_dataset(
        grid_fit_specification.binned_grid_filepath
    ).load()

    grid_fit_data: GridFitData = load_grid_fit_data(
        binned_grid, grid_fit_specification.data_name
    )
    grid_fit_parameter_layout: GridFitParameterLayout = build_grid_fit_parameter_layout(
        grid_fit_specification, binned_grid
    )
    flux_calibration_masks: Float[
        np.ndarray, "calibrated_spectral_group data_point"
    ] = build_flux_calibration_masks(
        grid_fit_data.spectral_groups,
        grid_fit_specification.flux_calibration_spectral_groups,
    )

    for parameter_specification in grid_fit_parameter_layout.parameter_specifications:
        print(
            f"  {parameter_specification.name}: {parameter_specification.prior_kind} "
            f"[{parameter_specification.lower_bound:g}, {parameter_specification.upper_bound:g}]"
            + (
                f", mean {parameter_specification.prior_mean:g}, "
                f"sigma {parameter_specification.prior_standard_deviation:g}"
                if parameter_specification.prior_kind == "normal"
                else ""
            )
        )

    calculate_grid_log_likelihoods = generate_vectorized_grid_log_likelihood(
        build_binned_flux_interpolator(binned_grid, grid_fit_specification.data_name),
        grid_fit_data,
        grid_fit_parameter_layout,
        flux_calibration_masks,
        grid_fit_specification.distance_to_system_in_parsecs,
    )

    prior: Prior = build_prior_from_parameter_specifications(
        grid_fit_parameter_layout.parameter_specifications
    )

    sampler_specification = grid_fit_specification.sampler
    sampler: Sampler = Sampler(
        prior,
        calculate_grid_log_likelihoods,
        n_live=sampler_specification.n_live,
        n_networks=sampler_specification.n_networks,
        vectorized=True,
        pass_dict=False,
        pool=(None, sampler_specification.number_of_processes),
        filepath=output_directory / "nautilus_checkpoint.hdf5",
        resume=True,
        seed=grid_fit_specification.random_seed,
    )

    start_time: float = time.time()
    sampler.run(
        f_live=sampler_specification.f_live,
        n_eff=sampler_specification.n_eff,
        discard_exploration=False,
        verbose=True,
    )
    print(f"  Sampling took {time.time() - start_time:.0f} s", flush=True)

    posterior_samples, log_weights, log_likelihoods = sampler.posterior()

    grid_fit_results: xr.Dataset = compile_grid_fit_results(
        grid_fit_specification,
        binned_grid,
        grid_fit_data,
        grid_fit_parameter_layout,
        flux_calibration_masks,
        np.asarray(posterior_samples),
        np.asarray(log_weights),
        np.asarray(log_likelihoods),
        float(sampler.log_z),
        float(sampler.n_eff),
    )

    results_filepath: Path = (
        output_directory / f"{grid_fit_specification.name}_results.nc"
    )
    grid_fit_results.to_netcdf(results_filepath)
    print(
        f"  ln Z = {sampler.log_z:.2f}, N_eff = {sampler.n_eff:.0f}, "
        f"max ln L = {grid_fit_results.attrs['maximum_log_likelihood']:.2f}"
    )
    print(f"  Wrote {results_filepath}", flush=True)

    return grid_fit_results


if __name__ == "__main__":
    argument_parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Run the grid fits in a grid fit specification file."
    )
    argument_parser.add_argument("specification_filepath", type=Path)
    argument_parser.add_argument(
        "--fit-names",
        nargs="*",
        default=None,
        help="Run only these fits (default: all of them, in order).",
    )
    arguments: argparse.Namespace = argument_parser.parse_args()

    grid_fit_specifications: list[GridFitSpecification] = load_grid_fit_specifications(
        arguments.specification_filepath
    )

    for grid_fit_specification in grid_fit_specifications:
        if (
            arguments.fit_names
            and grid_fit_specification.name not in arguments.fit_names
        ):
            continue

        run_grid_fit(grid_fit_specification)
