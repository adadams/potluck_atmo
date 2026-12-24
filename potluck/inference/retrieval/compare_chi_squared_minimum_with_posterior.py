import argparse
import json
from pathlib import Path
from typing import Final

import numpy as np
import xarray as xr

# Compares the minimum chi-squared of a case and its covariance (written by
# potluck.inference.retrieval.minimize_chi_squared_for_case) with the case's sampled
# posterior.
#   python -m potluck.inference.retrieval.compare_chi_squared_minimum_with_posterior \
#       CHI_SQUARED_MINIMUM.json RESULTS.nc

POSTERIOR_NAMES_BY_DERIVED_QUANTITY: Final[dict[str, str]] = {
    "effective_temperature_in_K": "Teff",
    "C_to_O_ratio": "c_to_o",
    "metallicity": "metallicity",
}
NUMBER_OF_LISTED_CORRELATION_DIFFERENCES: Final[int] = 10


# TODO: docstring (no description yet).
def calculate_weighted_quantiles(
    values: np.ndarray, weights: np.ndarray, quantiles: np.ndarray
) -> np.ndarray:
    sorting_indices: np.ndarray = np.argsort(values)
    cumulative_weights: np.ndarray = np.cumsum(weights[sorting_indices])
    cumulative_weights /= cumulative_weights[-1]

    weighted_quantiles: np.ndarray = np.interp(
        quantiles, cumulative_weights, values[sorting_indices]
    )

    return weighted_quantiles


# TODO: docstring (no description yet).
def calculate_weighted_covariance(
    samples_by_parameter: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    weighted_covariance: np.ndarray = np.cov(
        samples_by_parameter, aweights=weights, ddof=0
    )

    return weighted_covariance


if __name__ == "__main__":
    argument_parser: argparse.ArgumentParser = argparse.ArgumentParser()
    argument_parser.add_argument("chi_squared_minimum_filepath", type=Path)
    argument_parser.add_argument("posterior_results_filepath", type=Path)
    argument_parser.add_argument(
        "--covariance-variant", default="scaled_with_uniform_priors"
    )
    arguments: argparse.Namespace = argument_parser.parse_args()

    chi_squared_minimum: dict = json.loads(
        arguments.chi_squared_minimum_filepath.read_text()
    )
    posterior_results: xr.Dataset = xr.open_dataset(
        arguments.posterior_results_filepath
    )

    # Nested-sampling posterior weights are in log_weight, not log_likelihood.
    log_weights: np.ndarray = posterior_results.log_weight.to_numpy()
    posterior_weights: np.ndarray = np.exp(log_weights - np.max(log_weights))
    effective_sample_size: float = float(
        np.sum(posterior_weights) ** 2 / np.sum(posterior_weights**2)
    )

    print(
        f"chi-squared minimum: {chi_squared_minimum['data_chi_squared']:.1f} for "
        f"{chi_squared_minimum['number_of_data_points']} points (reduced "
        f"{chi_squared_minimum['reduced_data_chi_squared']:.3f}); "
        f"{chi_squared_minimum['message']}"
    )
    print(
        f"Posterior: {len(log_weights)} samples, effective {effective_sample_size:.0f}"
    )
    for fixed_parameter_name in chi_squared_minimum["fixed_parameter_names"]:
        if fixed_parameter_name not in posterior_results:
            continue

        posterior_median: float = float(
            calculate_weighted_quantiles(
                posterior_results[fixed_parameter_name].to_numpy(),
                posterior_weights,
                np.array([0.5]),
            )[0]
        )
        print(f"Posterior median of {fixed_parameter_name}: {posterior_median:.4g}")
    print(f"At bounds in the fit: {chi_squared_minimum['parameters_at_bounds']}")

    unscaled_variant: dict = chi_squared_minimum["covariance_variants"]["unscaled"]
    chosen_variant: dict = chi_squared_minimum["covariance_variants"][
        arguments.covariance_variant
    ]
    print(
        "\nsigma_post is half the 16-84% range; sigma is the standard error from the "
        "unscaled curvature, and sigma_var from the "
        f"{arguments.covariance_variant} one."
    )
    print(
        f"{'parameter':45s} {'median':>11s} {'sigma_post':>10s} {'best fit':>11s} "
        f"{'sigma':>9s} {'sigma_var':>9s} {'ratio':>6s} {'offset':>7s}"
    )

    comparison_rows: list[tuple[str, float, float, float, float, float]] = [
        (
            parameter_name,
            *calculate_weighted_quantiles(
                posterior_results[parameter_name].to_numpy(),
                posterior_weights,
                np.array([0.16, 0.5, 0.84]),
            ),
            chi_squared_minimum["best_parameters"][parameter_name],
            unscaled_variant["standard_errors"][parameter_name],
            chosen_variant["standard_errors"][parameter_name],
        )
        for parameter_name in chi_squared_minimum["fitted_parameter_names"]
    ]
    comparison_rows += [
        (
            derived_quantity_name,
            *calculate_weighted_quantiles(
                posterior_results[posterior_name].to_numpy(),
                posterior_weights,
                np.array([0.16, 0.5, 0.84]),
            ),
            chi_squared_minimum["derived_quantities"][derived_quantity_name],
            unscaled_variant["derived_quantity_standard_errors"][derived_quantity_name],
            chosen_variant["derived_quantity_standard_errors"][derived_quantity_name],
        )
        for derived_quantity_name, posterior_name in (
            POSTERIOR_NAMES_BY_DERIVED_QUANTITY.items()
        )
        if derived_quantity_name in chi_squared_minimum.get("derived_quantities", {})
    ]

    comparison_records: list[dict] = []
    for (
        parameter_name,
        lower_quantile,
        posterior_median,
        upper_quantile,
        best_fit_value,
        standard_error,
        variant_standard_error,
    ) in comparison_rows:
        posterior_half_width: float = 0.5 * (upper_quantile - lower_quantile)
        standard_error_ratio: float = variant_standard_error / posterior_half_width
        offset_in_posterior_widths: float = (
            best_fit_value - posterior_median
        ) / posterior_half_width

        print(
            f"{parameter_name:45s} {posterior_median:11.5g} "
            f"{posterior_half_width:10.3g} {best_fit_value:11.5g} "
            f"{standard_error:9.3g} {variant_standard_error:9.3g} "
            f"{standard_error_ratio:6.2f} {offset_in_posterior_widths:7.2f}"
        )
        comparison_records.append(
            {
                "parameter_name": parameter_name,
                "posterior_median": posterior_median,
                "posterior_half_width": posterior_half_width,
                "best_fit_value": best_fit_value,
                "standard_error": standard_error,
                "variant_standard_error": variant_standard_error,
                "variant_standard_error_over_posterior_half_width": (
                    standard_error_ratio
                ),
                "offset_in_posterior_half_widths": offset_in_posterior_widths,
            }
        )
    print("ratio = sigma_var / sigma_post; offset = (best fit - median) / sigma_post")

    fitted_parameter_names: list[str] = chi_squared_minimum["fitted_parameter_names"]
    posterior_samples_by_parameter: np.ndarray = np.stack(
        [
            posterior_results[parameter_name].to_numpy()
            for parameter_name in fitted_parameter_names
        ]
    )
    posterior_covariance: np.ndarray = calculate_weighted_covariance(
        posterior_samples_by_parameter, posterior_weights
    )
    posterior_standard_deviations: np.ndarray = np.sqrt(np.diag(posterior_covariance))
    posterior_correlation: np.ndarray = posterior_covariance / (
        posterior_standard_deviations[:, None] * posterior_standard_deviations[None, :]
    )
    curvature_correlation: np.ndarray = np.array(chosen_variant["correlation"])

    correlation_differences: np.ndarray = curvature_correlation - posterior_correlation
    upper_triangle_rows, upper_triangle_columns = np.triu_indices(
        len(fitted_parameter_names), k=1
    )
    largest_difference_order: np.ndarray = np.argsort(
        -np.abs(correlation_differences[upper_triangle_rows, upper_triangle_columns])
    )[:NUMBER_OF_LISTED_CORRELATION_DIFFERENCES]

    print("\nLargest differences in correlation (curvature against posterior):")
    for pair_index in largest_difference_order:
        row_index: int = int(upper_triangle_rows[pair_index])
        column_index: int = int(upper_triangle_columns[pair_index])
        print(
            f"  {fitted_parameter_names[row_index]} / "
            f"{fitted_parameter_names[column_index]}: "
            f"{curvature_correlation[row_index, column_index]:+.2f} against "
            f"{posterior_correlation[row_index, column_index]:+.2f}"
        )

    output_filepath: Path = arguments.chi_squared_minimum_filepath.with_name(
        f"{arguments.chi_squared_minimum_filepath.stem}_posterior_comparison_"
        f"{arguments.covariance_variant}.json"
    )
    output_filepath.write_text(
        json.dumps(
            {
                "posterior_results_filename": arguments.posterior_results_filepath.name,
                "covariance_variant": arguments.covariance_variant,
                "effective_sample_size": effective_sample_size,
                "comparison": comparison_records,
                "posterior_correlation": posterior_correlation.tolist(),
                "curvature_correlation": curvature_correlation.tolist(),
            },
            indent=2,
        )
    )
    print(f"Wrote {output_filepath}")
