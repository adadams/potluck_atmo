import argparse
import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np
from jax import Array
from jax import numpy as jnp
from jaxtyping import Float

from potluck.inference.retrieval.case_reference_model import find_model_inputs_filepath
from potluck.inference.retrieval.case_setup_jax import (
    ERROR_INFLATION_PARAMETER_NAMES,
    build_jax_likelihood_from_case,
)
from potluck.inference.retrieval.case_specification import (
    CASE_SPECIFICATION_FILENAME,
    CaseSpecification,
    load_case_specification,
)
from potluck.inference.retrieval.least_squares_jax import LeastSquaresProblem
from potluck.inference.retrieval.likelihood_jax import JAXLikelihood

#   python -m potluck.inference.retrieval.minimize_chi_squared_for_case CASE_DIRECTORY \
#       [--starting-parameters-filepath FILE.json] [--output-filepath FILE.json]

DERIVED_QUANTITY_NAMES: Final[tuple[str, ...]] = (
    "effective_temperature_in_K",
    "C_to_O_ratio",
    "metallicity",
)
KIBIBYTES_PER_GIGABYTE: Final[float] = 1024.0**2


# TODO: docstring (no description yet).
def read_available_memory_in_GB() -> float:
    available_memory_line: str = next(
        meminfo_line
        for meminfo_line in Path("/proc/meminfo").read_text().splitlines()
        if meminfo_line.startswith("MemAvailable:")
    )
    available_memory_in_kibibytes: int = int(available_memory_line.split()[1])

    available_memory_in_GB: float = (
        available_memory_in_kibibytes / KIBIBYTES_PER_GIGABYTE
    )

    return available_memory_in_GB


# TODO: docstring (no description yet).
def load_starting_parameters(
    starting_parameters_filepath: Path, jax_likelihood: JAXLikelihood
) -> Float[np.ndarray, " parameter"]:
    starting_values_by_name: dict[str, float] = json.loads(
        starting_parameters_filepath.read_text()
    )

    unknown_parameter_names: list[str] = [
        parameter_name
        for parameter_name in starting_values_by_name
        if parameter_name not in jax_likelihood.names
    ]
    if unknown_parameter_names:
        raise ValueError(
            f"Starting parameters {unknown_parameter_names} are not among the model "
            "parameters."
        )

    missing_parameter_names: list[str] = [
        parameter_name
        for parameter_name in jax_likelihood.names
        if parameter_name not in starting_values_by_name
    ]
    if missing_parameter_names:
        print(f"Starting from the case's initial values for {missing_parameter_names}")

    starting_parameters: Float[np.ndarray, " parameter"] = np.array(
        [
            starting_values_by_name.get(parameter_name, initial_value)
            for parameter_name, initial_value in zip(
                jax_likelihood.names, jax_likelihood.initial_values
            )
        ]
    )

    return starting_parameters


# TODO: docstring (no description yet).
def check_available_memory(minimum_available_memory_in_GB: float) -> None:
    available_memory_in_GB: float = read_available_memory_in_GB()

    if available_memory_in_GB < minimum_available_memory_in_GB:
        raise ValueError(
            f"Only {available_memory_in_GB:.1f} GB of memory is available, less than "
            f"the {minimum_available_memory_in_GB:.1f} GB asked for with "
            "--minimum-available-memory-in-GB."
        )


# TODO: docstring (no description yet).
def generate_derived_quantity_function(
    jax_likelihood: JAXLikelihood,
) -> Callable[[Float[Array, " parameter"]], Float[Array, " derived_quantity"]]:
    def calculate_derived_quantities(
        physical_parameters: Float[Array, " parameter"],
    ) -> Float[Array, " derived_quantity"]:
        _, effective_temperature, C_to_O_ratio, metallicity = (
            jax_likelihood.custom_model_metrics_function(physical_parameters)
        )
        derived_quantities: Float[Array, " derived_quantity"] = jnp.stack(
            [effective_temperature, C_to_O_ratio, metallicity]
        )

        return derived_quantities

    return calculate_derived_quantities


# TODO: docstring (no description yet).
def compile_fixed_parameters(
    jax_likelihood: JAXLikelihood,
    starting_parameters: Float[np.ndarray, " parameter"],
    requested_fixed_parameter_names: Sequence[str],
) -> tuple[list[str], dict[str, float]]:
    # Fix any error inflation parameters since the chi-squared metric
    # doesn't account for this. We just want the optimal goodness of fit, which
    # may never reach a reduced chi-squared statistic of 1.
    fixed_parameter_names: list[str] = [
        parameter_name
        for parameter_name in ERROR_INFLATION_PARAMETER_NAMES
        if parameter_name in jax_likelihood.names
    ] + list(requested_fixed_parameter_names)

    fixed_parameter_values_by_name: dict[str, float] = {
        parameter_name: float(starting_value)
        for parameter_name, starting_value in zip(
            jax_likelihood.names, starting_parameters
        )
        if parameter_name in requested_fixed_parameter_names
    }

    return fixed_parameter_names, fixed_parameter_values_by_name


# TODO: docstring (no description yet).
def minimize_chi_squared_for_case(
    case_directory: Path,
    starting_parameters_filepath: Path | None = None,
    maximum_function_evaluations: int = 200,
    include_normal_priors: bool = True,
    jacobian_batch_size: int = 1,
    skip_optimization: bool = False,
    requested_fixed_parameter_names: Sequence[str] = (),
) -> tuple[dict, str]:
    case_specification: CaseSpecification = load_case_specification(
        case_directory / CASE_SPECIFICATION_FILENAME
    )
    jax_likelihood, save_name = build_jax_likelihood_from_case(
        case_directory,
        case_specification,
        find_model_inputs_filepath(case_directory),
    )

    starting_parameters: Float[np.ndarray, " parameter"] = (
        load_starting_parameters(starting_parameters_filepath, jax_likelihood)
        if starting_parameters_filepath is not None
        else jax_likelihood.initial_values
    )

    fixed_parameter_names, fixed_parameter_values_by_name = compile_fixed_parameters(
        jax_likelihood, starting_parameters, requested_fixed_parameter_names
    )

    start_time: float = time.time()
    least_squares_problem: LeastSquaresProblem = LeastSquaresProblem(
        parameter_specifications=jax_likelihood.parameter_specifications,
        flux_function=jax_likelihood.flux_function,
        data_fluxes=jax_likelihood.data_fluxes,
        data_errors=jax_likelihood.data_errors,
        fixed_parameter_names=fixed_parameter_names,
        fixed_parameter_values_by_name=fixed_parameter_values_by_name,
        include_normal_priors=include_normal_priors,
        derived_quantity_function=generate_derived_quantity_function(jax_likelihood),
        derived_quantity_names=DERIVED_QUANTITY_NAMES,
        jacobian_batch_size=jacobian_batch_size,
    )
    print(f"  Init (JIT warmup): {time.time() - start_time:.2f}s")

    best_parameters_filepath: Path = (
        case_directory / f"{save_name}_chi_squared_minimum_best_parameters.json"
    )

    if skip_optimization:
        summary: dict = least_squares_problem.build_fit_summary(starting_parameters)
        summary["message"] = "Evaluated at the starting parameters, not optimized."
    else:
        start_time: float = time.time()
        optimization_result = least_squares_problem.minimize_chi_squared(
            start_physical_parameters=starting_parameters,
            max_nfev=maximum_function_evaluations,
            verbose=2,
            best_parameters_filepath=best_parameters_filepath,
        )
        optimization_time_in_seconds: float = time.time() - start_time

        summary: dict = least_squares_problem.build_optimization_summary(
            optimization_result
        )
        summary["starting_parameters"] = dict(
            zip(jax_likelihood.names, map(float, starting_parameters))
        )
        summary["optimization_time_in_seconds"] = optimization_time_in_seconds
        print(f"Best parameters so far were kept in {best_parameters_filepath}")
        print(
            f"\n{summary['message']} after {optimization_time_in_seconds:.0f} s "
            f"({summary['nfev']} evaluations)"
        )
    summary["case_directory"] = str(case_directory)

    return summary, save_name


# TODO: docstring (no description yet).
def print_chi_squared_minimum_summary(summary: dict) -> None:
    covariance_variants: dict[str, dict] = summary["covariance_variants"]
    print(
        f"chi-squared {summary['data_chi_squared']:.2f} "
        f"for {summary['number_of_data_points']} points "
        f"(reduced {summary['reduced_data_chi_squared']:.3f})"
    )
    print(f"At bounds: {summary['parameters_at_bounds']}")
    print(
        "Best fit and standard errors: "
        + ", ".join(
            f"{variant_name} (condition number "
            f"{covariance_variant['condition_number']:.3g})"
            for variant_name, covariance_variant in covariance_variants.items()
        )
    )
    for parameter_name in summary["fitted_parameter_names"]:
        best_fit_value: float = summary["best_parameters"][parameter_name]
        standard_errors: list[float] = [
            covariance_variant["standard_errors"][parameter_name]
            for covariance_variant in covariance_variants.values()
        ]
        print(
            f"  {parameter_name:45s} {best_fit_value:12.5g} "
            + " ".join(f"{standard_error:10.3g}" for standard_error in standard_errors)
        )
    for derived_quantity_name, derived_quantity in summary[
        "derived_quantities"
    ].items():
        standard_errors: list[float] = [
            covariance_variant["derived_quantity_standard_errors"][
                derived_quantity_name
            ]
            for covariance_variant in covariance_variants.values()
        ]
        print(
            f"  {derived_quantity_name:45s} {derived_quantity:12.5g} "
            + " ".join(f"{standard_error:10.3g}" for standard_error in standard_errors)
        )


if __name__ == "__main__":
    argument_parser: argparse.ArgumentParser = argparse.ArgumentParser()
    argument_parser.add_argument("case_directory", type=Path)
    argument_parser.add_argument("--starting-parameters-filepath", type=Path)
    argument_parser.add_argument("--output-filepath", type=Path)
    argument_parser.add_argument(
        "--maximum-function-evaluations", type=int, default=200
    )
    argument_parser.add_argument("--without-normal-priors", action="store_true")
    argument_parser.add_argument("--jacobian-batch-size", type=int, default=1)
    argument_parser.add_argument("--skip-optimization", action="store_true")
    argument_parser.add_argument(
        "--fixed-parameter-names", nargs="+", default=[], metavar="NAME"
    )
    argument_parser.add_argument(
        "--minimum-available-memory-in-GB", type=float, default=35.0
    )
    arguments: argparse.Namespace = argument_parser.parse_args()

    check_available_memory(arguments.minimum_available_memory_in_GB)

    case_directory: Path = arguments.case_directory.resolve()
    summary, save_name = minimize_chi_squared_for_case(
        case_directory,
        starting_parameters_filepath=arguments.starting_parameters_filepath,
        maximum_function_evaluations=arguments.maximum_function_evaluations,
        include_normal_priors=not arguments.without_normal_priors,
        jacobian_batch_size=arguments.jacobian_batch_size,
        skip_optimization=arguments.skip_optimization,
        requested_fixed_parameter_names=arguments.fixed_parameter_names,
    )

    print_chi_squared_minimum_summary(summary)

    output_filepath: Path = (
        arguments.output_filepath
        if arguments.output_filepath is not None
        else case_directory / f"{save_name}_chi_squared_minimum.json"
    )
    output_filepath.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {output_filepath}")
