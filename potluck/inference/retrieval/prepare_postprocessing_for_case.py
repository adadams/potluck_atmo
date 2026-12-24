import argparse
from pathlib import Path

import msgspec
import xarray as xr

from potluck.common.basic_types import DatasetWithDimensions
from potluck.inference.retrieval.case_reference_model import (
    ModelInputs,
    find_model_inputs_filepath,
    load_model_inputs,
)
from potluck.inference.retrieval.case_setup_jax import (
    ERROR_INFLATION_PARAMETER_NAMES,
    FLUX_CALIBRATION_PARAMETER_NAME_TEMPLATES_BY_FORM,
    find_flux_calibration_form,
)
from potluck.inference.retrieval.case_specification import (
    CASE_SPECIFICATION_FILENAME,
    CaseSpecification,
    load_case_specification,
)
from potluck.inference.retrieval.postprocessing import (
    build_model_inputs_from_sample,
    reconstitute_temperature_nodes_in_results,
    select_maximum_likelihood_sample,
)
from potluck.physics.temperature.models import TemperatureBounds

# Prepares a case's nested-sampling results (<prefix>_results.nc) for postprocess.py
# and potluck.plotting.plot_case_results, for any case written by
# potluck.inference.retrieval.generate_case_directory. It writes the results, the
# maximum-likelihood sample, its xarray model inputs and calibration factors, and the
# results with the scaled temperatures replaced by the node temperatures:
#   python -m potluck.inference.retrieval.prepare_postprocessing_for_case CASE_DIRECTORY


# TODO: docstring
def list_calibration_parameter_names(
    case_specification: CaseSpecification,
) -> list[str]:
    flux_calibration_parameter_names: list[str] = [
        parameter_name_template.format(spectral_group=spectral_group)
        for spectral_group in case_specification.data.flux_calibration_spectral_groups
        for parameter_name_template in (
            FLUX_CALIBRATION_PARAMETER_NAME_TEMPLATES_BY_FORM[
                find_flux_calibration_form(case_specification, spectral_group)
            ]
        )
    ]

    calibration_parameter_names: list[str] = [
        *flux_calibration_parameter_names,
        *(
            ERROR_INFLATION_PARAMETER_NAMES
            if case_specification.data.include_error_inflation
            else ()
        ),
    ]

    return calibration_parameter_names


# TODO: docstring
def prepare_postprocessing_for_case(case_directory: Path) -> None:
    case_specification: CaseSpecification = load_case_specification(
        case_directory / CASE_SPECIFICATION_FILENAME
    )
    results_prefix: str = f"{case_specification.model_ID}_{case_specification.run_date}"

    reference_model_inputs: ModelInputs = load_model_inputs(
        find_model_inputs_filepath(case_directory)
    )
    temperature_bounds: TemperatureBounds = (
        reference_model_inputs.temperature_profile.model_inputs
    )

    results: DatasetWithDimensions[" sample"] = xr.open_dataset(
        case_directory / f"{results_prefix}_results.nc"
    )
    maximum_likelihood_results: DatasetWithDimensions[""] = (
        select_maximum_likelihood_sample(results)
    )
    maximum_likelihood_results.to_netcdf(
        case_directory / f"{results_prefix}_MLE_results.nc"
    )

    maximum_likelihood_parameter_values: dict[str, float] = {
        variable_name: float(variable_value)
        for variable_name, variable_value in maximum_likelihood_results.items()
    }

    maximum_likelihood_model_inputs: ModelInputs = build_model_inputs_from_sample(
        reference_model_inputs,
        maximum_likelihood_parameter_values,
        case_specification,
    )
    model_inputs_filepath: Path = case_directory / f"{results_prefix}_MLE_inputs.toml"
    model_inputs_filepath.write_bytes(
        msgspec.toml.encode(maximum_likelihood_model_inputs)
    )
    print(f"Wrote {model_inputs_filepath}")

    calibration_factors: dict[str, float] = {
        parameter_name: maximum_likelihood_parameter_values[parameter_name]
        for parameter_name in list_calibration_parameter_names(case_specification)
    }
    calibration_factors_filepath: Path = (
        case_directory / f"{results_prefix}_MLE_calibration_factors.toml"
    )
    calibration_factors_filepath.write_bytes(msgspec.toml.encode(calibration_factors))
    print(f"Wrote {calibration_factors_filepath}")

    for results_to_reconstitute, filename_suffix in (
        (results, "reconstituted_results"),
        (maximum_likelihood_results, "MLE_reconstituted_results"),
    ):
        reconstituted_results: DatasetWithDimensions["*shape"] = (
            reconstitute_temperature_nodes_in_results(
                results_to_reconstitute,
                case_specification,
                temperature_bounds.lower_temperature_bound,
                temperature_bounds.upper_temperature_bound,
            )
        )
        reconstituted_results_filepath: Path = (
            case_directory / f"{results_prefix}_{filename_suffix}.nc"
        )
        reconstituted_results.to_netcdf(reconstituted_results_filepath)
        print(f"Wrote {reconstituted_results_filepath}")


if __name__ == "__main__":
    argument_parser = argparse.ArgumentParser(
        description="Write a case's maximum-likelihood model inputs and its "
        "reconstituted results from its nested-sampling results."
    )
    argument_parser.add_argument("case_directory", type=Path)
    arguments = argument_parser.parse_args()

    prepare_postprocessing_for_case(arguments.case_directory)
