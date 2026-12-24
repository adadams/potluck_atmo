import argparse
from pathlib import Path

import numpy as np
from jaxtyping import Float, Shaped
from nautilus import Prior, Sampler

from potluck.common.basic_types import DatasetWithDimensions
from potluck.inference.retrieval.case_reference_model import (
    ModelInputs,
    find_model_inputs_filepath,
    load_model_inputs,
)
from potluck.inference.retrieval.case_setup_jax import (
    build_parameter_specifications,
    build_prior_from_parameter_specifications,
)
from potluck.inference.retrieval.case_specification import (
    CASE_SPECIFICATION_FILENAME,
    CaseSpecification,
    load_case_specification,
)
from potluck.inference.retrieval.nautilus_retrieval_jax import (
    DEFAULT_BLOBS_DTYPE,
    compile_results_dataset,
)

#   python -m potluck.inference.retrieval.compile_results_from_nautilus_checkpoint CASE_DIRECTORY \
#       CHECKPOINT.hdf5 [--output-filepath FILE.nc]


def refuse_likelihood_evaluation(parameter_values_by_name: dict) -> float:
    raise ValueError("The checkpoint is only read, so no likelihood is evaluated.")


# TODO: docstring (no description yet).
def compile_results_dataset_from_nautilus_checkpoint(
    case_directory: Path, checkpoint_filepath: Path
) -> DatasetWithDimensions[" sample"]:
    case_specification: CaseSpecification = load_case_specification(
        case_directory / CASE_SPECIFICATION_FILENAME
    )

    _, all_parameter_specifications = build_parameter_specifications(case_specification)
    prior: Prior = build_prior_from_parameter_specifications(
        all_parameter_specifications
    )

    # Nautilus checks the prior and settings against the checkpoint when it resumes,
    # so these must match the run that wrote it.
    sampler: Sampler = Sampler(
        prior,
        refuse_likelihood_evaluation,
        n_live=case_specification.sampler.n_live,
        n_networks=case_specification.sampler.n_networks,
        filepath=str(checkpoint_filepath),
        blobs_dtype=DEFAULT_BLOBS_DTYPE,
        resume=True,
    )

    sampled_points, log_weights, log_likelihoods, blobs = sampler.posterior(
        return_blobs=True, return_as_dict=True
    )
    sampled_points: dict[str, Float[np.ndarray, " sample"]]
    log_weights: Float[np.ndarray, " sample"]
    log_likelihoods: Float[np.ndarray, " sample"]
    blobs: Shaped[np.ndarray, " sample"]

    evidence: float = float(sampler.log_z)

    # adding attributes to make it clear this is constituted from a checkpoint
    # rather than from a run that has met its stopping condition
    results_dataset: DatasetWithDimensions[" sample"] = compile_results_dataset(
        sampled_points,
        log_weights,
        log_likelihoods,
        blobs,
        evidence,
        case_specification.sampler.n_live,
        case_specification.sampler.n_networks,
    ).assign_attrs(
        checkpoint_filename=checkpoint_filepath.name,
        checkpoint_explored=int(sampler.explored),
        checkpoint_number_of_bounds=len(sampler.bounds),
        checkpoint_number_of_likelihood_calls=int(sampler.n_like),
        checkpoint_effective_sample_size=float(sampler.n_eff),
        checkpoint_live_evidence_fraction=float(sampler.f_live),
    )

    return results_dataset


if __name__ == "__main__":
    argument_parser: argparse.ArgumentParser = argparse.ArgumentParser()
    argument_parser.add_argument("case_directory", type=Path)
    argument_parser.add_argument("checkpoint_filepath", type=Path)
    argument_parser.add_argument("--output-filepath", type=Path)
    arguments: argparse.Namespace = argument_parser.parse_args()

    results_dataset: DatasetWithDimensions[" sample"] = (
        compile_results_dataset_from_nautilus_checkpoint(
            arguments.case_directory, arguments.checkpoint_filepath
        )
    )

    model_inputs: ModelInputs = load_model_inputs(
        find_model_inputs_filepath(arguments.case_directory)
    )
    save_name: str = (
        f"{model_inputs.metadata['model_ID']}_{model_inputs.metadata['run_date']}"
    )

    output_filepath: Path = (
        arguments.output_filepath
        or arguments.case_directory / f"{save_name}_results.nc"
    )
    results_dataset.to_netcdf(output_filepath)

    print(
        f"{results_dataset.sizes['sample']} samples, "
        f"log Z = {results_dataset.attrs['evidence']:.2f}, "
        f"{results_dataset.attrs['checkpoint_number_of_bounds']} bounds, "
        f"N_eff = {results_dataset.attrs['checkpoint_effective_sample_size']:.0f}, "
        f"f_live = {results_dataset.attrs['checkpoint_live_evidence_fraction']:.3f}"
    )
    print(f"Saved {output_filepath}.")
