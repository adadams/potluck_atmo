import gc
from collections.abc import Callable
from pathlib import Path

import numpy as np
import xarray as xr
from jaxtyping import Float, Shaped
from nautilus import Prior, Sampler

from potluck.common.basic_types import DataArrayWithDimensions, DatasetWithDimensions
from potluck.common.constants_and_conversions import JUPITER_RADIUS_IN_CM
from potluck.inference.retrieval.likelihood_jax import JAXLikelihood

FAILED_LIKELIHOOD_RESULT: tuple[float, float, float, float] = (-1e30, -1.0, -99.0, 0.0)

DEFAULT_BLOBS_DTYPE: list[tuple] = [
    ("c_to_o", float),
    ("metallicity", float),
    ("Teff", float),
]

WORKER_LIKELIHOOD_FUNCTION: Callable | None = None


def register_worker_likelihood(likelihood_function: Callable) -> None:
    global WORKER_LIKELIHOOD_FUNCTION

    WORKER_LIKELIHOOD_FUNCTION = likelihood_function


def pooled_likelihood_fn(parameter_values_by_name: dict):
    if WORKER_LIKELIHOOD_FUNCTION is None:
        raise RuntimeError(
            "No worker likelihood registered. Pass a worker_initializer that "
            "calls register_worker_likelihood() to run_jax_nautilus_retrieval."
        )

    return WORKER_LIKELIHOOD_FUNCTION(**parameter_values_by_name)


def make_nautilus_likelihood(
    jax_likelihood: JAXLikelihood,
    lower_bounds: Float[np.ndarray, " parameter"],
    upper_bounds: Float[np.ndarray, " parameter"],
) -> Callable:
    parameter_names: list[str] = jax_likelihood.names

    def likelihood_function(**parameter_values) -> tuple[float, float, float, float]:
        physical_parameters: Float[np.ndarray, " parameter"] = np.array(
            [parameter_values[parameter_name] for parameter_name in parameter_names],
            dtype=float,
        )

        try:
            log_likelihood, effective_temperature, C_to_O_ratio, metallicity = (
                jax_likelihood.evaluate_log_likelihood_with_blobs(physical_parameters)
            )
        except Exception as model_failure:
            print(
                f"  MODEL_FAILURE: {type(model_failure).__name__}: {model_failure}",
                flush=True,
            )
            return FAILED_LIKELIHOOD_RESULT

        if not np.isfinite(log_likelihood):
            return FAILED_LIKELIHOOD_RESULT

        del physical_parameters
        gc.collect()

        return log_likelihood, C_to_O_ratio, metallicity, effective_temperature

    return likelihood_function


def compile_results_dataset(
    sampled_points: dict[str, Float[np.ndarray, " sample"]],
    log_weights: Float[np.ndarray, " sample"],
    log_likelihoods: Float[np.ndarray, " sample"],
    blobs: Shaped[np.ndarray, " sample"],
    evidence: float,
    n_live: int,
    n_networks: int,
) -> DatasetWithDimensions[" sample"]:
    number_of_samples: int = len(log_likelihoods)

    sample_coordinate: DataArrayWithDimensions[" sample"] = xr.DataArray(
        data=np.arange(number_of_samples), dims=("sample",), name="sample"
    )

    sampled_points_formatted: dict = {
        parameter_name: {"dims": ("sample",), "data": samples, "name": parameter_name}
        for parameter_name, samples in sampled_points.items()
    }

    blobs_formatted: dict = {
        blob_name: {"dims": ("sample",), "data": blobs[blob_name], "name": blob_name}
        for blob_name in blobs.dtype.names
    }

    log_likelihood_dataarray: DataArrayWithDimensions[" sample"] = xr.DataArray(
        data=log_likelihoods,
        dims=("sample",),
        coords={"sample": sample_coordinate},
        name="log_likelihood",
    )

    log_weight_dataarray: DataArrayWithDimensions[" sample"] = xr.DataArray(
        data=log_weights,
        dims=("sample",),
        coords={"sample": sample_coordinate},
        name="log_weight",
    )

    sample_dataset: DatasetWithDimensions[" sample"] = xr.Dataset.from_dict(
        {
            "data_vars": sampled_points_formatted,
            "coords": {"sample": sample_coordinate.to_dict()},
            "dims": {"sample": "sample"},
            "attrs": {
                "evidence": evidence,
                "jupiter_radius_in_cm": JUPITER_RADIUS_IN_CM,
                "n_live": n_live,
                "n_networks": n_networks,
            },
        }
    )

    blobs_dataset: DatasetWithDimensions[" sample"] = xr.Dataset.from_dict(
        {
            "data_vars": blobs_formatted,
            "coords": {"sample": sample_coordinate.to_dict()},
            "dims": {"sample": "sample"},
            "attrs": {"evidence": evidence},
        }
    )

    results_dataset: DatasetWithDimensions[" sample"] = xr.merge(
        [sample_dataset, blobs_dataset, log_likelihood_dataarray, log_weight_dataarray]
    )

    return results_dataset


def run_jax_nautilus_retrieval(
    jax_likelihood: JAXLikelihood,
    prior: Prior,
    save_name: str,
    output_dir: Path,
    n_live: int = 1000,
    n_networks: int = 20,
    resume: bool = True,
    discard_exploration: bool = False,
    blobs_dtype: list[tuple] | None = None,
    worker_initializer: Callable | None = None,
    worker_initargs: tuple = (),
) -> tuple[DatasetWithDimensions[" sample"], float]:
    if blobs_dtype is None:
        blobs_dtype: list[tuple] = DEFAULT_BLOBS_DTYPE

    register_worker_likelihood(
        make_nautilus_likelihood(
            jax_likelihood=jax_likelihood,
            lower_bounds=jax_likelihood.lower_bounds,
            upper_bounds=jax_likelihood.upper_bounds,
        )
    )

    checkpoint_filepath: str = str(output_dir / f"{save_name}_nautilus.hdf5")

    print(f"\nStarting Nautilus retrieval: {save_name}")
    print(f"  {n_live=}, {n_networks=}, {resume=}, {discard_exploration=}")
    print(f"  {checkpoint_filepath=}")
    print(
        f"  {jax_likelihood.number_of_parameters=}, {jax_likelihood.number_of_data_points=}\n"
    )

    from mpi4py.futures import MPIPoolExecutor

    executor_keyword_arguments: dict = (
        {"initializer": worker_initializer, "initargs": worker_initargs}
        if worker_initializer is not None
        else {}
    )

    with MPIPoolExecutor(**executor_keyword_arguments) as pool:
        sampler: Sampler = Sampler(
            prior,
            pooled_likelihood_fn,
            n_live=n_live,
            n_networks=n_networks,
            pool=pool,
            filepath=checkpoint_filepath,
            blobs_dtype=blobs_dtype,
            resume=resume,
        )

        if resume and discard_exploration:
            sampler.discard_exploration = True

        sampler.run(verbose=True, discard_exploration=discard_exploration)

        sampled_points, log_weights, log_likelihoods, blobs = sampler.posterior(
            return_blobs=True, return_as_dict=True
        )
        evidence: float = float(sampler.log_z)

    print(f"\nSaving results: log_z = {evidence:.4f}, {len(log_likelihoods)} samples")

    results_dataset: DatasetWithDimensions[" sample"] = compile_results_dataset(
        sampled_points,
        log_weights,
        log_likelihoods,
        blobs,
        evidence,
        n_live,
        n_networks,
    )

    results_filepath: Path = output_dir / f"{save_name}_results.nc"
    results_dataset.to_netcdf(results_filepath)
    print(f"  Saved to {results_filepath}")

    return results_dataset, evidence
