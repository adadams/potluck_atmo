import argparse
import re
import shutil
from pathlib import Path

import msgspec

from potluck.inference.retrieval.case_specification import (
    CASE_SPECIFICATION_FILENAME,
    CaseSpecification,
    CloudSpecification,
    ReferenceModelSpecification,
    load_case_specifications,
    save_case_specification,
)
from potluck.inference.retrieval.machine_specification import (
    MachineSpecification,
    load_machine_specification,
)

CLOUD_TABLE_TEMPLATE: str = """\
[cloud_chemistry.@CLOUD_SPECIES@] # build_uniform_slab_cloud_chemistry
uniform_log_mixing_ratio = -18.00
cloud_top_log10_pressure = 5.00
cloud_log10_thickness = 1.00
pressure_units = "barye"
mean_particle_radius = 1.70e-4
log10_particle_distribution_standard_deviation = 0.1
radius_units = "cm"
areal_filling_fraction = @AREAL_FILLING_FRACTION@

"""

MODEL_INPUTS_TEMPLATE: str = """\
[metadata]
model_ID = "@MODEL_ID@"
run_date = "@RUN_DATE@"

[fundamental_parameters] # build_default_fundamental_parameters
planet_radius = @PLANET_RADIUS@
radius_units = "Jupiter_radii"
log10_planet_gravity = @LOG10_PLANET_GRAVITY@
gravity_units = "cm/s^2"

[pressure_profile] # build_pressure_profile_from_log_pressures
shallowest_log10_pressure = @SHALLOWEST_LOG10_PRESSURE@
deepest_log10_pressure = @DEEPEST_LOG10_PRESSURE@
units = "bar"
number_of_levels = @NUMBER_OF_LEVELS@

[temperature_profile] # build_temperature_profile -> generate_piette_model
[temperature_profile.model_inputs] # build_temperature_profile -> generate_piette_model -> TemperatureBounds
lower_temperature_bound = @LOWER_TEMPERATURE_BOUND@
upper_temperature_bound = @UPPER_TEMPERATURE_BOUND@

[temperature_profile.model_parameters] # build_temperature_profile -> generate_piette_model -> PietteTemperatureModelParameters
@TEMPERATURE_PARAMETERS@
[gas_chemistry] # build_uniform_gas_chemistry
filler_species  =   "@FILLER_SPECIES@"

[gas_chemistry.uniform_log_mixing_ratios]
@GAS_MIXING_RATIOS@
@CLOUD_TABLES@[observable_inputs]
distance_to_system = @DISTANCE_TO_SYSTEM@
distance_units = "parsecs"
stellar_radius = @STELLAR_RADIUS@
radius_units = "Solar_radii"

[reference_data]
gas_crosssection_catalog_filepath = "@GAS_OPACITY_CATALOG@"
reference_wavelength_filename = "@DATA_FILE@"
@CLOUD_CATALOG_LINE@"""


BUILD_MODEL_TEMPLATE: str = """\
# Reference model for @CASE_NAME@, written by potluck.inference.retrieval.generate_case_directory.
from pathlib import Path
import xarray as xr

from potluck.inference.retrieval.case_reference_model import ModelInputs
from potluck.inference.retrieval.case_reference_model import (
    build_model_from_inputs as build_case_model_from_inputs,
)
from potluck.inference.retrieval.case_reference_model import (
    evaluate_emission_spectrum as evaluate_case_emission_spectrum,
)
from potluck.inference.retrieval.case_reference_model import load_gas_opacity_catalog
from potluck.inference.retrieval.case_specification import (
    CASE_SPECIFICATION_FILENAME,
    CaseSpecification,
    load_case_specification,
)

case_directory: Path = Path(__file__).resolve().parent

case_specification: CaseSpecification = load_case_specification(
    case_directory / CASE_SPECIFICATION_FILENAME
)


def load_gas_opacity_catalog_for_case() -> xr.Dataset:
    return load_gas_opacity_catalog(case_specification)


def build_model_from_inputs(
    inputs_from_file: ModelInputs,
    gas_crosssection_catalog: xr.Dataset | None = None,
) -> xr.DataTree:
    return build_case_model_from_inputs(
        inputs_from_file, case_directory, case_specification, gas_crosssection_catalog
    )


def evaluate_emission_spectrum(
    inputs_from_toml_file: ModelInputs, resampling_FWHM_fraction: float | None = None
) -> xr.DataArray:
    return evaluate_case_emission_spectrum(
        inputs_from_toml_file,
        case_directory,
        case_specification,
        resampling_FWHM_fraction,
    )


_load_gas_opacity_catalog = load_gas_opacity_catalog_for_case
"""

RUN_SCRIPT_TEMPLATE: str = """\
# JAX Nautilus retrieval for @CASE_NAME@, written by
# potluck.inference.retrieval.generate_case_directory. @DESCRIPTION@
import os
import random
import time
from pathlib import Path

worker_rank: int = int(os.environ.get("SLURM_PROCID", 0))
if worker_rank > 0:
    time.sleep(random.uniform(1, 60))

os.environ["OMP_NUM_THREADS"] = "1"

import jax

jax.config.update("jax_enable_x64", True)

from nautilus import Prior

from potluck.inference.retrieval.case_setup_jax import (
    build_jax_likelihood_from_case,
    build_parameter_specifications,
    build_prior_from_parameter_specifications,
    initialize_worker_likelihood,
    run_jax_retrieval_from_case,
)
from potluck.inference.retrieval.case_specification import (
    CASE_SPECIFICATION_FILENAME,
    CaseSpecification,
    load_case_specification,
)
from potluck.inference.retrieval.likelihood_jax import JAXLikelihood

case_directory: Path = Path(__file__).resolve().parent

case_specification: CaseSpecification = load_case_specification(
    case_directory / CASE_SPECIFICATION_FILENAME
)

DATA_FILE: str = case_specification.data.data_filename
TOML_FILE: str = "@MODEL_INPUTS_FILENAME@"


def build_jax_likelihood() -> tuple[JAXLikelihood, str]:
    return build_jax_likelihood_from_case(
        case_directory, case_specification, case_directory / TOML_FILE
    )


def build_prior() -> Prior:
    _, all_parameter_specifications = build_parameter_specifications(case_specification)

    return build_prior_from_parameter_specifications(all_parameter_specifications)


def initialize_worker() -> None:
    initialize_worker_likelihood(build_jax_likelihood)


if __name__ == "__main__":
    run_jax_retrieval_from_case(
        case_directory, case_specification, build_jax_likelihood, initialize_worker
    )
"""

SUBMIT_SCRIPT_TEMPLATE: str = """\
#!/bin/bash

# @CASE_NAME@ (written by potluck.inference.retrieval.generate_case_directory)

#SBATCH --job-name=potluck_@SHORT_NAME@
#SBATCH --account=@ACCOUNT@
#SBATCH --partition=@PARTITION@
#SBATCH --nodes=@NODES@
#SBATCH --ntasks-per-node=@TASKS_PER_NODE@
#SBATCH --cpus-per-task=1
#SBATCH --mem=@MEMORY@
#SBATCH --time=@TIME_LIMIT@
#SBATCH --output=@SCRATCH@/joblogs/slurm-%j-@SHORT_NAME@.out
@MAIL_LINES@
if [ -n "$SLURM_JOB_NODELIST" ]; then echo $SLURM_JOB_NODELIST; fi
if [ -n "$SLURM_SUBMIT_DIR" ]; then cd $SLURM_SUBMIT_DIR; fi

@ENVIRONMENT_SETUP@
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export JAX_PLATFORM_NAME=cpu
export JAX_ENABLE_X64=True
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_ALLOCATOR=platform
export XLA_FLAGS=--xla_force_host_platform_device_count=1


export RETRIEVAL_OUTDIR=@SCRATCH@/retrieval_@SHORT_NAME@
mkdir -p "$RETRIEVAL_OUTDIR"

echo running $(which python) ...
cd @CASE_DIRECTORY_ON_CLUSTER@
LOCAL_LOG=/tmp/jax_@SHORT_NAME@_${SLURM_JOB_ID}.log
srun python -m mpi4py.futures @RUN_SCRIPT_FILENAME@ 2>&1 | tee "$LOCAL_LOG"
rc=${PIPESTATUS[0]}
echo "=== srun exited rc=$rc ==="
for f in /tmp/jax_@SHORT_NAME@_crash_*.txt /tmp/jax_@SHORT_NAME@_fault_*.log; do
  if [ -f "$f" ] && [ -s "$f" ]; then echo "----- $f -----"; cat "$f"; fi
done
exit $rc
"""


def fill_template(template: str, replacements: dict[str, str]) -> str:
    filled_template: str = template

    for placeholder, replacement in replacements.items():
        filled_template: str = filled_template.replace(f"@{placeholder}@", replacement)

    unfilled_placeholders: list[str] = re.findall(r"@[A-Z_]+@", filled_template)
    if unfilled_placeholders:
        raise ValueError(f"Unfilled template placeholders: {unfilled_placeholders}")

    return filled_template


def make_short_case_name(case_specification: CaseSpecification) -> str:
    return case_specification.name.removeprefix("case_")


def write_cloud_tables(cloud_specifications: list[CloudSpecification]) -> str:
    cloud_tables: str = "".join(
        fill_template(
            CLOUD_TABLE_TEMPLATE,
            {
                "CLOUD_SPECIES": cloud_specification.species,
                "AREAL_FILLING_FRACTION": repr(
                    cloud_specification.reference_areal_filling_fraction
                ),
            },
        )
        for cloud_specification in cloud_specifications
    )

    return cloud_tables


def write_model_inputs(case_specification: CaseSpecification) -> str:
    if case_specification.reference_model is None:
        raise ValueError(
            f"Case {case_specification.name!r} needs a reference_model table to write "
            "its model inputs."
        )

    reference_model: ReferenceModelSpecification = case_specification.reference_model

    reference_log_mixing_ratios: dict[str, float] = {
        gas_species: reference_model.log_mixing_ratios.get(
            gas_species, reference_model.default_log_mixing_ratio
        )
        for gas_species in case_specification.atmosphere.gas_species
    }

    gas_mixing_ratio_lines: str = "\n".join(
        f'"{gas_species}"'.ljust(8) + f"=   {log_mixing_ratio:.2f}"
        for gas_species, log_mixing_ratio in reference_log_mixing_ratios.items()
    )

    temperature_parameter_lines: str = "".join(
        f"{parameter_name} = {parameter_value!r}\n"
        for parameter_name, parameter_value in (
            reference_model.temperature_parameters.items()
        )
    )

    model_inputs: str = fill_template(
        MODEL_INPUTS_TEMPLATE,
        {
            "MODEL_ID": case_specification.model_ID,
            "RUN_DATE": case_specification.run_date,
            "PLANET_RADIUS": repr(reference_model.planet_radius_in_jupiter_radii),
            "LOG10_PLANET_GRAVITY": repr(reference_model.log10_planet_gravity),
            "SHALLOWEST_LOG10_PRESSURE": repr(
                reference_model.shallowest_log10_pressure_in_bar
            ),
            "DEEPEST_LOG10_PRESSURE": repr(
                reference_model.deepest_log10_pressure_in_bar
            ),
            "NUMBER_OF_LEVELS": str(reference_model.number_of_levels),
            "LOWER_TEMPERATURE_BOUND": repr(
                reference_model.lower_temperature_bound_in_K
            ),
            "UPPER_TEMPERATURE_BOUND": repr(
                reference_model.upper_temperature_bound_in_K
            ),
            "TEMPERATURE_PARAMETERS": temperature_parameter_lines,
            "DISTANCE_TO_SYSTEM": repr(reference_model.distance_to_system_in_parsecs),
            "STELLAR_RADIUS": repr(reference_model.stellar_radius_in_solar_radii),
            "FILLER_SPECIES": case_specification.atmosphere.filler_species,
            "GAS_MIXING_RATIOS": gas_mixing_ratio_lines + "\n",
            "CLOUD_TABLES": write_cloud_tables(case_specification.clouds),
            "GAS_OPACITY_CATALOG": case_specification.data.gas_opacity_catalog_filename,
            "DATA_FILE": case_specification.data.data_filename,
            "CLOUD_CATALOG_LINE": (
                'cloud_opacity_catalog_filepath = "cloud_reference_data.nc"\n'
                if case_specification.clouds
                else ""
            ),
        },
    )

    return model_inputs


def generate_case_directory(
    case_specification: CaseSpecification,
    machine_specification: MachineSpecification,
    output_directory: Path,
    data_directory: Path,
) -> Path:
    if case_specification.pipeline != "jax":
        raise ValueError(
            f"Only the jax pipeline can be generated so far, not "
            f"{case_specification.pipeline!r}."
        )

    short_case_name: str = make_short_case_name(case_specification)
    case_directory: Path = output_directory / case_specification.name
    case_directory.mkdir(parents=True, exist_ok=True)

    model_inputs_filename: str = f"model_inputs_{short_case_name}.toml"
    run_script_filename: str = f"run_jax_retrieval_{short_case_name}.py"

    if case_specification.data.gas_opacity_catalog_directory is None:
        case_specification = msgspec.structs.replace(
            case_specification,
            data=msgspec.structs.replace(
                case_specification.data,
                gas_opacity_catalog_directory=(
                    machine_specification.gas_opacity_catalog_directory
                ),
            ),
        )

    save_case_specification(
        case_specification, case_directory / CASE_SPECIFICATION_FILENAME
    )

    (case_directory / model_inputs_filename).write_text(
        write_model_inputs(case_specification)
    )

    (case_directory / f"build_model_{short_case_name}.py").write_text(
        fill_template(BUILD_MODEL_TEMPLATE, {"CASE_NAME": case_specification.name})
    )

    (case_directory / run_script_filename).write_text(
        fill_template(
            RUN_SCRIPT_TEMPLATE,
            {
                "CASE_NAME": case_specification.name,
                "DESCRIPTION": case_specification.description,
                "MODEL_INPUTS_FILENAME": model_inputs_filename,
            },
        )
    )

    cluster = case_specification.cluster
    (case_directory / f"submit_jax_retrieval_{short_case_name}.sh").write_text(
        fill_template(
            SUBMIT_SCRIPT_TEMPLATE,
            {
                "CASE_NAME": case_specification.name,
                "SHORT_NAME": short_case_name,
                "ACCOUNT": machine_specification.slurm_account,
                "PARTITION": machine_specification.slurm_partition,
                "NODES": str(cluster.nodes),
                "TASKS_PER_NODE": str(cluster.tasks_per_node),
                "MEMORY": cluster.memory,
                "TIME_LIMIT": cluster.time_limit,
                "SCRATCH": machine_specification.scratch_directory_base,
                "MAIL_LINES": (
                    f"#SBATCH --mail-user={machine_specification.mail_user}\n"
                    "#SBATCH --mail-type=ALL\n"
                    if machine_specification.mail_user is not None
                    else ""
                ),
                "ENVIRONMENT_SETUP": machine_specification.environment_setup.strip(),
                "CASE_DIRECTORY_ON_CLUSTER": (
                    f"{machine_specification.case_directory_base}/"
                    f"{case_specification.name}"
                ),
                "RUN_SCRIPT_FILENAME": run_script_filename,
            },
        )
    )

    data_filepath: Path = data_directory / case_specification.data.data_filename
    if data_filepath.is_file():
        shutil.copy2(data_filepath, case_directory / data_filepath.name)
    else:
        print(f"Data file not found, so not copied: {data_filepath}")

    return case_directory


if __name__ == "__main__":
    argument_parser = argparse.ArgumentParser(
        description="Write retrieval case directories from case specifications."
    )
    argument_parser.add_argument("specification_filepath", type=Path)
    argument_parser.add_argument("--machines-file", type=Path, required=True)
    argument_parser.add_argument("--machine", required=True)
    argument_parser.add_argument("--output-directory", type=Path, required=True)
    argument_parser.add_argument(
        "--data-directory",
        type=Path,
        required=True,
        help="Where the data files named in the specifications are.",
    )
    arguments = argument_parser.parse_args()

    machine_specification: MachineSpecification = load_machine_specification(
        arguments.machines_file, arguments.machine
    )

    for case_specification in load_case_specifications(
        arguments.specification_filepath
    ):
        case_directory: Path = generate_case_directory(
            case_specification,
            machine_specification,
            arguments.output_directory,
            arguments.data_directory,
        )
        print(f"Wrote {case_directory}")
