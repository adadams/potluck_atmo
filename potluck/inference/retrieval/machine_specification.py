from pathlib import Path

import msgspec


class MachineSpecification(msgspec.Struct, kw_only=True):
    gas_opacity_catalog_directory: str
    case_directory_base: str
    scratch_directory_base: str
    slurm_account: str
    slurm_partition: str
    environment_setup: str
    mail_user: str | None = None
    line_list_directory: str | None = None
    crosssection_directory: str | None = None


class MachineCollection(msgspec.Struct, kw_only=True):
    machines: dict[str, MachineSpecification]


def load_machine_specification(
    machines_filepath: Path, machine_name: str
) -> MachineSpecification:
    machine_collection: MachineCollection = msgspec.toml.decode(
        machines_filepath.read_bytes(), type=MachineCollection
    )

    if machine_name not in machine_collection.machines:
        raise ValueError(
            f"Machine {machine_name!r} is not in {machines_filepath}; it has "
            f"{sorted(machine_collection.machines)}."
        )

    machine_specification: MachineSpecification = machine_collection.machines[
        machine_name
    ]

    return machine_specification
