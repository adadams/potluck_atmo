import argparse
from pathlib import Path
from typing import Final

import msgspec
import numpy as np
import xarray as xr

from potluck.common.basic_types import DataArrayWithDimensions, DatasetWithDimensions
from potluck.common.package_paths import (
    BUNDLED_CLOUD_OPACITY_CATALOG_FILEPATH,
    CLOUD_REFERENCE_DATA_DIRECTORY,
)

# Converts petitRADTRANS cloud opacity tables into potluck's version, which uses
# cloud particle number rather than mass.
#   python -m potluck.reference_data.build_cloud_reference_data \
#       --pRT-clouds-directory ~/petitRADTRANS/input_data/opacities/continuum/clouds

DEFAULT_CLOUD_SPECIES_FILEPATH: Final[Path] = (
    CLOUD_REFERENCE_DATA_DIRECTORY / "cloud_reference_data_species.toml"
)


class CloudReferenceDataSpecification(msgspec.Struct, kw_only=True):
    cloud_species_filepaths: dict[str, str]


# TODO: docstring (no description yet).
def prepare_pRT_reference_data(
    cloud_species_reference_data_filepath: Path,
) -> xr.Dataset:
    cloud_species_reference_data: xr.Dataset = xr.open_dataset(
        cloud_species_reference_data_filepath
    )

    cloud_species_reference_data = (
        cloud_species_reference_data.rename_dims(
            {
                "phony_dim_1": "particle_radius",
                "phony_dim_2": "wavelength",
                "phony_dim_3": "particle_radius_bin_edges",
            }
        )
        .assign_coords(
            {
                "wavelength": xr.DataArray(
                    data=1e4 / cloud_species_reference_data["wavenumbers"],
                    dims="wavelength",
                    attrs={"units": "microns"},
                    name="wavelength",
                ),
                "particle_radius": cloud_species_reference_data.particles_radii,
                "particle_radius_bin_edges": cloud_species_reference_data.particle_radius_bins,
            }
        )
        .isel(wavelength=slice(None, None, -1))
    )

    return cloud_species_reference_data


# TODO: docstring (no description yet).
def create_dataset_by_cloud_species(
    cloud_species_reference_data_filepath: Path,
) -> DatasetWithDimensions["particle_radius wavelength"]:
    cloud_dataset: xr.Dataset = prepare_pRT_reference_data(
        cloud_species_reference_data_filepath
    )

    cloud_particle_radius: xr.Variable = xr.Variable(
        dims="particle_radius",
        data=cloud_dataset.particles_radii,
        attrs={"units": "cm"},
    )

    wavelengths: xr.Variable = xr.Variable(
        dims="wavelength",
        data=cloud_dataset.wavelength,
        attrs={"units": "microns"},
    )

    cloud_particle_radii_bin_widths: DataArrayWithDimensions[" particle_radius"] = (
        xr.DataArray(
            data=np.diff(cloud_dataset.particle_radius_bins.to_numpy()),
            dims=("particle_radius",),
            coords={"particle_radius": cloud_particle_radius},
            attrs={"units": "cm"},
        )
    )

    cloud_absorption_opacities_by_number: DataArrayWithDimensions[
        "particle_radius wavelength"
    ] = (
        (
            cloud_dataset.absorption_opacities
            * (
                4
                / 3
                * np.pi
                * cloud_dataset.particles_density
                * cloud_dataset.particles_radii**3
            )
        )
        .assign_coords(particle_radius=cloud_particle_radius)
        .rename("absorption_opacities")
        .assign_attrs({"units": "cm^2/particle"})
    )

    cloud_scattering_opacities_by_number: DataArrayWithDimensions[
        "particle_radius wavelength"
    ] = (
        (
            cloud_dataset.scattering_opacities
            * (
                4
                / 3
                * np.pi
                * cloud_dataset.particles_density
                * cloud_dataset.particles_radii**3
            )
        )
        .assign_coords(particle_radius=cloud_particle_radius)
        .rename("scattering_opacities")
        .assign_attrs({"units": "cm^2/particle"})
    )

    cloud_scattering_asymmetry_parameters: DataArrayWithDimensions[
        "particle_radius wavelength"
    ] = (
        (cloud_dataset.asymmetry_parameters)
        .assign_coords(particle_radius=cloud_particle_radius)
        .rename("scattering_asymmetry_parameters")
        .assign_attrs({"units": "dimensionless"})
    )

    cloud_dataset_for_potluck: DatasetWithDimensions["particle_radius wavelength"] = (
        xr.Dataset(
            data_vars={
                "cloud_absorption_opacities": cloud_absorption_opacities_by_number,
                "cloud_scattering_opacities": cloud_scattering_opacities_by_number,
                "cloud_scattering_asymmetry_parameters": cloud_scattering_asymmetry_parameters,
                "particle_radius_bin_widths": cloud_particle_radii_bin_widths,
                "cloud_material_density": cloud_dataset.particles_density,
            },
            coords={
                "wavelength": wavelengths,
                "particle_radius": cloud_particle_radius,
            },
            attrs={
                "cloud_species_name": cloud_dataset.mol_name.item(),
                "DOI": cloud_dataset.DOI.item(),
                "pRT_date_ID": cloud_dataset.Date_ID.item(),
            },
        )
    )

    return cloud_dataset_for_potluck


# TODO: docstring (no description yet).
def build_cloud_reference_data(
    specification: CloudReferenceDataSpecification, pRT_clouds_directory: Path
) -> xr.DataTree:
    cloud_species_nodes: dict[str, xr.DataTree] = {
        node_name: xr.DataTree(
            name=node_name,
            dataset=create_dataset_by_cloud_species(pRT_clouds_directory / filepath),
        )
        for node_name, filepath in specification.cloud_species_filepaths.items()
    }

    cloud_reference_data: xr.DataTree = xr.DataTree(
        name="cloud_reference_data", children=cloud_species_nodes
    )

    return cloud_reference_data


if __name__ == "__main__":
    argument_parser: argparse.ArgumentParser = argparse.ArgumentParser()
    argument_parser.add_argument("--pRT-clouds-directory", type=Path, required=True)
    argument_parser.add_argument(
        "--cloud-species-filepath", type=Path, default=DEFAULT_CLOUD_SPECIES_FILEPATH
    )
    argument_parser.add_argument(
        "--output-filepath", type=Path, default=BUNDLED_CLOUD_OPACITY_CATALOG_FILEPATH
    )
    arguments: argparse.Namespace = argument_parser.parse_args()

    specification: CloudReferenceDataSpecification = msgspec.toml.decode(
        arguments.cloud_species_filepath.read_bytes(),
        type=CloudReferenceDataSpecification,
    )

    build_cloud_reference_data(
        specification, arguments.pRT_clouds_directory.expanduser()
    ).to_netcdf(arguments.output_filepath)
    print(f"Wrote {arguments.output_filepath}")
