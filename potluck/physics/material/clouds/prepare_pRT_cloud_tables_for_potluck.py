from pathlib import Path

import numpy as np
import xarray as xr

from potluck.common.basic_types import DataArrayWithDimensions, DatasetWithDimensions
from potluck.common.package_paths import CLOUD_REFERENCE_DATA_DIRECTORY

reference_data_directory: Path = CLOUD_REFERENCE_DATA_DIRECTORY

clouds_directory: Path = (
    Path.home() / "petitRADTRANS" / "input_data" / "opacities" / "continuum" / "clouds"
)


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


if __name__ == "__main__":
    amorphous_enstatite_directory: Path = (
        clouds_directory / "MgSiO3(s)_amorphous" / "Mg-Si-O3-NatAbund(s)_amorphous"
    )

    amorphous_enstatite_mie_reference_data_filepath: Path = (
        amorphous_enstatite_directory
        / "Mg-Si-O3-NatAbund(s)_amorphous__Mie.R39_0.1-250mu.cotable.petitRADTRANS.h5"
    )

    amorphous_forsterite_directory: Path = (
        clouds_directory / "Mg2SiO4(s)_amorphous" / "Mg2-Si-O4-NatAbund(s)_amorphous"
    )

    amorphous_forsterite_mie_reference_data_filepath: Path = (
        amorphous_forsterite_directory
        / "Mg2-Si-O4-NatAbund(s)_amorphous__Mie.R39_0.1-250mu.cotable.petitRADTRANS.h5"
    )

    amorphous_forsterite_DHS_reference_data_filepath: Path = (
        amorphous_forsterite_directory
        / "Mg2-Si-O4-NatAbund(s)_amorphous__DHS.R39_0.1-250mu.cotable.petitRADTRANS.h5"
    )

    crystalline_iron_directory: Path = (
        clouds_directory / "Fe(s)_crystalline_000" / "Fe-NatAbund(s)_crystalline_000"
    )

    crystalline_iron_mie_reference_data_filepath: Path = (
        crystalline_iron_directory
        / "Fe-NatAbund(s)_crystalline_000__Mie.R39_0.1-250mu.cotable.petitRADTRANS.h5"
    )

    crystalline_iron_DHS_reference_data_filepath: Path = (
        crystalline_iron_directory
        / "Fe-NatAbund(s)_crystalline_000__DHS.R39_0.1-250mu.cotable.petitRADTRANS.h5"
    )

    crystalline_sodium_sulfide_directory: Path = (
        clouds_directory
        / "Na2S(s)_crystalline_000"
        / "Na2-S-NatAbund(s)_crystalline_000"
    )

    crystalline_sodium_sulfide_mie_reference_data_filepath: Path = (
        crystalline_sodium_sulfide_directory
        / "Na2-S-NatAbund(s)_crystalline_000__Mie.R39_0.1-250mu.cotable.petitRADTRANS.h5"
    )

    amorphous_forsterite_mie_cloud_dataset: DatasetWithDimensions[
        "particle_radius wavelength"
    ] = create_dataset_by_cloud_species(
        cloud_species_reference_data_filepath=amorphous_forsterite_mie_reference_data_filepath
    )

    amorphous_forsterite_DHS_cloud_dataset: DatasetWithDimensions[
        "particle_radius wavelength"
    ] = create_dataset_by_cloud_species(
        cloud_species_reference_data_filepath=amorphous_forsterite_DHS_reference_data_filepath
    )

    amorphous_enstatite_mie_cloud_dataset: DatasetWithDimensions[
        "particle_radius wavelength"
    ] = create_dataset_by_cloud_species(
        cloud_species_reference_data_filepath=amorphous_enstatite_mie_reference_data_filepath
    )

    crystalline_iron_mie_cloud_dataset: DatasetWithDimensions[
        "particle_radius wavelength"
    ] = create_dataset_by_cloud_species(
        cloud_species_reference_data_filepath=crystalline_iron_mie_reference_data_filepath
    )

    crystalline_iron_DHS_cloud_dataset: DatasetWithDimensions[
        "particle_radius wavelength"
    ] = create_dataset_by_cloud_species(
        cloud_species_reference_data_filepath=crystalline_iron_DHS_reference_data_filepath
    )

    crystalline_Na2S_mie_cloud_dataset: DatasetWithDimensions[
        "particle_radius wavelength"
    ] = create_dataset_by_cloud_species(
        cloud_species_reference_data_filepath=crystalline_sodium_sulfide_mie_reference_data_filepath
    )

    amorphous_forsterite_Mie_node: xr.DataTree = xr.DataTree(
        name="amorphous_forsterite_Mie", dataset=amorphous_forsterite_mie_cloud_dataset
    )

    amorphous_forsterite_DHS_node: xr.DataTree = xr.DataTree(
        name="amorphous_forsterite_DHS", dataset=amorphous_forsterite_DHS_cloud_dataset
    )

    amorphous_enstatite_Mie_node: xr.DataTree = xr.DataTree(
        name="amorphous_enstatite_Mie", dataset=amorphous_enstatite_mie_cloud_dataset
    )

    crystalline_iron_Mie_node: xr.DataTree = xr.DataTree(
        name="crystalline_iron_Mie", dataset=crystalline_iron_mie_cloud_dataset
    )

    crystalline_iron_DHS_node: xr.DataTree = xr.DataTree(
        name="crystalline_iron_DHS", dataset=crystalline_iron_DHS_cloud_dataset
    )

    crystalline_Na2S_Mie_node: xr.DataTree = xr.DataTree(
        name="crystalline_Na2S_Mie", dataset=crystalline_Na2S_mie_cloud_dataset
    )

    cloud_reference_data: xr.DataTree = xr.DataTree(
        name="cloud_reference_data",
        children={
            "amorphous_forsterite_Mie": amorphous_forsterite_Mie_node,
            "amorphous_forsterite_DHS": amorphous_forsterite_DHS_node,
            "amorphous_enstatite_Mie": amorphous_enstatite_Mie_node,
            "crystalline_iron_Mie": crystalline_iron_Mie_node,
            "crystalline_iron_DHS": crystalline_iron_DHS_node,
            "crystalline_Na2S_Mie": crystalline_Na2S_Mie_node,
        },
    )

    cloud_reference_data.to_netcdf(reference_data_directory / "cloud_reference_data.nc")
