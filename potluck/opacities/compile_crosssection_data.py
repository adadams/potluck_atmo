from time import time

import xarray as xr

from potluck.basic_types import DataArrayWithDimensions, DatasetWithDimensions


def curate_gas_crosssection_catalog(
    crosssection_catalog: DatasetWithDimensions["pressure temperature wavelength"],
    temperatures_by_layer: DataArrayWithDimensions[" pressure"],
    pressures_by_layer: DataArrayWithDimensions[" pressure"],
    species_present_in_model: list[str],
) -> DatasetWithDimensions["wavelength pressure"]:
    # TODO: check comment. a "trick" to make sure the species are in the same order
    crosssection_catalog_with_model_species: DatasetWithDimensions[
        "pressure temperature wavelength"
    ] = crosssection_catalog.get(species_present_in_model)

    start_time: float = time()
    interpolated_crosssection_catalog: DatasetWithDimensions["wavelength pressure"] = (
        crosssection_catalog_with_model_species.interp(
            pressure=pressures_by_layer,
            temperature=temperatures_by_layer,
            method="linear",
        )
    )
    end_time: float = time()
    print(f"Interpolation took {end_time - start_time} seconds")

    return interpolated_crosssection_catalog


def compile_crosssection_data_for_forward_model(
    vertical_inputs_by_layer: DatasetWithDimensions["species pressure"],
    crosssection_catalog: DatasetWithDimensions["pressure temperature wavelength"],
) -> DatasetWithDimensions["wavelength pressure"]:
    return curate_gas_crosssection_catalog(
        crosssection_catalog=crosssection_catalog,
        temperatures_by_layer=vertical_inputs_by_layer.temperature,
        pressures_by_layer=vertical_inputs_by_layer.pressure,
        species_present_in_model=vertical_inputs_by_layer.species,
    )


def curate_cloud_crosssection_catalog(
    crosssection_catalog: xr.DataTree, species_present_in_model: list[str]
) -> xr.DataTree:
    # TODO: check comment. a "trick" to make sure the species are in the same order
    crosssection_catalog_with_model_species: xr.DataTree = crosssection_catalog.filter(
        lambda species: species.name in species_present_in_model
    )

    return crosssection_catalog_with_model_species
