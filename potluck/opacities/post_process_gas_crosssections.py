import sys
from pathlib import Path

import xarray as xr

sys.path.append(str(Path(__file__).parents[2]))

from potluck.basic_types import (
    DataArrayWithDimensions,
    DatasetWithDimensions,
    NormalizedValue,
)
from potluck.material.scattering.rayleigh import (
    calculate_H2_rayleigh_scattering_crosssections_in_cm2,
)
from potluck.xarray_functional_wrappers import convert_units

current_directory: Path = Path(__file__).parent


def merge_two_species(
    species_A_crosssection: DataArrayWithDimensions["pressure temperature wavelength"],
    species_B_crosssection: DataArrayWithDimensions["pressure temperature wavelength"],
    relative_molecular_fraction_of_A: NormalizedValue,
) -> DataArrayWithDimensions["pressure temperature wavelength"]:
    relative_molecular_fraction_of_B: NormalizedValue = (
        1 - relative_molecular_fraction_of_A
    )

    return (
        relative_molecular_fraction_of_A * species_A_crosssection
        + relative_molecular_fraction_of_B * species_B_crosssection
    )


if __name__ == "__main__":
    gas_crosssection_filepath: Path = (
        "/home/Research/taurex_opacities/taurex_opacities_R10000_as_dataset.nc"
        # "/home/Research/Opacities_0v10/gases/nirfs30k-2025-resampled.nc"
    )

    gas_crosssection_dataset: DatasetWithDimensions[
        "pressure temperature wavelength"
    ] = xr.open_dataset(gas_crosssection_filepath)

    crosssection_wavelengths_in_angstroms: DataArrayWithDimensions[" wavelength"] = (
        convert_units(gas_crosssection_dataset.wavelength, {"wavelength": "angstroms"})
    )

    H2_rayleigh_scattering_crosssections: DataArrayWithDimensions[" wavelength"] = (
        calculate_H2_rayleigh_scattering_crosssections_in_cm2(
            crosssection_wavelengths_in_angstroms
        )
    )
    # test_slice: slice = slice(1.0, 2.0)
    # TODO: check comment. print(
    #    f"{(H2_rayleigh_scattering_crosssections.sel(wavelength=test_slice) / gas_crosssection_dataset.h2only.sel(wavelength=test_slice)).median()=}"
    # )

    H2_crosssections_with_rayleigh_scattering: DataArrayWithDimensions[
        "pressure temperature wavelength"
    ] = (
        gas_crosssection_dataset.h2 + H2_rayleigh_scattering_crosssections
    ).assign_attrs(notes="Rayleigh scattering added")

    gas_crosssection_dataset: DatasetWithDimensions[
        "pressure temperature wavelength"
    ] = gas_crosssection_dataset.assign(
        {"h2": H2_crosssections_with_rayleigh_scattering}
        # {"h2": gas_crosssection_dataset.h2only}
    )

    # gas_crosssection_dataset: xr.Dataset = gas_crosssection_dataset.assign(
    #    {
    #        "h2he": merge_two_species(
    #            gas_crosssection_dataset.h2,
    #            gas_crosssection_dataset.he,
    #            relative_molecular_fraction_of_A=0.83,
    #        )
    #    }
    # ).get(["h2", "he", "h2he", "h2o", "co", "co2", "ch4", "k", "nh3", "h2s"])

    gas_crosssection_dataset.to_netcdf(
        "/home/Research/taurex_opacities/taurex_opacities_R10000_as_dataset_with_rayleigh.nc"
        # "/home/Research/Opacities_0v10/gases/nirfs30k_2025_Ross458c_no_rayleigh.nc"
    )
