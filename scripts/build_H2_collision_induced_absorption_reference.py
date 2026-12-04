from pathlib import Path
from typing import Final

import h5py
import numpy as np
import xarray as xr

# pRT's alpha is in cm^-1 amagat^-2, so the binary coefficient k in cm^5 per pair of
# molecules is alpha / L0^2, with L0 the Loschmidt number.

REPOSITORY_DIRECTORY: Final[Path] = Path(__file__).resolve().parents[1]
PRT_TABLE_FILEPATHS: Final[dict[str, Path]] = {
    "H2_H2": REPOSITORY_DIRECTORY
    / "reference_data/pRT_CIA/H2--H2-NatAbund__BoRi.R831_0.6-250mu.ciatable.petitRADTRANS.h5",
    "H2_He": REPOSITORY_DIRECTORY
    / "reference_data/pRT_CIA/H2--He-NatAbund__BoRi.DeltaWavenumber2_0.5-500mu.ciatable.petitRADTRANS.h5",
}
OUTPUT_FILEPATH: Final[Path] = (
    REPOSITORY_DIRECTORY / "reference_data/H2_collision_induced_absorption_BoRi.nc"
)
LOSCHMIDT_NUMBER_IN_PER_CM3: Final[float] = 2.6867811e19


def read_pRT_binary_absorption_coefficients(
    pRT_table_filepath: Path, pair_name: str
) -> xr.DataArray:
    with h5py.File(pRT_table_filepath, "r") as pRT_table:
        temperatures_in_K: np.ndarray = pRT_table["t"][:]
        wavelengths_in_microns: np.ndarray = 1e4 / pRT_table["wavenumbers"][:]
        alpha_in_per_cm_per_amagat2: np.ndarray = pRT_table["alpha"][:]

    wavelength_order: np.ndarray = np.argsort(wavelengths_in_microns)
    binary_absorption_coefficients_in_cm5: np.ndarray = (
        alpha_in_per_cm_per_amagat2[:, wavelength_order].T
        / LOSCHMIDT_NUMBER_IN_PER_CM3**2
    )

    binary_absorption_coefficients: xr.DataArray = xr.DataArray(
        binary_absorption_coefficients_in_cm5,
        dims=(f"wavelength_{pair_name}", f"temperature_{pair_name}"),
        coords={
            f"wavelength_{pair_name}": (
                f"wavelength_{pair_name}",
                wavelengths_in_microns[wavelength_order],
                {"units": "micron"},
            ),
            f"temperature_{pair_name}": (
                f"temperature_{pair_name}",
                temperatures_in_K,
                {"units": "K"},
            ),
        },
        name=pair_name,
        attrs={
            "units": "cm^5",
            "description": f"{pair_name} binary absorption coefficient k; the absorption "
            "coefficient is k n_1 n_2.",
            "source": f"petitRADTRANS BoRi table {pRT_table_filepath.name}",
        },
    )

    return binary_absorption_coefficients


if __name__ == "__main__":
    collision_induced_absorption_reference: xr.Dataset = xr.Dataset(
        {
            pair_name: read_pRT_binary_absorption_coefficients(
                table_filepath, pair_name
            )
            for pair_name, table_filepath in PRT_TABLE_FILEPATHS.items()
        },
        attrs={
            "built_by": "scripts/build_H2_collision_induced_absorption_reference.py"
        },
    )
    collision_induced_absorption_reference.to_netcdf(OUTPUT_FILEPATH)
    print(f"Wrote {OUTPUT_FILEPATH}.")
