from dataclasses import dataclass
from typing import Protocol, TypeAlias

import xarray as xr

from potluck.basic_types import DataArrayWithDimensions, DatasetWithDimensions

XarrayValue: TypeAlias = xr.DataArray  # storing a single value (0-D) as a DataArray


class VerticalModelDataset(Protocol):
    planet_radius_in_cm: XarrayValue
    planet_gravity_in_cgs: XarrayValue
    pressures_by_level: DataArrayWithDimensions[" pressure"]
    log_pressures_by_level: DataArrayWithDimensions[" pressure"]
    temperatures_by_level: DataArrayWithDimensions[" pressure"]
    mixing_ratios_by_level: xr.DataArray


@dataclass(frozen=True)
class UserVerticalModelInputs:
    planet_radius_in_cm: float
    planet_gravity_in_cgs: float
    log_pressures_by_level: DataArrayWithDimensions[" pressure"]
    pressures_by_level: DataArrayWithDimensions[" pressure"]
    temperatures_by_level: DataArrayWithDimensions[" pressure"]
    mixing_ratios_by_level: xr.DataArray


@dataclass(frozen=True)
class UserForwardModelInputs:
    vertical_inputs: UserVerticalModelInputs
    crosssection_catalog: DatasetWithDimensions["pressure temperature wavelength"]
    output_wavelengths: DataArrayWithDimensions[" wavelength"]
    path_lengths_by_layer: DataArrayWithDimensions[" pressure"]
    altitudes_by_layer: DataArrayWithDimensions[" pressure"]
    distance_to_system_in_cm: float
    stellar_radius_in_cm: float
