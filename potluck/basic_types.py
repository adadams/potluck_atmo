from dataclasses import dataclass
from typing import Annotated, Literal, TypeAlias, TypeVar

import msgspec
import numpy as np
import xarray as xr

Shape = TypeVar("Shape", bound=tuple[int, ...])
DType = TypeVar("DType", bound=np.generic)

NormalizedValue: TypeAlias = Annotated[float, msgspec.Meta(ge=0, le=1)]
PositiveValue: TypeAlias = Annotated[float, msgspec.Meta(gt=0)]
NonnegativeValue: TypeAlias = Annotated[float, msgspec.Meta(ge=0)]
NonpositiveValue: TypeAlias = Annotated[float, msgspec.Meta(le=0)]

AltitudeValue: TypeAlias = NonnegativeValue
TemperatureValue: TypeAlias = PositiveValue
PressureValue: TypeAlias = NonnegativeValue
LogPressureValue: TypeAlias = float
MixingRatioValue: TypeAlias = NormalizedValue
LogMixingRatioValue: TypeAlias = NonpositiveValue

BaseUnits: TypeAlias = Literal["[mass]", "[time]", "[length]", "[temperature]"]
BaseUnitType: TypeAlias = Annotated[str, BaseUnits]
UnitType: TypeAlias = tuple[tuple[BaseUnitType, int]]

# TODO: check comment. Organize units here:
PressureUnits: UnitType = (("[mass]", 1), ("[time]", -2), ("[length]", -1))
WavelengthUnits: UnitType = (("[length]", 1),)
DimensionlessUnits: UnitType = (("", 1),)

DimensionAnnotation: TypeAlias = tuple[str, UnitType]

# TODO: check comment. Organize dimensions here:
WavelengthDimension: DimensionAnnotation = ("wavelength", WavelengthUnits)
PressureDimension: DimensionAnnotation = ("pressure", PressureUnits)
SpeciesDimension: DimensionAnnotation = ("species", DimensionlessUnits)
CosineAngleDimension: DimensionAnnotation = ("cosine_angle", DimensionlessUnits)
SampleDimension: DimensionAnnotation = ("sample", DimensionlessUnits)


@dataclass(frozen=True)
class Dimensions:
    names: tuple[str, ...]

    def __repr__(self) -> str:
        return f"Dimensions({' '.join(self.names)})"


# TODO: docstring
class DataArrayWithDimensions:
    def __class_getitem__(cls, dimension_names: str):
        return Annotated[xr.DataArray, Dimensions(tuple(dimension_names.split()))]


# TODO: docstring
class DatasetWithDimensions:
    def __class_getitem__(cls, dimension_names: str):
        return Annotated[xr.Dataset, Dimensions(tuple(dimension_names.split()))]
