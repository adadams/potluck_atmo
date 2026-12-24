from dataclasses import dataclass

from potluck.common.basic_types import DataArrayWithDimensions


@dataclass(frozen=True)
class TwoStreamScatteringCoefficients:
    forward_scattering_coefficients: DataArrayWithDimensions[
        "species wavelength pressure"
    ]
    backward_scattering_coefficients: DataArrayWithDimensions[
        "species wavelength pressure"
    ]
