from dataclasses import dataclass

import numpy as np
from jaxtyping import Float

from potluck.basic_types import DataArrayWithDimensions
from potluck.material.scattering.scattering_types import TwoStreamScatteringCoefficients


@dataclass
class TwoStreamMaterial:
    name: str
    scattering_coefficients: TwoStreamScatteringCoefficients
    absorption_coefficients: np.ndarray[np.float64]


# TODO: check comment. NOTE: these are meant as a cumulative struct, encompassing contributions from multiple materials.
@dataclass
class TwoStreamScatteringParameters:
    scattering_asymmetry_parameter: (
        Float[np.ndarray, "wavelength layer"]
        | DataArrayWithDimensions["wavelength pressure"]
    )  # g
    single_scattering_albedo: (
        Float[np.ndarray, "wavelength layer"]
        | DataArrayWithDimensions["wavelength pressure"]
    )  # TODO: check comment. w0


@dataclass
class TwoStreamParameters:
    scattering_asymmetry_parameter: DataArrayWithDimensions["wavelength pressure"]  # g
    single_scattering_albedo: DataArrayWithDimensions[
        "wavelength pressure"
    ]  # TODO: check comment. w0
    optical_depth: DataArrayWithDimensions[
        "wavelength pressure"
    ]  # TODO: check comment. tau
