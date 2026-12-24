import numpy as np
from jaxtyping import Float

from potluck.common.basic_types import (
    PressureDimension,
    SpeciesDimension,
    WavelengthDimension,
)
from potluck.common.xarray_functional_wrappers import (
    Dimensionalize,
    set_result_name_and_units,
)


@set_result_name_and_units(result_names="attenuation_coefficients", units="cm^-1")
@Dimensionalize(
    argument_dimensions=(
        (WavelengthDimension, PressureDimension, SpeciesDimension),
        (PressureDimension, SpeciesDimension),
    ),
    result_dimensions=((WavelengthDimension, PressureDimension, SpeciesDimension),),
)
def crosssections_to_attenuation_coefficients(
    crosssections: Float[np.ndarray, "wavelength layer species"],
    number_density: Float[np.ndarray, "layer species"],
) -> Float[np.ndarray, "wavelength layer species"]:
    return crosssections * number_density


@set_result_name_and_units(result_names="optical_depth", units="dimensionless")
@Dimensionalize(
    argument_dimensions=(
        (WavelengthDimension, PressureDimension),
        (PressureDimension,),
    ),
    result_dimensions=((WavelengthDimension, PressureDimension),),
)
def attenuation_coefficients_to_optical_depths(
    attenuation_coefficients: Float[np.ndarray, "wavelength layer"],
    path_length: Float[np.ndarray, " layer"],
) -> Float[np.ndarray, "wavelength layer"]:
    return attenuation_coefficients * path_length


@set_result_name_and_units(result_names="optical_depth", units="dimensionless")
@Dimensionalize(
    argument_dimensions=(
        (WavelengthDimension, SpeciesDimension, PressureDimension),
        (SpeciesDimension, PressureDimension),
        (PressureDimension,),
    ),
    result_dimensions=((WavelengthDimension, SpeciesDimension, PressureDimension),),
)
def crosssections_to_optical_depths(
    crosssections: Float[np.ndarray, "wavelength species layer"],
    number_density: Float[np.ndarray, "species layer"],
    path_length: Float[np.ndarray, " layer"],
) -> Float[np.ndarray, "wavelength species layer"]:
    return crosssections * number_density * path_length
