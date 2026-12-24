from collections.abc import Callable
from functools import partial, wraps
from typing import Any

import numpy as np
import xarray as xr
from jaxtyping import Float

from potluck.common.basic_types import DataArrayWithDimensions
from potluck.common.xarray_serialization import (
    UnitsAttrs,
    XarrayDimension,
    XarrayVariable,
)

type CoordinateBuilder = Callable[
    [np.ndarray[np.float64], XarrayDimension, UnitsAttrs, type], XarrayVariable
]


def build_coordinate(
    data: Float[np.ndarray, "*shape"],
    dims: XarrayDimension,
    attrs: UnitsAttrs,
    coordinate_class: type = XarrayVariable,
) -> XarrayVariable:
    return coordinate_class(data=data, dims=dims, attrs=attrs)


class WavelengthCoordinate(XarrayVariable): ...


build_wavelength_coordinate: CoordinateBuilder = partial(
    build_coordinate,
    dims=("wavelength",),
    attrs={"units": "micron"},
    # attrs=UnitsAttrs(units="micron"),
    coordinate_class=xr.Variable,
    # coordinate_class=WavelengthCoordinate,
)


def return_coordinate(dims: XarrayDimension, units: str) -> Callable:
    # attrs: UnitsAttrs = UnitsAttrs(units=units)
    attrs = {"units": units}

    def build_function_with_result_in_coordinate_form(
        function: Callable[[Any], Float[np.ndarray, "*shape"]],
    ):
        @wraps(function)
        def function_with_result_in_coordinate_form(
            *args: Any, **kwargs: Any
        ) -> WavelengthCoordinate:
            function_result: Float[np.ndarray, "*shape"] = function(*args, **kwargs)

            return build_wavelength_coordinate(
                data=function_result, dims=dims, attrs=attrs
            )

        return function_with_result_in_coordinate_form

    return build_function_with_result_in_coordinate_form


return_wavelength_coordinate: Callable[
    [XarrayDimension, str], Callable[[Any], WavelengthCoordinate]
] = partial(return_coordinate, dims=("wavelength",))


@return_wavelength_coordinate(units="micron")
def build_wavelength_array(
    minimum_wavelength: float,
    maximum_wavelength: float,
    effective_resolution: float,
) -> Float[np.ndarray, " wavelength"]:
    number_of_spectral_elements: int = int(
        effective_resolution * np.log(maximum_wavelength / minimum_wavelength) + 1
    )

    return minimum_wavelength * np.exp(
        np.arange(number_of_spectral_elements) / effective_resolution
    )


def get_number_of_wavelengths(
    starting_wavelength: float, ending_wavelength: float, resolution: float
) -> int:
    return int(np.ceil(resolution * np.log(ending_wavelength / starting_wavelength)))


def get_wavelengths_from_number_of_elements_and_resolution(
    starting_wavelength: float, number_of_elements: int, spectral_resolution: float
) -> Float[np.ndarray, " wavelength"]:
    return starting_wavelength * np.exp(
        np.arange(number_of_elements) / spectral_resolution
    )


def get_wavelengths_from_wavelength_bins(wavelength_bin_starts, wavelength_bin_ends):
    return (wavelength_bin_starts + wavelength_bin_ends) / 2


def calculate_resolution_by_wavelength_element(
    wavelengths: DataArrayWithDimensions[" wavelength"],
    number_of_pixels_per_resolution_element: float = 1.0,
) -> DataArrayWithDimensions[" wavelength"]:
    inbetween_wavelengths: DataArrayWithDimensions[" wavelength"] = (
        wavelengths.rolling(wavelength=2).mean().dropna("wavelength")
    )

    wavelength_spacings: DataArrayWithDimensions[" wavelength"] = (
        wavelengths.diff("wavelength") * number_of_pixels_per_resolution_element
    )

    return inbetween_wavelengths / wavelength_spacings


def calculate_mean_resolution(
    wavelengths: DataArrayWithDimensions[" wavelength"],
    number_of_pixels_per_resolution_element: float = 1.0,
):
    resolution_by_wavelength_element: DataArrayWithDimensions[" wavelength"] = (
        calculate_resolution_by_wavelength_element(
            wavelengths, number_of_pixels_per_resolution_element
        )
    )

    return resolution_by_wavelength_element.mean().item()


def convert_spectral_coordinate_by_level_to_by_layer(
    spectral_coordinate: xr.DataArray,
) -> xr.DataArray:
    mid_spectral_bin_values: np.ndarray = (
        spectral_coordinate.data[1:] + spectral_coordinate.data[:-1]
        # spectral_coordinate.to_numpy()[1:] + spectral_coordinate.to_numpy()[:-1]
    ) / 2

    return xr.DataArray(
        data=mid_spectral_bin_values,
        dims=(spectral_coordinate.name,),
        name=spectral_coordinate.name,
        attrs=spectral_coordinate.attrs,
    )


def calculate_spectral_quantity_at_wavelength_bin_midpoints(
    spectral_quantity: DataArrayWithDimensions[" wavelength"],
) -> DataArrayWithDimensions[" wavelength"]:
    midbin_wavelengths: DataArrayWithDimensions[" wavelength"] = (
        convert_spectral_coordinate_by_level_to_by_layer(spectral_quantity.wavelength)
    )

    midbin_fluxes_as_array: Float[np.ndarray, " wavelength-1"] = (
        spectral_quantity.data[1:] + spectral_quantity.data[:-1]
    ) / 2

    midbin_fluxes: DataArrayWithDimensions[" wavelength"] = xr.DataArray(
        data=midbin_fluxes_as_array,
        dims=("wavelength",),
        coords={"wavelength": midbin_wavelengths},
        name=spectral_quantity.name,
        attrs=spectral_quantity.attrs,
    )

    return midbin_fluxes


def calculate_spectrally_integrated_flux(
    spectral_dataarray: DataArrayWithDimensions[" wavelength"],
    flux_wavelength_units: str = "cm",
) -> DataArrayWithDimensions[" wavelength"]:
    midbin_fluxes: DataArrayWithDimensions[" wavelength"] = (
        calculate_spectral_quantity_at_wavelength_bin_midpoints(spectral_dataarray)
    )

    delta_wavelengths: DataArrayWithDimensions[" wavelength"] = (
        spectral_dataarray.wavelength.diff("wavelength")
        .assign_coords(wavelength=midbin_fluxes.wavelength)
        .rename("delta_wavelength")
        .assign_attrs(units=flux_wavelength_units)
    ).fillna(0.0)

    spectrally_integrated_flux: DataArrayWithDimensions[" wavelength"] = (
        midbin_fluxes * delta_wavelengths
    )

    return spectrally_integrated_flux
