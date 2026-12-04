import numpy as np
from jax import Array
from jaxtyping import Bool, Complex, Float, Shaped

from potluck.spectrum.convolve_jax import convolve_with_constant_FWHM_FFT


def make_bins(
    wavelengths: Float[np.ndarray, " bin"],
) -> tuple[Float[np.ndarray, " bin+1"], Float[np.ndarray, " bin"]]:
    """Bin edges and widths, ported from spectres."""

    number_of_wavelengths: int = wavelengths.shape[0]

    bin_edges: Float[np.ndarray, " bin+1"] = np.zeros(number_of_wavelengths + 1)
    bin_widths: Float[np.ndarray, " bin"] = np.zeros(number_of_wavelengths)

    bin_edges[0] = wavelengths[0] - (wavelengths[1] - wavelengths[0]) / 2
    bin_widths[-1] = wavelengths[-1] - wavelengths[-2]
    bin_edges[-1] = wavelengths[-1] + (wavelengths[-1] - wavelengths[-2]) / 2
    bin_edges[1:-1] = (wavelengths[1:] + wavelengths[:-1]) / 2
    bin_widths[:-1] = bin_edges[1:-1] - bin_edges[:-2]

    return bin_edges, bin_widths


def make_resampling_matrix(
    model_wavelengths: Float[np.ndarray, " wavelength"],
    new_wavelengths: Float[np.ndarray, " data_point"],
) -> Float[np.ndarray, "data_point wavelength"]:
    """
    (new, old) bin-overlap matrix, with each overlap divided by the new bin width, so
    that matrix @ flux reproduces spectres.
    """
    old_bin_edges, _ = make_bins(model_wavelengths)
    new_bin_edges, new_bin_widths = make_bins(new_wavelengths)

    overlap: Float[np.ndarray, "data_point wavelength"] = np.minimum(
        old_bin_edges[None, 1:], new_bin_edges[1:, None]
    ) - np.maximum(old_bin_edges[None, :-1], new_bin_edges[:-1, None])

    resampling_matrix: Float[np.ndarray, "data_point wavelength"] = (
        np.clip(overlap, 0.0, None) / new_bin_widths[:, None]
    )

    return resampling_matrix


def make_resampling_matrix_by_spectral_group(
    model_wavelengths: Float[np.ndarray, " wavelength"],
    new_wavelengths: Float[np.ndarray, " data_point"],
    new_spectral_groups: Shaped[np.ndarray, " data_point"],
) -> Float[np.ndarray, "data_point wavelength"]:
    """
    The same, with the bins made within each spectral group, as the xarray
    `calculate_*_emission_model_with_spectral_groups` do.
    """
    resampling_matrix: Float[np.ndarray, "data_point wavelength"] = np.zeros(
        (len(new_wavelengths), len(model_wavelengths))
    )

    for spectral_group in np.unique(new_spectral_groups):
        in_spectral_group: Bool[np.ndarray, " data_point"] = (
            new_spectral_groups == spectral_group
        )

        resampling_matrix[in_spectral_group] = make_resampling_matrix(
            model_wavelengths, new_wavelengths[in_spectral_group]
        )

    return resampling_matrix


def resample_spectral_quantity_to_new_wavelengths(
    model_spectral_quantity: Float[Array, " wavelength"],
    kernel_fft: Complex[Array, " wavelength"],
    resampling_matrix: Float[Array, "data_point wavelength"],
) -> Float[Array, " data_point"]:
    """Convolution, then binning."""
    convolved_spectral_quantity: Float[Array, " wavelength"] = (
        convolve_with_constant_FWHM_FFT(model_spectral_quantity, kernel_fft)
    )

    resampled_spectral_quantity: Float[Array, " data_point"] = (
        resampling_matrix @ convolved_spectral_quantity
    )

    return resampled_spectral_quantity
