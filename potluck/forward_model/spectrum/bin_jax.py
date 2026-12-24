import numpy as np
from jax import Array
from jaxtyping import Bool, Complex, Float, Int, Shaped
from scipy.special import erf

from potluck.forward_model.spectrum.convolve_jax import (
    FWHM_PER_STANDARD_DEVIATION,
    convolve_with_constant_FWHM_FFT,
)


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


def calculate_integrated_gaussian_cumulative_distribution(
    offsets: Float[np.ndarray, " edge"], standard_deviation: float
) -> Float[np.ndarray, " edge"]:
    standardized_offsets: Float[np.ndarray, " edge"] = offsets / standard_deviation

    integrated_cumulative_distribution: Float[np.ndarray, " edge"] = offsets * (
        1 + erf(standardized_offsets / np.sqrt(2))
    ) / 2 + standard_deviation * np.exp(-(standardized_offsets**2) / 2) / np.sqrt(
        2 * np.pi
    )

    return integrated_cumulative_distribution


# TODO: docstring
def make_line_spread_resampling_matrix(
    model_wavelengths: Float[np.ndarray, " wavelength"],
    lower_bin_edges: Float[np.ndarray, " data_point"],
    upper_bin_edges: Float[np.ndarray, " data_point"],
    resolving_powers: Float[np.ndarray, " data_point"],
    number_of_standard_deviations_in_window: float = 8.0,
) -> Float[np.ndarray, "data_point wavelength"]:
    model_bin_edges, _ = make_bins(model_wavelengths)

    resampling_matrix: Float[np.ndarray, "data_point wavelength"] = np.zeros(
        (len(lower_bin_edges), len(model_wavelengths))
    )

    for data_index, (lower_bin_edge, upper_bin_edge, resolving_power) in enumerate(
        zip(lower_bin_edges, upper_bin_edges, resolving_powers)
    ):
        bin_center: float = (lower_bin_edge + upper_bin_edge) / 2
        bin_width: float = upper_bin_edge - lower_bin_edge
        standard_deviation: float = (
            bin_center / resolving_power / FWHM_PER_STANDARD_DEVIATION
        )
        window_half_width: float = (
            bin_width / 2 + number_of_standard_deviations_in_window * standard_deviation
        )

        window_indices: Int[np.ndarray, " window_wavelength"] = np.flatnonzero(
            (model_bin_edges[1:] >= bin_center - window_half_width)
            & (model_bin_edges[:-1] <= bin_center + window_half_width)
        )
        window_edges: Float[np.ndarray, " window_wavelength+1"] = model_bin_edges[
            window_indices[0] : window_indices[-1] + 2
        ]

        cumulative_weights_at_edges: Float[np.ndarray, " window_wavelength+1"] = (
            calculate_integrated_gaussian_cumulative_distribution(
                window_edges - lower_bin_edge, standard_deviation
            )
            - calculate_integrated_gaussian_cumulative_distribution(
                window_edges - upper_bin_edge, standard_deviation
            )
        ) / bin_width

        resampling_matrix[data_index, window_indices] = np.diff(
            cumulative_weights_at_edges
        )

    row_sums: Float[np.ndarray, " data_point"] = resampling_matrix.sum(axis=1)
    if np.any(np.abs(row_sums - 1) > 1e-3):
        raise ValueError(
            "The model wavelength grid does not cover the line-spread function of "
            f"every data bin (smallest weight sum {row_sums.min():.4f})."
        )

    normalized_resampling_matrix: Float[np.ndarray, "data_point wavelength"] = (
        resampling_matrix / row_sums[:, None]
    )

    return normalized_resampling_matrix


def resample_spectral_quantity_to_new_wavelengths(
    model_spectral_quantity: Float[Array, " wavelength"],
    kernel_fft: Complex[Array, " wavelength"] | None,
    resampling_matrix: Float[Array, "data_point wavelength"],
) -> Float[Array, " data_point"]:
    convolved_spectral_quantity: Float[Array, " wavelength"] = (
        convolve_with_constant_FWHM_FFT(model_spectral_quantity, kernel_fft)
        if kernel_fft is not None
        else model_spectral_quantity
    )

    resampled_spectral_quantity: Float[Array, " data_point"] = (
        resampling_matrix @ convolved_spectral_quantity
    )

    return resampled_spectral_quantity
