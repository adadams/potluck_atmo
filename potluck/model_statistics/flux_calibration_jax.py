from collections.abc import Sequence

from jax import Array
from jaxtyping import Float


def adjust_model_for_flux_calibration(
    model_fluxes: Float[Array, " data_point"],
    flux_calibration_factors: Float[Array, " calibrated_spectral_group"],
    flux_calibration_masks: Sequence[Float[Array, " data_point"]],
) -> Float[Array, " data_point"]:
    """Multiplies each spectral group by (1 + its factor)."""
    calibrated_model_fluxes: Float[Array, " data_point"] = model_fluxes

    for calibration_index, flux_calibration_mask in enumerate(flux_calibration_masks):
        calibrated_model_fluxes: Float[Array, " data_point"] = (
            calibrated_model_fluxes
            * (
                1.0
                + flux_calibration_factors[calibration_index] * flux_calibration_mask
            )
        )

    return calibrated_model_fluxes
