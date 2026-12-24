from jax import Array
from jax import numpy as jnp
from jaxtyping import Float


def inflate_errors_by_flux_scaling_by_instrument(
    data_fluxes: Float[Array, " data_point"],
    data_errors: Float[Array, " data_point"],
    flux_scaled_error_inflation_factor: Float[Array, ""],
    log10_constant_error_inflation_term: Float[Array, ""],
) -> Float[Array, " data_point"]:
    """
    sqrt(sigma^2 + (factor * data flux)^2 + 10^log10 constant), the same formula and
    name as in `error_inflation.py`. The scaling uses the data flux.
    """
    inflated_errors: Float[Array, " data_point"] = jnp.sqrt(
        data_errors**2
        + (flux_scaled_error_inflation_factor * data_fluxes) ** 2
        + 10.0**log10_constant_error_inflation_term
    )

    return inflated_errors
