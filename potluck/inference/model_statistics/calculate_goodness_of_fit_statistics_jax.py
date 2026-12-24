from collections.abc import Sequence

from jax import Array
from jax import numpy as jnp
from jaxtyping import Float


def calculate_log_likelihood(
    model_fluxes: Float[Array, " data_point"],
    data_fluxes: Float[Array, " data_point"],
    data_errors: Float[Array, " data_point"],
) -> Float[Array, ""]:
    """The Gaussian log-likelihood, including the log(2 pi sigma^2) term."""
    chi_squared: Float[Array, ""] = jnp.sum(
        ((model_fluxes - data_fluxes) / data_errors) ** 2
    )
    log_normalization: Float[Array, ""] = jnp.sum(jnp.log(2 * jnp.pi * data_errors**2))

    log_likelihood: Float[Array, ""] = -0.5 * (chi_squared + log_normalization)

    return log_likelihood


def calculate_gaussian_prior_log_probability(
    physical_parameters: Float[Array, " parameter"],
    prior_indices: Sequence[int],
    prior_means: Sequence[float],
    prior_standard_deviations: Sequence[float],
) -> Float[Array, ""]:
    """-0.5 z^2 summed over the normal priors, for optimizers."""
    total_log_probability = 0.0

    for prior_index, prior_mean, prior_standard_deviation in zip(
        prior_indices, prior_means, prior_standard_deviations
    ):
        total_log_probability = (
            total_log_probability
            - 0.5
            * (
                (physical_parameters[prior_index] - prior_mean)
                / prior_standard_deviation
            )
            ** 2
        )

    return total_log_probability
