from collections.abc import Callable, Sequence
from functools import reduce

import jax.numpy as jnp
import numpy as np
from jax import Array
from jaxtyping import Float


# TODO: docstring (no description yet).
def compose(*functions: Sequence[Callable]) -> Callable:
    return reduce(lambda f, g: lambda *x: g(f(*x)), functions)


# TODO: docstring (no description yet).
def interleave(
    first_terms: Float[np.ndarray, " ..."],
    second_terms: Float[np.ndarray, " ..."],
    interleaved_axis: int = -1,
) -> Float[np.ndarray, " ..."]:
    interleaved_dimension_size = (
        np.shape(first_terms)[interleaved_axis]
        + np.shape(second_terms)[interleaved_axis]
    )
    interleaved_array_shape = np.asarray(np.shape(first_terms))
    interleaved_array_shape[interleaved_axis] = interleaved_dimension_size
    interleaved_array: Float[np.ndarray, " ..."] = np.empty(
        interleaved_array_shape, dtype=first_terms.dtype
    )

    base_slice_list = [slice(None)] * first_terms.ndim

    first_slice = slice(0, None, 2)
    first_slices = base_slice_list.copy()
    first_slices[interleaved_axis] = first_slice

    second_slice = slice(1, None, 2)
    second_slices = base_slice_list.copy()
    second_slices[interleaved_axis] = second_slice

    interleaved_array[*first_slices] = first_terms
    interleaved_array[*second_slices] = second_terms

    return interleaved_array


def interleave_with_jax(
    first_terms: Float[Array, " ..."],
    second_terms: Float[Array, " ..."],
    interleaved_axis: int = -1,
) -> Float[Array, " ..."]:
    interleaved_dimension_size = (
        jnp.shape(first_terms)[interleaved_axis]
        + jnp.shape(second_terms)[interleaved_axis]
    )

    first_terms_shape: tuple[int] = jnp.shape(first_terms)

    interleaved_array_shape: list[int] = list(first_terms_shape)
    interleaved_array_shape[interleaved_axis] = int(interleaved_dimension_size)

    interleaved_array_shape: tuple[int] = tuple(interleaved_array_shape)
    interleaved_array: Float[Array, " ..."] = jnp.empty(
        interleaved_array_shape, dtype=first_terms.dtype
    )

    base_slice_list = [slice(None)] * first_terms.ndim

    first_slices = base_slice_list.copy()
    first_slices[interleaved_axis] = slice(0, None, 2)  # even positions

    second_slices = base_slice_list.copy()
    second_slices[interleaved_axis] = slice(1, None, 2)  # odd positions

    interleaved_array: Float[Array, " ..."] = interleaved_array.at[
        tuple(first_slices)
    ].set(first_terms)
    interleaved_array: Float[Array, " ..."] = interleaved_array.at[
        tuple(second_slices)
    ].set(second_terms)

    return interleaved_array
