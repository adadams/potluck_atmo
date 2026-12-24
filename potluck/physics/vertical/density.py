import numpy as np
from jaxtyping import Float

from potluck.common.constants_and_conversions import GRAVITATIONAL_CONSTANT_IN_CGS


def calculate_mass_from_radius_and_surface_gravity(
    radius_in_cm: float | Float[np.ndarray, "*shape"],
    surface_gravity_in_cgs: float | Float[np.ndarray, "*shape"],
) -> float | Float[np.ndarray, "*shape"]:
    return (surface_gravity_in_cgs * radius_in_cm**2) / GRAVITATIONAL_CONSTANT_IN_CGS


def calculate_mean_density_from_radius_and_surface_gravity(
    radius_in_cm: float | Float[np.ndarray, "*shape"],
    surface_gravity_in_cgs: float | Float[np.ndarray, "*shape"],
) -> float | Float[np.ndarray, "*shape"]:
    return calculate_mass_from_radius_and_surface_gravity(
        radius_in_cm, surface_gravity_in_cgs
    ) / ((4 / 3) * np.pi * radius_in_cm**3)
