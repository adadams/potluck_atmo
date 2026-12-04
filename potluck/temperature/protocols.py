from typing import Protocol, TypeAlias

import msgspec
import numpy as np
from jaxtyping import Float


class TemperatureModel(Protocol):
    def __call__(
        self, profile_log_pressures: Float[np.ndarray, " level"]
    ) -> Float[np.ndarray, " level"]: ...


TemperatureModelInputs: TypeAlias = msgspec.Struct
TemperatureModelParameters: TypeAlias = msgspec.Struct
TemperatureModelArguments: TypeAlias = msgspec.Struct
TemperatureModelSamples: TypeAlias = msgspec.Struct


class TemperatureModelConstructor(Protocol):
    def __call__(
        self,
        temperature_model_inputs: TemperatureModelInputs,
        temperature_model_parameters: TemperatureModelParameters,
    ) -> TemperatureModel: ...
