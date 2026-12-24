import msgspec

from potluck.common.basic_types import NonnegativeValue


class JHModelCalibrationInputs(msgspec.Struct):
    VLT_flux_scaled_error_inflation_factor: NonnegativeValue
    VLT_log10_constant_error_inflation_term: float

    flux_calibration_J_band: float
    flux_calibration_H_band: float


class JHKsModelCalibrationInputs(msgspec.Struct):
    VLT_flux_scaled_error_inflation_factor: NonnegativeValue
    VLT_log10_constant_error_inflation_term: float

    flux_calibration_J_band: float
    flux_calibration_H_band: float
    flux_calibration_Ks_band: float


class G395MModelCalibrationInputs(msgspec.Struct):
    flux_scaled_error_inflation_factor: NonnegativeValue
    log10_constant_error_inflation_term: float


class JHG395ModelCalibrationInputs(msgspec.Struct):
    VLT_flux_scaled_error_inflation_factor: NonnegativeValue
    VLT_log10_constant_error_inflation_term: float

    flux_calibration_J_band: float
    flux_calibration_H_band: float

    JWST_flux_scaled_error_inflation_factor: NonnegativeValue
    JWST_log10_constant_error_inflation_term: float


class JHKsG395ModelCalibrationInputs(msgspec.Struct):
    VLT_flux_scaled_error_inflation_factor: NonnegativeValue
    VLT_log10_constant_error_inflation_term: float

    flux_calibration_J_band: float
    flux_calibration_H_band: float
    flux_calibration_Ks_band: float

    JWST_flux_scaled_error_inflation_factor: NonnegativeValue
    JWST_log10_constant_error_inflation_term: float


class JHKsG395UniformModelCalibrationInputs(msgspec.Struct):
    flux_scaled_error_inflation_factor: NonnegativeValue
    log10_constant_error_inflation_term: float

    flux_calibration_J_band: float
    flux_calibration_H_band: float
    flux_calibration_Ks_band: float
