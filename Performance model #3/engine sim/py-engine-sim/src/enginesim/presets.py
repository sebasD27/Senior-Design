"""Reference configurations used for demonstrations.

The presets are deliberately named ``*_like``: public JetCat data
does not expose the complete compressor/turbine/nozzle maps required for a
validated off-design model.
"""

from .turbojet import TurbojetConfig
from .units import IN_TO_M, LBF_TO_N, LBM_TO_KG


def p650_like() -> TurbojetConfig:
    """P650-PRO-S-R screening model, fitted at full-throttle sea-level static.

    Source: https://www.jetcat.de/en/productdetails/produkte/jetcat/produkte/Professionell/P650-PRO-S-R
    See the README for calibration assumptions and conflicting fuel references.
    """
    return TurbojetConfig(
        name="P650-PRO-S-R-like (screening model)",
        # Published specifications; design_* values are reference metadata.
        compressor_pressure_ratio=3.8,
        design_airflow_lbm_s=1.29 / LBM_TO_KG,
        design_static_thrust_lbf=650.0 / LBF_TO_N,
        # Published 2009 ml/min, converted using assumed density 0.80 kg/L.
        design_fuel_flow_lbm_s=2.009 * 0.80 / 60.0 / LBM_TO_KG,
        engine_mass_lbm=6.0 / LBM_TO_KG,
        diameter_in=0.1812 / IN_TO_M,
        length_in=0.429 / IN_TO_M,
        # Screening assumptions, not published component performance.
        inlet_pressure_recovery=0.96,
        compressor_efficiency=0.78,
        burner_efficiency=0.98,
        burner_pressure_ratio=0.95,
        turbine_efficiency=0.84,
        mechanical_efficiency=0.98,
        # Effective TIT and throat jointly fit to 650 N and 1.29 kg/s at SLS.
        # Neither is a measured dimension/temperature. Published EGT is not TIT.
        turbine_inlet_temperature_r=1898.0411608224,
        nozzle_throat_area_in2=9.4037875984,
        # Uncalibrated idle/throttle interpolation inherited from the P1000 model.
        idle_turbine_inlet_temperature_r=1530.0,
        nozzle_efficiency=0.97,
        nozzle_exit_area_ratio=1.0,
    )


def p1000_like() -> TurbojetConfig:
    return TurbojetConfig(
        name="P1000-like (screening model)",
        compressor_pressure_ratio=4.0,
        design_airflow_lbm_s=3.968,
        design_static_thrust_lbf=247.3,
        design_fuel_flow_lbm_s=2.9 * 0.80 * 2.20462262185 / 60.0,
        engine_mass_lbm=24.25,
        diameter_in=9.21,
        length_in=17.48,
        inlet_pressure_recovery=0.96,
        compressor_efficiency=0.78,
        burner_efficiency=0.98,
        burner_pressure_ratio=0.95,
        turbine_efficiency=0.84,
        mechanical_efficiency=0.98,
        turbine_inlet_temperature_r=2340.0,
        idle_turbine_inlet_temperature_r=1530.0,
        nozzle_efficiency=0.97,
        # Assumed effective throat, calibrated to 3.968 lbm/s SLS airflow
        # with the constant-property cycle. This is not a measured nozzle area.
        nozzle_throat_area_in2=12.3603693516,
        nozzle_exit_area_ratio=1.0,
    )
