"""
Sensor noise models for simulating realistic avionics sensor data.

Models barometer, accelerometer, and GPS with realistic noise
characteristics, sample rates, and failure modes.
"""

import numpy as np
from dataclasses import dataclass


@dataclass
class SensorData:
    """Noisy sensor measurements from a simulated flight."""
    # Barometer
    baro_t: np.ndarray       # timestamps (s)
    baro_alt: np.ndarray     # altitude readings (m)

    # Accelerometer (body-frame vertical axis)
    accel_t: np.ndarray      # timestamps (s)
    accel_a: np.ndarray      # acceleration readings (m/s^2)

    # GPS
    gps_t: np.ndarray        # timestamps (s)
    gps_alt: np.ndarray      # altitude readings (m)

    # Ground truth at sensor timestamps (for training/evaluation)
    true_h_at_baro: np.ndarray
    true_h_at_gps: np.ndarray
    true_a_at_accel: np.ndarray


def generate_sensor_data(flight, seed=42,
                         baro_rate=20.0, baro_noise_std=3.0, baro_bias=1.5,
                         accel_rate=100.0, accel_noise_std=0.5, accel_bias=0.2,
                         gps_rate=1.0, gps_noise_std=15.0,
                         gps_dropout_prob=0.1):
    """
    Generate realistic noisy sensor data from a ground truth flight.

    Args:
        flight: FlightData from rocket_sim.simulate()
        seed: Random seed for reproducibility
        baro_rate: Barometer sample rate (Hz)
        baro_noise_std: Barometer Gaussian noise std (m)
        baro_bias: Constant barometer bias (m)
        accel_rate: Accelerometer sample rate (Hz)
        accel_noise_std: Accelerometer noise std (m/s^2)
        accel_bias: Constant accelerometer bias (m/s^2)
        gps_rate: GPS update rate (Hz)
        gps_noise_std: GPS altitude noise std (m)
        gps_dropout_prob: Probability of GPS dropout per reading

    Returns:
        SensorData with noisy measurements
    """
    rng = np.random.default_rng(seed)

    t_max = flight.t[-1]

    # --- Barometer ---
    baro_t = np.arange(0, t_max, 1.0 / baro_rate)
    true_h_at_baro = np.interp(baro_t, flight.t, flight.h)
    baro_alt = (
        true_h_at_baro
        + rng.normal(0, baro_noise_std, len(baro_t))
        + baro_bias
    )

    # --- Accelerometer ---
    accel_t = np.arange(0, t_max, 1.0 / accel_rate)
    true_a_at_accel = np.interp(accel_t, flight.t, flight.a)
    # Accelerometer measures specific force (accel + g), not just accel
    # In flight: reads (a + g) when stationary on pad, reads a_net + g in flight
    accel_a = (
        true_a_at_accel + G_OFFSET
        + rng.normal(0, accel_noise_std, len(accel_t))
        + accel_bias
    )

    # --- GPS ---
    gps_t = np.arange(0, t_max, 1.0 / gps_rate)
    true_h_at_gps = np.interp(gps_t, flight.t, flight.h)
    gps_alt = (
        true_h_at_gps
        + rng.normal(0, gps_noise_std, len(gps_t))
    )

    # GPS dropouts
    dropout_mask = rng.random(len(gps_t)) < gps_dropout_prob
    gps_t = gps_t[~dropout_mask]
    gps_alt = gps_alt[~dropout_mask]
    true_h_at_gps = true_h_at_gps[~dropout_mask]

    return SensorData(
        baro_t=baro_t, baro_alt=baro_alt,
        accel_t=accel_t, accel_a=accel_a,
        gps_t=gps_t, gps_alt=gps_alt,
        true_h_at_baro=true_h_at_baro,
        true_h_at_gps=true_h_at_gps,
        true_a_at_accel=true_a_at_accel,
    )


# Gravity offset: accelerometers measure specific force
# On the pad: reads +g (9.81). In freefall: reads 0.
G_OFFSET = 9.81


def create_pinn_training_data(flight, sensors, n_collocation=2000, seed=42):
    """
    Package sensor data into tensors ready for PINN training.

    Returns:
        dict with:
            - 't_data': time points where we have sensor measurements
            - 'h_data': altitude measurements (from baro, noisy)
            - 'a_data': acceleration measurements (from accel, noisy)
            - 't_collocation': time points for physics loss evaluation
            - 't_range': [t_min, t_max] for normalization
            - 'true_h': ground truth altitude at data times (for evaluation only)
    """
    rng = np.random.default_rng(seed)

    # Use barometer data as primary altitude measurements
    t_data = sensors.baro_t.copy()
    h_data = sensors.baro_alt.copy()
    true_h = sensors.true_h_at_baro.copy()

    # Collocation points: uniformly sampled across the flight
    t_min, t_max = flight.t[0], flight.t[-1]
    t_collocation = rng.uniform(t_min, t_max, n_collocation)
    t_collocation = np.sort(t_collocation)

    return {
        "t_data": t_data,
        "h_data": h_data,
        "a_data_t": sensors.accel_t,
        "a_data": sensors.accel_a - G_OFFSET,  # Remove gravity offset for net acceleration
        "gps_t": sensors.gps_t,
        "gps_h": sensors.gps_alt,
        "t_collocation": t_collocation,
        "t_range": [t_min, t_max],
        "true_h": true_h,
    }
