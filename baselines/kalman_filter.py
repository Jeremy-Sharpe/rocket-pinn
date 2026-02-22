"""
Extended Kalman Filter (EKF) baseline for rocket state estimation.

This serves as the comparison baseline against the PINN.
A standard EKF is what most rocketry flight computers actually use,
so beating it (especially with sparse/noisy data) is a strong result.

State vector: [h, v] (altitude, velocity)
Measurements: barometer (altitude) and accelerometer (acceleration)
"""

import numpy as np


class RocketEKF:
    """
    Extended Kalman Filter for 1D vertical rocket flight.

    State: x = [h, v]^T
    Process model: h_k+1 = h_k + v_k*dt, v_k+1 = v_k + a_k*dt
    Measurement model: z_baro = h + noise, z_accel = a + noise
    """

    def __init__(self, dt=0.05,
                 process_noise_h=0.1, process_noise_v=1.0,
                 baro_noise=3.0, accel_noise=0.5):
        """
        Args:
            dt: Time step (s)
            process_noise_h: Process noise std for altitude (m)
            process_noise_v: Process noise std for velocity (m/s)
            baro_noise: Barometer measurement noise std (m)
            accel_noise: Accelerometer measurement noise std (m/s^2)
        """
        self.dt = dt

        # State estimate [h, v]
        self.x = np.array([0.0, 0.0])

        # State covariance
        self.P = np.diag([1.0, 1.0])

        # Process noise covariance
        self.Q = np.diag([process_noise_h ** 2, process_noise_v ** 2])

        # Measurement noise (barometer only)
        self.R_baro = np.array([[baro_noise ** 2]])

        # Measurement noise (accelerometer)
        self.R_accel = np.array([[accel_noise ** 2]])

    def predict(self, acceleration=0.0):
        """
        Prediction step using kinematic model.

        Args:
            acceleration: Estimated acceleration (m/s^2) — can come from
                         accelerometer or from a dynamics model
        """
        dt = self.dt

        # State transition matrix
        F = np.array([
            [1.0, dt],
            [0.0, 1.0],
        ])

        # Control input matrix
        B = np.array([0.5 * dt ** 2, dt])

        # Predict state
        self.x = F @ self.x + B * acceleration

        # Predict covariance
        self.P = F @ self.P @ F.T + self.Q

    def update_baro(self, z_baro):
        """
        Update step with barometer altitude measurement.

        Args:
            z_baro: Barometer altitude reading (m)
        """
        # Measurement matrix (observing altitude)
        H = np.array([[1.0, 0.0]])

        # Innovation
        y = z_baro - H @ self.x

        # Innovation covariance
        S = H @ self.P @ H.T + self.R_baro

        # Kalman gain
        K = self.P @ H.T @ np.linalg.inv(S)

        # Update state
        self.x = self.x + (K @ y.reshape(-1, 1)).flatten()

        # Update covariance (Joseph form for numerical stability)
        I = np.eye(2)
        IKH = I - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ self.R_baro @ K.T

    @property
    def altitude(self):
        return self.x[0]

    @property
    def velocity(self):
        return self.x[1]


def run_ekf(sensors, flight_dt=None):
    """
    Run the EKF on sensor data and return estimated trajectory.

    Uses barometer for altitude updates and accelerometer for
    the prediction model.

    Args:
        sensors: SensorData from noise_model
        flight_dt: Time step to use. If None, derived from barometer rate.

    Returns:
        dict with 't', 'h', 'v' arrays (EKF estimates)
    """
    # Determine time step from barometer data
    if flight_dt is None:
        flight_dt = float(sensors.baro_t[1] - sensors.baro_t[0])

    ekf = RocketEKF(dt=flight_dt)

    # Build unified timeline from barometer timestamps
    t_out = sensors.baro_t.copy()
    h_out = np.zeros_like(t_out)
    v_out = np.zeros_like(t_out)

    # Pre-interpolate accelerometer to barometer timestamps
    accel_at_baro = np.interp(sensors.baro_t, sensors.accel_t, sensors.accel_a)
    # Remove gravity offset (accelerometer reads a+g)
    accel_at_baro -= 9.81

    for i, t in enumerate(t_out):
        # Predict using accelerometer
        a = accel_at_baro[i]
        ekf.predict(acceleration=a)

        # Update with barometer
        ekf.update_baro(sensors.baro_alt[i])

        h_out[i] = ekf.altitude
        v_out[i] = ekf.velocity

    return {
        "t": t_out,
        "h": h_out,
        "v": v_out,
    }
