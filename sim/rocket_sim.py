"""
1D vertical rocket flight simulator using RK4 integration.

Simulates boost phase (with thrust), coast phase (ballistic),
and descent (after apogee). Outputs ground truth trajectory data.
"""

import numpy as np
from dataclasses import dataclass


# --- Constants ---
G = 9.81  # m/s^2
RHO_0 = 1.225  # sea level air density (kg/m^3)
SCALE_HEIGHT = 8500.0  # atmospheric scale height (m)


def air_density(h):
    """Exponential atmosphere model: ρ(h) = ρ₀ · exp(-h/H)"""
    return RHO_0 * np.exp(-np.clip(h, 0, 80000) / SCALE_HEIGHT)


@dataclass
class RocketConfig:
    """Physical properties of the rocket (excluding motor)."""
    dry_mass: float = 8.0       # airframe mass without motor (kg)
    Cd: float = 0.45            # drag coefficient
    A: float = 0.0082           # reference area (m^2), ~102mm diameter
    Cd_drogue: float = 1.5      # drogue chute Cd
    A_drogue: float = 0.3       # drogue chute area (m^2)

    def drag(self, h, v):
        """Aerodynamic drag force magnitude (N). Opposes motion."""
        rho = air_density(h)
        return 0.5 * rho * v * abs(v) * self.Cd * self.A

    def drag_drogue(self, h, v):
        """Drag with drogue chute deployed."""
        rho = air_density(h)
        return 0.5 * rho * v * abs(v) * self.Cd_drogue * self.A_drogue


def derivatives(t, state, rocket, motor, drogue_deployed):
    """
    Compute dh/dt and dv/dt.

    state = [h, v]  (altitude in m, velocity in m/s, positive = up)
    """
    h, v = state

    # Total mass = airframe + motor (motor mass decreases during burn)
    m = rocket.dry_mass + motor.mass(t)

    # Forces
    thrust = motor.thrust(t)
    gravity = m * G

    if drogue_deployed:
        drag = rocket.drag_drogue(h, v)
    else:
        drag = rocket.drag(h, v)

    # dv/dt = (T - D - mg) / m
    # drag term already has sign (opposes velocity)
    acceleration = (thrust - drag - gravity) / m

    return np.array([v, acceleration])


def rk4_step(t, state, dt, rocket, motor, drogue_deployed):
    """Single RK4 integration step."""
    k1 = derivatives(t, state, rocket, motor, drogue_deployed)
    k2 = derivatives(t + dt / 2, state + dt / 2 * k1, rocket, motor, drogue_deployed)
    k3 = derivatives(t + dt / 2, state + dt / 2 * k2, rocket, motor, drogue_deployed)
    k4 = derivatives(t + dt, state + dt * k3, rocket, motor, drogue_deployed)
    return state + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)


@dataclass
class FlightData:
    """Complete flight trajectory data."""
    t: np.ndarray       # time (s)
    h: np.ndarray       # altitude (m)
    v: np.ndarray       # velocity (m/s)
    a: np.ndarray       # acceleration (m/s^2)
    thrust: np.ndarray  # thrust (N)
    drag: np.ndarray    # drag force (N)
    mass: np.ndarray    # total mass (kg)
    mach: np.ndarray    # Mach number

    @property
    def apogee(self):
        return float(np.max(self.h))

    @property
    def apogee_time(self):
        return float(self.t[np.argmax(self.h)])

    @property
    def max_velocity(self):
        return float(np.max(self.v))

    @property
    def max_acceleration_g(self):
        return float(np.max(self.a) / G)

    @property
    def burn_time(self):
        """Time when thrust drops to zero."""
        thrusting = self.thrust > 0.1
        if not np.any(thrusting):
            return 0.0
        return float(self.t[np.where(thrusting)[0][-1]])


def simulate(rocket, motor, dt=0.001, max_time=120.0, deploy_drogue_at_apogee=True):
    """
    Run a full flight simulation from launch to landing.

    Args:
        rocket: RocketConfig instance
        motor: Motor instance
        dt: Integration timestep (s)
        max_time: Maximum simulation time (s)
        deploy_drogue_at_apogee: Whether to deploy drogue chute at apogee

    Returns:
        FlightData with full trajectory
    """
    n_steps = int(max_time / dt)

    # Preallocate arrays
    t_arr = np.zeros(n_steps)
    h_arr = np.zeros(n_steps)
    v_arr = np.zeros(n_steps)
    a_arr = np.zeros(n_steps)
    thrust_arr = np.zeros(n_steps)
    drag_arr = np.zeros(n_steps)
    mass_arr = np.zeros(n_steps)

    # Initial conditions: on the pad
    state = np.array([0.0, 0.0])  # h=0, v=0
    t = 0.0
    past_apogee = False
    drogue_deployed = False

    for i in range(n_steps):
        h, v = state

        # Stop if rocket has landed (after it was in the air)
        if h < 0 and i > 100:
            t_arr = t_arr[:i]
            h_arr = h_arr[:i]
            v_arr = v_arr[:i]
            a_arr = a_arr[:i]
            thrust_arr = thrust_arr[:i]
            drag_arr = drag_arr[:i]
            mass_arr = mass_arr[:i]
            break

        # Detect apogee (velocity crosses zero going negative)
        # Only after the rocket has actually ascended significantly
        if v < 0 and not past_apogee and h > 50.0:
            past_apogee = True
            if deploy_drogue_at_apogee:
                drogue_deployed = True

        # Record state
        m = rocket.dry_mass + motor.mass(t)
        T = motor.thrust(t)
        D = rocket.drag_drogue(h, v) if drogue_deployed else rocket.drag(h, v)
        acc = (T - D - m * G) / m

        t_arr[i] = t
        h_arr[i] = max(h, 0)
        v_arr[i] = v
        a_arr[i] = acc
        thrust_arr[i] = T
        drag_arr[i] = D
        mass_arr[i] = m

        # Integrate
        state = rk4_step(t, state, dt, rocket, motor, drogue_deployed)
        # Floor altitude at ground level
        if state[0] < 0 and i > 100:
            state[0] = 0.0
            state[1] = 0.0
        t += dt

    # Compute Mach number (speed of sound ≈ 343 m/s at sea level)
    speed_of_sound = 343.0
    mach_arr = np.abs(v_arr) / speed_of_sound

    return FlightData(
        t=t_arr, h=h_arr, v=v_arr, a=a_arr,
        thrust=thrust_arr, drag=drag_arr, mass=mass_arr, mach=mach_arr,
    )


def resample(flight, sample_rate=100.0):
    """
    Resample flight data to a uniform sample rate.

    Args:
        flight: FlightData from simulate()
        sample_rate: Desired samples per second (Hz)

    Returns:
        New FlightData at uniform sample rate
    """
    dt = 1.0 / sample_rate
    t_new = np.arange(flight.t[0], flight.t[-1], dt)

    return FlightData(
        t=t_new,
        h=np.interp(t_new, flight.t, flight.h),
        v=np.interp(t_new, flight.t, flight.v),
        a=np.interp(t_new, flight.t, flight.a),
        thrust=np.interp(t_new, flight.t, flight.thrust),
        drag=np.interp(t_new, flight.t, flight.drag),
        mass=np.interp(t_new, flight.t, flight.mass),
        mach=np.interp(t_new, flight.t, flight.mach),
    )
