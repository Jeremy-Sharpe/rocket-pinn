"""
Motor thrust curve loader and built-in motor profiles.

Supports loading thrust curves from thrustcurve.org CSV/ENG files,
and includes built-in profiles for common HPR motors.
"""

import numpy as np
from scipy.interpolate import interp1d


class Motor:
    """Rocket motor with thrust curve and mass properties."""

    def __init__(self, name, times, thrusts, prop_mass, dry_mass):
        """
        Args:
            name: Motor designation (e.g., "L1115")
            times: Time points (s) for thrust curve
            thrusts: Thrust values (N) at each time point
            prop_mass: Propellant mass (kg)
            dry_mass: Motor casing dry mass (kg)
        """
        self.name = name
        self.times = np.array(times, dtype=np.float64)
        self.thrusts = np.array(thrusts, dtype=np.float64)
        self.prop_mass = prop_mass
        self.dry_mass = dry_mass
        self.burn_time = self.times[-1]
        self.total_impulse = np.trapz(self.thrusts, self.times)

        self._thrust_func = interp1d(
            self.times, self.thrusts,
            kind="linear", bounds_error=False, fill_value=0.0
        )

        # Mass flow rate (assume uniform burn)
        self.mass_flow_rate = self.prop_mass / self.burn_time if self.burn_time > 0 else 0.0

    def thrust(self, t):
        """Get thrust (N) at time t."""
        return float(self._thrust_func(t))

    def mass(self, t):
        """Get remaining motor mass (kg) at time t (casing + remaining propellant)."""
        if t <= 0:
            return self.dry_mass + self.prop_mass
        elif t >= self.burn_time:
            return self.dry_mass
        else:
            burned = self.mass_flow_rate * t
            return self.dry_mass + self.prop_mass - burned


def cesaroni_L1115():
    """Cesaroni L1115 — a popular L-class HPR motor."""
    times = [
        0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0,
        1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6,
        2.8, 3.0, 3.1, 3.15, 3.2
    ]
    thrusts = [
        0.0, 800.0, 1200.0, 1300.0, 1250.0, 1200.0, 1150.0, 1120.0,
        1100.0, 1080.0, 1050.0, 1020.0, 980.0, 940.0, 900.0, 850.0,
        780.0, 600.0, 300.0, 100.0, 0.0
    ]
    return Motor(
        name="Cesaroni L1115",
        times=times,
        thrusts=thrusts,
        prop_mass=1.684,
        dry_mass=0.906,
    )


def aerotech_J350():
    """AeroTech J350 — a mid-power J motor, good for smaller rockets."""
    times = [
        0.0, 0.02, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9,
        1.0, 1.1, 1.2, 1.3, 1.35, 1.4
    ]
    thrusts = [
        0.0, 200.0, 380.0, 400.0, 370.0, 360.0, 350.0, 330.0,
        300.0, 250.0, 180.0, 80.0, 30.0, 0.0
    ]
    return Motor(
        name="AeroTech J350",
        times=times,
        thrusts=thrusts,
        prop_mass=0.366,
        dry_mass=0.242,
    )


def load_eng_file(filepath):
    """
    Load a .eng thrust curve file (standard RockSim/OpenRocket format).

    Format:
        ; comment lines
        MOTOR_NAME diameter length delays propellant_mass total_mass manufacturer
        time thrust
        time thrust
        ...
    """
    times = []
    thrusts = []
    name = ""
    prop_mass = 0.0
    dry_mass = 0.0

    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith(";"):
                continue

            parts = line.split()
            if len(parts) >= 7 and not parts[0].replace(".", "").replace("-", "").isdigit():
                # Header line
                name = parts[0]
                prop_mass = float(parts[4])
                total_mass = float(parts[5])
                dry_mass = total_mass - prop_mass
            elif len(parts) >= 2:
                times.append(float(parts[0]))
                thrusts.append(float(parts[1]))

    return Motor(
        name=name,
        times=times,
        thrusts=thrusts,
        prop_mass=prop_mass,
        dry_mass=dry_mass,
    )
