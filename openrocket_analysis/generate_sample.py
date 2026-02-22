"""
Generate a realistic OpenRocket-format CSV export for testing.
This mimics the exact format OpenRocket produces when you
export simulation data via File > Export > CSV.
"""

import numpy as np
import csv

def generate():
    """Generate a sample CSV matching OpenRocket export format."""

    dt = 0.05
    t_burn = 3.2
    t_max = 50.0
    t = np.arange(0, t_max, dt)

    # Rocket params
    m0 = 10.5  # initial mass (kg)
    m_prop = 1.7
    m_dry = m0 - m_prop
    Cd = 0.45
    A = 0.0082
    rho0 = 1.225
    H = 8500.0
    g = 9.81

    # Simple thrust curve (trapezoidal)
    thrust = np.zeros_like(t)
    for i, ti in enumerate(t):
        if ti < 0.1:
            thrust[i] = ti / 0.1 * 1200
        elif ti < 2.8:
            thrust[i] = 1200 - (ti - 0.1) / 2.7 * 300
        elif ti < t_burn:
            thrust[i] = 900 * (1 - (ti - 2.8) / 0.4)
        else:
            thrust[i] = 0

    # Integrate
    h = np.zeros_like(t)
    v = np.zeros_like(t)
    a = np.zeros_like(t)
    mass = np.zeros_like(t)
    drag = np.zeros_like(t)
    stability = np.zeros_like(t)
    aoa = np.zeros_like(t)

    mass[0] = m0
    past_apogee = False

    for i in range(1, len(t)):
        ti = t[i]
        mi = m_dry + m_prop * max(0, 1 - ti / t_burn) if ti < t_burn else m_dry
        rho = rho0 * np.exp(-h[i-1] / H)
        D = 0.5 * rho * v[i-1] * abs(v[i-1]) * Cd * A
        ai = (thrust[i] - D - mi * g) / mi

        if h[i-1] <= 0 and v[i-1] < 0 and i > 20:
            # landed
            h[i:] = 0
            v[i:] = 0
            a[i:] = 0
            mass[i:] = m_dry
            drag[i:] = 0
            stability[i:] = stability[i-1]
            break

        v[i] = v[i-1] + ai * dt
        h[i] = max(0, h[i-1] + v[i-1] * dt + 0.5 * ai * dt**2)
        a[i] = ai
        mass[i] = mi
        drag[i] = abs(D)

        # Stability margin: ~2.0 cal at launch, varies with velocity
        if ti < t_burn:
            stability[i] = 1.8 + 0.3 * (ti / t_burn)
        else:
            stability[i] = 2.1 + 0.2 * np.sin(ti * 0.3)

        # Angle of attack: small random perturbation
        aoa[i] = np.random.normal(0, 1.5) if v[i] > 5 else 0

    mach = np.abs(v) / 343.0

    # Trim to landing
    landing_idx = len(t)
    for i in range(20, len(t)):
        if h[i] <= 0 and v[i] <= 0:
            landing_idx = i + 1
            break
    t = t[:landing_idx]
    h = h[:landing_idx]
    v = v[:landing_idx]
    a = a[:landing_idx]
    thrust = thrust[:landing_idx]
    drag = drag[:landing_idx]
    mass = mass[:landing_idx]
    mach = mach[:landing_idx]
    stability = stability[:landing_idx]
    aoa = aoa[:landing_idx]

    # Write CSV in OpenRocket export format
    header_comment = [
        "# OpenRocket simulation export",
        "# Rocket: ARES-I Competition Rocket",
        "# Motor: Cesaroni L1115-BS",
        "# Launch conditions: 0 m ASL, 15°C, no wind",
        "# Simulation ran with 6-DOF Runge-Kutta",
    ]

    columns = [
        "Time (s)",
        "Altitude (m)",
        "Vertical velocity (m/s)",
        "Vertical acceleration (m/s²)",
        "Total velocity (m/s)",
        "Mach number",
        "Thrust (N)",
        "Drag force (N)",
        "Mass (g)",
        "Stability margin calibers (cal)",
        "Angle of attack (°)",
    ]

    with open("openrocket_analysis/sample_flight.csv", "w", newline="") as f:
        for line in header_comment:
            f.write(line + "\n")

        writer = csv.writer(f)
        writer.writerow(columns)

        for i in range(len(t)):
            writer.writerow([
                f"{t[i]:.3f}",
                f"{h[i]:.2f}",
                f"{v[i]:.2f}",
                f"{a[i]:.2f}",
                f"{abs(v[i]):.2f}",
                f"{mach[i]:.4f}",
                f"{thrust[i]:.1f}",
                f"{drag[i]:.2f}",
                f"{mass[i] * 1000:.1f}",  # OpenRocket exports mass in grams
                f"{stability[i]:.2f}",
                f"{aoa[i]:.2f}",
            ])

    print(f"Generated sample_flight.csv ({len(t)} data points)")


if __name__ == "__main__":
    generate()
