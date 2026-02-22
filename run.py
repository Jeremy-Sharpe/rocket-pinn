"""
Main entry point: simulate a flight, train the PINN, run EKF baseline,
compare results, and export data for the visualizer.
"""

import numpy as np
import torch
import json
import os

from sim.motor_data import cesaroni_L1115
from sim.rocket_sim import RocketConfig, FlightData, simulate, resample
from sim.noise_model import generate_sensor_data, create_pinn_training_data
from pinn.model import RocketPINN
from pinn.physics import RocketPhysics
from pinn.train import train
from baselines.kalman_filter import run_ekf


def crop_flight(flight, t_end):
    """Crop flight data to [0, t_end]."""
    mask = flight.t <= t_end
    return FlightData(
        t=flight.t[mask], h=flight.h[mask], v=flight.v[mask],
        a=flight.a[mask], thrust=flight.thrust[mask],
        drag=flight.drag[mask], mass=flight.mass[mask], mach=flight.mach[mask],
    )


def main():
    print("=" * 60)
    print("  Rocket PINN — Physics-Informed State Estimation")
    print("=" * 60)

    # ---- 1. Simulate ground truth flight ----
    print("\n[1/5] Simulating ground truth flight...")
    motor = cesaroni_L1115()
    rocket = RocketConfig(
        dry_mass=8.0,   # 8 kg airframe
        Cd=0.45,
        A=0.0082,       # 102mm diameter
    )

    flight_raw = simulate(rocket, motor, dt=0.001)
    flight_full = resample(flight_raw, sample_rate=100.0)

    print(f"  Motor: {motor.name}")
    print(f"  Total impulse: {motor.total_impulse:.0f} Ns")
    print(f"  Burn time: {motor.burn_time:.2f} s")
    print(f"  Apogee: {flight_full.apogee:.0f} m ({flight_full.apogee * 3.281:.0f} ft)")
    print(f"  Apogee time: {flight_full.apogee_time:.1f} s")
    print(f"  Max velocity: {flight_full.max_velocity:.1f} m/s (Mach {flight_full.max_velocity/343:.2f})")
    print(f"  Max acceleration: {flight_full.max_acceleration_g:.1f} g")

    # Focus on ascent phase for PINN training
    # This is the critical phase for avionics (apogee prediction, deployment)
    # The physics model matches ascent (no drogue chute), so residuals are correct
    ascent_margin = 5.0  # seconds after apogee to include
    t_end = flight_full.apogee_time + ascent_margin
    flight = crop_flight(flight_full, t_end)

    print(f"\n  Training window: 0 to {t_end:.1f} s (ascent + {ascent_margin:.0f}s coast)")
    print(f"  Training window duration: {flight.t[-1]:.1f} s")

    # ---- 2. Generate noisy sensor data ----
    print("\n[2/5] Generating noisy sensor data...")
    sensors = generate_sensor_data(
        flight,
        seed=42,
        baro_noise_std=5.0,
        accel_noise_std=0.8,
        gps_noise_std=15.0,
        gps_dropout_prob=0.15,
    )
    training_data = create_pinn_training_data(flight, sensors, n_collocation=2000)

    print(f"  Barometer points: {len(sensors.baro_t)}")
    print(f"  Accelerometer points: {len(sensors.accel_t)}")
    print(f"  GPS points: {len(sensors.gps_t)}")
    print(f"  Collocation points: {len(training_data['t_collocation'])}")

    # ---- 3. Train PINN ----
    print("\n[3/5] Training PINN...")
    t_range = (float(flight.t[0]), float(flight.t[-1]))
    model = RocketPINN(
        hidden_layers=6,
        hidden_size=128,
        t_range=t_range,
        h_scale=flight.apogee * 1.2,
        v_scale=max(abs(flight.max_velocity), abs(float(np.min(flight.v)))) * 1.2,
    )

    physics = RocketPhysics(
        motor=motor,
        rocket_dry_mass=rocket.dry_mass,
        Cd=rocket.Cd,
        A=rocket.A,
    )

    history = train(model, training_data, physics, config={
        "adam_epochs": 8000,
        "adam_lr": 1e-3,
        "lbfgs_epochs": 500,
        "lambda_physics": 1.0,
        "lambda_ic": 10.0,
        "lambda_accel": 1.0,
        "print_every": 1000,
        "subsample_collocation": 800,
    })

    # ---- 4. Run EKF baseline ----
    print("\n[4/5] Running EKF baseline...")
    ekf_result = run_ekf(sensors)

    # ---- 5. Evaluate and export ----
    print("\n[5/5] Evaluating and exporting results...")

    # PINN predictions at dense time points
    t_eval = np.linspace(flight.t[0], flight.t[-1], 2000)
    pinn_pred = model.predict(t_eval)

    # Ground truth at eval points
    h_true = np.interp(t_eval, flight.t, flight.h)
    v_true = np.interp(t_eval, flight.t, flight.v)
    a_true = np.interp(t_eval, flight.t, flight.a)

    # EKF at eval points
    h_ekf = np.interp(t_eval, ekf_result["t"], ekf_result["h"])
    v_ekf = np.interp(t_eval, ekf_result["t"], ekf_result["v"])

    # Compute errors
    pinn_h_rmse = np.sqrt(np.mean((pinn_pred["h"] - h_true) ** 2))
    ekf_h_rmse = np.sqrt(np.mean((h_ekf - h_true) ** 2))
    pinn_v_rmse = np.sqrt(np.mean((pinn_pred["v"] - v_true) ** 2))
    ekf_v_rmse = np.sqrt(np.mean((v_ekf - v_true) ** 2))

    baro_h_rmse = np.sqrt(np.mean((sensors.baro_alt - sensors.true_h_at_baro) ** 2))

    print(f"\n  {'Method':<20} {'Alt RMSE (m)':<15} {'Vel RMSE (m/s)':<15}")
    print(f"  {'-'*50}")
    print(f"  {'Raw Barometer':<20} {baro_h_rmse:<15.2f} {'N/A':<15}")
    print(f"  {'EKF':<20} {ekf_h_rmse:<15.2f} {ekf_v_rmse:<15.2f}")
    print(f"  {'PINN':<20} {pinn_h_rmse:<15.2f} {pinn_v_rmse:<15.2f}")

    if pinn_h_rmse < ekf_h_rmse:
        improvement = (1 - pinn_h_rmse / ekf_h_rmse) * 100
        print(f"\n  PINN outperforms EKF by {improvement:.1f}% on altitude RMSE")
    else:
        print(f"\n  EKF outperforms PINN (try tuning hyperparameters)")

    # PINN apogee prediction
    pinn_apogee = float(np.max(pinn_pred["h"]))
    pinn_apogee_time = float(t_eval[np.argmax(pinn_pred["h"])])
    print(f"\n  PINN apogee estimate: {pinn_apogee:.0f} m at t={pinn_apogee_time:.1f}s")
    print(f"  True apogee:          {flight.apogee:.0f} m at t={flight.apogee_time:.1f}s")
    print(f"  Apogee error:         {abs(pinn_apogee - flight.apogee):.1f} m "
          f"({abs(pinn_apogee - flight.apogee) / flight.apogee * 100:.2f}%)")

    # ---- Export data for visualizer ----
    os.makedirs("data", exist_ok=True)

    export = {
        "metadata": {
            "motor": motor.name,
            "rocket_mass_kg": rocket.dry_mass,
            "Cd": rocket.Cd,
            "apogee_m": float(flight.apogee),
            "max_velocity_ms": float(flight.max_velocity),
            "flight_duration_s": float(flight.t[-1]),
            "total_impulse_ns": float(motor.total_impulse),
            "burn_time_s": float(motor.burn_time),
        },
        "ground_truth": {
            "t": t_eval.tolist(),
            "h": h_true.tolist(),
            "v": v_true.tolist(),
            "a": a_true.tolist(),
        },
        "sensors": {
            "baro_t": sensors.baro_t.tolist(),
            "baro_alt": sensors.baro_alt.tolist(),
            "gps_t": sensors.gps_t.tolist(),
            "gps_alt": sensors.gps_alt.tolist(),
            "accel_t": sensors.accel_t[::5].tolist(),
            "accel_a": (sensors.accel_a[::5] - 9.81).tolist(),
        },
        "pinn": {
            "t": t_eval.tolist(),
            "h": pinn_pred["h"].tolist(),
            "v": pinn_pred["v"].tolist(),
            "a": pinn_pred["a"].tolist(),
        },
        "ekf": {
            "t": t_eval.tolist(),
            "h": h_ekf.tolist(),
            "v": v_ekf.tolist(),
        },
        "metrics": {
            "pinn_h_rmse": float(pinn_h_rmse),
            "ekf_h_rmse": float(ekf_h_rmse),
            "pinn_v_rmse": float(pinn_v_rmse),
            "ekf_v_rmse": float(ekf_v_rmse),
            "baro_h_rmse": float(baro_h_rmse),
            "pinn_apogee_m": float(pinn_apogee),
        },
        "training_history": {
            "epochs": history.epochs[::10],
            "total_loss": history.total_loss[::10],
            "data_loss": history.data_loss[::10],
            "physics_loss": history.physics_loss[::10],
        },
    }

    with open("data/flight_results.json", "w") as f:
        json.dump(export, f)

    print(f"\n  Results exported to data/flight_results.json")

    # Save model weights
    torch.save(model.state_dict(), "data/pinn_weights.pt")
    print(f"  Model saved to data/pinn_weights.pt")

    print("\n" + "=" * 60)
    print("  Done! Run the visualizer to explore results.")
    print("  $ cd ares_app && python -m http.server 8080")
    print("  Then open http://localhost:8080/viz/")
    print("=" * 60)


if __name__ == "__main__":
    main()
