"""
OpenRocket Flight Data Analyzer

Parses OpenRocket CSV simulation exports and produces a standardized
flight analysis report with key metrics and annotated plots.

Usage:
    python analyze.py sample_flight.csv
    python analyze.py flight1.csv flight2.csv   # compare two sims
"""

import csv
import sys
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


def parse_openrocket_csv(filepath):
    """
    Parse an OpenRocket CSV export file.

    Handles comment lines (starting with #) and extracts
    column headers and data. Returns a dict of numpy arrays
    keyed by column name.
    """
    headers = []
    rows = []

    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if not headers:
                headers = [h.strip() for h in line.split(",")]
                continue
            values = [float(x) for x in line.split(",")]
            rows.append(values)

    data = {}
    rows = np.array(rows)
    for i, h in enumerate(headers):
        data[h] = rows[:, i]

    return data, os.path.basename(filepath)


def compute_metrics(data):
    """Extract key flight metrics from parsed data."""
    t = data["Time (s)"]
    h = data["Altitude (m)"]
    v = data["Vertical velocity (m/s)"]
    a = data["Vertical acceleration (m/s²)"]

    apogee_idx = np.argmax(h)
    apogee = h[apogee_idx]
    apogee_time = t[apogee_idx]

    max_vel = np.max(v)
    max_vel_time = t[np.argmax(v)]

    max_accel_g = np.max(a) / 9.81
    max_mach = np.max(data.get("Mach number", np.abs(v) / 343.0))

    # Burn time: last time thrust > 1 N
    thrust = data.get("Thrust (N)", np.zeros_like(t))
    burning = thrust > 1.0
    burn_time = t[np.where(burning)[0][-1]] if np.any(burning) else 0

    # Stability margin at rail departure (~30m/s)
    stability = data.get("Stability margin calibers (cal)", None)
    if stability is not None:
        rail_idx = np.argmax(v > 30)
        stab_at_rail = stability[rail_idx] if rail_idx > 0 else stability[0]
    else:
        stab_at_rail = None

    # Landing velocity
    if len(v) > 10 and h[-1] < 5:
        landing_v = abs(v[-1])
    else:
        landing_v = None

    return {
        "apogee_m": apogee,
        "apogee_ft": apogee * 3.281,
        "apogee_time_s": apogee_time,
        "max_velocity_ms": max_vel,
        "max_velocity_time_s": max_vel_time,
        "max_accel_g": max_accel_g,
        "max_mach": max_mach,
        "burn_time_s": burn_time,
        "flight_duration_s": t[-1],
        "stability_at_rail_cal": stab_at_rail,
        "landing_velocity_ms": landing_v,
    }


def print_report(name, metrics):
    """Print a formatted flight analysis report."""
    m = metrics
    print(f"\n{'=' * 50}")
    print(f"  FLIGHT ANALYSIS: {name}")
    print(f"{'=' * 50}")
    print(f"  Apogee:              {m['apogee_m']:.0f} m ({m['apogee_ft']:.0f} ft)")
    print(f"  Apogee time:         T+{m['apogee_time_s']:.1f} s")
    print(f"  Max velocity:        {m['max_velocity_ms']:.1f} m/s at T+{m['max_velocity_time_s']:.1f} s")
    print(f"  Max Mach:            {m['max_mach']:.2f}")
    print(f"  Max acceleration:    {m['max_accel_g']:.1f} g")
    print(f"  Burn time:           {m['burn_time_s']:.2f} s")
    print(f"  Flight duration:     {m['flight_duration_s']:.1f} s")
    if m["stability_at_rail_cal"] is not None:
        stab = m["stability_at_rail_cal"]
        status = "OK" if 1.5 <= stab <= 3.0 else "WARNING"
        print(f"  Stability at rail:   {stab:.1f} cal [{status}]")
    if m["landing_velocity_ms"] is not None:
        print(f"  Landing velocity:    {m['landing_velocity_ms']:.1f} m/s")
    print(f"{'=' * 50}")


def plot_flight(datasets, output_path="openrocket_analysis/flight_report.png"):
    """Generate annotated flight analysis plot."""
    fig = plt.figure(figsize=(14, 10), facecolor="#0a0a14")
    gs = GridSpec(2, 2, hspace=0.35, wspace=0.3)

    colors = ["#00e8ff", "#ffb800", "#ff5577", "#00ff88"]
    plt.rcParams.update({
        "text.color": "#b8b8c8",
        "axes.labelcolor": "#b8b8c8",
        "axes.edgecolor": "#2a2a3e",
        "xtick.color": "#5a5a6e",
        "ytick.color": "#5a5a6e",
        "axes.facecolor": "#0d0d18",
        "figure.facecolor": "#0a0a14",
        "grid.color": "#1a1a2e",
        "grid.alpha": 0.5,
    })

    titles = ["Altitude", "Velocity", "Acceleration", "Stability Margin"]
    y_keys = [
        "Altitude (m)",
        "Vertical velocity (m/s)",
        "Vertical acceleration (m/s²)",
        "Stability margin calibers (cal)",
    ]
    y_labels = ["Altitude (m)", "Velocity (m/s)", "Acceleration (m/s²)", "Stability (cal)"]

    for idx in range(4):
        ax = fig.add_subplot(gs[idx // 2, idx % 2])
        ax.set_title(titles[idx], fontsize=11, fontweight="bold", color="#e0e0e8", pad=8)
        ax.set_xlabel("Time (s)", fontsize=9)
        ax.set_ylabel(y_labels[idx], fontsize=9)
        ax.grid(True, linewidth=0.5)

        for i, (data, name) in enumerate(datasets):
            t = data["Time (s)"]
            key = y_keys[idx]
            if key not in data:
                continue
            y = data[key]

            c = colors[i % len(colors)]
            ax.plot(t, y, color=c, linewidth=1.5, label=name, alpha=0.9)

            # Annotate peak on altitude plot
            if idx == 0:
                peak_idx = np.argmax(y)
                ax.annotate(
                    f"{y[peak_idx]:.0f} m",
                    xy=(t[peak_idx], y[peak_idx]),
                    xytext=(t[peak_idx] + 2, y[peak_idx] - y[peak_idx] * 0.08),
                    fontsize=8, color=c,
                    arrowprops=dict(arrowstyle="->", color=c, lw=0.8),
                )

            # Draw stability limits
            if idx == 3:
                ax.axhline(y=1.5, color="#ff5577", linestyle="--", linewidth=0.8, alpha=0.5)
                ax.axhline(y=3.0, color="#ff5577", linestyle="--", linewidth=0.8, alpha=0.5)
                ax.text(t[-1] * 0.85, 1.3, "min", fontsize=7, color="#ff5577", alpha=0.6)
                ax.text(t[-1] * 0.85, 3.2, "max", fontsize=7, color="#ff5577", alpha=0.6)

        if len(datasets) > 1:
            ax.legend(fontsize=8, facecolor="#12121e", edgecolor="#2a2a3e", labelcolor="#b8b8c8")

    fig.suptitle("OpenRocket Flight Analysis", fontsize=14, fontweight="bold",
                 color="#e0e0e8", y=0.98)

    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"\nPlot saved to {output_path}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python analyze.py <flight.csv> [flight2.csv ...]")
        print("       Parses OpenRocket CSV exports and generates flight analysis.")
        sys.exit(1)

    datasets = []
    for path in sys.argv[1:]:
        data, name = parse_openrocket_csv(path)
        metrics = compute_metrics(data)
        print_report(name, metrics)
        datasets.append((data, name))

    plot_flight(datasets)

    # Print comparison if multiple flights
    if len(datasets) > 1:
        print(f"\n{'=' * 50}")
        print(f"  COMPARISON")
        print(f"{'=' * 50}")
        print(f"  {'Metric':<22}", end="")
        for _, name in datasets:
            print(f" {name:<18}", end="")
        print()
        print(f"  {'-' * (22 + 18 * len(datasets))}")

        for _, name in datasets:
            pass

        metrics_list = [compute_metrics(d) for d, _ in datasets]
        rows = [
            ("Apogee (m)", "apogee_m", ".0f"),
            ("Max velocity (m/s)", "max_velocity_ms", ".1f"),
            ("Max Mach", "max_mach", ".2f"),
            ("Max accel (g)", "max_accel_g", ".1f"),
            ("Stability (cal)", "stability_at_rail_cal", ".1f"),
        ]
        for label, key, fmt in rows:
            print(f"  {label:<22}", end="")
            for m in metrics_list:
                val = m.get(key)
                print(f" {format(val, fmt) if val is not None else 'N/A':<18}", end="")
            print()
        print(f"{'=' * 50}")


if __name__ == "__main__":
    main()
