"""
Physics residual computation for the rocket PINN.

Uses PyTorch autograd to compute derivatives of the network output
with respect to time, then evaluates the residual of the governing equations:

    dh/dt = v                            (kinematic constraint)
    m · dv/dt = T(t) - D(h,v) - m·g     (Newton's 2nd law)
"""

import torch
import numpy as np


# Physical constants
G = 9.81              # gravitational acceleration (m/s^2)
RHO_0 = 1.225         # sea level air density (kg/m^3)
SCALE_HEIGHT = 8500.0  # atmospheric scale height (m)


def air_density(h):
    """Exponential atmosphere model (differentiable)."""
    return RHO_0 * torch.exp(-torch.clamp(h, min=0, max=80000) / SCALE_HEIGHT)


class RocketPhysics:
    """
    Encapsulates the rocket's physical parameters for residual computation.

    Stores thrust curve, mass curve, and aerodynamic properties as
    differentiable torch tensors/functions.
    """

    def __init__(self, motor, rocket_dry_mass, Cd, A):
        """
        Args:
            motor: Motor instance from sim.motor_data
            rocket_dry_mass: Airframe mass without motor (kg)
            Cd: Drag coefficient
            A: Reference area (m^2)
        """
        self.Cd = Cd
        self.A = A
        self.rocket_dry_mass = rocket_dry_mass

        # Pre-compute thrust and mass as lookup tensors
        # Sample at high resolution for interpolation
        t_samples = np.linspace(0, motor.burn_time * 1.5, 5000)
        thrust_samples = np.array([motor.thrust(t) for t in t_samples])
        mass_samples = np.array([
            rocket_dry_mass + motor.mass(t) for t in t_samples
        ])

        self._t_samples = torch.tensor(t_samples, dtype=torch.float32)
        self._thrust_samples = torch.tensor(thrust_samples, dtype=torch.float32)
        self._mass_samples = torch.tensor(mass_samples, dtype=torch.float32)

        self.motor_burn_time = motor.burn_time
        self.min_mass = rocket_dry_mass + motor.dry_mass

    def thrust(self, t):
        """Interpolate thrust at time t (differentiable-friendly)."""
        return self._interp(t, self._t_samples, self._thrust_samples)

    def total_mass(self, t):
        """Interpolate total mass at time t."""
        return self._interp(t, self._t_samples, self._mass_samples)

    def _interp(self, t, t_samples, y_samples):
        """Linear interpolation using torch (batched)."""
        t_flat = t.reshape(-1)
        device = t.device

        t_s = self._t_samples.to(device)
        y_s = y_samples.to(device)

        # Clamp to range
        t_clamped = torch.clamp(t_flat, t_s[0], t_s[-1])

        # Find indices
        idx = torch.searchsorted(t_s, t_clamped) - 1
        idx = torch.clamp(idx, 0, len(t_s) - 2)

        # Linear interpolation
        t0 = t_s[idx]
        t1 = t_s[idx + 1]
        y0 = y_s[idx]
        y1 = y_s[idx + 1]

        alpha = (t_clamped - t0) / (t1 - t0 + 1e-10)
        result = y0 + alpha * (y1 - y0)

        return result.reshape(t.shape)

    def drag_force(self, h, v):
        """
        Compute drag force (N). Opposes motion.

        D = 0.5 · ρ(h) · v · |v| · Cd · A
        (v·|v| preserves sign so drag opposes velocity)
        """
        rho = air_density(h)
        return 0.5 * rho * v * torch.abs(v) * self.Cd * self.A


def compute_residuals(model, t, physics):
    """
    Compute physics residuals at collocation points.

    The residuals measure how well the network's output satisfies:
        r1 = dh/dt - v                          → should be 0
        r2 = m·(dv/dt) - T(t) + D(h,v) + m·g   → should be 0

    Args:
        model: RocketPINN network
        t: Collocation time points (N,1) tensor with requires_grad=True
        physics: RocketPhysics instance

    Returns:
        (r_kinematic, r_momentum) — residual tensors, each shape (N,1)
    """
    # Forward pass
    h, v = model(t)

    # Compute dh/dt and dv/dt using autograd
    dh_dt = torch.autograd.grad(
        h, t, grad_outputs=torch.ones_like(h),
        create_graph=True, retain_graph=True,
    )[0]

    dv_dt = torch.autograd.grad(
        v, t, grad_outputs=torch.ones_like(v),
        create_graph=True, retain_graph=True,
    )[0]

    # Kinematic residual: dh/dt should equal v
    r_kinematic = dh_dt - v

    # Momentum residual: m·(dv/dt) = T - D - mg
    T = physics.thrust(t)
    m = physics.total_mass(t)
    D = physics.drag_force(h, v)

    r_momentum = m * dv_dt - T + D + m * G

    return r_kinematic, r_momentum


def physics_loss(model, t_collocation, physics):
    """
    Compute the mean squared physics residual loss.

    Args:
        model: RocketPINN
        t_collocation: Collocation points tensor (N,) — will be reshaped
        physics: RocketPhysics

    Returns:
        Scalar loss tensor
    """
    t = t_collocation.reshape(-1, 1).requires_grad_(True)

    r_kin, r_mom = compute_residuals(model, t, physics)

    # Normalize momentum residual by characteristic force scale
    # This helps balance the two residual terms
    force_scale = physics.min_mass * G  # ~100 N
    r_mom_normalized = r_mom / force_scale

    loss = torch.mean(r_kin ** 2) + torch.mean(r_mom_normalized ** 2)
    return loss
