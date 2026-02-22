"""
Physics-Informed Neural Network architecture for rocket state estimation.

The network maps time t → [h(t), v(t)] (altitude and velocity),
and is constrained by the equations of motion via automatic differentiation.
"""

import torch
import torch.nn as nn
import numpy as np


class RocketPINN(nn.Module):
    """
    MLP that maps normalized time → rocket state [h, v].

    Uses tanh activations for smooth derivatives (required for physics loss).
    Includes input normalization and output scaling.
    """

    def __init__(self, hidden_layers=6, hidden_size=128, t_range=(0.0, 30.0),
                 h_scale=1000.0, v_scale=200.0):
        """
        Args:
            hidden_layers: Number of hidden layers
            hidden_size: Neurons per hidden layer
            t_range: (t_min, t_max) for input normalization
            h_scale: Characteristic altitude scale (m) for output normalization
            v_scale: Characteristic velocity scale (m/s) for output normalization
        """
        super().__init__()

        self.t_min = t_range[0]
        self.t_max = t_range[1]
        self.h_scale = h_scale
        self.v_scale = v_scale

        # Build MLP: input(1) → hidden layers → output(2)
        layers = []
        layers.append(nn.Linear(1, hidden_size))
        layers.append(nn.Tanh())

        for _ in range(hidden_layers - 1):
            layers.append(nn.Linear(hidden_size, hidden_size))
            layers.append(nn.Tanh())

        layers.append(nn.Linear(hidden_size, 2))  # output: [h_normalized, v_normalized]

        self.net = nn.Sequential(*layers)

        # Xavier initialization (helps PINN training convergence)
        self._init_weights()

    def _init_weights(self):
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def normalize_t(self, t):
        """Normalize time to [-1, 1] range."""
        return 2.0 * (t - self.t_min) / (self.t_max - self.t_min) - 1.0

    def forward(self, t):
        """
        Forward pass: time → [altitude, velocity].

        Args:
            t: Time tensor of shape (N, 1) or (N,)

        Returns:
            Tuple of (h, v) each of shape (N, 1)
        """
        if t.dim() == 1:
            t = t.unsqueeze(-1)

        t_norm = self.normalize_t(t)
        out = self.net(t_norm)

        # Scale outputs to physical units
        h = out[:, 0:1] * self.h_scale
        v = out[:, 1:2] * self.v_scale

        return h, v

    def predict(self, t_numpy):
        """
        Convenience method for numpy input/output.

        Args:
            t_numpy: numpy array of time values

        Returns:
            dict with 'h', 'v', 'a' numpy arrays
        """
        self.eval()
        t_tensor = torch.tensor(t_numpy, dtype=torch.float32).requires_grad_(True)

        with torch.no_grad():
            h, v = self.forward(t_tensor)

        # For acceleration, we need gradients
        t_tensor2 = torch.tensor(t_numpy, dtype=torch.float32).requires_grad_(True)
        h2, v2 = self.forward(t_tensor2)

        # dv/dt via autograd
        dv_dt = torch.autograd.grad(
            v2, t_tensor2,
            grad_outputs=torch.ones_like(v2),
            create_graph=False,
        )[0]

        return {
            "h": h.detach().numpy().flatten(),
            "v": v.detach().numpy().flatten(),
            "a": dv_dt.detach().numpy().flatten(),
        }
