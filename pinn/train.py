"""
Training loop for the Rocket PINN.

Uses a two-phase training strategy:
1. Adam optimizer for initial convergence (robust, handles noisy gradients)
2. L-BFGS optimizer for fine-tuning (quasi-Newton, faster final convergence)

Loss = L_data + λ_phys · L_physics + λ_ic · L_initial_conditions
"""

import torch
import torch.optim as optim
import numpy as np
import time


def data_loss(model, t_data, h_data):
    """MSE between network predictions and sensor altitude measurements."""
    t = t_data.reshape(-1, 1)
    h_pred, _ = model(t)
    return torch.mean((h_pred.squeeze() - h_data) ** 2)


def accel_data_loss(model, t_accel, a_data):
    """MSE between network acceleration and accelerometer readings."""
    t = t_accel.reshape(-1, 1).requires_grad_(True)
    _, v = model(t)

    # dv/dt via autograd
    dv_dt = torch.autograd.grad(
        v, t, grad_outputs=torch.ones_like(v),
        create_graph=True, retain_graph=True,
    )[0]

    return torch.mean((dv_dt.squeeze() - a_data) ** 2)


def initial_condition_loss(model, h0=0.0, v0=0.0):
    """Enforce initial conditions: h(0)=h0, v(0)=v0."""
    t0 = torch.tensor([[0.0]])
    h, v = model(t0)
    return (h.squeeze() - h0) ** 2 + (v.squeeze() - v0) ** 2


class TrainingHistory:
    """Records loss values during training."""

    def __init__(self):
        self.total_loss = []
        self.data_loss = []
        self.physics_loss = []
        self.ic_loss = []
        self.accel_loss = []
        self.epochs = []
        self.time_elapsed = []

    def record(self, epoch, total, data, physics, ic, accel, elapsed):
        self.epochs.append(epoch)
        self.total_loss.append(total)
        self.data_loss.append(data)
        self.physics_loss.append(physics)
        self.ic_loss.append(ic)
        self.accel_loss.append(accel)
        self.time_elapsed.append(elapsed)


def train(model, training_data, physics, config=None):
    """
    Train the PINN model.

    Args:
        model: RocketPINN instance
        training_data: dict from noise_model.create_pinn_training_data()
        physics: RocketPhysics instance
        config: dict of training hyperparameters (optional)

    Returns:
        TrainingHistory
    """
    # Default config
    cfg = {
        "adam_epochs": 5000,
        "adam_lr": 1e-3,
        "lbfgs_epochs": 500,
        "lbfgs_lr": 0.5,
        "lambda_physics": 1.0,
        "lambda_ic": 10.0,
        "lambda_accel": 0.1,
        "print_every": 500,
        "subsample_collocation": 1000,  # Use subset of collocation pts per step
    }
    if config:
        cfg.update(config)

    # Convert data to tensors
    t_data = torch.tensor(training_data["t_data"], dtype=torch.float32)
    h_data = torch.tensor(training_data["h_data"], dtype=torch.float32)
    t_accel = torch.tensor(training_data["a_data_t"], dtype=torch.float32)
    a_data = torch.tensor(training_data["a_data"], dtype=torch.float32)
    t_collocation = torch.tensor(training_data["t_collocation"], dtype=torch.float32)

    history = TrainingHistory()
    start_time = time.time()

    # ---- Phase 1: Adam ----
    print(f"Phase 1: Adam optimizer ({cfg['adam_epochs']} epochs, lr={cfg['adam_lr']})")
    optimizer = optim.Adam(model.parameters(), lr=cfg["adam_lr"])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg["adam_epochs"])

    for epoch in range(cfg["adam_epochs"]):
        optimizer.zero_grad()

        # Subsample collocation points for efficiency
        idx = np.random.choice(
            len(t_collocation), cfg["subsample_collocation"], replace=False
        )
        t_coll_batch = t_collocation[idx]

        # Compute losses
        from pinn.physics import physics_loss as phys_loss_fn

        l_data = data_loss(model, t_data, h_data)
        l_phys = phys_loss_fn(model, t_coll_batch, physics)
        l_ic = initial_condition_loss(model)
        l_accel = accel_data_loss(model, t_accel[::10], a_data[::10])  # subsample accel

        loss = (
            l_data
            + cfg["lambda_physics"] * l_phys
            + cfg["lambda_ic"] * l_ic
            + cfg["lambda_accel"] * l_accel
        )

        loss.backward()
        optimizer.step()
        scheduler.step()

        if (epoch + 1) % cfg["print_every"] == 0 or epoch == 0:
            elapsed = time.time() - start_time
            print(
                f"  Epoch {epoch+1:5d} | Loss: {loss.item():.4f} | "
                f"Data: {l_data.item():.4f} | Phys: {l_phys.item():.4f} | "
                f"IC: {l_ic.item():.4f} | Accel: {l_accel.item():.4f} | "
                f"Time: {elapsed:.1f}s"
            )

        history.record(
            epoch, loss.item(), l_data.item(), l_phys.item(),
            l_ic.item(), l_accel.item(), time.time() - start_time,
        )

    # ---- Phase 2: L-BFGS ----
    print(f"\nPhase 2: L-BFGS optimizer ({cfg['lbfgs_epochs']} iterations)")
    optimizer_lbfgs = optim.LBFGS(
        model.parameters(), lr=cfg["lbfgs_lr"],
        max_iter=20, history_size=50, line_search_fn="strong_wolfe",
    )

    for epoch in range(cfg["lbfgs_epochs"]):
        def closure():
            optimizer_lbfgs.zero_grad()

            from pinn.physics import physics_loss as phys_loss_fn

            l_data = data_loss(model, t_data, h_data)
            l_phys = phys_loss_fn(model, t_collocation, physics)
            l_ic = initial_condition_loss(model)
            l_accel = accel_data_loss(model, t_accel[::10], a_data[::10])

            loss = (
                l_data
                + cfg["lambda_physics"] * l_phys
                + cfg["lambda_ic"] * l_ic
                + cfg["lambda_accel"] * l_accel
            )
            loss.backward()
            return loss

        loss = optimizer_lbfgs.step(closure)

        total_epoch = cfg["adam_epochs"] + epoch
        if (epoch + 1) % 100 == 0 or epoch == 0:
            elapsed = time.time() - start_time

            # Recompute individual losses for logging
            with torch.no_grad():
                from pinn.physics import physics_loss as phys_loss_fn
                l_data = data_loss(model, t_data, h_data)

            print(
                f"  L-BFGS iter {epoch+1:4d} | Loss: {loss.item():.4f} | "
                f"Time: {elapsed:.1f}s"
            )

        history.record(
            total_epoch, loss.item(), 0, 0, 0, 0, time.time() - start_time,
        )

    total_time = time.time() - start_time
    print(f"\nTraining complete in {total_time:.1f}s")

    return history
