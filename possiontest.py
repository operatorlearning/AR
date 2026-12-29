import os
import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib
import matplotlib.pyplot as plt
from scipy import interpolate
from scipy.sparse import diags, eye as speye, kron
from scipy.sparse.linalg import splu
from scipy.spatial.distance import cdist


# ============================================================
# Configuration
# ============================================================
CONFIG = {
    # Reproducibility
    "seed": 42,

    # Data
    "sampling_points": 41,
    "n_samples": 600,
    "length_scale": 0.8,
    "random_dim": 11,

    # Model
    "conv_channels": 4,
    "branch_hidden1": 256,
    "branch_hidden2": 256,
    "trunk_input_dim": 2,
    "trunk_hidden": 512,
    "p": 384,

    # Training
    "epochs": 2,
    "lambda_": 1e-7,

    # Testing (independent unseen samples)
    "n_test": 50,
    "test_length_scale": 0.8,

    # Visualization
    "show_plots": True,
    "n_plot_samples": 1,
    "colormap": "viridis",
    "dpi": 150,
    "save_path": None,
}
# ============================================================


def set_seed(seed=42):
    """Set random seeds for reproducible runs."""
    np.random.seed(seed)
    torch.manual_seed(seed)


class GRF2D:
    """2D Gaussian Random Field generator with RBF covariance and cubic spline evaluation."""

    def __init__(self, begin=0.0, end=1.0, length_scale=0.8, n_coarse=11):
        self.n_coarse = n_coarse
        self.x = np.linspace(begin, end, num=n_coarse)
        xg, yg = np.meshgrid(self.x, self.x, indexing="ij")
        coords = np.stack([xg.ravel(), yg.ravel()], axis=1)
        dist_sq = cdist(coords, coords, metric="sqeuclidean") / (length_scale ** 2)
        cov = np.exp(-0.5 * dist_sq)
        self.chol = np.linalg.cholesky(cov + 1e-12 * np.eye(n_coarse ** 2))

    def sample(self, n_samples, out_dim=41, mean=0.0):
        """Sample n_samples smooth 2D fields evaluated on an out_dim x out_dim grid."""
        raw = (self.chol @ np.random.randn(self.n_coarse ** 2, n_samples)).T + mean
        coarse_fields = raw.reshape(n_samples, self.n_coarse, self.n_coarse)
        grid = np.linspace(self.x[0], self.x[-1], out_dim)
        fields = np.zeros((n_samples, out_dim, out_dim), dtype=np.float64)
        for i in range(n_samples):
            spline = interpolate.RectBivariateSpline(self.x, self.x, coarse_fields[i], kx=3, ky=3)
            fields[i] = spline(grid, grid)
        return fields


def solve_poisson_2d(f, epsilon=1.0):
    """Solve -epsilon * Delta u = f on [0, 1]^2 with homogeneous Dirichlet BC via 5-point FD."""
    n_samples, n_grid, _ = f.shape
    n_in = n_grid - 2
    h = 1.0 / (n_grid - 1)
    alpha = epsilon / (h ** 2)

    d1 = diags([-alpha, 2.0 * alpha, -alpha], [-1, 0, 1], shape=(n_in, n_in), format="csc")
    i1 = speye(n_in, format="csc")
    lap = kron(i1, d1, format="csc") + kron(d1, i1, format="csc")
    lu = splu(lap)

    u = np.zeros_like(f, dtype=np.float64)
    for k in range(n_samples):
        rhs = f[k, 1:-1, 1:-1].ravel()
        u[k, 1:-1, 1:-1] = lu.solve(rhs).reshape(n_in, n_in)
    return u


def remove_2d_outer(tensor):
    """Strip the outermost boundary layer of each 2D slice in a 3D tensor (N, H, W)."""
    if tensor.dim() != 3:
        raise ValueError(f"Input must be a 3D tensor, got {tensor.dim()}D")
    h, w = tensor.shape[-2], tensor.shape[-1]
    if h < 3 or w < 3:
        raise ValueError(f"Spatial size must be at least 3x3, got {h}x{w}")
    return tensor[..., 1:-1, 1:-1]


class LpLoss:
    """Relative Lp error metric."""

    def __init__(self, p=2, size_average=True, reduction=True):
        self.p = p
        self.size_average = size_average
        self.reduction = reduction

    def __call__(self, pred, target):
        n_examples = pred.size(0)
        diff_norms = torch.norm(pred.reshape(n_examples, -1) - target.reshape(n_examples, -1), self.p, dim=1)
        target_norms = torch.norm(target.reshape(n_examples, -1), self.p, dim=1)
        rel = diff_norms / (target_norms + 1e-12)
        if not self.reduction:
            return rel
        return torch.mean(rel) if self.size_average else torch.sum(rel)


class FrozenCNNBranch(nn.Module):
    """Frozen random-projection CNN branch encoder."""

    def __init__(self, input_size, conv_channels=4, hidden1=256, hidden2=256):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, conv_channels, kernel_size=2, stride=1, padding=0),
            nn.Sigmoid(),
            nn.AvgPool2d(kernel_size=2, stride=2),
        )
        pooled = ((input_size - 1) - 2) // 2 + 1
        self.classifier = nn.Sequential(
            nn.Linear(conv_channels * pooled * pooled, hidden1),
            nn.Sigmoid(),
            nn.Linear(hidden1, hidden2),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


class AlternatingRandONet2D:
    """Alternating RandONet with frozen random branch/trunk projections and closed-form updates."""

    def __init__(self, input_size, conv_channels, branch_hidden1, branch_hidden2,
                 trunk_input_dim, trunk_hidden):
        self.branch = FrozenCNNBranch(
            input_size=input_size,
            conv_channels=conv_channels,
            hidden1=branch_hidden1,
            hidden2=branch_hidden2,
        ).double()
        self.trunk_W1 = torch.randn(trunk_input_dim, trunk_hidden * 2).double()
        self.trunk_b1 = torch.randn(1, trunk_hidden * 2).double()
        self.trunk_W2 = torch.randn(trunk_hidden * 2, trunk_hidden).double()
        self.trunk_b2 = torch.randn(1, trunk_hidden).double()
        self.branch_beta = None
        self.trunk_beta = None

    def _branch_hidden(self, f):
        return self.branch(f)

    def _trunk_hidden(self, x):
        return torch.sigmoid(
            torch.sigmoid(x @ self.trunk_W1 + self.trunk_b1) @ self.trunk_W2 + self.trunk_b2
        )

    def fit(self, data_X, data_f, data_y, epochs=2, lambda_=1e-7, p=384):
        start_time = time.time()
        n_samples = data_f.shape[0]
        n_points = data_X.shape[0]
        print(f"Training with {n_samples} samples, {n_points} spatial points per sample")

        with torch.no_grad():
            B = self._branch_hidden(data_f).double()
            T = self._trunk_hidden(data_X).double()
        print(f"Hidden feature shapes: B={tuple(B.shape)}, T={tuple(T.shape)}")

        eye_b = lambda_ * torch.eye(B.shape[1], dtype=torch.float64)
        eye_t = lambda_ * torch.eye(T.shape[1], dtype=torch.float64)
        eye_p = lambda_ * torch.eye(p, dtype=torch.float64)

        self.branch_beta = torch.randn(B.shape[1], p, dtype=torch.float64)
        self.trunk_beta = torch.randn(T.shape[1], p, dtype=torch.float64)

        train_losses = []
        for epoch in range(epochs):
            epoch_start = time.time()

            # Step 1: fix trunk_beta, solve for branch_beta in closed form
            VT_T = self.trunk_beta.T @ T.T
            left_b = torch.linalg.solve(B.T @ B + eye_b, B.T @ data_y @ VT_T.T)
            self.branch_beta = torch.linalg.solve(VT_T @ VT_T.T + eye_p, left_b.T).T

            # Step 2: fix branch_beta, solve for trunk_beta in closed form
            BT_W = B @ self.branch_beta
            left_t = torch.linalg.solve(BT_W.T @ BT_W + eye_p, BT_W.T @ data_y @ T)
            V_T = torch.linalg.solve(T.T @ T + eye_t, left_t.T).T
            self.trunk_beta = V_T.T

            with torch.no_grad():
                u_pred = B @ self.branch_beta @ self.trunk_beta.T @ T.T
                loss = torch.mean((u_pred - data_y) ** 2).item()
                train_losses.append(loss)

            epoch_time = time.time() - epoch_start
            print(f"Epoch {epoch + 1:3d}/{epochs} | Train MSE: {loss:.6e} | Time: {epoch_time:.3f}s")

        total_time = time.time() - start_time
        print(f"Training completed in {total_time:.3f}s")
        return train_losses

    def predict(self, X, f):
        if f.dim() == 3:
            f = f.unsqueeze(1)
        with torch.no_grad():
            B = self._branch_hidden(f.double()).double()
            T = self._trunk_hidden(X.double()).double()
            return B @ self.branch_beta @ self.trunk_beta.T @ T.T


def visualize_results(X_test, pred, true,
                      figsize=(12, 5), dpi=150, save_path=None, colormap="viridis"):
    """Plot 2D contour comparison, pointwise error surface, and 3D surfaces with shared colorbars."""
    x_coords = np.unique(X_test[:, 0])
    y_coords = np.unique(X_test[:, 1])
    X_grid, Y_grid = np.meshgrid(x_coords, y_coords, indexing="ij")

    pred_grid = pred.reshape(len(x_coords), len(y_coords))
    true_grid = true.reshape(len(x_coords), len(y_coords))
    vmin = min(pred.min(), true.min())
    vmax = max(pred.max(), true.max())

    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        pass

    # 2D contour comparison
    fig, axes = plt.subplots(1, 2, figsize=figsize, dpi=dpi)
    for ax, data, title in zip(axes, [pred_grid, true_grid], ["Model Prediction", "Reference Solution"]):
        im = ax.contourf(X_grid, Y_grid, data, levels=100, cmap=colormap, vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(title, fontsize=14, weight="bold")
        ax.set_xlabel("$x$")
        ax.set_ylabel("$y$")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=dpi)
    if matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)

    # Pointwise error surface
    error_grid = pred_grid - true_grid
    vmax_err = max(np.max(np.abs(error_grid)), 1e-12)
    fig_err = plt.figure(figsize=(8, 6), dpi=dpi, facecolor="white")
    ax_err = fig_err.add_subplot(111, projection="3d")
    norm_err = plt.Normalize(-vmax_err, vmax_err)
    ax_err.plot_surface(
        X_grid, Y_grid, error_grid,
        cmap="PiYG", norm=norm_err, linewidth=0.3, edgecolor="gray", alpha=0.85,
        rcount=30, ccount=30,
    )
    mappable = plt.cm.ScalarMappable(cmap=plt.cm.PiYG, norm=norm_err)
    mappable.set_array(error_grid)
    cbar = fig_err.colorbar(mappable, ax=ax_err, shrink=0.5, aspect=15, pad=0.05)
    cbar.set_label("Error", fontsize=10, color="dimgray", labelpad=8)
    ax_err.set_title("Pointwise Error", fontsize=13, weight="bold", pad=10)
    ax_err.set_xlabel("$x$", labelpad=8, fontsize=11)
    ax_err.set_ylabel("$y$", labelpad=8, fontsize=11)
    ax_err.set_zlabel("Error", labelpad=8, fontsize=11)
    ax_err.set_zlim(-vmax_err * 1.2, vmax_err * 1.2)
    ax_err.view_init(elev=25, azim=-60)
    ax_err.set_box_aspect([1, 1, 0.6])
    plt.tight_layout()
    if save_path:
        root, ext = os.path.splitext(save_path)
        plt.savefig(f"{root}_err{ext}", bbox_inches="tight", dpi=dpi)
    if matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig_err)

    # 3D surface comparison
    fig3d = plt.figure(figsize=(13, 5), dpi=dpi, facecolor="white")
    for col, (data, title) in enumerate(zip([pred_grid, true_grid], ["Model Prediction", "Reference Solution"])):
        ax = fig3d.add_subplot(1, 2, col + 1, projection="3d")
        surf = ax.plot_surface(
            X_grid, Y_grid, data,
            cmap="coolwarm", vmin=vmin, vmax=vmax,
            linewidth=0, antialiased=True, alpha=0.95, rcount=60, ccount=60,
        )
        offset = vmin - 0.15 * (vmax - vmin)
        ax.contourf(X_grid, Y_grid, data, zdir="z", offset=offset, levels=20, cmap="coolwarm", alpha=0.4)
        ax.set_title(title, fontsize=13, weight="bold", pad=10)
        ax.set_xlabel("$x$", labelpad=6)
        ax.set_ylabel("$y$", labelpad=6)
        ax.set_zlim(offset, vmax)
        ax.view_init(elev=25, azim=-60)
        cbar_ax = fig3d.add_axes([0.47 if col == 0 else 0.955, 0.20, 0.010, 0.55])
        fig3d.colorbar(surf, cax=cbar_ax)
    fig3d.subplots_adjust(left=0.01, right=0.945, top=0.93, bottom=0.07, wspace=0.15)
    if save_path:
        root, ext = os.path.splitext(save_path)
        plt.savefig(f"{root}_3d{ext}", bbox_inches="tight", dpi=dpi)
    if matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig3d)


def main():
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    cfg = CONFIG
    set_seed(cfg["seed"])
    sp = cfg["sampling_points"]

    # Interior coordinate grid
    x = torch.linspace(0.0, 1.0, sp)[1:-1]
    y = torch.linspace(0.0, 1.0, sp)[1:-1]
    x_grid, y_grid = torch.meshgrid([x, y], indexing="ij")
    xy_grid = torch.cat([x_grid.reshape(-1, 1), y_grid.reshape(-1, 1)], dim=1).double()

    # Generate independent training and testing datasets
    grf_train = GRF2D(0.0, 1.0, length_scale=cfg["length_scale"], n_coarse=cfg["random_dim"])
    f_train_np = grf_train.sample(cfg["n_samples"], out_dim=sp)
    u_train_np = solve_poisson_2d(f_train_np)

    f_train = torch.unsqueeze(remove_2d_outer(torch.from_numpy(f_train_np)), 1).double()
    u_train = remove_2d_outer(torch.from_numpy(u_train_np)).reshape(cfg["n_samples"], -1).double()

    print("=== Solving 2D Poisson Equation with Alternating RandONet ===")
    print(f"Data shapes: xy_grid={tuple(xy_grid.shape)}, f_train={tuple(f_train.shape)}, u_train={tuple(u_train.shape)}")

    model = AlternatingRandONet2D(
        input_size=sp - 2,
        conv_channels=cfg["conv_channels"],
        branch_hidden1=cfg["branch_hidden1"],
        branch_hidden2=cfg["branch_hidden2"],
        trunk_input_dim=cfg["trunk_input_dim"],
        trunk_hidden=cfg["trunk_hidden"],
    )

    model.fit(
        xy_grid, f_train, u_train,
        epochs=cfg["epochs"],
        lambda_=cfg["lambda_"],
        p=cfg["p"],
    )

    # Evaluate on independent unseen test samples
    grf_test = GRF2D(0.0, 1.0, length_scale=cfg["test_length_scale"], n_coarse=cfg["random_dim"])
    f_test_np = grf_test.sample(cfg["n_test"], out_dim=sp)
    u_test_np = solve_poisson_2d(f_test_np)

    f_test = torch.unsqueeze(remove_2d_outer(torch.from_numpy(f_test_np)), 1).double()
    u_test = remove_2d_outer(torch.from_numpy(u_test_np)).reshape(cfg["n_test"], -1).double()

    pred_test = model.predict(xy_grid, f_test)
    mse_per_sample = torch.mean((pred_test - u_test) ** 2, dim=1)
    rel_l2_per_sample = LpLoss(p=2, reduction=False)(pred_test, u_test)

    print(f"\n=== Unseen Test Evaluation ({cfg['n_test']} samples) ===")
    print(f"Test MSE         : {mse_per_sample.mean().item():.4e} +/- {mse_per_sample.std().item():.4e}")
    print(f"Test Relative L2 : {rel_l2_per_sample.mean().item():.4e} +/- {rel_l2_per_sample.std().item():.4e}")

    if cfg["show_plots"]:
        for idx in range(min(cfg["n_plot_samples"], cfg["n_test"])):
            visualize_results(
                xy_grid.numpy(),
                pred_test[idx].numpy(),
                u_test[idx].numpy(),
                dpi=cfg["dpi"],
                save_path=cfg["save_path"],
                colormap=cfg["colormap"],
            )


if __name__ == "__main__":
    main()
