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
    "n_samples": 200,
    "length_scale": 0.7,
    "random_dim": 11,

    # Model
    "conv_channels": 2,
    "trunk_hidden_dim": 128,
    "p": 128,

    # Training (unsupervised physics-informed)
    "epochs": 1,
    "lambda_b": 1e-7,
    "lambda_t": 1e-7,
    "c_bd": 3.0,

    # Testing (independent unseen samples evaluated against FD reference)
    "n_test": 50,
    "test_length_scale": 0.7,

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

    def __init__(self, begin=0.0, end=1.0, length_scale=0.7, n_coarse=11):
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
    """Reference FD solver for -epsilon * Delta u = f (used only for test evaluation)."""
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

    def __init__(self, input_dim, conv_channels=2, output_dim=128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, conv_channels, kernel_size=2, stride=1, padding=0),
            nn.Sigmoid(),
            nn.AvgPool2d(kernel_size=2, stride=2),
        )
        pooled = ((input_dim - 1) - 2) // 2 + 1
        self.classifier = nn.Sequential(
            nn.Linear(conv_channels * pooled * pooled, 256),
            nn.Sigmoid(),
            nn.Linear(256, output_dim),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


class PIAlternatingRandONet2D:
    """Physics-Informed Alternating RandONet for 2D Poisson equation (no solution labels needed)."""

    def __init__(self, trunk_input_dim, trunk_hidden_dim, input_dim, conv_channels=2):
        self.branch = FrozenCNNBranch(
            input_dim=input_dim,
            conv_channels=conv_channels,
            output_dim=trunk_hidden_dim,
        ).double()
        self.trunk_W = torch.randn(trunk_input_dim, trunk_hidden_dim).double()
        self.trunk_b = torch.randn(1, trunk_hidden_dim).double()
        self.branch_beta = None
        self.trunk_beta = None

    def _branch_hidden(self, f):
        return self.branch(f)

    def _trunk_hidden(self, x):
        return torch.sigmoid(x @ self.trunk_W + self.trunk_b)

    def _pde_negative_laplacian(self, x):
        """Analytic differential feature: -Delta(sigmoid(x W + b))."""
        W_x = self.trunk_W[0:1, :]
        W_y = self.trunk_W[1:2, :]
        z = x @ self.trunk_W + self.trunk_b
        sig = torch.sigmoid(z)
        dsig = sig * (1.0 - sig)
        d2sig = dsig * (1.0 - 2.0 * sig)
        return -(d2sig * (W_x ** 2) + d2sig * (W_y ** 2))

    def fit(self, data_X_pde, data_X_bd, data_f, data_y_pde, data_y_bd,
            epochs=1, lambda_b=1e-7, lambda_t=1e-7, p=128, c_bd=3.0):
        start_time = time.time()
        n_samples = data_f.shape[0]
        n_pde = data_X_pde.shape[0]
        n_bd = data_X_bd.shape[0]
        print(f"Training PI-Alternating RandONet (unsupervised)")
        print(f"  Samples: {n_samples} | Interior PDE pts: {n_pde} | Boundary pts: {n_bd}")

        with torch.no_grad():
            B = self._branch_hidden(data_f).double()
            T_pde = self._pde_negative_laplacian(data_X_pde)
            T_bd = self._trunk_hidden(data_X_bd)
            sqrt_c_bd = float(np.sqrt(c_bd))
            T = torch.cat([T_pde, sqrt_c_bd * T_bd], dim=0)
            data_y = torch.cat([data_y_pde, sqrt_c_bd * data_y_bd], dim=1)

        print(f"Hidden feature shapes: B={tuple(B.shape)}, T_phys={tuple(T.shape)}")

        eye_b = lambda_b * torch.eye(B.shape[1], dtype=torch.float64)
        eye_pb = lambda_b * torch.eye(p, dtype=torch.float64)
        eye_pt = lambda_t * torch.eye(p, dtype=torch.float64)
        eye_t = lambda_t * torch.eye(T.shape[1], dtype=torch.float64)

        self.branch_beta = torch.randn(B.shape[1], p, dtype=torch.float64)
        self.trunk_beta = torch.randn(T.shape[1], p, dtype=torch.float64)

        history = {"total": [], "pde": [], "bd": []}
        for epoch in range(epochs):
            # Step 1: fix trunk_beta, solve for branch_beta
            VT_T = self.trunk_beta.T @ T.T
            left_b = torch.linalg.solve(B.T @ B + eye_b, B.T @ data_y @ VT_T.T)
            self.branch_beta = torch.linalg.solve(VT_T @ VT_T.T + eye_pb, left_b.T).T

            # Step 2: fix branch_beta, solve for trunk_beta
            BT_W = B @ self.branch_beta
            left_t = torch.linalg.solve(BT_W.T @ BT_W + eye_pt, BT_W.T @ data_y @ T)
            V_T = torch.linalg.solve(T.T @ T + eye_t, left_t.T).T
            self.trunk_beta = V_T.T

            with torch.no_grad():
                u_phys = B @ self.branch_beta @ self.trunk_beta.T @ T.T
                pde_loss = torch.mean((u_phys[:, :n_pde] - data_y_pde) ** 2).item()
                bd_loss = torch.mean((u_phys[:, n_pde:] / sqrt_c_bd - data_y_bd) ** 2).item()
                total_loss = pde_loss + c_bd * bd_loss
                history["total"].append(total_loss)
                history["pde"].append(pde_loss)
                history["bd"].append(bd_loss)
                print(
                    f"Epoch {epoch + 1:3d}/{epochs} | Total: {total_loss:.6e} | "
                    f"PDE: {pde_loss:.6e} | BD: {bd_loss:.6e}"
                )

        print(f"Training completed in {time.time() - start_time:.3f}s")
        return history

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

    # Interior and unique boundary collocation grids
    x = torch.linspace(0.0, 1.0, sp)
    y = torch.linspace(0.0, 1.0, sp)
    x_in, y_in = x[1:-1], y[1:-1]

    x_grid_in, y_grid_in = torch.meshgrid([x_in, y_in], indexing="ij")
    xy_grid_in = torch.cat([x_grid_in.reshape(-1, 1), y_grid_in.reshape(-1, 1)], dim=1).double()

    x_bd, y_bd = torch.tensor([0.0, 1.0]), torch.tensor([0.0, 1.0])
    x_grid_bd1, y_grid_bd1 = torch.meshgrid([x_bd, y], indexing="ij")
    x_grid_bd2, y_grid_bd2 = torch.meshgrid([x, y_bd], indexing="ij")
    xy_grid_bd = torch.cat([
        torch.cat([x_grid_bd1.reshape(-1, 1), y_grid_bd1.reshape(-1, 1)], dim=1),
        torch.cat([x_grid_bd2.reshape(-1, 1), y_grid_bd2.reshape(-1, 1)], dim=1),
    ], dim=0).double()
    xy_grid_bd = torch.unique(xy_grid_bd, dim=0)

    # Unsupervised training inputs (source fields only; no PDE solutions needed)
    n_samples = cfg["n_samples"]
    grf_train = GRF2D(0.0, 1.0, length_scale=cfg["length_scale"], n_coarse=cfg["random_dim"])
    f_train_np = grf_train.sample(n_samples, out_dim=sp)
    f_train = torch.unsqueeze(torch.from_numpy(f_train_np), 1).double()
    data_y_pde = f_train[:, :, 1:-1, 1:-1].reshape(n_samples, -1).double()
    data_y_bd = torch.zeros(n_samples, xy_grid_bd.shape[0], dtype=torch.float64)

    print("=== Solving 2D Poisson Equation with PI-Alternating RandONet ===")
    model = PIAlternatingRandONet2D(
        trunk_input_dim=2,
        trunk_hidden_dim=cfg["trunk_hidden_dim"],
        input_dim=sp,
        conv_channels=cfg["conv_channels"],
    )

    model.fit(
        data_X_pde=xy_grid_in,
        data_X_bd=xy_grid_bd,
        data_f=f_train,
        data_y_pde=data_y_pde,
        data_y_bd=data_y_bd,
        epochs=cfg["epochs"],
        lambda_b=cfg["lambda_b"],
        lambda_t=cfg["lambda_t"],
        p=cfg["p"],
        c_bd=cfg["c_bd"],
    )

    # Evaluate against independent FD reference solutions on unseen test samples
    grf_test = GRF2D(0.0, 1.0, length_scale=cfg["test_length_scale"], n_coarse=cfg["random_dim"])
    f_test_np = grf_test.sample(cfg["n_test"], out_dim=sp)
    u_test_np = solve_poisson_2d(f_test_np)

    f_test = torch.unsqueeze(torch.from_numpy(f_test_np), 1).double()
    u_test_interior = torch.from_numpy(u_test_np[:, 1:-1, 1:-1]).reshape(cfg["n_test"], -1).double()

    pred_test = model.predict(xy_grid_in, f_test)
    mse_per_sample = torch.mean((pred_test - u_test_interior) ** 2, dim=1)
    rel_l2_per_sample = LpLoss(p=2, reduction=False)(pred_test, u_test_interior)

    print(f"\n=== Unseen Test Evaluation ({cfg['n_test']} samples) ===")
    print(f"Test MSE         : {mse_per_sample.mean().item():.4e} +/- {mse_per_sample.std().item():.4e}")
    print(f"Test Relative L2 : {rel_l2_per_sample.mean().item():.4e} +/- {rel_l2_per_sample.std().item():.4e}")

    if cfg["show_plots"]:
        for idx in range(min(cfg["n_plot_samples"], cfg["n_test"])):
            visualize_results(
                xy_grid_in.numpy(),
                pred_test[idx].numpy(),
                u_test_interior[idx].numpy(),
                dpi=cfg["dpi"],
                save_path=cfg["save_path"],
                colormap=cfg["colormap"],
            )


if __name__ == "__main__":
    main()
