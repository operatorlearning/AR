import os
import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import diags, eye as speye, kron
from scipy.sparse.linalg import splu
from scipy.spatial.distance import cdist


# ============================================================
# Configuration
# ============================================================
CONFIG = {
    # Reproducibility
    "seed": 42,

    # Data (full 3D grid including Dirichlet boundary -> 18^3 = 5832 interior points)
    "grid_size": 20,
    "n_samples": 500,
    "random_dim": 11,
    "length_scale": 1.0,

    # Model
    "trunk_input_dim": 3,
    "trunk_hidden": 512,
    "p": 512,

    # Training
    "epochs": 2,
    "lambda_": 1e-7,

    # Testing (independent unseen samples)
    "n_test": 50,
    "test_length_scale": 1.0,

    # Visualization
    "show_plots": True,
    "n_plot_samples": 1,
    "colormap": "RdYlBu_r",
    "interpolation": "bicubic",
    "dpi": 150,
    "save_path": None,
}
# ============================================================


def set_seed(seed=42):
    """Set random seeds for reproducible runs."""
    np.random.seed(seed)
    torch.manual_seed(seed)


class GRF3D:
    """3D Gaussian Random Field generator with RBF covariance and trilinear grid evaluation."""

    def __init__(self, begin=0.0, end=1.0, length_scale=1.0, n_coarse=11):
        self.begin = begin
        self.end = end
        self.n_coarse = n_coarse
        self.x = np.linspace(begin, end, num=n_coarse)
        xg, yg, zg = np.meshgrid(self.x, self.x, self.x, indexing="ij")
        coords = np.stack([xg.ravel(), yg.ravel(), zg.ravel()], axis=1)
        dist_sq = cdist(coords, coords, metric="sqeuclidean") / (length_scale ** 2)
        cov = np.exp(-0.5 * dist_sq)
        self.chol = np.linalg.cholesky(cov + 1e-10 * np.eye(n_coarse ** 3))

    def sample(self, n_samples, out_dim=20, mean=0.0):
        """Sample n_samples 3D fields evaluated on an out_dim^3 grid."""
        raw = (self.chol @ np.random.randn(self.n_coarse ** 3, n_samples)).T + mean
        coarse = raw.reshape(n_samples, self.n_coarse, self.n_coarse, self.n_coarse)
        if out_dim == self.n_coarse:
            return coarse

        target = np.linspace(self.begin, self.end, out_dim)
        xt, yt, zt = np.meshgrid(target, target, target, indexing="ij")
        points = np.stack([xt.ravel(), yt.ravel(), zt.ravel()], axis=1)

        fields = np.zeros((n_samples, out_dim, out_dim, out_dim), dtype=np.float64)
        for i in range(n_samples):
            interp = RegularGridInterpolator((self.x, self.x, self.x), coarse[i], method="linear")
            fields[i] = interp(points).reshape(out_dim, out_dim, out_dim)
        return fields


def solve_poisson_3d(f, epsilon=1.0):
    """Solve -epsilon * (u_xx + u_yy + u_zz) = f on [0, 1]^3 with homogeneous Dirichlet BC via 7-point FD."""
    n_samples, n_grid, _, _ = f.shape
    n_in = n_grid - 2
    h = 1.0 / (n_grid - 1)
    alpha = epsilon / (h ** 2)

    d1 = diags([-alpha, 2.0 * alpha, -alpha], [-1, 0, 1], shape=(n_in, n_in), format="csc")
    i1 = speye(n_in, format="csc")
    lap = (
        kron(kron(i1, i1, format="csc"), d1, format="csc")
        + kron(kron(i1, d1, format="csc"), i1, format="csc")
        + kron(kron(d1, i1, format="csc"), i1, format="csc")
    )
    lu = splu(lap)

    u = np.zeros_like(f, dtype=np.float64)
    for k in range(n_samples):
        rhs = f[k, 1:-1, 1:-1, 1:-1].ravel()
        u[k, 1:-1, 1:-1, 1:-1] = lu.solve(rhs).reshape(n_in, n_in, n_in)
    return u


def remove_3d_boundary(tensor):
    """Strip the outermost boundary layer of each 3D volume in a 4D tensor (N, D, H, W)."""
    if tensor.dim() != 4:
        raise ValueError(f"Input must be a 4D tensor, got {tensor.dim()}D")
    d, h, w = tensor.shape[-3], tensor.shape[-2], tensor.shape[-1]
    if d < 3 or h < 3 or w < 3:
        raise ValueError(f"Spatial size must be at least 3x3x3, got {d}x{h}x{w}")
    return tensor[:, 1:-1, 1:-1, 1:-1]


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


class FrozenCNN3DBranch(nn.Module):
    """Frozen random-projection Conv3D branch encoder."""

    def __init__(self, inner_size=18, hidden_dim=512):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(1, 8, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),
            nn.AvgPool3d(kernel_size=2, stride=2),
            nn.Conv3d(8, 16, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),
            nn.AvgPool3d(kernel_size=2, stride=2),
        )
        pooled = (inner_size // 2) // 2
        self.classifier = nn.Sequential(
            nn.Linear(16 * (pooled ** 3), 512),
            nn.Sigmoid(),
            nn.Linear(512, hidden_dim),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


class AlternatingRandONet3D:
    """3D Alternating RandONet with frozen Conv3D branch, frozen MLP trunk, and closed-form updates."""

    def __init__(self, inner_size=18, trunk_input_dim=3, trunk_hidden=512):
        self.branch = FrozenCNN3DBranch(inner_size=inner_size, hidden_dim=trunk_hidden).double()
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

    def fit(self, data_X, data_f, data_y, epochs=2, lambda_=1e-7, p=512):
        start_time = time.time()
        print(f"Training with {data_f.shape[0]} samples, {data_X.shape[0]} 3D points per sample")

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

            print(f"Epoch {epoch + 1:3d}/{epochs} | Train MSE: {loss:.6e} | Time: {time.time() - epoch_start:.3f}s")

        print(f"Training completed in {time.time() - start_time:.3f}s")
        return train_losses

    def predict(self, X, f):
        if f.dim() == 4:
            f = f.unsqueeze(1)
        with torch.no_grad():
            B = self._branch_hidden(f.double()).double()
            T = self._trunk_hidden(X.double()).double()
            return B @ self.branch_beta @ self.trunk_beta.T @ T.T


def visualize_3d_slices(xyz_grid, pred, true,
                        colormap="RdYlBu_r", interpolation="bicubic",
                        dpi=150, save_path=None):
    """Visualize x, y, and z midpoint cross-sectional slices with shared colorbars."""
    n_points = len(pred)
    inner_size = int(round(n_points ** (1.0 / 3.0)))

    X = xyz_grid[:, 0].reshape(inner_size, inner_size, inner_size)
    Y = xyz_grid[:, 1].reshape(inner_size, inner_size, inner_size)
    Z = xyz_grid[:, 2].reshape(inner_size, inner_size, inner_size)
    coords = np.unique(xyz_grid[:, 0])
    extent = [coords[0], coords[-1], coords[0], coords[-1]]

    pred_3d = pred.reshape(inner_size, inner_size, inner_size)
    true_3d = true.reshape(inner_size, inner_size, inner_size)
    mid = inner_size // 2

    vmin = min(pred.min(), true.min())
    vmax = max(pred.max(), true.max())

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), dpi=dpi)
    slice_specs = [
        (pred_3d[mid, :, :].T, true_3d[mid, :, :].T, f"Prediction: x={X[mid, 0, 0]:.2f}", "$y$", "$z$"),
        (pred_3d[:, mid, :].T, true_3d[:, mid, :].T, f"Prediction: y={Y[0, mid, 0]:.2f}", "$x$", "$z$"),
        (pred_3d[:, :, mid].T, true_3d[:, :, mid].T, f"Prediction: z={Z[0, 0, mid]:.2f}", "$x$", "$y$"),
    ]

    for col, (p_slice, t_slice, title, xlabel, ylabel) in enumerate(slice_specs):
        im_p = axes[0, col].imshow(
            p_slice, cmap=colormap, vmin=vmin, vmax=vmax,
            origin="lower", extent=extent, aspect="equal", interpolation=interpolation,
        )
        axes[0, col].set_title(title, fontsize=12, weight="bold")
        axes[0, col].set_xlabel(xlabel)
        axes[0, col].set_ylabel(ylabel)
        fig.colorbar(im_p, ax=axes[0, col], fraction=0.046, pad=0.04)

        im_t = axes[1, col].imshow(
            t_slice, cmap=colormap, vmin=vmin, vmax=vmax,
            origin="lower", extent=extent, aspect="equal", interpolation=interpolation,
        )
        axes[1, col].set_title("Reference Solution", fontsize=12, weight="bold")
        axes[1, col].set_xlabel(xlabel)
        axes[1, col].set_ylabel(ylabel)
        fig.colorbar(im_t, ax=axes[1, col], fraction=0.046, pad=0.04)

    plt.tight_layout()
    if save_path:
        root, ext = os.path.splitext(save_path)
        plt.savefig(f"{root}{ext}", bbox_inches="tight", dpi=dpi)
    if matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def main():
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    cfg = CONFIG
    set_seed(cfg["seed"])
    grid_size = cfg["grid_size"]
    inner_size = grid_size - 2

    # 3D interior spatial coordinates
    coords_in = torch.linspace(0.0, 1.0, grid_size)[1:-1]
    x_in, y_in, z_in = torch.meshgrid([coords_in, coords_in, coords_in], indexing="ij")
    xyz_grid = torch.stack([x_in.ravel(), y_in.ravel(), z_in.ravel()], dim=1).double()

    # Generate independent training data
    print("=== Solving 3D Poisson Equation with Alternating RandONet ===")
    t0 = time.time()
    grf_train = GRF3D(0.0, 1.0, length_scale=cfg["length_scale"], n_coarse=cfg["random_dim"])
    f_train_np = grf_train.sample(cfg["n_samples"], out_dim=grid_size)
    u_train_np = solve_poisson_3d(f_train_np)
    print(f"Generated {cfg['n_samples']} training volumes ({grid_size}^3 grid) in {time.time() - t0:.2f}s")

    f_train = torch.unsqueeze(remove_3d_boundary(torch.from_numpy(f_train_np)), 1).double()
    u_train = remove_3d_boundary(torch.from_numpy(u_train_np)).reshape(cfg["n_samples"], -1).double()
    print(f"Data shapes: xyz_grid={tuple(xyz_grid.shape)}, f_train={tuple(f_train.shape)}, u_train={tuple(u_train.shape)}")

    model = AlternatingRandONet3D(
        inner_size=inner_size,
        trunk_input_dim=cfg["trunk_input_dim"],
        trunk_hidden=cfg["trunk_hidden"],
    )

    model.fit(
        xyz_grid, f_train, u_train,
        epochs=cfg["epochs"],
        lambda_=cfg["lambda_"],
        p=cfg["p"],
    )

    # Evaluate on independent unseen 3D test samples
    grf_test = GRF3D(0.0, 1.0, length_scale=cfg["test_length_scale"], n_coarse=cfg["random_dim"])
    f_test_np = grf_test.sample(cfg["n_test"], out_dim=grid_size)
    u_test_np = solve_poisson_3d(f_test_np)

    f_test = torch.unsqueeze(remove_3d_boundary(torch.from_numpy(f_test_np)), 1).double()
    u_test = remove_3d_boundary(torch.from_numpy(u_test_np)).reshape(cfg["n_test"], -1).double()

    pred_test = model.predict(xyz_grid, f_test)
    mse_per_sample = torch.mean((pred_test - u_test) ** 2, dim=1)
    rel_l2_per_sample = LpLoss(p=2, reduction=False)(pred_test, u_test)

    print(f"\n=== Unseen 3D Test Evaluation ({cfg['n_test']} samples) ===")
    print(f"Test MSE         : {mse_per_sample.mean().item():.4e} +/- {mse_per_sample.std().item():.4e}")
    print(f"Test Relative L2 : {rel_l2_per_sample.mean().item():.4e} +/- {rel_l2_per_sample.std().item():.4e}")

    if cfg["show_plots"]:
        for idx in range(min(cfg["n_plot_samples"], cfg["n_test"])):
            visualize_3d_slices(
                xyz_grid.numpy(),
                pred_test[idx].numpy(),
                u_test[idx].numpy(),
                colormap=cfg["colormap"],
                interpolation=cfg["interpolation"],
                dpi=cfg["dpi"],
                save_path=cfg["save_path"],
            )


if __name__ == "__main__":
    main()
