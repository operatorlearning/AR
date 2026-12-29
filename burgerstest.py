import os
import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib
import matplotlib.pyplot as plt
from scipy import interpolate
from scipy.spatial.distance import cdist


# ============================================================
# Configuration
# ============================================================
class Config:
    """Hyperparameters for the 1D+time viscous Burgers equation benchmark."""
    seed = 42

    # Physical parameters
    L = 1.0
    T = 1.0
    nu = 0.01

    # Spatiotemporal grid
    Nt = 40
    Nx = 20

    # GRF parameters
    random_dim = 11
    length_scale = 0.8

    # Branch CNN parameters
    input_height = 38  # Nt - 2
    input_width = 18   # Nx - 2
    conv_channels = 4
    cnn_hidden_dim1 = 512
    cnn_hidden_dim2 = 512

    # Trunk MLP parameters
    trunk_input_dim = 2
    trunk_hidden = 512

    # Training parameters
    n_samples = 512
    epochs = 2
    rank_p = 600
    lambda_reg = 1e-5
    branch_elm_scale = 3.0
    trunk_elm_scale = 1.0

    # Testing parameters (independent unseen samples)
    n_test_samples = 50

    # Visualization parameters
    show_plots = True
    n_plot_samples = 1
    figsize = (12, 5)
    dpi = 150
    colormap = "turbo"
    colormap_3d = "plasma"
    colormap_error = "seismic"
    save_path = None


def set_seed(seed=42):
    """Set random seeds for reproducible runs."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def solve_burgers_1d(f, Nt, Nx, nu=Config.nu, L=Config.L, T=Config.T):
    """Upwind/central FD solver for u_t + u * u_x = nu * u_xx + f with zero IC and Dirichlet BC."""
    n_samples = f.shape[0]
    dx = L / Nx
    dt = T / Nt
    u = np.zeros((n_samples, Nt + 1, Nx + 1), dtype=np.float64)
    for n in range(Nt):
        un = u[:, n, :]
        u_c = un[:, 1:-1]
        u_l = un[:, :-2]
        u_r = un[:, 2:]
        conv = np.where(u_c > 0.0, u_c * (u_c - u_l) / dx, u_c * (u_r - u_c) / dx)
        diff = nu * (u_r - 2.0 * u_c + u_l) / (dx ** 2)
        u[:, n + 1, 1:-1] = u_c - dt * conv + dt * diff + dt * f[:, n, 1:-1]
    return u


class GRF2D:
    """2D Gaussian Random Field generator over (t, x) using cubic spline evaluation."""

    def __init__(self, begin=0.0, end=1.0, length_scale=0.8, n_coarse=11):
        self.n_coarse = n_coarse
        self.x = np.linspace(begin, end, num=n_coarse)
        xg, yg = np.meshgrid(self.x, self.x, indexing="ij")
        coords = np.stack([xg.ravel(), yg.ravel()], axis=1)
        dist_sq = cdist(coords, coords, metric="sqeuclidean") / (length_scale ** 2)
        cov = np.exp(-0.5 * dist_sq)
        self.chol = np.linalg.cholesky(cov + 1e-12 * np.eye(n_coarse ** 2))

    def sample(self, n_samples, Nt=Config.Nt, Nx=Config.Nx, mean=0.0):
        raw = (self.chol @ np.random.randn(self.n_coarse ** 2, n_samples)).T + mean
        coarse_fields = raw.reshape(n_samples, self.n_coarse, self.n_coarse)
        t_grid = np.linspace(self.x[0], self.x[-1], Nt)
        x_grid = np.linspace(self.x[0], self.x[-1], Nx)
        fields = np.zeros((n_samples, Nt, Nx), dtype=np.float64)
        for i in range(n_samples):
            spline = interpolate.RectBivariateSpline(self.x, self.x, coarse_fields[i], kx=3, ky=3)
            fields[i] = spline(t_grid, x_grid)
        return fields


def remove_2d_outer(tensor):
    """Strip the outermost border of each 2D slice in a 3D tensor (N, Nt, Nx)."""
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
    """Frozen random-projection CNN branch encoder with uniform ELM initialization."""

    def __init__(self, input_height=Config.input_height, input_width=Config.input_width,
                 conv_channels=Config.conv_channels, elm_scale=Config.branch_elm_scale):
        super().__init__()
        self.elm_scale = elm_scale
        self.features = nn.Sequential(
            nn.Conv2d(1, conv_channels, kernel_size=2, stride=1, padding=0),
            nn.Sigmoid(),
            nn.AvgPool2d(kernel_size=2, stride=2),
        )
        dim_h = ((input_height - 1) - 2) // 2 + 1
        dim_w = ((input_width - 1) - 2) // 2 + 1
        self.classifier = nn.Sequential(
            nn.Linear(conv_channels * dim_h * dim_w, Config.cnn_hidden_dim1),
            nn.Sigmoid(),
            nn.Linear(Config.cnn_hidden_dim1, Config.cnn_hidden_dim2),
            nn.Sigmoid(),
        )
        self._elm_init()

    def _elm_init(self):
        """Fan-in scaled uniform ELM initialization to prevent sigmoid saturation."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                fan_in = module.in_channels * module.kernel_size[0] * module.kernel_size[1]
                bound = self.elm_scale / np.sqrt(fan_in)
                nn.init.uniform_(module.weight, -bound, bound)
                if module.bias is not None:
                    nn.init.uniform_(module.bias, -bound, bound)
            elif isinstance(module, nn.Linear):
                bound = self.elm_scale / np.sqrt(module.in_features)
                nn.init.uniform_(module.weight, -bound, bound)
                if module.bias is not None:
                    nn.init.uniform_(module.bias, -bound, bound)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


class AlternatingRandONet:
    """Alternating RandONet with uniform ELM initialization and two-sided ridge updates."""

    def __init__(self, trunk_input_dim=Config.trunk_input_dim, trunk_hidden=Config.trunk_hidden,
                 branch_elm_scale=Config.branch_elm_scale, trunk_elm_scale=Config.trunk_elm_scale):
        self.elm_scale = trunk_elm_scale
        self.branch = FrozenCNNBranch(elm_scale=branch_elm_scale).double()
        self.trunk_W1 = torch.empty(trunk_input_dim, trunk_hidden * 2).uniform_(-trunk_elm_scale, trunk_elm_scale).double()
        self.trunk_b1 = torch.empty(1, trunk_hidden * 2).uniform_(-trunk_elm_scale, trunk_elm_scale).double()
        self.trunk_W2 = torch.empty(trunk_hidden * 2, trunk_hidden).uniform_(-trunk_elm_scale, trunk_elm_scale).double()
        self.trunk_b2 = torch.empty(1, trunk_hidden).uniform_(-trunk_elm_scale, trunk_elm_scale).double()
        self.branch_beta = None
        self.trunk_beta = None

    def _branch_hidden(self, f):
        return self.branch(f)

    def _trunk_hidden(self, x):
        return torch.sigmoid(
            torch.sigmoid(x @ self.trunk_W1 + self.trunk_b1) @ self.trunk_W2 + self.trunk_b2
        )

    def fit(self, data_X, data_f, data_y, epochs=Config.epochs, lambda_=Config.lambda_reg, p=Config.rank_p):
        start_time = time.time()
        print(f"Training with {data_f.shape[0]} samples, {data_X.shape[0]} points per sample")

        with torch.no_grad():
            B = self._branch_hidden(data_f).double()
            T = self._trunk_hidden(data_X).double()
        print(f"Hidden feature shapes: B={tuple(B.shape)}, T={tuple(T.shape)}")

        eye_b = lambda_ * torch.eye(B.shape[1], dtype=torch.float64)
        eye_t = lambda_ * torch.eye(T.shape[1], dtype=torch.float64)
        eye_p = lambda_ * torch.eye(p, dtype=torch.float64)

        self.branch_beta = torch.empty(B.shape[1], p, dtype=torch.float64).uniform_(-self.elm_scale, self.elm_scale)
        self.trunk_beta = torch.empty(T.shape[1], p, dtype=torch.float64).uniform_(-self.elm_scale, self.elm_scale)

        train_losses = []
        for epoch in range(epochs):
            epoch_start = time.time()

            # Step 1: fix trunk_beta, solve for branch_beta
            VT_T = self.trunk_beta.T @ T.T
            left_b = torch.linalg.solve(B.T @ B + eye_b, B.T @ data_y @ VT_T.T)
            self.branch_beta = torch.linalg.solve(VT_T @ VT_T.T + eye_p, left_b.T).T

            # Step 2: fix branch_beta, solve for trunk_beta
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
        if f.dim() == 3:
            f = f.unsqueeze(1)
        with torch.no_grad():
            B = self._branch_hidden(f.double()).double()
            T = self._trunk_hidden(X.double()).double()
            return B @ self.branch_beta @ self.trunk_beta.T @ T.T


def visualize_results(X_test, pred, true,
                      figsize=Config.figsize, dpi=Config.dpi,
                      save_path=Config.save_path,
                      colormap=Config.colormap,
                      colormap_3d=Config.colormap_3d,
                      colormap_error=Config.colormap_error):
    """Plot 2D spatiotemporal heatmaps, pointwise error surface, and 3D surfaces."""
    t_coords = np.unique(X_test[:, 0])
    x_coords = np.unique(X_test[:, 1])
    T_grid, X_grid = np.meshgrid(t_coords, x_coords, indexing="ij")

    pred_grid = pred.reshape(len(t_coords), len(x_coords))
    true_grid = true.reshape(len(t_coords), len(x_coords))
    vmin = min(pred.min(), true.min())
    vmax = max(pred.max(), true.max())

    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        pass

    # 2D heatmap comparison
    fig, axes = plt.subplots(1, 2, figsize=figsize, dpi=dpi)
    for ax, data, title in zip(axes, [pred_grid, true_grid], ["Model Prediction", "Reference Solution"]):
        im = ax.contourf(X_grid, T_grid, data, levels=100, cmap=colormap, vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(title, fontsize=14, weight="bold")
        ax.set_xlabel("$x$")
        ax.set_ylabel("$t$")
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
        X_grid, T_grid, error_grid,
        cmap=colormap_error, norm=norm_err, linewidth=0.3, edgecolor="gray", alpha=0.85,
        rcount=30, ccount=30,
    )
    mappable = plt.cm.ScalarMappable(cmap=colormap_error, norm=norm_err)
    mappable.set_array(error_grid)
    cbar = fig_err.colorbar(mappable, ax=ax_err, shrink=0.5, aspect=15, pad=0.05)
    cbar.set_label("Error", fontsize=10, color="dimgray", labelpad=8)
    ax_err.set_title("Pointwise Error", fontsize=13, weight="bold", pad=10)
    ax_err.set_xlabel("$x$", labelpad=8, fontsize=11)
    ax_err.set_ylabel("$t$", labelpad=8, fontsize=11)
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
            X_grid, T_grid, data,
            cmap=colormap_3d, vmin=vmin, vmax=vmax,
            linewidth=0, antialiased=True, alpha=0.95, rcount=60, ccount=60,
        )
        offset = vmin - 0.15 * (vmax - vmin)
        ax.contourf(X_grid, T_grid, data, zdir="z", offset=offset, levels=20, cmap=colormap_3d, alpha=0.4)
        ax.set_title(title, fontsize=13, weight="bold", pad=10)
        ax.set_xlabel("$x$", labelpad=6)
        ax.set_ylabel("$t$", labelpad=6)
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
    set_seed(Config.seed)

    # Spatiotemporal interior coordinates (t, x)
    t = torch.linspace(0.0, 1.0, Config.Nt)[1:-1]
    x = torch.linspace(0.0, 1.0, Config.Nx)[1:-1]
    t_grid, x_grid = torch.meshgrid([t, x], indexing="ij")
    tx_grid = torch.cat([t_grid.reshape(-1, 1), x_grid.reshape(-1, 1)], dim=1).double()

    # Independent training and testing datasets
    grf = GRF2D(0.0, 1.0, length_scale=Config.length_scale, n_coarse=Config.random_dim)
    f_train_np = grf.sample(Config.n_samples, Nt=Config.Nt, Nx=Config.Nx)
    u_train_np = solve_burgers_1d(f_train_np, Nt=Config.Nt - 1, Nx=Config.Nx - 1)

    f_train = torch.unsqueeze(remove_2d_outer(torch.from_numpy(f_train_np)), 1).double()
    u_train = remove_2d_outer(torch.from_numpy(u_train_np)).reshape(Config.n_samples, -1).double()

    print("=== Solving Burgers Equation with Alternating RandONet ===")
    print(f"Data shapes: tx_grid={tuple(tx_grid.shape)}, f_train={tuple(f_train.shape)}, u_train={tuple(u_train.shape)}")

    model = AlternatingRandONet()
    model.fit(tx_grid, f_train, u_train)

    f_test_np = grf.sample(Config.n_test_samples, Nt=Config.Nt, Nx=Config.Nx)
    u_test_np = solve_burgers_1d(f_test_np, Nt=Config.Nt - 1, Nx=Config.Nx - 1)

    f_test = torch.unsqueeze(remove_2d_outer(torch.from_numpy(f_test_np)), 1).double()
    u_test = remove_2d_outer(torch.from_numpy(u_test_np)).reshape(Config.n_test_samples, -1).double()

    pred_test = model.predict(tx_grid, f_test)
    mse_per_sample = torch.mean((pred_test - u_test) ** 2, dim=1)
    rel_l2_per_sample = LpLoss(p=2, reduction=False)(pred_test, u_test)

    print(f"\n=== Unseen Test Evaluation ({Config.n_test_samples} samples) ===")
    print(f"Test MSE         : {mse_per_sample.mean().item():.4e} +/- {mse_per_sample.std().item():.4e}")
    print(f"Test Relative L2 : {rel_l2_per_sample.mean().item():.4e} +/- {rel_l2_per_sample.std().item():.4e}")

    if Config.show_plots:
        for idx in range(min(Config.n_plot_samples, Config.n_test_samples)):
            visualize_results(tx_grid.numpy(), pred_test[idx].numpy(), u_test[idx].numpy())


if __name__ == "__main__":
    main()
