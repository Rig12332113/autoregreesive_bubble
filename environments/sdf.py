from .obstacles import *
import torch


@define
class Bubble:
    pos: np.ndarray
    radius: float


@define
class TrajPoint:
    pos: np.ndarray
    vel: np.ndarray
    acc: np.ndarray


@define
class Trajectory:
    points: list[TrajPoint]


@define
class Boundary:
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    zMin: float = field(default=0.0)
    zMax: float = field(default=0.0)

    def as_tuple(self) -> tuple:
        if self.zMax > self.zMin:
            return (
                self.x_min,
                self.x_max,
                self.y_min,
                self.y_max,
                self.zMin,
                self.zMax,
            )

        return (self.x_min, self.x_max, self.y_min, self.y_max)

    def mins(self):
        if self.zMax > self.zMin:
            return np.array([self.x_min, self.y_min, self.zMin])
        return np.array([self.x_min, self.y_min])

    def maxs(self):
        if self.zMax > self.zMin:
            return np.array([self.x_max, self.y_max, self.zMax])
        return np.array([self.x_max, self.y_max])

    # def generate_grid(self, grid_size: tuple[int, int]) -> np.ndarray:
    #     """
    #     Generate a grid of points within the specified bounds.
    #     """
    #     # ensure grid_size is valid
    #     assert (
    #         grid_size[0] > 0 and grid_size[1] > 0
    #     ), "Grid size must be positive integers."
    #     xMin, xMax = self.bounds.x_min, self.bounds.x_max
    #     yMin, yMax = self.bounds.y_min, self.bounds.y_max
    #     x = np.linspace(xMin, xMax, grid_size[1])
    #     y = np.linspace(yMin, yMax, grid_size[0])
    #     grid = np.array(np.meshgrid(x, y, indexing="ij")).T.reshape(-1, 2)
    #     return grid
    #
    # def compute_sdf(self, grid_size: tuple[int, int]) -> np.ndarray:
    #     """
    #     Compute the SDF value for each point in the grid.
    #     """
    #     grid = self.generate_grid(grid_size)
    #     self.sdf_grid = np.array([self.sdf.query(point) for point in grid])
    #     self.sdf_grid = self.sdf_grid.reshape(grid_size)
    #     return self.sdf_grid

    # if view_sdf_grid:
    #     assert self.sdf_grid is not None, "SDF grid has not been computed yet."
    #     pos_mask = self.sdf_grid >= 0
    #     neg_mask = self.sdf_grid < 0
    #
    #     # Create masked arrays
    #     pos_grid = np.ma.masked_where(
    #         ~pos_mask, self.sdf_grid
    #     )  # only positive values
    #     neg_grid = np.ma.masked_where(
    #         ~neg_mask, self.sdf_grid
    #     )  # only negative values
    #
    #     # Plot positive SDF
    #     im_pos = ax.imshow(
    #         pos_grid,
    #         extent=self.bounds.as_tuple(),
    #         origin="lower",
    #         cmap="viridis",
    #         alpha=1.0,
    #     )
    #
    #     # Plot negative SDF
    #     im_neg = ax.imshow(
    #         neg_grid,
    #         extent=self.bounds.as_tuple(),
    #         origin="lower",
    #         cmap="coolwarm",
    #         alpha=1.0,
    #     )
    #
    #     ax.set_title("Environment Visualization with SDF")
    #
    #     # Create two colorbars
    #     cbar_pos = plt.colorbar(im_pos, ax=ax, fraction=0.046, pad=0.184)
    #     cbar_pos.set_label("Positive SDF")
    #
    #     cbar_neg = plt.colorbar(im_neg, ax=ax, fraction=0.046, pad=0.08)
    #     cbar_neg.set_label("Negative SDF")


@define
class Environment:
    bounds = field(type=Boundary)
    obstacles = field(type=list)
    unknown_regions = field(type=list, default=[])

    def plot_obstacles(self, ax: Axes):
        for obs in self.obstacles:
            obs.plot(ax)

    def plot_unobserved(self, ax: Axes):
        for reg in self.unknown_regions:
            reg.plot(ax, color="gray", fill_opacity=0.5)

    def plot(self, ax: Axes):
        ax.set_title("Environment Visualization")
        ax.set_xlabel("X-axis")
        ax.set_ylabel("Y-axis")
        ax.set_xlim(self.bounds.x_min, self.bounds.x_max)
        ax.set_ylim(self.bounds.y_min, self.bounds.y_max)
        self.plot_obstacles(ax)
        self.plot_unobserved(ax)


@define
class SDF:
    env: Environment
    bounds: Boundary

    def query(self, pos: np.ndarray, optimistic=True) -> float:
        val = np.inf
        for obs in self.env.obstacles:
            value = obs.check_sdf(pos)
            if value < val:
                val = value

        if not optimistic:
            # pessimistic: consider all unknown areas obstacles
            for reg in self.env.unknown_regions:
                value = reg.check_sdf(pos)
                if value < val:
                    val = value
        return val

    def query_torch(
        self,
        pos: torch.Tensor,
        optimistic: bool = True,
    ) -> torch.Tensor:
        """
        pos: [..., 2]
        returns: [...]
        """
        values = [
            obs.check_sdf_torch(pos)
            for obs in self.env.obstacles
            if obs.is_observed()
        ]

        if not optimistic:
            values.extend(
                reg.check_sdf_torch(pos)
                for reg in self.env.unknown_regions
                if reg.is_observed()
            )

        if len(values) == 0:
            return torch.full(
                pos.shape[:-1],
                float("inf"),
                dtype=pos.dtype,
                device=pos.device,
            )

        return torch.stack(values, dim=0).min(dim=0).values

    def multi_query(self, points: np.ndarray, optimistic=True) -> np.ndarray:
        vals = np.zeros(points.shape[0])
        for i, point in enumerate(points):
            vals[i] = self.query(point, optimistic=optimistic)
        return vals

    def query_with_deriv(
        self, pos: np.ndarray, optimistic=True
    ) -> tuple[float, np.ndarray]:
        val = np.inf
        closest_obs = None
        for obs in self.env.obstacles:
            value = obs.check_sdf(pos)
            if value < val:
                val = value
                closest_obs = obs
        if not optimistic:
            # pessimistic: consider all unknown areas obstacles
            for reg in self.env.unknown_regions:
                value = reg.check_sdf(pos)
                if value < val:
                    val = value
                    closest_obs = reg
        return val, closest_obs.sdf_deriv(pos)

    def query_with_deriv_torch(
        self,
        pos: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        pos: [..., 2]

        returns:
            val:  [...]
            grad: [..., 2]
        """

        values = []
        grads = []

        for obs in self.env.obstacles:
            if not obs.is_observed():
                continue

            values.append(obs.check_sdf_torch(pos))
            grads.append(obs.sdf_deriv_torch(pos))

        if len(values) == 0:
            val = torch.full(
                pos.shape[:-1],
                float("inf"),
                dtype=pos.dtype,
                device=pos.device,
            )

            grad = torch.zeros_like(pos)

            return val, grad

        values = torch.stack(values, dim=0)   # [N_obs, ...,]
        grads = torch.stack(grads, dim=0)     # [N_obs, ..., 2]

        val, min_idx = values.min(dim=0)

        # pick gradient from the same closest obstacle
        gather_idx = min_idx.unsqueeze(0).unsqueeze(-1)

        gather_idx = gather_idx.expand(
            1,
            *min_idx.shape,
            pos.shape[-1],
        )

        grad = torch.gather(
            grads,
            dim=0,
            index=gather_idx,
        ).squeeze(0)

        return val, grad

    def get_bounds(self) -> Boundary:
        return self.bounds

    def plot_sample(self, ax: Axes, sample: np.ndarray):
        # pessimistic
        p_sdf_val, p_deriv = self.query_with_deriv(sample, optimistic=False)
        pess_circ = patches.Circle(
            sample, p_sdf_val, color="Orange", fill=False, linewidth=1
        )
        ax.add_patch(pess_circ)
        p_vec = -p_sdf_val * p_deriv
        ax.quiver(
            sample[0],
            sample[1],
            p_vec[0],
            p_vec[1],
            angles="xy",
            scale_units="xy",
            scale=1,
            color="Orange",
            width=0.005,
        )

        # optimistic circle
        sdf_val, deriv = self.query_with_deriv(sample)
        circ = patches.Circle(sample, sdf_val, color="g", fill=False, linewidth=1)
        ax.add_patch(circ)
        vec = -sdf_val * deriv
        ax.quiver(
            sample[0],
            sample[1],
            vec[0],
            vec[1],
            angles="xy",
            scale_units="xy",
            scale=1,
            color="g",
            width=0.005,
        )

    def plot_samples(self, ax: Axes, samples: np.ndarray):
        for sample in samples:
            self.plot_sample(ax, sample)


