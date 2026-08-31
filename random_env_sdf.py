from __future__ import annotations

import os

import matplotlib
import numpy as np


if os.name == "nt":
    matplotlib.use("TkAgg")
elif os.environ.get("DISPLAY") is None:
    matplotlib.use("Agg")
else:
    try:
        matplotlib.use("TkAgg")
    except Exception:
        matplotlib.use("Agg")

import matplotlib.pyplot as plt

from environments.obstacles import Circle, Rectangle
from environments.sdf import Boundary, Environment, SDF


# =====================================================================
# Test configuration
# =====================================================================

RANDOM_SEED = 7
NUM_SCENES = 5000

# Workspace.
X_MIN = -32.0
X_MAX = 32.0
Y_MIN = -32.0
Y_MAX = 32.0

# Random obstacle count.
MIN_OBSTACLES = 1
MAX_OBSTACLES = 8

# Probability of generating a circle.
# The remaining probability generates a rectangle.
CIRCLE_PROBABILITY = 0.2

# Circle size.
MIN_CIRCLE_RADIUS = 3
MAX_CIRCLE_RADIUS = 10

# Rectangle half-extents.
MIN_RECT_HALF_EXTENT = 3
MAX_RECT_HALF_EXTENT = 10

# Keep obstacles away from the workspace boundary.
OBSTACLE_BOUNDARY_MARGIN = 5

# Approximate obstacle-spacing constraint.
#
# 1.0 strongly discourages overlap.
# 0.7 permits some overlap and compound obstacle shapes.
# 0.0 disables the spacing constraint.
OBSTACLE_SEPARATION_FACTOR = 0.9

MAX_OBSTACLE_PLACEMENT_ATTEMPTS = 1000

# Number of times to regenerate an environment if no suitable
# start-goal pair can be found.
MAX_ENVIRONMENT_ATTEMPTS = 10


# =====================================================================
# Random environment
# =====================================================================

class RandomEnv:
    """
    Same interface as BasicEnv:

        random_env.env
        random_env.plot(ax)

    The environment is created using:

        Environment(
            bounds=boundary,
            obstacles=obstacles,
        )
    """

    def __init__(
        self,
        rng: np.random.Generator,
        boundary: Boundary,
    ) -> None:
        self.rng = rng
        self.boundary = boundary

        obstacle_count = int(
            rng.integers(
                MIN_OBSTACLES,
                MAX_OBSTACLES + 1,
            )
        )

        obstacles = self._generate_obstacles(
            obstacle_count
        )

        self.env = Environment(
            bounds=boundary,
            obstacles=obstacles,
        )

    def plot(self, ax) -> None:
        self.env.plot(ax)

    def _generate_obstacles(
        self,
        obstacle_count: int,
    ) -> list:
        obstacles = []

        attempts = 0

        while (
            len(obstacles) < obstacle_count
            and attempts < MAX_OBSTACLE_PLACEMENT_ATTEMPTS
        ):
            attempts += 1

            if (
                self.rng.random()
                < CIRCLE_PROBABILITY
            ):
                candidate = self._generate_circle()
            else:
                candidate = self._generate_rectangle()

            if self._placement_is_valid(
                candidate,
                obstacles,
            ):
                obstacles.append(candidate)

        if len(obstacles) < obstacle_count:
            raise RuntimeError(
                "Could not place the requested number of obstacles. "
                "Reduce OBSTACLE_SEPARATION_FACTOR or obstacle sizes."
            )

        return obstacles

    def _generate_circle(self) -> Circle:
        radius = float(
            self.rng.uniform(
                MIN_CIRCLE_RADIUS,
                MAX_CIRCLE_RADIUS,
            )
        )

        center = np.array(
            [
                self.rng.uniform(
                    X_MIN
                    + radius
                    + OBSTACLE_BOUNDARY_MARGIN,
                    X_MAX
                    - radius
                    - OBSTACLE_BOUNDARY_MARGIN,
                ),
                self.rng.uniform(
                    Y_MIN
                    + radius
                    + OBSTACLE_BOUNDARY_MARGIN,
                    Y_MAX
                    - radius
                    - OBSTACLE_BOUNDARY_MARGIN,
                ),
            ],
            dtype=float,
        )

        return Circle(
            center=center,
            radius=radius,
        )

    def _generate_rectangle(self) -> Rectangle:
        half_extents = self.rng.uniform(
            MIN_RECT_HALF_EXTENT,
            MAX_RECT_HALF_EXTENT,
            size=2,
        ).astype(float)

        center = np.array(
            [
                self.rng.uniform(
                    X_MIN
                    + half_extents[0]
                    + OBSTACLE_BOUNDARY_MARGIN,
                    X_MAX
                    - half_extents[0]
                    - OBSTACLE_BOUNDARY_MARGIN,
                ),
                self.rng.uniform(
                    Y_MIN
                    + half_extents[1]
                    + OBSTACLE_BOUNDARY_MARGIN,
                    Y_MAX
                    - half_extents[1]
                    - OBSTACLE_BOUNDARY_MARGIN,
                ),
            ],
            dtype=float,
        )

        return Rectangle(
            center=center,
            half_extents=half_extents,
        )

    @staticmethod
    def _obstacle_center(
        obstacle,
    ) -> np.ndarray:
        return np.asarray(
            obstacle.center,
            dtype=float,
        )

    @staticmethod
    def _obstacle_bounding_radius(
        obstacle,
    ) -> float:
        """
        Conservative scalar size used only for random placement.
        """

        if isinstance(obstacle, Circle):
            return float(obstacle.radius)

        if isinstance(obstacle, Rectangle):
            return float(
                np.linalg.norm(
                    obstacle.half_extents
                )
            )

        raise TypeError(
            f"Unsupported obstacle type: {type(obstacle)}"
        )

    def _placement_is_valid(
        self,
        candidate,
        existing_obstacles: list,
    ) -> bool:
        if OBSTACLE_SEPARATION_FACTOR <= 0.0:
            return True

        candidate_center = (
            self._obstacle_center(candidate)
        )

        candidate_size = (
            self._obstacle_bounding_radius(candidate)
        )

        for existing in existing_obstacles:
            existing_center = (
                self._obstacle_center(existing)
            )

            existing_size = (
                self._obstacle_bounding_radius(existing)
            )

            center_distance = float(
                np.linalg.norm(
                    candidate_center
                    - existing_center
                )
            )

            required_distance = (
                OBSTACLE_SEPARATION_FACTOR
                * (
                    candidate_size
                    + existing_size
                )
            )

            if center_distance < required_distance:
                return False

        return True

# =====================================================================
# Plotting
# =====================================================================   
def plot_scene(random_env: RandomEnv) -> None:
    fig, ax = plt.subplots(
        figsize=(10, 10)
    )

    random_env.plot(ax)
    ax.set_title("random environment")

    ax.set_xlim(X_MIN, X_MAX)
    ax.set_ylim(Y_MIN, Y_MAX)
    ax.set_aspect("equal", adjustable="box")

    fig.tight_layout()

    plt.show()

    plt.close(fig)


# =====================================================================
# Main test loop
# =====================================================================

def main() -> None:
    rng = np.random.default_rng(
        RANDOM_SEED
    )

    boundary = Boundary(
        x_min=X_MIN,
        x_max=X_MAX,
        y_min=Y_MIN,
        y_max=Y_MAX,
    )

    generated_scenes = 0
    environment_attempts = 0

    while generated_scenes < NUM_SCENES:
        environment_attempts += 1

        if (
            environment_attempts
            > NUM_SCENES
            * MAX_ENVIRONMENT_ATTEMPTS
        ):
            raise RuntimeError(
                "Could not generate enough valid random scenes."
            )

        try:
            random_env = RandomEnv(
                rng=rng,
                boundary=boundary,
            )
        except RuntimeError:
            continue

        sdf = SDF(
            random_env.env,
            random_env.env.bounds,
        )

        resolution = 64

        x_coords = np.linspace(-31.5, 31.5, resolution)
        y_coords = np.linspace(-31.5, 31.5, resolution)

        X, Y = np.meshgrid(x_coords, y_coords)

        sample_points = np.stack(
            [X.ravel(), Y.ravel()],
            axis=1,
        )

        sdf_grid = np.array(
            [sdf.query(point) for point in sample_points],
            dtype=np.float32,
        ).reshape(64, 64)

        # consider boundary as obstacle

        # boundary_sdf = np.minimum.reduce([
        #     X - X_MIN,
        #     X_MAX - X,
        #     Y - Y_MIN,
        #     Y_MAX - Y,
        # ]).astype(np.float32)

        # sdf_grid = np.minimum(
        #     sdf_grid,
        #     boundary_sdf,
        # )

        obstacles = random_env.env.obstacles

        circles = [
            obstacle
            for obstacle in obstacles
            if isinstance(obstacle, Circle)
        ]

        rectangles = [
            obstacle
            for obstacle in obstacles
            if isinstance(obstacle, Rectangle)
        ]
        
        np.savez_compressed(
            f"sdf_dataset/environment_{environment_attempts:06d}.npz",
            sdf_grid=sdf_grid.astype(np.float32),

            circle_centers=np.asarray(
                [circle.center for circle in circles],
                dtype=np.float32,
            ).reshape(-1, 2),

            circle_radii=np.asarray(
                [circle.radius for circle in circles],
                dtype=np.float32,
            ),

            rectangle_centers=np.asarray(
                [rectangle.center for rectangle in rectangles],
                dtype=np.float32,
            ).reshape(-1, 2),

            rectangle_half_extents=np.asarray(
                [rectangle.half_extents for rectangle in rectangles],
                dtype=np.float32,
            ).reshape(-1, 2),
        )

        generated_scenes += 1
        # plot_scene(random_env=random_env)


if __name__ == "__main__":
    main()
