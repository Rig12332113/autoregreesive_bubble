from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np


# matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

from bubble_generate import bubble
from environments.obstacles import Circle, Rectangle
from environments.sdf import Boundary, Environment, SDF


# =====================================================================
# Test configuration
# =====================================================================

RANDOM_SEED = 0
NUM_SCENES = 100
NUM_PATH = 250

OUTPUT_DIR = Path("hard_bubble_dataset")
SDF_GRID_SIZE = 64
MAX_PATH_ATTEMPTS_PER_ENV = 400

# Workspace.
X_MIN = -32.0
X_MAX = 32.0
Y_MIN = -32.0
Y_MAX = 32.0

# Random obstacle count.
MIN_OBSTACLES = 15 #3
MAX_OBSTACLES = 15  

# Probability of generating a circle.
# The remaining probability generates a rectangle.
CIRCLE_PROBABILITY = 0.1

# Circle size.
MIN_CIRCLE_RADIUS = 0.5
MAX_CIRCLE_RADIUS = 10

# Rectangle half-extents.
MIN_RECT_HALF_EXTENT = 2
MAX_RECT_HALF_EXTENT = 7

# Keep obstacles away from the workspace boundary.
OBSTACLE_BOUNDARY_MARGIN = 0

# Approximate obstacle-spacing constraint.
#
# 1.0 strongly discourages overlap.
# 0.7 permits some overlap and compound obstacle shapes.
# 0.0 disables the spacing constraint.
OBSTACLE_SEPARATION_FACTOR = 0.6 #0.8

MAX_OBSTACLE_PLACEMENT_ATTEMPTS = 5000

# Start-goal sampling.
MIN_ENDPOINT_CLEARANCE = 3
MIN_START_GOAL_DISTANCE = 20 #10.0
ENDPOINT_BOUNDARY_MARGIN = 5
MAX_START_GOAL_ATTEMPTS = 1000

# Only use start-goal pairs for which the direct line intersects
# an obstacle.
REQUIRE_BLOCKED_DIRECT_PATH = True
SEGMENT_CHECK_STEP = 0.03

# Number of times to regenerate an environment if no suitable
# start-goal pair can be found.
MAX_ENVIRONMENT_ATTEMPTS = 100

# Planner settings.
PLANNER_MIN_SDF = 0.5
PLANNER_RADIUS_WEIGHT = 3.0
PLANNER_N_SAMPLES = 64

# Save one preview image for each accepted environment.
SAVE_PREVIEW = True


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
# Start-goal generation
# =====================================================================

def sample_free_point(
    rng: np.random.Generator,
    sdf: SDF,
) -> np.ndarray | None:
    low = np.array(
        [
            X_MIN + ENDPOINT_BOUNDARY_MARGIN,
            Y_MIN + ENDPOINT_BOUNDARY_MARGIN,
        ],
        dtype=float,
    )

    high = np.array(
        [
            X_MAX - ENDPOINT_BOUNDARY_MARGIN,
            Y_MAX - ENDPOINT_BOUNDARY_MARGIN,
        ],
        dtype=float,
    )

    for _ in range(MAX_START_GOAL_ATTEMPTS):
        point = rng.uniform(
            low=low,
            high=high,
        )

        clearance = float(
            sdf.query(point)
        )

        if (
            np.isfinite(clearance)
            and clearance >= MIN_ENDPOINT_CLEARANCE
        ):
            return point

    return None


def straight_segment_is_free(
    sdf: SDF,
    start: np.ndarray,
    goal: np.ndarray,
) -> bool:
    difference = goal - start

    distance = float(
        np.linalg.norm(difference)
    )

    if distance <= 1e-12:
        return True

    sample_count = max(
        2,
        int(
            np.ceil(
                distance
                / SEGMENT_CHECK_STEP
            )
        )
        + 1,
    )

    for alpha in np.linspace(
        0.0,
        1.0,
        sample_count,
    ):
        position = (
            start
            + alpha * difference
        )

        clearance = float(
            sdf.query(position)
        )

        if (
            not np.isfinite(clearance)
            or clearance <= 0.0
        ):
            return False

    return True


def sample_start_goal_pair(
    rng: np.random.Generator,
    sdf: SDF,
) -> tuple[np.ndarray, np.ndarray] | None:
    for _ in range(MAX_START_GOAL_ATTEMPTS):
        start = sample_free_point(
            rng,
            sdf,
        )

        goal = sample_free_point(
            rng,
            sdf,
        )

        if start is None or goal is None:
            return None

        direct_distance = float(
            np.linalg.norm(
                goal - start
            )
        )

        if (
            direct_distance
            < MIN_START_GOAL_DISTANCE
        ):
            continue

        if REQUIRE_BLOCKED_DIRECT_PATH:
            if straight_segment_is_free(
                sdf,
                start,
                goal,
            ):
                continue

        return start, goal

    return None



# =====================================================================
# Dataset serialization
# =====================================================================

def sample_sdf_grid(
    sdf: SDF,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample the environment SDF on the 64 x 64 encoder grid."""
    x_coordinates = np.linspace(
        X_MIN,
        X_MAX,
        SDF_GRID_SIZE,
        dtype=np.float32,
    )

    y_coordinates = np.linspace(
        Y_MIN,
        Y_MAX,
        SDF_GRID_SIZE,
        dtype=np.float32,
    )

    sdf_grid = np.empty(
        (SDF_GRID_SIZE, SDF_GRID_SIZE),
        dtype=np.float32,
    )

    for row, y in enumerate(y_coordinates):
        for column, x in enumerate(x_coordinates):
            sdf_grid[row, column] = float(
                sdf.query(
                    np.array([x, y], dtype=float)
                )
            )

    return x_coordinates, y_coordinates, sdf_grid


def save_environment(
    environment_directory: Path,
    random_env: RandomEnv,
    sdf: SDF,
) -> None:
    """Save exact obstacle geometry and the sampled 64 x 64 SDF."""
    obstacle_types = []
    obstacle_centers = []
    obstacle_parameters = []

    for obstacle in random_env.env.obstacles:
        obstacle_centers.append(
            np.asarray(obstacle.center, dtype=np.float32)
        )

        if isinstance(obstacle, Circle):
            # type 0: parameters = [radius, 0]
            obstacle_types.append(0)
            obstacle_parameters.append(
                np.array(
                    [float(obstacle.radius), 0.0],
                    dtype=np.float32,
                )
            )
        elif isinstance(obstacle, Rectangle):
            # type 1: parameters = [half_extent_x, half_extent_y]
            obstacle_types.append(1)
            obstacle_parameters.append(
                np.asarray(
                    obstacle.half_extents,
                    dtype=np.float32,
                )
            )
        else:
            raise TypeError(
                f"Unsupported obstacle type: {type(obstacle)}"
            )

    np.savez_compressed(
        environment_directory / "environment.npz",
        bounds=np.array(
            [X_MIN, X_MAX, Y_MIN, Y_MAX],
            dtype=np.float32,
        ),
        obstacle_types=np.asarray(
            obstacle_types,
            dtype=np.int8,
        ),
        obstacle_centers=np.asarray(
            obstacle_centers,
            dtype=np.float32,
        ),
        obstacle_parameters=np.asarray(
            obstacle_parameters,
            dtype=np.float32,
        ),
    )

    x_coordinates, y_coordinates, sdf_grid = (
        sample_sdf_grid(sdf)
    )

    np.savez_compressed(
        environment_directory / "sdf.npz",
        sdf=sdf_grid,
        x=x_coordinates,
        y=y_coordinates,
    )

def reconstruct_environment(
    environment_directory: Path,
    bounds: tuple[float, float, float, float],
):
    with np.load(environment_directory / "environment.npz") as d:
        obstacle_types = d["obstacle_types"]
        obstacle_centers = d["obstacle_centers"]
        obstacle_params = d["obstacle_parameters"]

    obstacles = []
    for i in range(len(obstacle_types)):
        if obstacle_types[i] == 0:
            obstacles.append(Circle(obstacle_centers[i], obstacle_params[i][0]))
        else:
            obstacles.append(Rectangle(obstacle_centers[i], obstacle_params[i]))

    boundary = Boundary(*bounds)
    env = Environment(boundary, obstacles)

    return boundary, env, SDF(env, boundary), obstacles


def save_paths(
    environment_directory: Path,
    starts: list[np.ndarray],
    goals: list[np.ndarray],
    paths: list,
) -> None:
    """
    Save all 20 successful paths in one NPZ file.

    Paths have different numbers of bubbles, so unused entries are padded
    with NaN. The valid part of each path is the consecutive non-NaN prefix.
    """
    max_bubbles = max(len(path) for path in paths)

    bubble_centers = np.full(
        (NUM_PATH, max_bubbles, 2),
        np.nan,
        dtype=np.float32,
    )

    bubble_radii = np.full(
        (NUM_PATH, max_bubbles),
        np.nan,
        dtype=np.float32,
    )

    sdf_grads = np.full(
        (NUM_PATH, max_bubbles, 2),
        np.nan,
        dtype=np.float32
    )

    for path_index, path in enumerate(paths):
        number_of_bubbles = len(path)

        bubble_centers[
            path_index,
            :number_of_bubbles,
        ] = np.asarray(
            [node.center for node in path],
            dtype=np.float32,
        )

        bubble_radii[
            path_index,
            :number_of_bubbles,
        ] = np.asarray(
            [node.radius for node in path],
            dtype=np.float32,
        )

        sdf_grads[
            path_index,
            :number_of_bubbles,
        ] = np.asarray(
            [node.grad for node in path],
            dtype=np.float32,
        )
        
    np.savez_compressed(
        environment_directory / "paths.npz",
        starts=np.asarray(starts, dtype=np.float32),
        goals=np.asarray(goals, dtype=np.float32),
        bubble_centers=bubble_centers,
        bubble_radii=bubble_radii,
        sdf_grads=sdf_grads,
    )


def save_preview(
    file_path: Path,
    random_env: RandomEnv,
    starts: list[np.ndarray],
    goals: list[np.ndarray],
    paths: list,
) -> None:
    """Save a non-interactive image showing all paths in the environment."""
    fig, ax = plt.subplots(figsize=(10, 10))
    random_env.plot(ax)

    for start, goal, path in zip(starts, goals, paths):
        centers = np.asarray(
            [node.center for node in path],
            dtype=float,
        )

        complete_path = np.vstack(
            [
                start.reshape(1, 2),
                centers,
                goal.reshape(1, 2),
            ]
        )

        for node in path:
            bubble_circle = plt.Circle(
                node.center,
                node.radius,
                fill=False,
                linewidth=0.7,
                alpha=0.25,
            )
            ax.add_patch(bubble_circle)

        ax.plot(
            complete_path[:, 0],
            complete_path[:, 1],
            linewidth=0.8,
            alpha=0.65,
        )

    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"{len(paths)} bubble paths")
    fig.tight_layout()
    fig.savefig(file_path, dpi=150)
    plt.close(fig)


# =====================================================================
# Main dataset-generation loop
# =====================================================================

def main() -> None:
    rng = np.random.default_rng(RANDOM_SEED)

    boundary = Boundary(
        x_min=X_MIN,
        x_max=X_MAX,
        y_min=Y_MIN,
        y_max=Y_MAX,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    generated_scenes = 0
    environment_attempts = 0

    while generated_scenes < NUM_SCENES:
        environment_attempts += 1

        if (
            environment_attempts
            > NUM_SCENES * MAX_ENVIRONMENT_ATTEMPTS
        ):
            raise RuntimeError(
                "Could not generate enough valid environments."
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

        starts: list[np.ndarray] = []
        goals: list[np.ndarray] = []
        paths: list = []

        path_attempt = 0

        while (
            len(paths) < NUM_PATH
            and path_attempt < MAX_PATH_ATTEMPTS_PER_ENV
        ):
            path_attempt += 1

            start_goal_pair = sample_start_goal_pair(
                rng,
                sdf,
            )

            if start_goal_pair is None:
                continue

            start, goal = start_goal_pair

            planner = bubble(
                sdf=sdf,
                min_sdf=PLANNER_MIN_SDF,
                radius_weight=PLANNER_RADIUS_WEIGHT,
                n_sample=PLANNER_N_SAMPLES,
            )

            path = planner.plan(start, goal)

            success = path is not None and len(path) > 0

            print(
                f"environment={generated_scenes:03d}/{NUM_SCENES} | "
                f"accepted_paths={len(paths):02d}/{NUM_PATH} | "
                f"attempt={path_attempt:03d}/{MAX_PATH_ATTEMPTS_PER_ENV} | "
                f"{'PASS' if success else 'FAIL'}"
            )

            if not success:
                continue

            starts.append(
                np.asarray(start, dtype=np.float32)
            )
            goals.append(
                np.asarray(goal, dtype=np.float32)
            )
            paths.append(path)

        # Discard environments that cannot produce exactly 20 valid paths.
        if len(paths) < NUM_PATH:
            # print(
            #     f"Discard environment candidate: only "
            #     f"{len(paths)+1}/{NUM_PATH} successful paths."
            # )
            continue

        environment_directory = (
            OUTPUT_DIR / f"env_{generated_scenes:06d}"
        )
        environment_directory.mkdir(
            parents=True,
            exist_ok=False,
        )

        save_environment(
            environment_directory,
            random_env,
            sdf,
        )

        save_paths(
            environment_directory,
            starts,
            goals,
            paths,
        )

        if SAVE_PREVIEW:
            save_preview(
                environment_directory / "preview.png",
                random_env,
                starts,
                goals,
                paths,
            )

        generated_scenes += 1

        print(
            f"Saved environment {generated_scenes}/{NUM_SCENES}: "
            f"{environment_directory}"
        )


if __name__ == "__main__":
    main()
