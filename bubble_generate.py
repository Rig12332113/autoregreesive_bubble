"""
Adaptive-radius bubble planner.

For every expanded parent bubble:

1. Sample SDF values on the parent bubble boundary.
2. Compute the adaptive reference radius:

       r_ref = mean(valid boundary SDF samples)

3. Penalize child bubbles smaller than r_ref:

       deficit = max(0, 1 - child_radius / r_ref)

       edge_cost
           = movement_distance
             * (1 + radius_weight * deficit^2)

Because r_ref is recomputed for every parent bubble:

- open space produces a larger reference radius;
- narrow space produces a smaller reference radius;
- narrow passages remain feasible;
- locally small bubbles are discouraged.
"""

from __future__ import annotations

import heapq

import numpy as np
from attrs import define, field

from environments.sdf import SDF


@define
class node:
    center: tuple[float, float]
    cost: float = 0.0
    parent: "node | None" = None
    radius: float = 0.0
    grad: np.ndarray | None = None

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, node):
            return NotImplemented

        return self.center == other.center

    def __hash__(self) -> int:
        return hash(self.center)

    def distance(self, other: "node") -> float:
        dx = self.center[0] - other.center[0]
        dy = self.center[1] - other.center[1]

        return float(np.hypot(dx, dy))


@define
class bubble:
    sdf: SDF

    start: node | None = None
    goal: node | None = None

    openHeap: list = field(factory=list)
    close: set = field(factory=set)
    closed_nodes: list[node] = field(factory=list)
    best_g: dict = field(factory=dict)

    _counter: int = field(
        init=False,
        default=0,
    )

    sdf_count: int = field(
        init=False,
        default=0,
    )

    # Reject samples with less clearance than this.
    min_sdf: float = 0.1

    # Strength of the penalty below the local mean radius.
    radius_weight: float = 5.0

    # Number of samples around each parent bubble boundary.
    n_sample: int = 64

    # Records all detected candidates before coverage rejection.
    all_maxima: list[node] = field(
        factory=list,
    )

    # Records one adaptive r_ref for each expanded parent bubble.
    adaptive_r_ref_record: list[
        tuple[tuple[float, float], float]
    ] = field(
        factory=list,
    )

    def getHeuristic(
        self,
        other: node,
    ) -> float:
        if self.goal is None:
            raise ValueError(
                "Goal is not set."
            )

        return other.distance(self.goal)

    def pushOpen(
        self,
        new_node: node,
    ) -> None:
        state = new_node.center

        if state in self.close:
            return

        new_g = new_node.cost
        old_g = self.best_g.get(state)

        if (
            old_g is not None
            and new_g >= old_g
        ):
            return

        f = (
            new_g
            + self.getHeuristic(new_node)
        )

        self.best_g[state] = new_g
        self._counter += 1

        heapq.heappush(
            self.openHeap,
            (
                f,
                self._counter,
                new_node,
            ),
        )

    def popOpen(
        self,
    ) -> node | None:
        while self.openHeap:
            _, _, current = heapq.heappop(
                self.openHeap
            )

            state = current.center

            if state in self.close:
                continue

            best_cost = self.best_g.get(state)

            if best_cost is None:
                continue

            # Ignore stale heap entries.
            if (
                current.cost
                > best_cost + 1e-12
            ):
                continue

            return current

        return None

    def addClosed(
        self,
        current: node,
    ) -> None:
        self.close.add(
            current.center
        )

        self.closed_nodes.append(
            current
        )

    def goalReached(
        self,
        current: node,
    ) -> bool:
        if self.goal is None:
            raise ValueError(
                "Goal is not set."
            )

        distance_to_goal = (
            current.distance(self.goal)
        )

        # The goal lies inside the current bubble.
        if current.radius >= distance_to_goal:
            self.goal.parent = current

            self.goal.cost = (
                current.cost
                + distance_to_goal
            )

            return True

        return False

    def getNeighbors(
        self,
        parent: node,
    ) -> list[node]:
        """
        Generate candidate child bubbles.

        First pass:
            Sample valid child radii around the parent boundary.

        Second pass:
            Compute the local mean radius and score every sample.

        Adaptive reference:

            adaptive_r_ref = mean(child radii)

        Radius penalty:

            deficit
                = max(
                    0,
                    1 - child_radius / adaptive_r_ref
                  )

            edge_cost
                = parent.radius
                  * (
                        1
                        + radius_weight * deficit^2
                    )
        """

        if self.goal is None:
            raise ValueError(
                "Goal is not set."
            )

        if self.radius_weight < 0.0:
            raise ValueError(
                "radius_weight cannot be negative."
            )

        if self.min_sdf < 0.0:
            raise ValueError(
                "min_sdf cannot be negative."
            )

        if self.n_sample < 1:
            raise ValueError(
                "n_sample must be at least one."
            )

        parent_center = np.asarray(
            parent.center,
            dtype=float,
        )

        goal_center = np.asarray(
            self.goal.center,
            dtype=float,
        )

        # =========================================================
        # First pass: sample SDF on the parent bubble boundary
        # =========================================================

        raw_samples: list[dict] = []

        for i in range(self.n_sample):
            angle = (
                2.0
                * np.pi
                * float(i)
                / float(self.n_sample)
            )

            direction = np.array(
                [
                    np.cos(angle),
                    np.sin(angle),
                ],
                dtype=float,
            )

            # Child center lies on the parent bubble boundary.
            position = (
                parent_center
                + parent.radius * direction
            )

            child_radius, child_grad = self.sdf.query_with_deriv(position)
        

            self.sdf_count += 1

            if not np.isfinite(
                child_radius
            ):
                continue

            if child_radius < self.min_sdf:
                continue

            heuristic = float(
                np.linalg.norm(
                    position - goal_center
                )
            )

            raw_samples.append(
                {
                    "angle": angle,
                    "position": position,
                    "direction": direction,
                    "radius": child_radius,
                    "grad": child_grad,
                    "heuristic": heuristic,
                }
            )

        if not raw_samples:
            return []

        # =========================================================
        # Compute adaptive reference from mean boundary SDF
        # =========================================================

        sampled_radii = np.asarray(
            [
                sample["radius"]
                for sample in raw_samples
            ],
            dtype=float,
        )

        adaptive_r_ref = float(
            np.mean(sampled_radii)
        )

        adaptive_r_ref = max(
            adaptive_r_ref,
            self.min_sdf,
            1e-12,
        )

        self.adaptive_r_ref_record.append(
            (
                parent.center,
                adaptive_r_ref,
            )
        )

        # =========================================================
        # Second pass: calculate radius-aware A* scores
        # =========================================================

        scored_samples: list[
            tuple[float, node]
        ] = []

        for sample in raw_samples:
            position = sample["position"]
            child_radius = sample["radius"]
            child_grad = sample["grad"]
            heuristic = sample["heuristic"]

            radius_deficit = max(
                0.0,
                1.0
                - child_radius
                / adaptive_r_ref,
            )

            # Child center is exactly parent.radius away.
            movement_distance = (
                parent.radius
            )

            clearance_multiplier = (
                1.0
                + self.radius_weight
                * radius_deficit**2
            )

            edge_cost = (
                movement_distance
                * clearance_multiplier
            )

            child_cost = (
                parent.cost
                + edge_cost
            )

            center = (
                float(position[0]),
                float(position[1]),
            )

            candidate = node(
                center=center,
                cost=child_cost,
                parent=parent,
                radius=child_radius,
                grad=child_grad
            )

            score = (
                child_cost
                + heuristic
            )

            scored_samples.append(
                (
                    score,
                    candidate,
                )
            )

        if not scored_samples:
            return []

        # =========================================================
        # Detect local minima of radius-aware A* score
        # =========================================================

        detected_candidates: list[node] = []

        if len(scored_samples) < 3:
            detected_candidates = [
                sample[1]
                for sample in scored_samples
            ]

        else:
            sample_count = len(
                scored_samples
            )

            for i in range(sample_count):
                previous_score = (
                    scored_samples[i - 1][0]
                )

                current_score = (
                    scored_samples[i][0]
                )

                next_score = (
                    scored_samples[
                        (i + 1) % sample_count
                    ][0]
                )

                # Accept strict minima and flat minima.
                if (
                    current_score
                    <= previous_score
                    and current_score
                    <= next_score
                ):
                    detected_candidates.append(
                        scored_samples[i][1]
                    )

        # Always return at least one candidate if valid samples exist.
        if not detected_candidates:
            _, best_candidate = min(
                scored_samples,
                key=lambda item: item[0],
            )

            detected_candidates.append(
                best_candidate
            )

        # Record before closed-bubble pruning.
        self.all_maxima.extend(
            detected_candidates
        )

        # =========================================================
        # Reject candidates already covered by closed bubbles
        # =========================================================

        accepted_neighbors: list[node] = []

        for candidate in detected_candidates:
            is_inside_closed = False

            for closed_node in self.closed_nodes:
                # Candidate is intentionally on its parent boundary.
                if closed_node is parent:
                    continue

                dx = (
                    candidate.center[0]
                    - closed_node.center[0]
                )

                dy = (
                    candidate.center[1]
                    - closed_node.center[1]
                )

                distance = float(
                    np.hypot(dx, dy)
                )

                tolerance = (
                    1e-6
                    * max(
                        1.0,
                        closed_node.radius,
                    )
                )

                # Reject only strict interior.
                if (
                    distance
                    < closed_node.radius
                    - tolerance
                ):
                    is_inside_closed = True
                    break

            if is_inside_closed:
                continue

            if candidate.center in self.close:
                continue

            accepted_neighbors.append(
                candidate
            )

        return accepted_neighbors

    def backtracking(
        self,
        final_node: node,
    ) -> list[node]:
        path: list[node] = []

        current: node | None = (
            final_node
        )

        while current is not None:
            path.append(current)
            current = current.parent

        path.reverse()

        return path

    def plan(
        self,
        start: np.ndarray,
        goal: np.ndarray,
    ) -> list[node] | None:
        self.openHeap.clear()
        self.close.clear()
        self.closed_nodes.clear()
        self.best_g.clear()
        self.all_maxima.clear()
        self.adaptive_r_ref_record.clear()

        self._counter = 0
        self.sdf_count = 0

        if self.radius_weight < 0.0:
            raise ValueError(
                "radius_weight cannot be negative."
            )

        if self.n_sample < 1:
            raise ValueError(
                "n_sample must be at least one."
            )

        start_center = (
            float(start[0]),
            float(start[1]),
        )

        goal_center = (
            float(goal[0]),
            float(goal[1]),
        )

        start_radius, start_grad = self.sdf.query_with_deriv(
            np.asarray(
                start_center,
                dtype=float,
            )
        )
        

        self.sdf_count += 1

        if not np.isfinite(
            start_radius
        ):
            return None

        if start_radius <= 0.0:
            return None

        self.start = node(
            center=start_center,
            cost=0.0,
            parent=None,
            radius=start_radius,
            grad=start_grad
        )

        self.goal = node(
            center=goal_center,
            cost=np.inf,
            parent=None,
            radius=0.0,
            grad=None
        )

        self.pushOpen(
            self.start
        )

        while self.openHeap:
            current = self.popOpen()

            if current is None:
                break

            if self.goalReached(current):
                return self.backtracking(
                    current
                )

            self.addClosed(
                current
            )

            neighbors = self.getNeighbors(
                current
            )

            for neighbor in neighbors:
                if neighbor.center in self.close:
                    continue

                self.pushOpen(
                    neighbor
                )

        return None

    def local_maxima_record(
        self,
    ) -> list[node]:
        """
        Return all detected candidate nodes before coverage pruning.
        """

        return self.all_maxima