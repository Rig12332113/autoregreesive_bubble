from abc import ABC, abstractmethod

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from attrs import define, field
from matplotlib.axes import Axes

import torch


@define
class Obstacle(ABC):
    @abstractmethod
    def check_sdf(self, pos: np.ndarray) -> float:
        """
        Calculate the signed distance function (SDF) value for a given position.
        """
        pass

    @abstractmethod
    def check_sdf_torch(self, pos: torch.Tensor) -> torch.Tensor:
        """
        Calculate the signed distance function (SDF) value for a given position in torch.
        """
        pass

    @abstractmethod
    def sdf_deriv(self, pos: np.ndarray) -> np.ndarray:
        """
        Calculate the derivative of the SDF value wrt. a given position.
        """
        pass

    @abstractmethod
    def plot(self, ax: Axes, color="red", fill_opacity=-1):
        """Visualize to a matplotlib plot"""
        pass

    @abstractmethod
    def set_observed(self, obs: bool):
        """Set if the SDF should see this obstacle"""
        pass

    @abstractmethod
    def is_observed(self):
        """True if the SDF should see this obstacle"""
        pass


@define
class Circle(Obstacle):
    center: np.ndarray
    radius: float
    observed: bool = field(default=True)

    def check_sdf(self, pos: np.ndarray) -> float:
        if not self.observed:
            return np.inf
        return float(np.linalg.norm(pos - self.center) - self.radius)

    def check_sdf_torch(self, pos):
        center = torch.as_tensor(
            self.center,
            dtype=pos.dtype,
            device=pos.device,
        )

        return torch.linalg.vector_norm(
            pos - center,
            dim=-1,
        ) - self.radius

    def sdf_deriv(self, pos: np.ndarray) -> np.ndarray:
        direction = pos - self.center
        norm = np.linalg.norm(direction)
        if norm == 0:
            return np.zeros_like(direction)
        return direction / norm

    def sdf_deriv_torch(self, pos: torch.Tensor) -> torch.Tensor:
        direction = pos - torch.as_tensor(
            self.center,
            dtype=pos.dtype,
            device=pos.device,
        )

        norm = torch.linalg.vector_norm(direction, dim=-1, keepdim=True)

        return torch.where(
            norm > 0,
            direction / norm.clamp_min(1e-8),
            torch.zeros_like(direction),
        )

    def plot(self, ax: Axes, color="red", fill_opacity=0.6):
        alpha = fill_opacity if fill_opacity > 0 else 1
        circle = patches.Circle(
            self.center,
            self.radius,
            color=color,
            fill=fill_opacity >= 0,
            linewidth=2,
            alpha=alpha,
        )
        ax.add_artist(circle)

    def set_observed(self, obs: bool):
        self.observed = obs

    def is_observed(self):
        return self.observed


@define
class Rectangle(Obstacle):
    center: np.ndarray
    half_extents: np.ndarray
    observed: bool = field(default=True)

    def check_sdf(self, pos: np.ndarray) -> float:
        if not self.observed:
            return np.inf
        d = np.abs(pos - self.center) - self.half_extents
        return np.linalg.norm(np.maximum(d, 0)) + min(np.max(d), 0)

    def check_sdf_torch(self, pos: torch.Tensor) -> torch.Tensor:
        center = torch.as_tensor(
            self.center,
            dtype=pos.dtype,
            device=pos.device,
        )

        half_extents = torch.as_tensor(
            self.half_extents,
            dtype=pos.dtype,
            device=pos.device,
        )

        d = torch.abs(pos - center) - half_extents

        outside_distance = torch.linalg.vector_norm(
            torch.clamp(d, min=0.0),
            dim=-1,
        )

        inside_distance = torch.clamp(
            d.max(dim=-1).values,
            max=0.0,
        )

        return outside_distance + inside_distance

    def sdf_deriv(self, pos: np.ndarray) -> np.ndarray:
        d = pos - self.center
        clamped = np.maximum(np.abs(d) - self.half_extents, 0)
        norm = np.linalg.norm(clamped)
        if norm == 0:
            return np.zeros_like(d)
        sign = np.sign(d)
        deriv = clamped / norm
        deriv *= sign
        return deriv

    def sdf_deriv_torch(self, pos: torch.Tensor) -> torch.Tensor:
        center = torch.as_tensor(
            self.center,
            dtype=pos.dtype,
            device=pos.device,
        )

        half_extents = torch.as_tensor(
            self.half_extents,
            dtype=pos.dtype,
            device=pos.device,
        )

        d = pos - center

        clamped = torch.clamp(
            torch.abs(d) - half_extents,
            min=0.0,
        )

        norm = torch.linalg.vector_norm(
            clamped,
            dim=-1,
            keepdim=True,
        )

        sign = torch.sign(d)

        deriv = clamped / norm.clamp_min(1e-8)
        deriv = deriv * sign

        # match your NumPy behavior:
        # inside rectangle / exactly on side -> zero gradient
        deriv = torch.where(
            norm > 0,
            deriv,
            torch.zeros_like(deriv),
        )

        return deriv

    def plot(self, ax: Axes, color="red", fill_opacity=0.6):
        alpha = fill_opacity if fill_opacity > 0 else 1
        lower_left = self.center - self.half_extents
        width, height = 2 * self.half_extents
        rect = patches.Rectangle(
            lower_left,
            width,
            height,
            color=color,
            fill=fill_opacity >= 0,
            linewidth=2,
            alpha=alpha,
        )
        ax.add_artist(rect)

    def set_observed(self, obs: bool):
        self.observed = obs

    def is_observed(self):
        return self.is_observed


@define
class Oval(Obstacle):
    center: np.ndarray
    radii: np.ndarray
    observed: bool = field(default=True)

    def check_sdf(self, pos: np.ndarray) -> float:
        if not self.observed:
            return np.inf
        q = (pos - self.center) / self.radii
        return float(np.linalg.norm(q) - 1)

    def sdf_deriv(self, pos: np.ndarray) -> np.ndarray:
        return (
            2
            * (pos - self.center)
            / (self.radii**2)
            / np.linalg.norm((pos - self.center) / self.radii)
        )

    def plot(self, ax: Axes, color="red", fill_opacity=0):
        alpha = fill_opacity if fill_opacity > 0 else 1
        ellipse = patches.Ellipse(
            self.center,
            2 * self.radii[0],
            2 * self.radii[1],
            color=color,
            fill=fill_opacity >= 0,
            linewidth=2,
            alpha=alpha,
        )
        ax.add_artist(ellipse)

    def set_observed(self, obs: bool):
        self.observed = obs

    def is_observed(self):
        return self.observed
