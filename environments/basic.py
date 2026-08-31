from .obstacles import *
from .sdf import Boundary, Environment


@define
class BasicEnv:
    env: Environment = field(init=False)

    def __attrs_post_init__(self):
        # Env1
        circle1 = Circle(center=np.array([-1.0, -1.0]), radius=1.5)
        rectangle1 = Rectangle(
            center=np.array([0.0, 2.0]), half_extents=np.array([1.0, 0.5])
        )
        circle2 = Circle(center=np.array([-2, -2]), radius=0.75)
        rectangle2 = Rectangle(
            center=np.array([2.5, -1.5]), half_extents=np.array([0.5, 0.5])
        )
        boundary = Boundary(x_min=-4.0, x_max=4.0, y_min=-4.0, y_max=4.0)
        # unobserved_rect = Rectangle(
        #    center=np.array([-2, -2]), half_extents=np.array([0.75, 0.75])
        # )
        # Create environment
        self.env = Environment(
            bounds=boundary,
            obstacles=[circle1, rectangle1, circle2, rectangle2],
            # obstacles=[]
            # unknown_regions=[unobserved_rect],
        )
        # Env2
        # circle = Circle(center=np.array([0.0, 0.0]), radius=1.5)
        # boundary = Boundary(x_min=-3.0, x_max=3.0, y_min=-3.0, y_max=3.0)
        # self.env = Environment(
        #     bounds=boundary,
        #     obstacles=[circle]
        # )
        # Env3
        # rectangle = Rectangle(
        #     center=np.array([0.0, 0.0]), half_extents=np.array([0.75, 0.75])
        # )
        # boundary = Boundary(x_min=-3.0, x_max=3.0, y_min=-3.0, y_max=3.0)
        # self.env = Environment(
        #     bounds=boundary,
        #     obstacles=[rectangle]
        # )
        # Env4: Narrow Path
        rectangle1 = Rectangle(
            center=np.array([0.0, 3.0]), half_extents=np.array([0.35, 4.0])
        )
        rectangle2 = Rectangle(
            center=np.array([-1.0, -3.0]), half_extents=np.array([0.35, 4.0])
        )
        self.env = Environment(
            bounds=boundary,
            obstacles=[rectangle1, rectangle2]
        )
        # Env5: Opposite first
        # rectangle1 = Rectangle(
        #     center=np.array([0.5, 1.0]), half_extents=np.array([0.5, 2.0])
        # )
        # rectangle2 = Rectangle(
        #     center=np.array([-1.0, -0.5]), half_extents=np.array([1.0, 0.5])
        # )

        # self.env = Environment(
        #     bounds=boundary,
        #     obstacles=[rectangle1, rectangle2]
        # )

    def plot(self, ax: Axes):
        self.env.plot(ax)
