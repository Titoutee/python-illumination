import numpy as np
from .mesh import Mesh
from abc import abstractmethod
from dataclasses import dataclass


@dataclass
class Collider:
    mesh: Mesh | None = None

    def display(self, source, ax=None):
        self.mesh.display(source, ax)

    @abstractmethod
    def intersect(self, ray_origin, ray_direction):
        pass
