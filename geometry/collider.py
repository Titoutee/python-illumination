import numpy as np
from .mesh import Mesh
from abc import abstractmethod
from dataclasses import dataclass


@dataclass
class Collider:
    mesh: Mesh | None = None

    def display(self, source, irradiances, ax=None):
        self.mesh.display(source, ax, irradiances)

    @abstractmethod
    def intersect(self, ray_origin, ray_direction):
        pass

    def tessellate(self, resolution: int):
        """Tesselle le collider en utilisant la résolution spécifiée"""
        if self.mesh is not None:
            self.mesh = self.mesh.tessellate(resolution)

    def eclairement(self, source, eeg, eed):
        return self.mesh.eclairement(source, eeg, eed)
