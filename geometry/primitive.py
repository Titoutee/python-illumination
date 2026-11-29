from dataclasses import dataclass
from .collider import Collider
from utils.vec3 import vec3
import matplotlib.pyplot as plt

def figure():
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    
    ax.grid(True)
    return fig, ax

@dataclass
class Primitive:
    material: int
    collider_list: list[Collider]

    def display(self, source: vec3):
        _, _ = figure()
        for col in self.collider_list:
            col.display(source)
        plt.show()

    def __add__(self, other: "Primitive"):
        """Addition de deux objets 3D sous forme de Primitive avec conservation des matériaux"""
        return Primitive(self.material, self.collider_list + other.collider_list)

    def tessellate(self, resolution: int):
        """Tesselle tous les colliders de l'objet"""
        for col in self.collider_list:
            col.tessellate(resolution)