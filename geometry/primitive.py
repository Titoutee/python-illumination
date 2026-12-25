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

    def display(self, source: vec3, irradiances):
        ax = figure()[1]
        
        for col in self.collider_list:
            col.display(source, ax, irradiances)

        ax.set_aspect("equal")
        plt.show()

    def eclairement(self, source, eeg, eed):
        eclairements = []
        for col in self.collider_list:
            eclairements.extend(col.eclairement(source, eeg, eed))

        return eclairements

    def __add__(self, other: "Primitive"):
        """Addition de deux objets 3D sous forme de Primitive avec conservation des matériaux"""
        return Primitive(self.material, self.collider_list + other.collider_list)

    def tessellate(self, resolution: int):
        """Tesselle tous les colliders de l'objet"""
        for col in self.collider_list:
            col.tessellate(resolution)