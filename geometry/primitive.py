import numpy as np
from dataclasses import dataclass
from .collider import Collider
from abc import abstractmethod
from utils.vec3 import vec3
import matplotlib.pyplot as plt

def figure():
    """
    Create and configure a new 3D figure with standard settings.

    Returns:
    --------
    fig : matplotlib Figure
        The created figure
    ax : matplotlib 3D Axes
        The 3D axes
    """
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
        fig, ax = figure()
        for col in self.collider_list:
            col.display(source)
        plt.show()