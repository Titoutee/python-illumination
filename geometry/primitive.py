import numpy as np
from dataclasses import dataclass
from .collider import Collider
from abc import abstractmethod
from utils.vec3 import vec3

@dataclass
class Primitive:
    material: int
    collider_list: list[Collider]

    def display(self, source: vec3):
        for col in self.collider_list:
            col.display(source)