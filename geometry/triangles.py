import numpy as np

from ..geometry.primitive import Primitive
from ..geometry.collider import Collider

class Triangle(Primitive):
    def __init__(self, center, _material, max_ray_depth=1, shadow=True):
        super().__init__(center, _material, max_ray_depth, shadow = shadow)
        self.collider_list += [Triangle]

class Triangle_Collider(Collider):
    def __init__(self, assigned_primitive, p1, p2, p3):
        self.assigned_primitive = assigned_primitive
        self.p1 = p1
        self.p2 = p2
        self.p3 = p3
        self.normal = ((self.p2 - self.p1).cro)