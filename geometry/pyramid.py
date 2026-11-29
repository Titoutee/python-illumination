import numpy as np
from .primitive import Primitive
from .collider import Collider
from utils.vec3 import vec3
from .mesh import Mesh
from .triangle import *

# Pyramid is made of 4 triangles, with a triangle base and 3 triangles for the sides. The base is a square, and the sides are isosceles triangles. The apex of the pyramid is at the center of the base, and the height of the pyramid is defined by the distance from the apex to the base.
class Pyramid(Primitive):
    def __init__(self, material: int, w, h, z, u_axis: vec3 = vec3(1, 0, 0), v_axis: vec3 = vec3(0, 1, 0), anchor_point: vec3 = vec3(0, 0, 0)):
        super().__init__(material, [])
        self.collider_list += [PyramidCollider(anchor_point=anchor_point, u_axis=u_axis, v_axis=v_axis, w=w, h=h, z=z)]

class PyramidCollider(Collider):
    def __init__(self, anchor_point: vec3, u_axis: vec3, v_axis: vec3, w, h, z, mesh: Mesh | None = None):
        # Anchor points decides the altitude z of the plane
        if mesh is not None:
            self.mesh = mesh
        else: # Then we use the anchor point and the dimensions to calculate the mesh
            # Pyramid is triangle base with 3 triangles for the sides. The base is a square, and the sides are isosceles triangles. The apex of the pyramid is at the center of the base, and the height of the pyramid is defined by the distance from the apex to the base.
            A = anchor_point
            B = anchor_point + u_axis * w
            C = anchor_point + v_axis * h
            d = triangle_gravity(A, B, C)
            D = d + vec3(0, 0, z)
            vertices = np.array([A.to_array(), B.to_array(), C.to_array(), D.to_array()], dtype=float)
            triangles = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
            self.mesh = Mesh(vertices, triangles, materials=[1] * 4, name="Pyramid")

    def intersect(self, ray_P1, ray_P2):
        for triangle in self.mesh.triangles:
            A, B, C = self.mesh.coords_of_triangle(triangle)
            (test, I) = triangle_intersect_line(A, B, C, ray_P1, ray_P2)
            if test:
                return I
        
