import numpy as np
from .primitive import Primitive
from .collider import Collider
from utils.vec3 import vec3
from .mesh import Mesh
from .triangle import *

class Plane(Primitive):
    def __init__(self, material: int, w, h, u_axis: vec3 = vec3(1, 0, 0), v_axis: vec3 = vec3(0, 1, 0), anchor_point: vec3 = vec3(0, 0, 0)):
        super().__init__(material, [])
        self.collider_list += [PlaneCollider(anchor_point=anchor_point, u_axis=u_axis, v_axis=v_axis, w=w, h=h)]

class PlaneCollider(Collider):
    def __init__(self, anchor_point: vec3, u_axis: vec3, v_axis: vec3, w, h, mesh: Mesh | None = None):
        # Anchor points decides the altitude z of the plane
        if mesh is not None:
            self.mesh = mesh
        else: # Then we use the anchor point and the dimensions to calculate the mesh
            A = anchor_point
            B = anchor_point + u_axis * w
            C = anchor_point + v_axis * h
            D = B + C - anchor_point
            vertices = np.array([A.to_array(), B.to_array(), C.to_array(), D.to_array()], dtype=float)
            triangles = np.array([[0, 1, 2], [1, 2, 3]])
            self.mesh = Mesh(vertices, triangles, materials=[1] * 2, name="Plane")

    def intersect(self, ray_P1, ray_P2):
        for triangle in self.mesh.triangles:
            A, B, C = self.mesh.coords_of_triangle(triangle)
            (test, I) = triangle_intersect_line(A, B, C, ray_P1, ray_P2)
            if test:
                return I
        
