import numpy as np
from .primitive import Primitive
from .collider import Collider
from utils.vec3 import vec3
from .mesh import Mesh
from .triangle import *

class Scene(Primitive):
    def __init__(self, material: int, mesh: Mesh):
        super().__init__(material, [])
        self.collider_list += [SceneCollider(mesh=mesh)]

class SceneCollider(Collider):
    def __init__(self, mesh: Mesh | None = None):
        # Anchor points decides the altitude z of the scene
        if mesh is None:
            raise ValueError("SceneCollider requires a mesh to be provided.")
        self.mesh = mesh
        
