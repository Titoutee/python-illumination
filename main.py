from geometry.plane import Plane
from geometry.pyramid import Pyramid
from geometry.scene import Scene
from utils.vec3 import vec3
import matplotlib.pyplot as plt
from geometry.mesh import Mesh
import warnings
import numpy as np
from numba import njit, prange

warnings.simplefilter("error", RuntimeWarning)
np.seterr(all="raise")

if __name__ == "__main__":
    source = vec3(500, 600, 700)
    plane = Plane(1, 4, 4)
    scene = Scene(1, Mesh.from_files("sommets.mat", "triangles.mat"))
    scene = scene + plane
    print("Tessellating scene with resolution 1000...")
    scene.tessellate(10)
    scene.display(source)