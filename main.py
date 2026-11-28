
from geometry.mesh import Mesh
from geometry.plane import Plane
from utils.vec3 import vec3

if __name__ == "__main__":
    plane = Plane(1, 400, 400)
    source = vec3(500, 600, 700)
    plane.display(source)