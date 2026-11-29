from geometry.plane import Plane
from geometry.pyramid import Pyramid
from utils.vec3 import vec3
import matplotlib.pyplot as plt

if __name__ == "__main__":
    source = vec3(500, 600, 700)
    pyramid = Pyramid(1, 400, 400, 300)
    pyramid.display(source)