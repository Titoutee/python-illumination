import numpy as np
from utils.vec3 import vec3
import matplotlib.pyplot as plt
import math

def triangle_normal(A: vec3, B: vec3, C: vec3):
    AB = B - A
    AC = C - A
    normale = AB.cross(AC)
    norm = math.sqrt(normale.x**2 + normale.y**2 + normale.z**2)
    return normale / norm

def triangle_intersect_line(A: vec3, B: vec3, C: vec3, P1: vec3, P2: vec3):
    test = False
    I = None

    N = triangle_normal(A, B, C)
    direction = P2 - P1
    den = N.dot(direction)

    if abs(den) > np.finfo(float).eps:  # Segment not parallel to triangle plane
        t = N.dot(A - P1) / den

        if 0 <= t <= 1:  # Intersection within segment bounds
            I = P1 + t * direction

            # Check if intersection point is inside triangle
            # (point is inside if it's "to the left" of all edges)
            if (N.dot((B - A).cross(I - A)) >= 0 and
                N.dot((C - B).cross(I - B)) >= 0 and
                N.dot((A - C).cross(I - C)) >= 0):
                test = True
            
    return test, I

def triangle_gravity(A: vec3, B: vec3, C: vec3):
    return (A + B + C) / 3

def display_triangle(A, B, C, ax=None):
    if ax is None:
        ax = plt.gca()

    # Draw triangle edges
    triangle = np.array([A, B, C, A])
    ax.plot(triangle[:, 0], triangle[:, 1], triangle[:, 2], 'blue')

    # Calculate and draw normal
    G = triangle_gravity(A, B, C)
    H = triangle_normal(A, B, C)

    # Scale normal to 30% of edge length for visibility
    H = H * np.linalg.norm(A - B) * 0.3

    ax.quiver(G[0], G[1], G[2], H[0], H[1], H[2], color='red', arrow_length_ratio=0.1)