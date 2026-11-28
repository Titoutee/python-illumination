from dataclasses import dataclass, field
import numpy as np

# Représente un objet 3D sous la forme de sommets (N, 3) et de triangles (M, 3), en utilisant le décorateur @dataclass pour s'éviter la définition de classe pénible de python par défaut

@dataclass
class Mesh:
    vertices: np.ndarray
    triangles: np.ndarray
    name: str = "Object"

    def __post_init__(self):
        self.vertices = np.asanyarray(self.vertices, dtype=float)
        self.triangles = np.asarray(self.triangles, dtype=int)

    @property
    def centers(self) -> np.ndarray:
        # Renvoie liste des centres des triangles du mesh
        return self.vertices[self.triangles].mean(axis=1)

    @property
    def normals(self) -> np.ndarray:
        # Renvoie la liste des normales aux triangles du mesh
        A, B, C = (self.vertices[self.triangles[:, i]] for i in range(3))
        n = np.cross(B - A, C - A)
        normalized = np.linalg.norm(n, axis=1, keepdims=True)
        return np.divide(n, normalized, out=np.zeros_like(n), where=normalized > 1e-12)

    @property
    def areas(self) -> np.ndarray:
        A, B, C = (self.vertices[self.triangles[:, i]] for i in range(3))
        return 0.5 * np.linalg.norm(np.cross(B - A, C - A), axis=1)

    def copy(self) -> "Mesh":
        return Mesh(self.vertices.copy(), self.triangles.copy(), self.name)

    def shift(self, dx: float, dy: float, dz: float) -> "Mesh":
        m = self.copy()
        m.vertices += np.array([dx, dy, dz], dtype=float)

        
