from dataclasses import dataclass
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from .triangle import triangle_intersect_line
from utils.vec3 import vec3
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

MATERIALS = {
    1: "Sol",
    2: "Autre bâtiment",
    3: "Façade Nord (+Y)",
    4: "Façade Sud (-Y)",
    5: "Façade Est (+X)",
    6: "Façade Ouest (-X)",
    7: "Toit (+Z)",
}

@dataclass
class Mesh:
    """ Représente un objet 3D sous la forme de sommets (N, 3) et de triangles (M, 3), en utilisant le décorateur @dataclass pour s'éviter la définition de classe pénible de python par défaut """
    vertices: np.ndarray
    triangles: np.ndarray
    materials: np.ndarray | None = None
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

    def coords(self, triangle_idx):
        A, B, C = (self.vertices[self.triangles[:, triangle_idx]])
        return (A, B, C)

    def coords_of_triangle(self, triangle):
        (A, B, C) = triangle
        (self.vertices[A], self.vertices[B], self.vertices[C])
    def __add__(self, other: Mesh):
        """Addition d'objets 3D sous forme de Mesh avec conservation des matériaux"""
        if len(self.vertices) == 0:
            return other.copy()
        if len(other.vertices) == 0:
            return self.copy()

        offset = len(self.vertices)
        return Mesh(
            vertices=np.vstack([self.vertices, other.vertices]),
            triangles=np.vstack([self.triangles, other.triangles + offset]), # Add + offset
            materials=np.concatenate([self.materials, other.materials]),
            name=f"{self.name}+{other.name}",
        )

    def tessellate(self, max_area: float):
        """Subdivise les triangles jusqu'à ce que leur aire soit inférieure ou égale à max_area."""
        vertices = self.vertices.tolist()
        triangles = self.triangles.tolist()
        materials = self.materials

        while 1:
            new_triangles, new_materials = [], [] # iterative
            mid_cache = {}
            subdivided = False

            triangle_indices = np.asarray(triangles, dtype=int).reshape(-1, 3)
            if len(triangle_indices):
                current_vertices = np.asarray(vertices)
                A, B, C = (current_vertices[triangle_indices[:, i]] for i in range(3))
                areas = 0.5 * np.linalg.norm(np.cross(B - A, C - A), axis=1)
            else:
                areas = np.empty(0)

            def get_mid(i1: int, i2: int):
                key = (i1, i2) if i1 < i2 else (i2, i1)
                if key not in mid_cache:
                    mid = 0.5*(np.array(vertices[i1] + np.array(vertices[i2])))
                    vertices.append(mid.tolist()) # ajoute le centre de l'arête (i1, i2) en fin de vertices
                    mid_cache[key] = len(vertices) - 1 # pointe vers le sommet précédent
                return mid_cache[key]

            for (iA, iB, iC), mat, area in zip(triangles, materials, areas):
                if area > max_area:
                    subdivided = True
                    iAB, iBC, iCA = get_mid(iA, iB), get_mid(iB, iC), get_mid(iC, iA)
                    new_triangles.extend([[iA, iAB, iCA], [iAB, iB, iBC], [iCA, iBC, iC], [iAB, iBC, iCA]])
                    new_materials.extend([mat] * 4)
                else:
                    new_triangles.append([iA, iB, iC])
                    new_materials.append(mat)

            triangles, materials = new_triangles, new_materials
            if not subdivided:
                break

        return Mesh(np.array(vertices), np.array(triangles), np.array(materials), self.name)
        
    def copy(self) -> "Mesh":
        return Mesh(self.vertices.copy(), self.triangles.copy(), self.materials.copy(), self.name)

    def shift(self, dx: float, dy: float, dz: float) -> "Mesh":
        m = self.copy()
        m.vertices += np.array([dx, dy, dz], dtype=float)
        return m

    def resize(self, sx: float, sy: float, sz: float) -> "Mesh":
        m = self.copy()
        m.vertices *= np.array([sx, sy, sz], dtype=float)
        return m

    def compute_shadows(self, source: vec3, epsilon: float = 1e-5) -> np.ndarray:
        num_triangles = len(self.triangles)
        in_shadow = np.zeros(num_triangles, dtype=bool)

        centers = self.centers
        normals = self.normals

        tri_verts = [
            (
                vec3(*self.vertices[t[0]]),
                vec3(*self.vertices[t[1]]),
                vec3(*self.vertices[t[2]]),
            )
            for t in self.triangles
        ]

        for i in range(num_triangles):
            
            n_vec = vec3(*normals[i])
            c_vec = vec3(*centers[i])

            P1 = c_vec + n_vec * epsilon
            to_light = source - P1

            if n_vec.dot(to_light) <= 0:
                in_shadow[i] = True
                continue

            for j in range(num_triangles):
                if i == j: # Avoid the same triangle
                    continue

                A, B, C = tri_verts[j]
                hit, _ = triangle_intersect_line(A, B, C, P1, source)

                if hit:
                    in_shadow[i] = True
                    break

        return in_shadow
    
    def display(self, source: vec3, ax=None):
        if ax is None:
            ax = plt.gca()


        # Compute shadows before rendering
        shadows = self.compute_shadows(source)

        # Create triangle collection with colors
        verts = [[self.vertices[t[0]], self.vertices[t[1]], self.vertices[t[2]]] for t in self.triangles]
        face_colors = ['#3a404a' if is_shadow else '#d8dce3' for is_shadow in shadows]
        collection = Poly3DCollection(verts,
                                       edgecolors='k', linewidths=0.1, alpha=0.9, facecolors=face_colors)
        ax.add_collection(collection)
    
        # Display light source
        ax.scatter(*[source.x, source.y, source.z], color='yellow', marker='*', edgecolors='black', linewidths=2)
    
        # Set axis limits with equal scales (based on all plotted data)
        # set_axes_equal(ax)

    @staticmethod
    def _load_array(filepath: str | Path) -> np.ndarray:
        import scipy.io as sio
        """Loads a 2D numeric array from .mat, .npy, .csv, or whitespace-delimited .txt."""
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        ext = path.suffix.lower()
        if ext == ".mat":
            mat = sio.loadmat(path)
            keys = [k for k in mat if not k.startswith("__")] # Exclure les headers inutiles pour la lecture des données de triangles/sommets
            if len(keys) != 1:
                raise ValueError(f"Expected 1 variable in {path.name}, found: {keys}")
            return np.asarray(mat[keys[0]])

        delimiter = "," if ext == ".csv" else None
        return np.loadtxt(path, delimiter=delimiter)
    
    @classmethod
    def from_files(
        cls,
        sommets_path: str | Path,
        triangles_path: str | Path,
        material_id: int = 2,
        one_based: bool | None = True,
        name: str = "PartDieu",
    ) -> "Mesh":
        """Charge Sommets et Triangles depuis deux fichiers séparés."""

        sommets = np.asarray(cls._load_array(sommets_path), dtype=float)
        if sommets.ndim != 2 or sommets.shape[1] != 3:
            raise ValueError(f"Expected vertices with 3 columns, got shape {sommets.shape}")
        if not np.isfinite(sommets).all():
            raise ValueError("Vertex coordinates must be finite")

        raw_tris = np.asarray(cls._load_array(triangles_path))
        if raw_tris.ndim != 2 or raw_tris.shape[1] not in (3, 4):
            raise ValueError(f"Expected triangles with 3 or 4 columns, got shape {raw_tris.shape}")
        if not np.isfinite(raw_tris).all() or not np.equal(raw_tris, np.floor(raw_tris)).all():
            raise ValueError("Triangle indices and material IDs must be finite integers")
        raw_tris = raw_tris.astype(int)

        triangles = raw_tris[:, :3].copy()

        # Auto-detect 1-based (MATLAB) vs 0-based (Python) indexing if not specified
        if one_based is None:
            if triangles.size == 0:
                one_based = False
            elif triangles.min() == 0:
                one_based = False
            elif triangles.max() == len(sommets):
                one_based = True
            else:
                raise ValueError("Cannot infer triangle indexing; specify one_based explicitly")
        if one_based:
            triangles -= 1

        if triangles.size and (triangles.min() < 0 or triangles.max() >= len(sommets)):
            raise IndexError(
                f"Triangle indices [{triangles.min()}, {triangles.max()}] out of bounds for {len(sommets)} vertices."
            )

        # Use 4th column as material IDs if present, otherwise fill with default material_id
        if raw_tris.shape[1] == 4:
            material_ids = raw_tris[:, 3].copy()
        else:
            material_ids = np.full(len(triangles), material_id, dtype=int)

        return cls(
            vertices=sommets,
            triangles=triangles,
            materials=material_ids,
            name=name or Path(sommets_path).stem,
        )

