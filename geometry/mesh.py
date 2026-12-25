from dataclasses import dataclass
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from .triangle import triangle_intersect_line, calcul_eclairement_triangle
from utils.vec3 import vec3
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from numba import njit, prange


MATERIALS = {
    1: "Sol",
    2: "Autre bâtiment",
    3: "Façade Nord (+Y)",
    4: "Façade Sud (-Y)",
    5: "Façade Est (+X)",
    6: "Façade Ouest (-X)",
    7: "Toit (+Z)",
}

@njit(parallel=True, fastmath=True, cache=True)
def _compute_shadows_numba(vertices, triangles, centers, normals, source, epsilon):
    num_triangles = len(triangles)
    in_shadow = np.zeros(num_triangles, dtype=np.bool_)

    # Pre-extract triangle vertices and bounding boxes for ultra-fast culling
    A = np.empty((num_triangles, 3), dtype=np.float64)
    E1 = np.empty((num_triangles, 3), dtype=np.float64)
    E2 = np.empty((num_triangles, 3), dtype=np.float64)
    bmin = np.empty((num_triangles, 3), dtype=np.float64)
    bmax = np.empty((num_triangles, 3), dtype=np.float64)

    for j in range(num_triangles):
        v0 = vertices[triangles[j, 0]]
        v1 = vertices[triangles[j, 1]]
        v2 = vertices[triangles[j, 2]]
        for d in range(3):
            A[j, d] = v0[d]
            E1[j, d] = v1[d] - v0[d]
            E2[j, d] = v2[d] - v0[d]
            bmin[j, d] = min(v0[d], min(v1[d], v2[d]))
            bmax[j, d] = max(v0[d], max(v1[d], v2[d]))

    sx, sy, sz = source[0], source[1], source[2]

    for i in prange(num_triangles):
        nx, ny, nz = normals[i, 0], normals[i, 1], normals[i, 2]
        px = centers[i, 0] + nx * epsilon
        py = centers[i, 1] + ny * epsilon
        pz = centers[i, 2] + nz * epsilon

        dx = sx - px
        dy = sy - py
        dz = sz - pz

        # Back-face culling against light source
        dot_nd = nx * dx + ny * dy + nz * dz
        if dot_nd <= 0.0:
            in_shadow[i] = True
            continue

        inv_dist = 1.0 / np.sqrt(dx * dx + dy * dy + dz * dz)
        dx *= inv_dist
        dy *= inv_dist
        dz *= inv_dist
        # Ray segment AABB bounds [P1, source]
        rmin_x = min(px, sx); rmax_x = max(px, sx)
        rmin_y = min(py, sy); rmax_y = max(py, sy)
        rmin_z = min(pz, sz); rmax_z = max(pz, sz)

        # Möller-Trumbore segment intersection against all other triangles
        for j in range(num_triangles):
            if i == j:
                continue

            # 1. Instant AABB overlap rejection (skips ~98% of triangles)
            if (bmax[j, 0] < rmin_x or bmin[j, 0] > rmax_x or
                bmax[j, 1] < rmin_y or bmin[j, 1] > rmax_y or
                bmax[j, 2] < rmin_z or bmin[j, 2] > rmax_z):
                continue

            # 2. Möller-Trumbore ray-triangle intersection (t in)
            e1x, e1y, e1z = E1[j, 0], E1[j, 1], E1[j, 2]
            e2x, e2y, e2z = E2[j, 0], E2[j, 1], E2[j, 2]

            # h = D x E2
            hx = dy * e2z - dz * e2y
            hy = dz * e2x - dx * e2z
            hz = dx * e2y - dy * e2x

            a = e1x * hx + e1y * hy + e1z * hz
            if -1e-12 < a < 1e-12:
                continue

            f = 1.0 / a
            tx = px - A[j, 0]
            ty = py - A[j, 1]
            tz = pz - A[j, 2]

            u = f * (tx * hx + ty * hy + tz * hz)
            if u < 0.0 or u > 1.0:
                continue

            # q = T x E1
            qx = ty * e1z - tz * e1y
            qy = tz * e1x - tx * e1z
            qz = tx * e1y - ty * e1x

            v = f * (dx * qx + dy * qy + dz * qz)
            if v < 0.0 or u + v > 1.0:
                continue

            t = f * (e2x * qx + e2y * qy + e2z * qz)
            if t > 0.0:
                in_shadow[i] = True
                break

    return in_shadow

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
        return (self.vertices[A], self.vertices[B], self.vertices[C])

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

    def vertices_coords(self, idxA, idxB, idxC):
        A = self.vertices[idxA]
        B = self.vertices[idxB]
        C = self.vertices[idxC]

        return (A, B, C)

    def tessellate(self, max_area: float):
        """Subdivide triangles until all areas are <= max_area."""
        vertices_list = [self.vertices]
        num_vertices = len(self.vertices)
        
        active_tris = np.asarray(self.triangles)
        active_mats = np.asarray(self.materials)
        
        done_tris = []
        done_mats = []
        
        # Compare 4 * area^2 against 4 * max_area^2 to avoid 0.5 and sqrt()
        max_area_sq_4 = 4.0 * (max_area ** 2)
    
        while len(active_tris) > 0:
            A = self.vertices[active_tris[:, 0]] if len(vertices_list) == 1 else vertices_all[active_tris[:, 0]]
            B = self.vertices[active_tris[:, 1]] if len(vertices_list) == 1 else vertices_all[active_tris[:, 1]]
            C = self.vertices[active_tris[:, 2]] if len(vertices_list) == 1 else vertices_all[active_tris[:, 2]]
            
            cross = np.cross(B - A, C - A)
            area_sq_4 = np.einsum('ij,ij->i', cross, cross)
            
            split = area_sq_4 > max_area_sq_4
            
            # Separate finished triangles so they are never checked again
            if not np.all(split):
                done_tris.append(active_tris[~split])
                done_mats.append(active_mats[~split])
                if not np.any(split):
                    break
                active_tris = active_tris[split]
                active_mats = active_mats[split]
    
            # Extract edges: (N, 3, 2) -> (3N, 2)
            edges = active_tris[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
            
            # Sort vertex pairs without mutating/copying overhead
            e_min = np.minimum(edges[:, 0], edges[:, 1])
            e_max = np.maximum(edges[:, 0], edges[:, 1])
            
            # Pack two vertex IDs into a single 64-bit integer for fast 1D np.unique
            packed_edges = (e_min.astype(np.int64) << 32) | e_max.astype(np.int64)
            unique_packed, edge_ids = np.unique(packed_edges, return_inverse=True)
            
            # Unpack unique edges
            u0 = (unique_packed >> 32).astype(active_tris.dtype)
            u1 = (unique_packed & 0xFFFFFFFF).astype(active_tris.dtype)
            
            # Compute midpoints using current vertex pool
            if len(vertices_list) == 1:
                vertices_all = vertices_list[0]
            midpoints = 0.5 * (vertices_all[u0] + vertices_all[u1])
            vertices_list.append(midpoints)
            vertices_all = np.vstack(vertices_list)
            
            midpoint_ids = np.arange(num_vertices, num_vertices + len(midpoints), dtype=active_tris.dtype)
            num_vertices += len(midpoints)
            
            # Map midpoints back to triangles
            edge_ids = edge_ids.reshape(-1, 3)
            iAB, iBC, iCA = midpoint_ids[edge_ids[:, 0]], midpoint_ids[edge_ids[:, 1]], midpoint_ids[edge_ids[:, 2]]
            
            # Build 4 sub-triangles per split triangle
            n_split = len(active_tris)
            next_tris = np.empty((n_split * 4, 3), dtype=active_tris.dtype)
            next_tris[0::4] = np.column_stack((active_tris[:, 0], iAB, iCA))
            next_tris[1::4] = np.column_stack((iAB, active_tris[:, 1], iBC))
            next_tris[2::4] = np.column_stack((iCA, iBC, active_tris[:, 2]))
            next_tris[3::4] = np.column_stack((iAB, iBC, iCA))
            
            active_tris = next_tris
            active_mats = np.repeat(active_mats, 4)
    
        final_vertices = np.vstack(vertices_list) if len(vertices_list) > 1 else self.vertices.copy()
        final_triangles = np.vstack(done_tris) if done_tris else np.empty((0, 3), dtype=self.triangles.dtype)
        final_materials = np.concatenate(done_mats) if done_mats else np.empty((0,), dtype=self.materials.dtype)
    
        return Mesh(final_vertices, final_triangles, final_materials, self.name)

        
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
        src_arr = np.array([source.x, source.y, source.z], dtype=np.float64)
        return _compute_shadows_numba(
            np.asarray(self.vertices, dtype=np.float64),
            np.asarray(self.triangles, dtype=np.int64),
            np.asarray(self.centers, dtype=np.float64),
            np.asarray(self.normals, dtype=np.float64),
            src_arr,
            float(epsilon),
        )

    def eclairement(self, source: vec3, eeg: float, eed: float) -> np.ndarray:
        """Calcule l'éclairement global calibré (W/m²) pour chaque triangle du mesh."""
        src_arr = np.array([source.x, source.y, source.z], dtype=np.float64)
        # 1. Nuit (soleil sous l'horizon)
        if src_arr[2] <= 0.0:
            return np.zeros(len(self.triangles), dtype=np.float64)
        # 2. Facteur d'étalonnage via un triangle horizontal de référence (normale =)
        sun_dist = np.linalg.norm(src_arr)
        E_hor = src_arr[2] / sun_dist
        if E_hor <= 1e-6:
            return np.zeros(len(self.triangles), dtype=np.float64)
        factor = max(0.0, eeg - eed) / E_hor
        # 3. Éclairement direct relatif (cos theta) pour chaque triangle
        rays = src_arr - self.centers
        dists = np.linalg.norm(rays, axis=1, keepdims=True)
        cos_theta = np.sum(self.normals * (rays / dists), axis=1)
        E_td = np.maximum(0.0, cos_theta)
        # 4. Application des ombres et de la calibration + diffus
        shadows = self.compute_shadows(source)
        E_td[shadows] = 0.0
        return factor * E_td + eed

    def display(self, source: vec3, irradiances=None, ax=None, vmin=0, vmax=1000, cmap_name="inferno"):
        if ax is None:
            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111, projection="3d")
        else:
            fig = ax.figure
    
        # Build triangle vertices: shape (N, 3, 3)
        verts = [[self.vertices[t[0]], self.vertices[t[1]], self.vertices[t[2]]] for t in self.triangles]
    
        if irradiances is not None:
            # Color smoothly according to calibrated irradiance (W/m²)
            norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
            cmap = plt.get_cmap(cmap_name)
            face_colors = cmap(norm(irradiances))
    
            # Add colorbar (only once if animating)
            sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
            sm.set_array([])
            fig.colorbar(sm, ax=ax, shrink=0.6, pad=0.08, label="Irradiance (W/m²)")
        else:
            # Fallback binary shadow coloring
            shadows = self.compute_shadows(source)
            face_colors = ['#3a404a' if is_shadow else '#d8dce3' for is_shadow in shadows]
    
        # Use edgecolors='none' so dense meshes/shadows don't turn black
        collection = Poly3DCollection(
            verts,
            facecolors=face_colors,
            edgecolors='none',
            linewidths=0,
            alpha=1.0
        )
        ax.add_collection3d(collection)
    
        # IMPORTANT (Slide 6): Do NOT scatter the sun when source is at 1.5e11 m!
        # Keep axis limits tightly fitted to self.vertices
        ax.set_xlim(self.vertices[:, 0].min(), self.vertices[:, 0].max())
        ax.set_ylim(self.vertices[:, 1].min(), self.vertices[:, 1].max())
        ax.set_zlim(0, self.vertices[:, 2].max())
        ax.set_box_aspect([
            self.vertices[:, 0].max() - self.vertices[:, 0].min(),
            self.vertices[:, 1].max() - self.vertices[:, 1].min(),
            self.vertices[:, 2].max()
        ])
        return ax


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

