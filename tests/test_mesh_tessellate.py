import unittest

import numpy as np

from geometry.mesh import Mesh


class MeshTessellateTests(unittest.TestCase):
    def test_tessellate_shares_edge_midpoints_and_preserves_materials(self):
        mesh = Mesh(
            vertices=np.array(
                [[0, 0, 0], [4, 0, 0], [0, 4, 0], [4, 4, 0]],
                dtype=float,
            ),
            triangles=np.array([[0, 1, 2], [1, 3, 2]]),
            materials=np.array([3, 5]),
        )

        result = mesh.tessellate(max_area=2)

        self.assertEqual(len(result.triangles), 8)
        self.assertEqual(len(result.vertices), 9)
        np.testing.assert_array_equal(result.materials, [3] * 4 + [5] * 4)
        self.assertTrue(np.all(result.areas <= 2))

        shared_midpoint = np.flatnonzero(
            np.all(np.isclose(result.vertices, [2, 2, 0]), axis=1)
        )
        self.assertEqual(len(shared_midpoint), 1)
        for material in (3, 5):
            material_triangles = result.triangles[result.materials == material]
            self.assertTrue(np.any(material_triangles == shared_midpoint[0]))

    def test_tessellate_without_subdivision_returns_independent_arrays(self):
        mesh = Mesh(
            vertices=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float),
            triangles=np.array([[0, 1, 2]]),
            materials=np.array([7]),
        )

        result = mesh.tessellate(max_area=1)

        np.testing.assert_array_equal(result.vertices, mesh.vertices)
        np.testing.assert_array_equal(result.triangles, mesh.triangles)
        np.testing.assert_array_equal(result.materials, mesh.materials)
        self.assertIsNot(result.vertices, mesh.vertices)
        self.assertIsNot(result.triangles, mesh.triangles)
        self.assertIsNot(result.materials, mesh.materials)


if __name__ == "__main__":
    unittest.main()
