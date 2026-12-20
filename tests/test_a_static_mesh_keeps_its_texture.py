# SPDX-License-Identifier: Apache-2.0
"""A static ``.obj`` keeps its UVs and its ``AssetSpec.texture``, as an object's mesh does.

The static loader built ``newton.Mesh(vertices, faces)`` and nothing else, so a
textured table top -- a slab OBJ with UVs and a wood map named on its asset --
drew in the tiled renderer as its flat colour, pixel for pixel the untextured
box. The object loader had always joined the two (``mesh_texturing``); the
static one now does the same, and refuses a texture with no UVs to sample it at
rather than drawing it flat.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

TIER = "medium"
"""Compiles a scene on a GPU."""

QUAD = """v -0.1 -0.1 0
v 0.1 -0.1 0
v 0.1 0.1 0
v -0.1 0.1 0
{vt}f 1{t1} 2{t2} 3{t3}
f 1{t1} 3{t3} 4{t4}
"""


def _write(root: Path, *, uvs: bool) -> tuple[Path, Path]:
    from PIL import Image

    vt = "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n" if uvs else ""
    tags = {f"t{i}": (f"/{i}" if uvs else "") for i in range(1, 5)}
    mesh = root / "top.obj"
    mesh.write_text(QUAD.format(vt=vt, **tags))
    image = root / "wood.png"
    Image.fromarray(np.full((4, 4, 3), 128, dtype=np.uint8)).save(image)
    return mesh, image


def _compile(mesh: Path, image: Path):
    from robosimstudio.scene import BuildRequest, compile_scene
    from robosimstudio.specs import ArrangementSpec, AssetSpec, ObjectSpec, StaticSpec
    from robosimstudio.specs.asset import ShapeSpec

    top = StaticSpec(name="top", asset=AssetSpec(path=str(mesh), texture=str(image)), collide=False)
    # A scene of scenery alone does not compile: one free cube to integrate.
    cube = ObjectSpec(name="cube", shape=ShapeSpec(half_extents=(0.02,) * 3), pose=(0.5, 0.0, 0.02))
    return compile_scene(BuildRequest(name="textured", cell="void", entities=(top, cube), physics=ArrangementSpec()))


class TestAStaticMeshKeepsItsTexture(unittest.TestCase):
    def test_its_uvs_and_texture_reach_the_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mesh, image = _write(Path(tmp), uvs=True)
            scene = _compile(mesh, image)
            labels = list(scene.model.shape_label)
            source = scene.model.shape_source[labels.index("top")]
            self.assertIsNotNone(source.uvs)
            self.assertEqual(len(source.vertices), len(source.uvs))
            self.assertIsNotNone(source.texture)

    def test_a_texture_with_no_uvs_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mesh, image = _write(Path(tmp), uvs=False)
            with self.assertRaisesRegex(ValueError, "no per-vertex UVs"):
                _compile(mesh, image)


if __name__ == "__main__":
    unittest.main()
