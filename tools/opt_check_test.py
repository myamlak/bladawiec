#!/usr/bin/env python3
"""Unit tests for the independent geometry-optimisation checker."""
from __future__ import annotations

import importlib.util
import pathlib
import tomllib
import unittest

import numpy as np


def _load():
    path = pathlib.Path(__file__).with_name("opt_check.py")
    spec = importlib.util.spec_from_file_location("opt_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


OC = _load()


class OptCheckTest(unittest.TestCase):
    def test_rewrite_input_replaces_atoms_and_units(self):
        template = (
            '[molecule]\natoms = [["O", 0, 0, 0], ["H", 0, 0.757, 0.586], '
            '["H", 0, -0.757, 0.586]]\n'
            "[properties]\ntotal_gradient = false  # keep the comment\n"
        )
        xyz = np.array([[0.0, 0.0, 0.0], [0.0, 1.4, 1.1], [0.0, -1.4, 1.1]])
        text = OC.rewrite_input(template, xyz)
        data = tomllib.loads(text)
        self.assertEqual(data["molecule"]["units"], "bohr")
        self.assertEqual(len(data["molecule"]["atoms"]), 3)
        self.assertAlmostEqual(data["molecule"]["atoms"][1][2], 1.4)
        self.assertTrue(data["properties"]["total_gradient"])
        self.assertFalse(data["optimization"]["run"])
        self.assertIn("# keep the comment", text)

    def test_rewrite_input_handles_existing_multiline_blocks(self):
        template = (
            '[molecule]\nunits = "angstrom"\natoms = [\n'
            '    ["H", 0, 0, 0],\n    ["H", 0, 0, 1.4]\n]\n'
            "[properties]\ntotal_gradient = true\n"
            "[optimization]\nrun = true\ntarget = \"minimum\"\n"
        )
        xyz = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]])
        data = tomllib.loads(OC.rewrite_input(template, xyz))
        self.assertEqual(data["molecule"]["units"], "bohr")
        self.assertEqual(data["molecule"]["atoms"][1][3], 2.0)
        self.assertFalse(data["optimization"]["run"])
        self.assertEqual(data["optimization"]["target"], "minimum")
        self.assertTrue(data["properties"]["total_gradient"])

    def test_canonical_order_follows_element_then_position(self):
        symbols = ["H", "O", "H"]
        xyz = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
        self.assertEqual(OC.canonical_order(symbols, xyz), [2, 0, 1])

    def test_kabsch_align_removes_rotation_and_translation(self):
        rng = np.random.default_rng(4)
        xyz = rng.normal(size=(5, 3))
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(rotation) < 0.0:
            rotation[:, 0] *= -1.0
        moved = xyz @ rotation.T + np.array([1.0, -2.0, 3.0])
        _, rms, max_shift = OC.kabsch_align(xyz, moved)
        self.assertLess(rms, 1e-12)
        self.assertLess(max_shift, 1e-12)


if __name__ == "__main__":
    unittest.main()
