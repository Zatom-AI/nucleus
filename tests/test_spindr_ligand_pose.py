import tempfile
import unittest
from pathlib import Path

import numpy as np
from rdkit import Chem

try:
    import pytest
except ImportError:
    pytest = None
else:
    pytest.importorskip("gemmi")

from scripts.spindr_metrics.score_ligand_pose import (
    cif_atoms,
    kabsch,
    pose_rmsd,
    smiles_info,
)


class PoseTests(unittest.TestCase):
    def setUp(self):
        self.protein = np.array([[0.0, 0, 0], [3, 0, 0], [0, 4, 0], [1, 2, 3]])
        self.ligand = np.array([[1.0, 1, 1], [2, 1, 1], [2, 2, 1]])

    def test_global_motion_leaves_pose_zero(self):
        r = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
        shift = np.array([5.0, -7, 3])
        mobile = self.protein @ r.T + shift
        lig = self.ligand @ r.T + shift
        rot, trans, rmsd = kabsch(mobile, self.protein)
        self.assertLess(rmsd, 1e-12)
        pose, _ = pose_rmsd(lig @ rot.T + trans, self.ligand, np.array([[0, 1, 2]]))
        self.assertLess(pose, 1e-12)

    def test_ligand_translation_is_not_aligned_away(self):
        rot, trans, _ = kabsch(self.protein, self.protein)
        moved = (self.ligand + [0, 0, 5]) @ rot.T + trans
        rmsd, _ = pose_rmsd(moved, self.ligand, np.array([[0, 1, 2]]))
        self.assertAlmostEqual(rmsd, 5.0)

    def test_symmetric_atom_exchange(self):
        coords = np.array([[-1.0, 0, 0], [0, 1, 0], [1, 0, 0]])
        # Two identical terminal carbons in propane are interchangeable.
        mol = Chem.MolFromSmiles("CCC")
        maps = np.array(mol.GetSubstructMatches(mol, uniquify=False, useChirality=True))
        rmsd, _ = pose_rmsd(coords[::-1], coords, maps)
        self.assertEqual(rmsd, 0.0)

    def test_mapping_preserves_chirality(self):
        a = Chem.MolFromSmiles("N[C@@H](C)C(=O)O")
        b = Chem.MolFromSmiles("N[C@H](C)C(=O)O")
        self.assertFalse(b.GetSubstructMatches(a, useChirality=True))

    def test_proper_rotation_and_count_check(self):
        reflected = self.protein * [-1, 1, 1]
        rot, _, rmsd = kabsch(reflected, self.protein)
        self.assertAlmostEqual(np.linalg.det(rot), 1.0)
        self.assertGreater(rmsd, 0.1)
        with self.assertRaises(ValueError):
            kabsch(self.protein[:-1], self.protein)

    def test_pinned_esmfold2_names(self):
        _, names = smiles_info("O[C@@H]1[C@@H](O)[C@@H](O)OC[C@H]1O")
        self.assertEqual(
            names,
            ["O14", "C19", "C18", "O13", "C17", "O11", "O12", "C16", "C20", "O15"],
        )

    def test_two_letter_elements(self):
        cif = """data_test
loop_
_atom_site.group_PDB
_atom_site.label_asym_id
_atom_site.label_comp_id
_atom_site.label_atom_id
_atom_site.type_symbol
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.label_seq_id
_atom_site.pdbx_PDB_model_num
HETATM L LIG BR1 Br 0 0 0 . 1
HETATM L LIG CL1 Cl 1 0 0 . 1
"""
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "halogens.cif"
            path.write_text(cif)
            meta, _ = cif_atoms(path)
            self.assertEqual(list(meta[:, 4]), ["BR", "CL"])


if __name__ == "__main__":
    unittest.main()
