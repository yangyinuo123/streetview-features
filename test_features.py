import unittest

from streetview_features import extract_features


class TestFeatures(unittest.TestCase):
    def test_denominators_and_masking(self):
        row = extract_features([[2, 2], [0, 10]], [[3, 15], [15, 15]])
        self.assertEqual(row["window_ratio"], 0.25)
        self.assertEqual(row["window_ratio_in_structure"], 0.5)
        self.assertEqual(row["material_share_masonry"], 0.5)
        self.assertEqual(row["material_share_glass"], 0.5)

    def test_rgb_matches_ids(self):
        rgb = [[[70, 70, 70], [128, 64, 128]]]
        self.assertEqual(extract_features(rgb, [[3, 0]]),
                         extract_features([[2, 0]], [[3, 0]]))

    def test_no_structure(self):
        self.assertIsNone(extract_features([[10]], [[3]]))

    def test_unknown_material(self):
        row = extract_features([[2]], [[255]])
        self.assertEqual(row["material_share_glass"], 0)

    def test_alignment(self):
        with self.assertRaises(ValueError):
            extract_features([[2, 2]], [[3]])
