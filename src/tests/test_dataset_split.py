import unittest
from face_detection.dataset_builder import group_near_duplicates, split_groups


class TestDuplicateFreeSplit(unittest.TestCase):
    def test_near_duplicates_grouped(self):
        hashes = [0b0, 0b1, 0b11, 0xFFFF_FFFF_FFFF_FFFF, None]  # 0,1,3 differ by <= 2 bits
        g = group_near_duplicates(hashes, max_dist=4)
        self.assertEqual(g[0], g[1])
        self.assertEqual(g[1], g[2])
        self.assertNotEqual(g[0], g[3])
        self.assertNotEqual(g[4], g[0])

    def test_group_stays_in_one_split(self):
        items = list(range(100))
        groups = [i // 4 for i in items]  # 25 groups of 4
        out = split_groups(items, groups, (0.8, 0.1, 0.1), seed=1)
        self.assertEqual(sorted(out["train"] + out["val"] + out["test"]), items)
        where = {i: s for s, xs in out.items() for i in xs}
        for g in range(25):
            self.assertEqual(len({where[i] for i in items if groups[i] == g}), 1)
        self.assertEqual(len(out["train"]), 80)


if __name__ == "__main__":
    unittest.main()
