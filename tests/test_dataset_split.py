import unittest

import numpy as np

from dataset import load_data, split_indices


class DatasetSplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = load_data()
        _, cls.groups, cls.sizes = np.unique(
            cls.X, axis=0, return_inverse=True, return_counts=True
        )

    def test_all_seeds_and_sizes(self):
        self.assertEqual(len(self.y), 19020)
        self.assertEqual(len(self.sizes), 18905)
        unique_tests = set()
        for seed in range(42, 47):
            fixed_test = None
            previous = set()
            for percent, size in zip((20, 40, 60, 80, 100), (3043, 6086, 9130, 12173, 15216)):
                with self.subTest(seed=seed, percent=percent):
                    train, test = split_indices(self.y, seed, percent, X=self.X)
                    repeat_train, repeat_test = split_indices(self.y, seed, percent, X=self.X)
                    np.testing.assert_array_equal(repeat_train, train)
                    np.testing.assert_array_equal(repeat_test, test)
                    if fixed_test is None:
                        fixed_test = test
                    np.testing.assert_array_equal(test, fixed_test)
                    self.assertEqual(len(train), size)
                    self.assertEqual(len(test), 3804)
                    self.assertEqual(np.intersect1d(self.groups[train], self.groups[test]).size, 0)
                    for indices in (train, test):
                        group_ids, counts = np.unique(self.groups[indices], return_counts=True)
                        np.testing.assert_array_equal(counts, self.sizes[group_ids])
                        actual_gamma = np.count_nonzero(self.y[indices] == "g")
                        expected_gamma = len(indices) * 12332 / 19020
                        self.assertLessEqual(abs(actual_gamma - expected_gamma), 1)
                    self.assertTrue(previous.issubset(train))
                    previous = set(train)
            np.testing.assert_array_equal(np.sort(np.concatenate([train, test])), np.arange(len(self.y)))
            unique_tests.add(tuple(np.sort(fixed_test)))
        self.assertEqual(len(unique_tests), 5)

    def test_original_call_uses_the_source_features(self):
        train, test = split_indices(self.y, 42, 20)
        explicit_train, explicit_test = split_indices(self.y, 42, 20, X=self.X)
        np.testing.assert_array_equal(train, explicit_train)
        np.testing.assert_array_equal(test, explicit_test)


if __name__ == "__main__":
    unittest.main()
