"""Regression tests for the global MPDS sampler, independent of local datasets."""
from types import SimpleNamespace
from unittest import TestCase, main

import numpy as np

from unifolm_wla.dataloader.full_pipeline import FourSourceMixSampler


class TestHILSampling(TestCase):
    def sampler(self, fractions):
        names = ("original_long", "original_short", "hil_teleop", "hil_model")
        data = SimpleNamespace(ends=np.array([13, 30, 42]), episodes=[
            dict(train_path="fold_the_long_jeans/demo"),
            dict(train_path="fold_the_short_jeans/mistake/demo"),
            dict(train_path="fold_the_jeans_HIL/demo", teleop_anchor_rows=[1, 4, 11]),
        ])
        config = dict(source_fractions=dict(zip(names, fractions)), hil_teleop_scope="anchor")
        return FourSourceMixSampler(data, config, seed=7, global_batch=512)

    def test_39_61_with_teleop(self):
        sampler = self.sampler([0.351, 0.549, 0.10, 0])
        self.assertEqual(len(sampler.batch_counts), 125)
        sources = np.full(42, 3)
        sources[:13], sources[13:30], sources[[31, 34, 41]] = 0, 1, 2
        batches = sources[list(sampler)].reshape(-1, 512)
        counts = np.stack([np.bincount(batch, minlength=4) for batch in batches])
        np.testing.assert_array_equal(counts, sampler.batch_counts)
        np.testing.assert_array_equal(counts[:, 2], [51, 51, 52, 51, 51] * 25)
        np.testing.assert_array_equal(counts.sum(0) * 16, [359424, 562176, 102400, 0])

    def test_trial2(self):
        sampler = self.sampler([0.35, 0.35, 0.20, 0.10])
        counts = np.array(sampler.batch_counts)
        np.testing.assert_array_equal(counts[:, 0], counts[:, 1])
        np.testing.assert_array_equal(counts.sum(0), [896, 896, 512, 256])


if __name__ == "__main__":
    main()
