"""Verify synthetic masks and their reusable WeakLightLab rectangles."""

from dataclasses import replace
from importlib import import_module
import json
from pathlib import Path
import shutil
import unittest
from uuid import uuid4

import numpy as np
from PIL import Image

from 弱光场景生成器 import generate_scene, load_config, save_experiment, save_weaklightlab_dataset
from 弱光场景生成器.config import SPOT_SHAPES
from 弱光场景生成器.output import MASK_NAME, ROI_NAME, _target_region


class TargetAnnotationsTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parents[1]
        self.output = (self.root / "输出" / f".annotation-test-{uuid4().hex}").resolve()
        self.assertEqual(self.output.parent, (self.root / "输出").resolve())
        self.output.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, self.output)
        self.config = load_config(self.root / "配置" / "single_target.yaml")

    def test_dataset_exports_mask_and_usable_box(self):
        dataset = save_weaklightlab_dataset("sample", [self.config], self.output)
        sample = dataset / "001"
        signal = np.asarray(Image.open(sample / "T_光斑真值.tif"))
        mask = np.asarray(Image.open(sample / MASK_NAME))
        annotation = json.loads((sample / ROI_NAME).read_text(encoding="utf-8"))
        metadata = json.loads((sample / "metadata.json").read_text(encoding="utf-8"))
        np.testing.assert_array_equal(mask == 255, signal.astype(np.float64) >= float(signal.max()) * .01)
        self.assertEqual(annotation["rois"], [{"x": 58, "y": 58, "w": 13, "h": 13}])
        self.assertEqual(annotation["image_id"], "D_混合图像")
        self.assertEqual((annotation["image_width"], annotation["image_height"]), (128, 128))
        self.assertEqual(metadata["files"]["target_rois"], ROI_NAME)
        self.assertEqual(metadata["files"]["target_mask"], MASK_NAME)
        self.assertEqual(metadata["target_annotation"]["center_xy_pixel_indices"], [64.0, 64.0])

    def test_all_shapes_and_zero_intensity(self):
        for shape in SPOT_SHAPES:
            target = self.config.targets.items[0]
            target = replace(target, kernel=replace(target.kernel, type=shape), position=(2.25, 2.5))
            config = replace(self.config, targets=replace(self.config.targets, items=(target,)))
            signal = generate_scene(config)["signal"][0]
            mask, region = _target_region(signal, config)
            selected = signal.astype(np.float64) >= float(signal.max()) * .01
            np.testing.assert_array_equal(mask == 255, selected)
            ys, xs = np.nonzero(selected)
            self.assertEqual(region["roi"], {"x": int(xs.min()), "y": int(ys.min()),
                                             "w": int(xs.max()-xs.min()+1), "h": int(ys.max()-ys.min()+1)})
            self.assertTrue(region["touches_image_edge"])
        target = replace(self.config.targets.items[0], intensity=0)
        config = replace(self.config, targets=replace(self.config.targets, items=(target,)))
        data = generate_scene(config)
        mask, region = _target_region(data["signal"][0], config)
        self.assertFalse(mask.any())
        self.assertIsNone(region["roi"])
        result = save_weaklightlab_dataset("empty", [config], self.output)
        self.assertEqual(json.loads((result / "001" / ROI_NAME).read_text(encoding="utf-8"))["rois"], [])

    def test_standard_export_preserves_continuous_truth(self):
        data = generate_scene(self.config)
        path = save_experiment(self.config, data, self.output)
        np.testing.assert_array_equal(np.load(path / "数组" / "signal.npy"), data["signal"])
        mask = np.asarray(Image.open(path / "标注" / "目标掩膜.png"))
        self.assertEqual(set(np.unique(mask)), {0, 255})
        annotations = json.loads((path / "标注" / "targets.json").read_text(encoding="utf-8"))
        self.assertEqual(annotations["target_region"]["version"], "synthetic-peak-mask-v1.0")

    def test_legacy_backfill_refuses_unverified_truth_and_existing_labels(self):
        backfill = import_module("示例.补充合成标注")
        sample = save_weaklightlab_dataset("legacy", [self.config], self.output) / "001"
        with self.assertRaises(FileExistsError):
            backfill.prepare(sample)
        (sample / MASK_NAME).unlink()
        (sample / ROI_NAME).unlink()
        _, mask, record = backfill.prepare(sample)
        self.assertTrue(mask.any())
        self.assertEqual(record["rois"], [{"x": 58, "y": 58, "w": 13, "h": 13}])
        self.assertTrue(record["provenance"]["component_sum_matches_stored_truth_exactly"])
        path = sample / "T_光斑真值.tif"
        with Image.open(path) as original:
            truth = np.array(original)
        truth[0, 0] = 1
        Image.fromarray(truth).save(path)
        with self.assertRaisesRegex(ValueError, "不完全一致"):
            backfill.prepare(sample)
        self.assertFalse((sample / ROI_NAME).exists())


if __name__ == "__main__":
    unittest.main()
