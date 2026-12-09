"""Add reproducible masks and boxes to old Gaussian synthetic sample folders."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

from 弱光场景生成器.config import ImageConfig, SpotKernelConfig, TargetConfig
from 弱光场景生成器.output import ANNOTATION_VERSION, MASK_NAME, ROI_NAME, _target_region_at
from 弱光场景生成器.target import render_single_target


def prepare(sample: Path) -> tuple[Path, np.ndarray, dict]:
    """Verify component reconstruction before proposing any annotation."""
    sample = sample.resolve()
    metadata_bytes = (sample / "metadata.json").read_bytes()
    metadata = json.loads(metadata_bytes.decode("utf-8-sig"))
    info, config = metadata["image"], metadata["config"]
    if info["channels"] != 1 or info["dtype"] != "float32" or info["format"] != "TIFF":
        raise ValueError(f"{sample}: 不支持的真值格式。")
    t_path = (sample / metadata["files"]["T"]).resolve()
    if t_path.parent != sample:
        raise ValueError(f"{sample}: T 文件须位于样本目录。")
    for name in (MASK_NAME, ROI_NAME):
        if (sample / name).exists():
            raise FileExistsError(f"{sample / name}: 已存在，不能覆盖。")
    image = ImageConfig(height=info["height"], width=info["width"], num_frames=1)
    summed = np.zeros((image.height, image.width), dtype=np.float32)
    union = np.zeros_like(summed, dtype=np.uint8)
    regions = []
    items = config["targets"]["items"]
    if len(items) != config["targets"]["count"]:
        raise ValueError(f"{sample}: 目标数量与生成记录不一致。")
    for index, item in enumerate(items):
        kernel = item["kernel"]
        if kernel.get("type") != "gaussian" or item.get("intensity_mode", "peak") != "peak":
            raise ValueError(f"{sample}: 旧数据补充仅支持峰值模式高斯光斑。")
        spot = TargetConfig(position=tuple(item["position"]), intensity=item["intensity"],
                            kernel=SpotKernelConfig(type="gaussian", sigma_x=kernel["sigma_x"],
                                                    sigma_y=kernel["sigma_y"],
                                                    angle_deg=kernel.get("angle_deg", 0.0)))
        truth = render_single_target(image, spot)[0]
        summed += truth
        mask, region = _target_region_at(truth, spot.position)
        np.maximum(union, mask, out=union)
        regions.append({"target_id": index, **region})
    with Image.open(t_path) as file:
        stored = np.asarray(file)
    if stored.dtype != np.float32 or stored.shape != summed.shape or not np.array_equal(stored, summed):
        raise ValueError(f"{sample}: 按生成记录重建的 T 与原始真值不完全一致，未写入标注。")
    d_name = metadata["files"]["D"]
    result = {
        "image_id": Path(d_name).stem,
        "image_width": image.width,
        "image_height": image.height,
        "rois": [region["roi"] for region in regions if region["roi"] is not None],
        "annotation_version": ANNOTATION_VERSION,
        "mask": MASK_NAME,
        "mask_definition": "union of per-target 1% peak masks",
        "targets": regions,
        "provenance": {
            "metadata": "metadata.json",
            "metadata_sha256": sha256(metadata_bytes).hexdigest(),
            "target_truth": t_path.name,
            "target_truth_sha256": sha256(t_path.read_bytes()).hexdigest(),
            "component_sum_matches_stored_truth_exactly": True,
        },
    }
    return sample, union, result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", nargs="+", type=Path, help="需要补充标注的样本目录")
    args = parser.parse_args()
    if len(set(path.resolve() for path in args.samples)) != len(args.samples):
        parser.error("同一个样本目录不能重复指定。")
    prepared = [prepare(path) for path in args.samples]
    created = []
    try:
        for sample, mask, annotation in prepared:
            mask_path, roi_path = sample / MASK_NAME, sample / ROI_NAME
            with mask_path.open("xb") as out:
                created.append(mask_path)
                Image.fromarray(mask).save(out, format="PNG")
            with roi_path.open("x", encoding="utf-8", newline="\n") as out:
                created.append(roi_path)
                json.dump(annotation, out, indent=2, ensure_ascii=False, allow_nan=False)
                out.write("\n")
            print(f"已添加 {sample}：{len(annotation['rois'])} 个矩形框。")
    except Exception:
        for path in reversed(created):
            path.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    main()
