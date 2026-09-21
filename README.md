# weak-light-scene-generator

用于弱光图像处理研究的参数化数字场景生成器。

当前仅实现 MVP 阶段 1：

- 从 YAML 读取并校验配置；
- 生成单个、固定位置、固定强度的 Gaussian 目标；
- 所有图像数组保持 `[T, H, W]`，且当前要求 `T = 1`；
- 当前黑背景、无噪声，因此 `observed == clean == signal`。

背景、噪声、文件输出、多目标和运动均尚未实现。

## 运行阶段 1 示例

安装依赖：

```powershell
python -m pip install -r requirements.txt
```

从项目根目录运行：

```powershell
$env:PYTHONPATH = "src"
python examples/generate_example.py configs/single_target.yaml
```

示例只在内存中生成数据并打印验证结果，不写入 `outputs/`。

## 坐标和数据约定

- 数组形状始终为 `[T, H, W]`；
- 坐标写作 `[x, y]`；
- 原点位于左上角，`x` 向右，`y` 向下；
- 整数坐标对应像素中心；
- 内部图像数据类型为 `float32`；
- Gaussian 核的连续峰值归一化为 1；
- 目标 `intensity` 表示光斑峰值强度。
