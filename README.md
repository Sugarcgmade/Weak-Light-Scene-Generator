# weak-light-scene-generator

用于弱光图像处理研究的参数化数字场景生成器。

当前已实现至 MVP 阶段 4：

- 从 YAML 读取并校验配置；
- 生成单个、固定位置、固定强度的 Gaussian 目标；
- 生成 black、constant 或 gradient 背景；
- 支持 Gaussian 和 Poisson 噪声；
- 保存完整实验目录，包括数组、配置、预览图和目标标注；
- 所有图像数组保持 `[T, H, W]`，且当前要求 `T = 1`；
- 始终满足 `clean == signal + background`。

多目标和运动均尚未实现。

## 运行示例

安装依赖：

```powershell
python -m pip install -r requirements.txt
```

从项目根目录运行：

```powershell
$env:PYTHONPATH = "src"
python examples/generate_example.py configs/single_target.yaml
```

示例生成数据并保存到 `outputs/<experiment_name>/`。如果同名目录已经存在，
会依次使用 `_001`、`_002` 等后缀，不覆盖已有实验。

每个实验目录的结构为：

```text
<experiment_name>/
├── config.yaml
├── arrays/
│   ├── observed.npy
│   ├── clean.npy
│   ├── signal.npy
│   └── background.npy
├── frames/
│   ├── observed_0000.png
│   ├── clean_0000.png
│   ├── signal_0000.png
│   └── background_0000.png
└── annotations/
    └── targets.json
```

PNG 会将归一化强度裁剪至 `[0, 1]` 后映射为 8 bit，仅用于查看。科研计算
应使用 `arrays/` 下保持 `float32` 的 `.npy` 文件。

## 背景配置

黑背景：

```yaml
background:
  type: black
```

常值背景：

```yaml
background:
  type: constant
  value: 0.01
```

从左到右的线性渐变背景：

```yaml
background:
  type: gradient
  start: 0.0
  end: 0.02
  direction: horizontal
```

## 噪声配置

噪声处理顺序固定为 Poisson 后 Gaussian。两类噪声默认关闭：

```yaml
noise:
  poisson:
    enabled: true
    photon_scale: 1000.0

  gaussian:
    enabled: true
    mean: 0.0
    sigma: 0.01
```

`experiment.seed` 控制噪声随机数；相同配置和 seed 会得到完全相同的
`observed`。噪声不会原地修改 `signal`、`background` 或 `clean`。

## 坐标和数据约定

- 数组形状始终为 `[T, H, W]`；
- 坐标写作 `[x, y]`；
- 原点位于左上角，`x` 向右，`y` 向下；
- 整数坐标对应像素中心；
- 内部图像数据类型为 `float32`；
- Gaussian 核的连续峰值归一化为 1；
- 目标 `intensity` 表示光斑峰值强度。
