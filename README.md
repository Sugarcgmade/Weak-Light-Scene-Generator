# weak-light-scene-generator

用于弱光图像处理研究的参数化数字场景生成器。

当前已实现至 MVP 阶段 2：

- 从 YAML 读取并校验配置；
- 生成单个、固定位置、固定强度的 Gaussian 目标；
- 生成 black、constant 或 gradient 背景；
- 所有图像数组保持 `[T, H, W]`，且当前要求 `T = 1`；
- 当前无噪声，因此 `observed == clean`；
- 始终满足 `clean == signal + background`。

噪声、文件输出、多目标和运动均尚未实现。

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

示例只在内存中生成数据并打印验证结果，不写入 `outputs/`。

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

## 坐标和数据约定

- 数组形状始终为 `[T, H, W]`；
- 坐标写作 `[x, y]`；
- 原点位于左上角，`x` 向右，`y` 向下；
- 整数坐标对应像素中心；
- 内部图像数据类型为 `float32`；
- Gaussian 核的连续峰值归一化为 1；
- 目标 `intensity` 表示光斑峰值强度。
