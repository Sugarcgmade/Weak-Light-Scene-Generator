# 弱光场景生成器

本项目根据 YAML 配置生成弱光图像，供图像处理研究使用。
当前支持单帧、单目标，以及三种背景和五种噪声机制。

生成器返回四个 `float32` 数组，形状为 `[T, H, W]`。
当前要求 `T = 1`，并始终保持 `clean == signal + background`。
所有噪声机制只修改观测图像 `observed`。

## 开始使用

在项目根目录打开 PowerShell。按顺序执行以下步骤。

1. 安装依赖。

   ```powershell
   python -m pip install -r requirements.txt
   ```

2. 设置源代码路径。每次打开新的终端时，重新执行此命令。

   ```powershell
   $env:PYTHONPATH = "源代码"
   ```

3. 生成单目标场景。

   ```powershell
   python 示例/generate_example.py 配置/single_target.yaml
   ```

程序将结果保存到 `输出/单高斯目标_阶段1_YYYYMMDD/`。
日期取自运行电脑的本地日期。
如果目录已存在，程序添加 `_001`、`_002` 等序号，保留已有结果。

## 导出到 WeakLightLab

指定 `--dataset-name` 后，程序保存可直接复制的 WeakLightLab 数据集。
每份配置生成一张图。用 `--sample-config` 追加其他配置，样本按传入顺序编号。

```powershell
python 示例/generate_example.py 配置/single_target.yaml --dataset-name Dataset_Name --sample-config 配置/sensor_noise_test.yaml
```

把生成的 `输出/Dataset_Name/` 整个复制到 WeakLightLab 的 `输入图像/Synthetic/`。
在 WeakLightLab 的实验配置中，将 `inputs.images` 指向 `D_混合图像.tif`，将 `inputs.annotations` 指向同目录的 `D_混合图像.weaklight.json`。生成记录可用于定位其余真值。
要更改保存位置，在第一份配置后加上输出根目录，例如 `配置/single_target.yaml "D:/实验数据" --dataset-name Dataset_Name`。
同名时添加 `_001`、`_002` 等序号，保留已有数据。
样本文件和噪声真值定义见[配置说明](文档/配置说明.md#weaklightlab-数据集)。
导出时同时保存目标掩膜和评价用矩形框。标注规则见[合成目标标注](文档/配置说明.md#合成目标标注)。

## 选择示例配置

| 配置文件 | 用途 |
| --- | --- |
| [single_target.yaml](配置/single_target.yaml) | 在黑背景上生成一个高斯目标 |
| [background_test.yaml](配置/background_test.yaml) | 查看线性渐变背景 |
| [noise_test.yaml](配置/noise_test.yaml) | 查看高斯噪声 |
| [sensor_noise_test.yaml](配置/sensor_noise_test.yaml) | 组合启用五种噪声机制 |

等通量形态示例适合比较同样亮度分布在不同区域时的恢复误差。各配置都在一张图中生成一个光斑。标准生成和 WeakLightLab 导出均使用上面的命令，只需替换配置文件。

| 高斯对照 | 平顶椭圆 | 空心环 | 对称双瓣 | 单侧拖尾 | Moffat 长翼 |
| --- | --- | --- | --- | --- | --- |
| [gaussian](配置/spot_gaussian.yaml) | [flat_top](配置/spot_flat_top.yaml) | [ring](配置/spot_ring.yaml) | [double_lobe](配置/spot_double_lobe.yaml) | [comet](配置/spot_comet.yaml) | [moffat](配置/spot_moffat.yaml) |

修改配置前，先阅读[配置说明](文档/配置说明.md)。
其中列出全部字段、默认值、取值限制和错误处理方法。

## 查找文件

| 目录 | 内容 |
| --- | --- |
| `配置/` | 可运行的 YAML 配置 |
| `示例/` | 生成场景和绘制对比图的脚本 |
| `源代码/弱光场景生成器/` | 配置校验、图像生成、噪声处理和文件保存代码 |
| `文档/` | 配置说明 |
| `输出/` | 已有实验和新生成的结果；Git 忽略此目录 |

目录已使用中文名称。Python 导入方式也随目录改名而变化：

```python
from 弱光场景生成器 import generate_scene, load_config, save_experiment
```

YAML 字段、函数名和数据文件名保留原名，便于直接复制和核对。
`README.md`、`AGENTS.md`、`.git` 和 `__pycache__` 保留工具约定的名称。

## 读取结果

每个标准实验目录包含以下文件：

```text
单高斯目标_阶段1_YYYYMMDD/
├── config.yaml
├── 数组/
│   ├── observed.npy
│   ├── clean.npy
│   ├── signal.npy
│   └── background.npy
├── 预览图/
│   ├── observed_0000.png
│   ├── clean_0000.png
│   ├── signal_0000.png
│   └── background_0000.png
└── 标注/
    ├── targets.json
    └── 目标掩膜.png
```

使用 `数组/` 中的 `.npy` 文件进行计算。
这些文件保留 `float32` 数值和 `[T, H, W]` 形状。
PNG 预览先将数值裁剪到 `[0, 1]`，再转成 8 位灰度图。

`experiment.seed` 是唯一主种子。
在相同运行环境中，相同配置和种子可以精确复现结果。
各噪声机制使用独立随机流。

## 阅读约定

说明文档使用短句、统一术语和分步操作。
写作参考 [ASD-STE100 官方写作规则](https://www.asd-ste100.org/assets/files/ASD-STE100_ISSUE9.pdf)。
“80%”作为本项目的可读性目标，不作为合规测评分数。
中文文档采用其中适用的表达原则，不套用英语词表和英语词数限制。
