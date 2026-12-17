# Method 2｜DINOv2 显微分割质量评估程序

给定同一显微图像的多个候选 Mask，程序比较各候选与图像特征的吻合程度，给出排序与建议复核的位置。推理不读取人工标注。训练监督排序器和验证实验结果时才使用参考标注（GT）。

**实验分册**　[Mask-only](MASK_ONLY.md) · [高分辨率分块](TILING.md) · [融合](FUSION.md) · [数据与工具来源](../../references/DINOv2.md)

## 1　选择运行入口

| 任务 | 入口 | 主要输出 |
|---|---|---|
| 从项目主程序调用 | `python main.py --method dinov2` | 独立评分、15 项诊断量和原尺寸风险图 |
| 2D 或 3D 固定规则对比 | `python -m methods.dinov2` | 整图、分块、Mask-only、融合四组相对分数 |
| 已训练的三选一 SEM 排序 | `python -m methods.dinov2.deploy` | 排序分数、领先者复核建议、风险网格 |

主程序的[默认评分器](method.py)独立评价每个候选，结合边界对齐、区域分离和局部特征解释度。下文的八维研究方法会比较同一图像的候选。只有 `deploy` 加载监督模型。不同入口的分数范围和含义不同，不能跨图像比较。

### 安装与输入

在仓库根目录使用 Python 3.11。第一次运行权重命令会下载并验证两个文件的 SHA-256，推理可离线运行。

```bash
python -m pip install -r methods/dinov2/requirements.txt \
  -r methods/dinov2/requirements-extra.txt \
  transformers==4.57.6 scikit-learn==1.8.0
python -m methods.dinov2.weights
python -m methods.dinov2 --raw image.tif a.tif b.tif c.tif > scores.json
```

提供同一坐标系、同一尺寸的灰度 TIFF 和非负整数 Mask。二维按 YX、体积按 ZYX 排列，0 是背景。二维保留类别，三维将非零值合为前景。排除空 Mask、没有背景的 Mask 和未配准的输入。官方 SEM 的四个选项含人工校对版，先用附录的准备步骤剔除它。

在 `scores.json` 中按 `candidates` 顺序读取 `scores.global`，从高到低排序，并列最高都保留。`features.global` 每行对应一个候选。其余三个评分字段各自独立，详见分册。

## 2　从图像到八维特征

[编码器](encoder.py)把灰度复制到三个通道，使用冻结的 ViT-S/14。每个图块得到 384 维向量。将 Mask 按面积投影到相同网格，每个位置保留前景占比。不同候选共享图像编码。[深层特征实现](deep.py)对存在的前景类别分别计算，再取类别均值。

| 顺序及字段 | 计算方式 | 解释 |
|---|---|---|
| D1 edge | 相邻前景占比变化与第 1 层特征距离的余弦相似度 | 边界是否跟随视觉变化 |
| D2 separation | 最终层前景与背景原型的余弦距离 | 内外区域能否区分 |
| D3 coherence | 最终层前景单位向量均值的模长 | 已选区域是否一致，漏分也可能得高分 |
| D4 predictability | 用其他空间分组的第 6 层原型预测留出区域 | 同类特征能否在别处重现 |
| D5 attention | 前景和背景指向前景的末层注意力差 | 模型注意力是否支持分区 |
| D6 graph | 第 6 层特征构建 12 近邻图，计算归一化关联 | 相似图块是否落在同一区域 |
| D7 agreement | 12 层边界吻合度均值减标准差 | 边界证据是否跨层稳定 |
| D8 local | 1 减去边界加权的局部占比预测误差 | 相似邻居是否支持局部标签 |

固定规则按图像在候选间逐维标准化，取八维均值。二维再映射到 0–1，三维保留相对值。某类被完全漏掉时，按现有类别求平均可能掩盖该错误。

## 3　监督排序与 Practical Equivalence

[排序器](research.py)使用两个网格宽度 36、60。完整模型每个尺度使用八维特征和 12 个逐层边界分数，再拼接原值、标准化值和去均值结果。Extra Trees 的 256 棵树学习识别同图中参考 Dice 最高的候选。训练时按批次留出评估，同一图的三个候选始终在一起。模型不读取候选名称或生成器 ID。

```bash
python -m methods.dinov2.deploy --model "$OUT/full.json" \
  --raw image.tif --masks a.tif b.tif c.tif --out new_case
```

需要附录生成的模型和一个尚不存在的输出目录。`new_case/decision.json` 包含 `scores`、`records`、`large_gaps`、`decision`。索引从 0 开始。特征差距超过训练数据第 90 百分位会被标记，仍需结合图像判断方向。

**只检查与第一名分差不超过 0.12 的候选。** 例如 0.82、0.77、0.30 只比较前两名。0.82、0.40、0.39 直接返回 clear。多人接近时逐个与领先者比较，取最需谨慎的结论。该步骤不改变排名。

| 状态 | 两个候选之间必须同时满足的条件 | 建议 |
|---|---|---|
| equivalent | 类别平均 Dice ≥ 0.99，边界 F1 ≥ 0.95，最大相对面积误差 ≤ 2% | 核对下游容差后考虑互换 |
| similar | 未达到上一档，三项分别 ≥ 0.95、≥ 0.80、≤ 10% | 检查差异区域 |
| different | 其余接近第一名的候选 | 优先人工复核 |

二维边界允许 3 像素切比雪夫距离。只有相近 SEM 场景下的完整模型才适合显式加入 `--sem-calibration`。置信值估计的是所选 Dice ≥ 0.90 且距最优 ≤ 0.01 的历史成功率，按状态加一平滑，少于 10 例不输出。它不能解释为严格第一名概率或科研等效证明。未经校准时保留空值。

## 4　局部错误热力图

| 入口 | 在哪里查看 | 空间含义 |
|---|---|---|
| 二维统一入口 | JSON 中的 `global_risk_grids` 和 `global_review` | 每个候选一张整图网格，复核针对整图排序 |
| 二维监督入口 | `new_case/risk.npy` 和记录中的 `peak_yxyx` | 第 0 维是候选，峰值框使用原图坐标 |
| 默认管道 | Python 返回值中的 `heatmaps` 和 [review_regions](review.py) | 预算允许时返回原尺寸图或体积 |

二维网格将邻域占比误差与分类方向冲突相加，截到 0–1，再取类别间最大风险。数值大表示值得复核。先看峰值框，再检查内外边界和漏分。网格分辨率有限，插值不能恢复真实像素边界。

```python
import numpy as np
risk = np.load("new_case/risk.npy")
print(risk.shape)
print(np.unravel_index(risk.argmax(), risk.shape))
```

默认管道超过 128 MiB 热力图预算时省略整幅图，放弃评分的候选也可能返回空图。获取默认体积管道的复核位置可运行以下示例。统一入口的三维输出只提供分数、特征和有效覆盖率。

```python
from loader import demo
from pipeline import run_pipeline
from methods.dinov2.review import review_regions

image, masks, meta = demo(volume=True)
result = run_pipeline(image, masks, meta, methods=["dinov2"])["dinov2"]
if not result["available"]:
    raise RuntimeError(result.get("error") or result["details"]["reason"])
details = result["details"]
for name, c in zip(meta["candidate_ids"], details["candidates"]):
    print(name, dict(zip(details["feature_names"], c["feature_vector"])))
print(result["ranking"])
print(list(review_regions(result, masks)))
```

## 5　CryoET 与胎盘 CT 全体积评估

```bash
python -m methods.dinov2 --raw cryo.tif --depth 8 a.tif b.tif c.tif > et.json
python -m methods.dinov2 --raw ct.tif --depth 16 a.tif b.tif c.tif > ct.json
```

示例使用三个候选，实际运行传入同一体积的全部预测。程序连续读取整个 Z 轴，按组取图像均值和前景占比。最后一组按实际层数加权。整图最长边为 20 个 token。对缺乏前景背景对比的区域不计权重，`support` 记录有效体素占比。若某候选完全没有可用证据，程序报错。

这是 2.5D 评分，沿 Z 轴平均可能掩盖薄层错误。验证时使用原始体素计算三维指标。以下仅包含有 GT 的 7 个官方体积，共 60 个候选，另有 60 个无 GT 体积未运行。

| 官方数据 | 覆盖范围 | 整图严格命中 | 所选平均 Dice | 逐例最优平均 Dice |
|---|---|---:|---:|---:|
| CryoET | 5 例、515 层，每例 8 个候选 | 0/5 | 0.8648 | 0.8867 |
| 胎盘 CT | 2 例、1,024 层，每例 10 个候选 | 1/2 | 0.8314 | 0.9239 |

**失败案例 WL011。** 候选 190 的内部一致性比组内均值高 2.90 个标准差。其精确率为 98.43%，召回率仅 57.61%，Dice 为 0.7268。最优候选 039 的 Dice 为 0.9119。人工复核应同时检查 Mask 外的相似组织，避免遗漏目标的大块区域。

## 6　如何解释实验结果

- 严格 Top-1 以 GT Dice 最高为正确，预测并列平分命中。成对正确率排除真实质量相同的对，预测并列计半分。每张图或每个体积等权。
- Dice 损失是逐例最优减所选。综合质量取 Dice、边界 F1、1 减相对大小误差的均值。大小误差除以较大的面积或体积。二维取最差类别的面积误差，三维用六邻域内表面，容许一个面相邻体素。
- 官方 SEM 共 169 张，完整树模型按 7 个批次轮流留出，严格命中 112/169，平均 Dice 0.9741，90.53% 的选择损失不超过 0.01。改用综合质量后，29 张的最优候选发生变化。
- 90 张进入领先者复核。达到代理成功标准的数量分别为 equivalent 34/34、similar 37/37、different 7/19。分组校准在内部留批次预测上估计，外层留出验证。样本少且指标共享重叠信息，不能将前两组理解为必然正确。
- 在 UroCell 的 3 个外部体块、48 张切片上，完整树模型严格命中 24/48，平均 Dice 0.8346。简化为每尺度八维的树模型命中 32/48，平均 Dice 0.8442。切片相关，不能视为 48 个独立样本。

## 附录　复现两轮实验

在 Bash 中先设置路径变量。`SEM_ROOT` 包含 data.csv，`KEY` 指向单独的 key.csv，`OUT` 使用新的实验目录，预留约 15 GiB。下列命令将候选提取与 GT 评估隔离。只有需要重新训练或复现论文指标时才需执行。

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m methods.dinov2.sem_features prepare --root "$SEM_ROOT" --key "$KEY" --folder "$OUT"
python -m methods.dinov2.sem_features infer --folder "$OUT"
python -m methods.dinov2.sem_features freeze --folder "$OUT"
python -m methods.dinov2.sem_features reference --folder "$OUT"
python -m methods.dinov2.sem_study --folder "$OUT" --manifest "$OUT/inputs.json" --mapping "$OUT/evaluation.json"
python -m methods.dinov2.leader --folder "$OUT" --manifest "$OUT/inputs.json"
python -m methods.dinov2.ablate --folder "$OUT"
for i in 0 1 2; do
  python -m methods.dinov2.negative_control --folder "$OUT" --manifest "$OUT/inputs.json" --shard "$i"
done
python -m methods.dinov2.negative_control --folder "$OUT" --manifest "$OUT/inputs.json"
python -m methods.dinov2.deploy --folder "$OUT" --model "$OUT/full.json"
python -m methods.dinov2.deploy --folder "$OUT" --model "$OUT/no-agreement.json" --omit-agreement
```

复现外部验证时，将 UroCell 检出到 `$OUT/uro`。只有完整模型提供数值校准。简化树模型可用以下命令导出。

```bash
python -m methods.dinov2.deploy --folder "$OUT" --model "$OUT/summary-only.json" --summary-only
URO="$OUT/uro"
python -m methods.dinov2.urocell --root "$URO" --rules "$OUT/rules.json" --out "$OUT/external"
for i in 0 1 2; do
  python -m methods.dinov2.uro_ablation --root "$URO" --folder "$OUT" --block "$i"
done
```

全体积和三份分册共用下列批处理。设置 `ET`、`CT` 为官方数据根目录，`RUN` 为新输出目录。`EXT` 下按发布结构放置 imagesTr、labelsTr、tomogram、annotation/Membrane。只复现官方 3D 时可仅保留函数及 cryoet、ct 两行，无需外部生成和错位实验。

```bash
SEM="$OUT"
DEEP="$OUT"
python -m methods.dinov2.scale_run generate "$EXT" "$RUN"
run_scale_group() {
    python -m methods.dinov2.scale_run "$1" "$2" "$RUN" &&
    python -m methods.dinov2.scale_report "$1" "$2" "$RUN" --deep "$DEEP" &&
    python -m methods.dinov2.mask_control "$1" "$2" "$RUN" &&
    python -m methods.dinov2.mask_control "$1" "$2" "$RUN" --report
}
run_scale_group cryoet "$ET"
run_scale_group ct "$CT"
run_scale_group spleen "$EXT"
run_scale_group membrane "$EXT"
run_scale_group sem "$SEM/inputs.json"
run_scale_group uro "$DEEP"
python -m methods.dinov2.scale_shift "$EXT" "$RUN"
```

`scale_run` 输出每例 JSON，`scale_report` 在读取测试标注前写入校验值，随后生成各组的候选、逐例和汇总 CSV。`mask_control` 生成独立重叠对照。`scale_shift` 使用人工平移的标注，结果单列。并行提取可给各组的 `scale_run` 添加 `--workers N --shard i`，所有分片完成后再评估。
