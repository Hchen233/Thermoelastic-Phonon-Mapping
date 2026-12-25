# 数据和模型说明

## 运行所需数据

| 文件 | 内容 | 用途 |
|---|---|---|
| `data/q_pretraining.npz` | 1,519 种材料、14,663 个直 q 段，每段 32×49 的频率分位曲线 | 声子网络训练、补全测试、训练侧 PCA |
| `data/phonon_targets13.npz` | `classes[13]`、`curves_cm1[13,3,32,49]` | 13 类目标声子表示 |
| `data/marmousi13.npz` | 13 类热弹性轨迹、Marmousi 受控观测、标签、调参/测试划分和标准化参数 | 重建 1,300 个优化样本及评价 13 类识别 |
| `data/mineral_properties13.csv` | 13 类矿物的支撑属性 | 数据追溯 |
| `data/phonon_sources13.json` | 类名、源材料编号、来源链接、许可和使用的 q 段 | 谱来源追溯 |
| `data/pretraining_metadata.json` | 材料数、分段数、按化学式分组的划分信息 | 声子训练数据追溯 |

`q_pretraining.npz` 是原训练输入的逐字节复制。另两份 NPZ 将原来分散的数据统一导出为 13 类输入，训练和测试不依赖旧项目目录。所有派生数据的运行输入都已随包保存，无需下载。

## 数组定义

`marmousi13.npz`：

- `clean_curves[13,25,3]`：5×5 个压力/温度点上的 Vp、Vs、密度轨迹。
- `design_pinv[4,25]`：提取 12 维对数轨迹描述量的设计矩阵伪逆。
- `section_curves[86751,25,3]`：剖面岩石像素的受控观测。
- `section_labels[86751]`：0–12 的矿物类别索引。
- `calibration_mask`：左半剖面的 43,299 个像素。
- `test_mask`：右半剖面的 43,452 个像素。
- `trajectory_mean/trajectory_scale[12]`：原协议的 P–T 基线标准化参数。

1,300 个优化样本由类轨迹和各种子的 NumPy 随机数确定生成，噪声参数与原实验相同。左半剖面只用于选择权重，没有参与映射网络的梯度更新；右半剖面不用于选权重。

目标谱使用每类三条射线或直 q 段的 32 条有序频率分位曲线。不同晶体的 q 方向不完全一致；分位曲线描述模式集合，没有执行基于本征矢的声子分支追踪。目标谱以 cm⁻¹ 为单位，频率中心化除以 50 后进入声子网络。

## 来源和许可记录

声子预训练输入来自项目保存的 Petretto 完整声子色散档案。原项目未附可确认的再分发许可文本，本包保存原输入和来源哈希，权利状态沿用原数据。NIMS PhononDB/Phonix 的目标谱来源和 CC BY 4.0 标记保存在 `phonon_sources13.json`；其余目标谱使用 Petretto 档案中按化学式明确对应的矿物和记录的 q 段。

Marmousi 来源为 University of Houston 的 AGL Elastic Marmousi / Marmousi2，作者 Gary S. Martin、Robert Wiley、Kurt J. Marfurt。原始来源说明和 CC BY 4.0 许可全文保存在 `licenses/`。本包的剖面观测和标签是依据其空间结构生成的派生实验输入。

矿物支撑属性来自原项目的 MineralPhysicsDatabase_190612 和矿物弹性/速度支撑表。运行需要的 13 类轨迹、基线标准化参数已固化保存，来源输入哈希见 `data/export_provenance.json`。

## 已训练模型

- `models/phonon/q_seed_*.pt`：原声子网络的最佳验证检查点，包含权重、训练配置、最佳步数和历史；权重保持原值。
- `models/marmousi13/mapper_seed_*.pt`：本次已验证的正确监督映射网络，包含权重、13 类目标表示、输入/目标标准化参数和最终融合权重。

两类检查点均可用 `torch.load(..., weights_only=True)` 加载。映射网络的最佳权重选择在左半剖面完成；交付保存三个随机种子，最终表格取三个种子的平均值。

