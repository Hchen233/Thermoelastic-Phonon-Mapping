# 模型与训练流程

## 1. 声子谱补全网络

每条样本是一条长度为 49 的频率曲线。输入张量为 `(batch, 3, 49)`：

- 通道 1：可见频率，按可见部分的锚点中心化并除以 `50 cm⁻¹`；
- 通道 2：可见掩码；
- 通道 3：从 -1 到 1 的 q 位置编码。

`QResidualNet` 先用 `Conv1d(3, 32, kernel_size=5)` 提取局部模式，再串联膨胀率为 1、2、4、8 的残差块，最后输出长度为 49 的频率曲线。

训练时随机遮挡连续 q 区间，并叠加 1–8 `cm⁻¹` 的噪声。损失由遮挡区域加权的频率均方误差和曲线斜率损失组成。验证集按材料划分，避免同一材料的不同 q 段同时出现在训练和验证中。

## 2. 13 类识别网络

热弹性轨迹在 5×5 个压力/温度点上给出 `Vp`、`Vs` 和密度。通过 `design_pinv` 提取 12 维对数轨迹描述量。声子网络输出的 13 类目标谱经过 PCA，保留 8 维表示 `phi`。

MLP 输入 12 维轨迹描述量，输出 8 维预测声子表示。训练目标包含：

```text
MSE(预测表示, 对应类别表示) + NT-Xent 对比损失
```

最终分类分数为：

```text
热弹性轨迹距离 + output_weight × 声子表示距离
```

`dynamic_weight` 和 `output_weight` 只在左半剖面的 calibration 像素上选择；右半剖面只用于最终测试。

## 3. 推荐阅读顺序

1. `phonon_core/models.py`：两个网络结构；
2. `phonon_core/pretraining.py`：遮挡采样、补全训练和 RMSE 评价；
3. `phonon_core/representation.py`：PCA 目标表示；
4. `phonon_core/recognition.py`：轨迹描述、MLP 训练、距离融合和评价；
5. `train_phonon.py`、`train_marmousi13.py`：命令行入口。

