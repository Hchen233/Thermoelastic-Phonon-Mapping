# Phonon-Spectrum Core · Marmousi 13-Class Demo

这是一个面向学习和复现实验流程的源码版，展示如何把声子谱补全网络接入 Marmousi 13 类矿物识别。

## 方法概览

项目分为两个阶段：

1. **声子谱补全**：输入 49 个 q 位置上的可见频率、可见掩码和 q 位置编码，用一维膨胀残差卷积网络恢复完整的中心化频率曲线。
2. **矿物识别**：冻结声子网络，使用声子目标谱的 PCA 表示训练一个 `12 → 64 → 64 → 8` 的 MLP；最终把热弹性轨迹距离与声子表示距离融合，用于 13 类识别。

核心实现位于 `phonon_core/`，训练和评估入口位于仓库根目录。

## 目录

```text
phonon_core/             网络结构、数据采样、训练、表示和识别逻辑
configs/                 两阶段训练配置
train_phonon.py          声子谱补全训练入口
train_marmousi13.py      13 类映射网络训练入口
evaluate.py              训练样本、调参剖面和测试剖面评估
test_project.py          完整交付包验收脚本
docs/                    模型、训练、数据和许可说明
data/                    数据来源元数据与字段说明
licenses/                Marmousi 来源与许可记录
models/                  模型文件放置说明
```

## 安装

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## 数据与模型

本投稿版本包含运行核心实验所需的 `.npz` 数据分片和 `.pt` 权重。大型 `.npz` 文件位于 `v1.0-submission` Release 附件中；下载后先运行 `python data/restore_data.py --parts-dir <release-assets>` 还原数据。数据来源、派生关系和许可证说明见 `docs/DATA_AND_LICENSE.md`。

```text
data/q_pretraining.npz
data/phonon_targets13.npz
data/marmousi13.npz
models/phonon/q_seed_20260927.pt
models/phonon/q_seed_20260928.pt
models/phonon/q_seed_20260929.pt
models/marmousi13/mapper_seed_20260927.pt
models/marmousi13/mapper_seed_20260928.pt
models/marmousi13/mapper_seed_20260929.pt
```

如果只学习网络结构和训练逻辑，可以直接阅读 `phonon_core/`；如果要复现论文结果，可直接运行下面的验收命令。

## 运行

准备好数据和权重后：

```powershell
python test_project.py
python evaluate.py --check-phonon
```

从头训练：

```powershell
python train_phonon.py --device cpu --seeds 20260927
python train_marmousi13.py --seeds 20260927 --q-model-dir artifacts/retrained_phonon
python evaluate.py --model-dir artifacts/retrained_marmousi13 --q-model-dir artifacts/retrained_phonon --check-phonon
```

## 结果说明

原始交付包在三个随机种子下的 Marmousi 测试识别率约为 87.89%、89.17% 和 89.93%，平均约 89.00%。这些数字是原实验记录，不代表在不同硬件、PyTorch 版本或数据版本上必然完全复现。

## 许可证

原创代码采用 MIT License。第三方数据、矿物声子谱、Marmousi 派生输入和模型权重仍需遵守各自上游条款，详见 `docs/DATA_AND_LICENSE.md`。


