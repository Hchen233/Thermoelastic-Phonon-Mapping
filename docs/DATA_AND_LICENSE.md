# 数据、权重与许可

## 公开版的边界

本投稿版本包含论文核心实验所需的 `.npz` 数据分片和 `.pt` 权重。由于大型二进制文件不适合直接写入 Git 历史，三个 `.npz` 文件作为 `v1.0.1-submission` Release 附件的分片发布；使用 `data/restore_data.py` 可还原原始文件。它们是项目作者授权上传的实验材料；其中第三方数据和派生材料仍须按照各自上游条款使用。

## 数据文件

完整实验需要三个输入文件：

| 文件 | 作用 |
|---|---|
| `data/q_pretraining.npz` | 1,519 种材料的声子曲线预训练数据 |
| `data/phonon_targets13.npz` | 13 类矿物的目标声子曲线 |
| `data/marmousi13.npz` | 热弹性轨迹、Marmousi 剖面、标签和划分 |

字段和形状见原项目的 `DATA.md`；来源追溯信息保留在 `data/pretraining_metadata.json`、`data/phonon_sources13.json` 和 `data/export_provenance.json`。

## 许可证注意事项

- Marmousi 来源和许可记录见 `licenses/`。
- 13 类部分声子谱的来源和 CC BY 4.0 标记见 `data/phonon_sources13.json`。
- 预训练声子输入包含来自 Petretto 档案的派生数据；使用者应保留来源和哈希记录，不应将本仓库的 MIT License 解释为第三方数据的再许可。
- `models/` 中的权重是由上述数据训练得到的派生文件，也应按数据来源条款和论文作者的许可政策处理。

## 发布前检查

在使用或再分发完整数据版时，建议逐项确认：

1. 每个第三方数据源的再分发条件；
2. 是否保留作者、来源链接和变更说明；
3. 数据和权重是否只用于论文复现；
4. 使用者是否遵守 MIT License 与第三方数据条款的边界。


