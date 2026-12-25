# 数据目录

由于 GitHub 普通仓库和当前上传通道对大型二进制文件有限制，论文核心数据以 Release 分片附件发布，而不是直接写入 Git 历史。下载 `v1.0.1-submission` Release 中的全部 `.partNNN` 文件后，运行：

```powershell
python data/restore_data.py --parts-dir path/to/release-assets
```

脚本会在 `data/` 中还原三个数据文件：

- `q_pretraining.npz`：声子预训练输入；
- `phonon_targets13.npz`：13 类目标声子谱；
- `marmousi13.npz`：热弹性轨迹、剖面输入、标签和划分。

来源、哈希和 13 类材料信息见本目录中的 JSON/CSV 文件。第三方数据仍须遵守上游条款。


