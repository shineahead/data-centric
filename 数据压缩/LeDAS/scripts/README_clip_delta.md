# CLIP 预筛选 + delta-loss 鲁棒性实验

运行入口：`bash scripts/tiny_clip_delta_robustness.sh`。

默认对 TinyImageNet 的 noisy/corrupted 两种训练集运行 ResNet50，污染比例 20%，
CLIP 先保留 80%，delta-loss 再按 20%/30% 保留训练池中的样本。
在 100,000 个训练样本上，预筛选池有 80,000 个样本，动态剪枝阶段分别保留
16,000/24,000 个。两轮预热和末期恢复全量训练也只使用这 80,000 个样本。
验证集始终保持干净和完整。

## 权重与运行

在线编码需要 `requirements-clip.txt` 中的可选依赖；CLIP 使用 OpenCLIP 的
`ViT-B-32`、`pretrained='openai'`。若服务器无法下载，可将 `CLIP_PRETRAINED`
设为本地基础模型 checkpoint 路径。

如果 `openai` 标签经 Hugging Face 下载失败，会自动尝试 OpenAI 官方的
ViT-B/32 地址，并核对完整 SHA256。原始 TorchScript 权重会转换为普通
state_dict，配置 QuickGELU 和 OpenAI 图像归一化，兼容新版 OpenCLIP 的
`weights_only=True` 加载方式。成功后默认缓存到 `~/.cache/clip_delta/`，
后续运行直接复用；可用 `CLIP_DOWNLOAD_DIR` 指定其它可写目录。

如果两个下载源都不可访问，在其它机器下载官方 `ViT-B-32.pt` 并传入：

```bash
CLIP_PRETRAINED=/absolute/path/ViT-B-32.pt bash scripts/tiny_clip_delta_robustness.sh
```

基础模型与两个 Linear adapter 是不同文件。原始官方 TorchScript 会自动
转换；若使用 OpenAI 格式的普通 state_dict/.bin，可设置
`CLIP_FORCE_QUICK_GELU=1` 保持激活函数配置一致。

```bash
python -m pip install -r requirements-clip.txt
DATASET_PATH=/path/to/datasets \
CLIP_ROOT=/path/to/Experiment-Noisy-Samples \
bash scripts/tiny_clip_delta_robustness.sh
```

`DATASET_PATH` 可以是数据集父目录或 `tiny-imagenet-200` 本身。
`CLIP_ROOT` 默认使用 ref 中的 NAS 路径，并读取：

- `ckpt/tiny/corrupted_0.1_adapater_text_0.001.pth`
- `ckpt/tiny/corrupted_0.1_adapater_img_0.001.pth`

也可以分别通过 `CLIP_TEXT_ADAPTER`、`CLIP_IMAGE_ADAPTER` 指定完整路径。
两者是独立的 Linear 层，支持 `module.` 前缀的 DataParallel state_dict。
显式设置某个变量为空可以省略相应 adapter。

类别文本使用数据集的 `words.txt`，按训练集类别 ID 排列，不使用 ref 中的
217 项类别表。自定义映射通过 `CLIP_CLASS_NAMES=/path/to/names.json` 指定，
JSON 格式为 `{"n01443537": "goldfish", ...}`。

## 筛选含义

CLIP 和 adapters 冻结后，对每张图与其**当前训练标签**计算配对余弦相似度，
保留得分最高的 80%。不读取真实干净标签来决定保留谁。这个阶段是一次性
语义预筛选；后续模型训练、bandit 更新和 staleness 仍由现有 delta-loss 流程执行。

corrupted 模式在线打分时，为每个受影响样本构造一个按数据种子固定的损坏视图；
训练时仍按原设置随机施加五种损坏。预筛选与训练都不会修改原始图片文件。

## 预计算特征与缓存

脚本先为每种模式生成分数缓存，再并行运行两个 ratio，因此不会重复做 CLIP 编码。
已有预计算特征也可使用：

- `CLIP_NOISY_IMAGE_FEATURES`：noisy 模式图像特征。
- `CLIP_CORRUPTED_IMAGE_FEATURES`：对应污染配置的 corrupted 图像特征。
- `CLIP_TEXT_FEATURES`：已适配的类别文本特征，按训练类别顺序。
- `CLIP_FEATURES_ADAPTED=0`：图像缓存尚未经过 image adapter；默认缓存已经适配。

两类特征均提供时，无需加载 OpenCLIP 主模型。支持 `.pt`、`.npy`、`.npz`。
图像特征必须与完整训练集样本顺序一致，文本特征必须与 `class_to_idx` 一致。
推荐使用带 `features`、`classes`、图像 `relative_paths` 的字典/NPZ；提供的顺序
元数据会被验证。corrupted 图像缓存还可提供 `noise_mode`、`noise_ratio`、
`seed_dataset` 供核对，不能把干净图片特征当作损坏图片特征。

分数缓存绑定样本顺序、当前标签、污染掩码、权重/特征文件状态和模型配置。
配置不符会报错，应使用新缓存路径或重新生成。

## 输出

默认目录：`logs/tinyimagenet/clip_delta_robustness-时间戳/`。

- `clip_cache/{mode}.npz`：预筛选分数与配置指纹。
- 每组的 `clip_prefilter.npz`：保留样本的原始索引、全部样本相似度。
- 每组的 `perturbation_manifest.npz`：训练池标签/污染掩码及原始索引映射。
- `result.json`：准确率、原始/预筛选样本数和实际选择比例。
- `summary.csv`：四组实验的汇总结果。

默认 `GPUS=(1 2)`、`SEEDS=(42)`，可在脚本中调整。
