# TensorScope · 张量工作台

TensorScope 是面向 Transformer 模型研究的本地可视化工具。它将模型架构、
算子关系、权重和前向计算的中间量连接在同一个界面中，帮助研究者观察数值分布、
定位异常值，并理解张量在模型中的位置。

默认附带 **Qwen3-0.6B 第一个 Transformer 块（Block 00）的真实 BF16 预览**。
打开工具即可查看；导入完整模型并采集后，可以浏览全部 28 层。

[下载项目 ZIP](https://github.com/Goudan1811/TensorScope/archive/refs/heads/main.zip) · [快速开始](#快速开始)

## 功能

- **层级导航与计算框图**：全模型 → Transformer Block → Attention / FFN → 算子。
  点击节点定位张量，切换输入、权重和输出；架构总览显示模型结构与当前位置。
- **二维张量 Mapping**：缩放、平移、转置、原始标量值与位置信息、行列统计气泡、
  对齐标尺，以及可拖拽调整宽度的侧栏。导航和流程图可分别收起。
- **数值分布观察**：全量极值色标、带刻度的 colorbar、64 箱分布、Linear / Signed Log、
  有符号和非负配色、Mean / Max abs 缩小聚合。
- **真实数据与来源记录**：BF16 原始位型、FP32 内部量、测试文本与 Token、
  模型和语料版本、输入及文件 SHA256。
- **采集与导出**：完整采集、检查点加选层采集、单层补算、任务进度及取消，
  独立 NPY 导入，原始切片和元数据、PNG、快照索引导出。

查看器按需读取张量文件，用有界图块缓存绘图。模型前向采集由独立进程执行。

## 界面预览

### Attention：矩阵、色标与缩放

左侧按层和查询头定位张量，中间查看注意力概率矩阵，右侧切换线性或有符号对数色标。
下图展示 Block 00 / Head 00 的真实 1024-token 数据；斜线区域表示 causal mask。

![Attention 概率矩阵、层级导航和对数色标](docs/images/attention-map.jpg)

### FFN：权重与精确数值检查

从 FFN 权重入口选择投影矩阵，在输入、权重、输出页签间切换。
下图对门控投影权重进行转置和缩放，使用 Blue / Red 显示正负值，
数据检查栏给出选中元素的坐标、BF16 数值及张量形状。

![FFN 门控投影权重、转置视图和标量检查](docs/images/ffn-weights.jpg)

### 架构总览：全模型与 Transformer 块

“架构总览”将当前张量定位到 28 层模型和块内计算流中，显示 Attention、FFN 和残差连接。
预览只附带 Block 00 的数据；其余节点保留架构位置并标记为“未采集”。

![全模型架构与 Transformer 块内 Attention、FFN 和残差连接](docs/images/model-architecture.jpg)

## 快速开始

运行平台为 **Windows x64**，使用现代浏览器显示界面。

1. 在 GitHub 仓库页面选择 **Code → Download ZIP**，解压到可写目录中。
2. 双击 **[启动 TensorScope.vbs](启动%20TensorScope.vbs)**。
3. 浏览器打开后，默认显示 **Block 00 / Head 00 / Softmax P**。
4. 在左侧展开 Block 00，查看各头投影权重、Q/K/V、Attention、FFN、归一化和残差。

首次启动会打开私有 Python 运行环境安装窗口，点击 **Install**，完成后再次双击启动器。
安装器联网下载 Python 和浏览依赖，并安装在项目自己的 `.runtime` 中；已安装时直接打开界面。
预览数据和构建好的界面随项目附带，日常使用无需终端、Node.js 或系统 Python。
安装器会在检查依赖实际可导入后显示 **Runtime ready**。需要补齐或修复依赖时，
双击 **[修复运行环境.vbs](修复运行环境.vbs)**；已有模型与快照会保留。

滚轮缩放，拖动平移；悬停单元格读取原始值，悬停行列标尺查看该行或列的
最大值、最小值、均值和总体方差。使用“适配视图”返回全图。

## 默认包含什么

| 内容 | 说明 |
|---|---|
| 模型结构 | Qwen3-0.6B 的 28 层架构，16 个 Q 头、8 个共享 KV 头，head dimension 128 |
| 预览层 | **第 1 层，即从 0 编号的 Block 00** |
| 权重 | Block 00 的全部投影、FFN 和归一化权重 |
| 中间量 | Block 00 的全部 16 个查询头，以及完整 Attention、FFN、归一化和残差观测点 |
| 输入 | WikiText-2 raw / test 的前 1024 个模型 Token；batch=1，不加聊天模板 |
| 数据精度 | 官方 BF16 权重和 BF16 主计算路径；实际产生的 FP32 内部量保持 FP32 |
| 预览文件 | 295 个张量/视图，共享切片引用 166 个 NPY 文件，约 **299 MiB** |
| 标准测试语料 | 固定版本 WikiText-2 raw test 分片和输入记录 |

其他层在架构导航中标记为“未采集”。导入完整模型后，可以新建采集获取它们的数据。
完整模型的原始权重、Embedding、Final RMSNorm、LM Head 和其他 27 层数据由用户按需获取。

## 导入完整 Qwen3-0.6B 并采集中间量

### 1. 准备采集依赖

请点击工具中的 **模型导入 → 安装采集依赖**，
或双击 **[安装采集环境.vbs](安装采集环境.vbs)**，在安装窗口点击 Install。
完成后重新打开“模型导入”，状态会显示“采集依赖已就绪”。

采集使用 CPU BF16，支持在没有独立显卡的机器上运行。

### 2. 选择模型来源

**方式 A：在工具内下载。** 点击 **模型导入 → 下载官方模型**。
任务窗口显示下载、SHA256 校验和完成状态，下载量约 1.42 GiB。

**方式 B：导入已经下载的 HF 模型文件夹。** 从
[固定版本的 Qwen/Qwen3-0.6B 仓库](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)
下载下列文件并放在同一个文件夹中：

```text
Qwen3-0.6B/
  config.json
  generation_config.json
  model.safetensors
  tokenizer.json
  tokenizer_config.json
  vocab.json
  merges.txt
```

然后点击 **模型导入 → 选择文件夹 → 校验并导入本地模型**。
也可以直接粘贴文件夹路径。工具将验证固定版本的文件大小及 SHA256，
再复制到项目的 `data/models/Qwen3-0.6B/`，并记录来源。
原始 LICENSE 和模型卡由项目附带。

从镜像或其他设备获取文件时，也使用相同 revision 的官方原始 BF16 文件。
本工具的完整采集入口适配 **Qwen3-0.6B 官方 BF16 safetensors**。

### 3. 新建采集

模型准备完成后，点击 **新建采集**：

- **完整保存**：保存全部 28 层权重和已声明算子的中间量，之后可离线浏览。
  选择 **1024 tokens** 可生成与默认预览对应的完整上下文快照。
- **检查点＋选层采集**：保存完整权重、各层输入检查点和指定层的详细中间量。
  详细层填 `0–27`；填 `-1` 只保存检查点。随后在缺失张量页面点“采集本层中间量”补算。

点击 **开始采集**，在任务窗口等待完成后点 **打开快照**。
完整采集完成后会成为下次启动的默认快照；原有 Block 00 预览仍可从顶部快照菜单打开。
检查点派生快照引用父快照的数据，移动时应同时保留父快照。

### 资源参考

| 操作 | 存储与内存参考 |
|---|---|
| 浏览预览 | 原始预览数据约 299 MiB；查看服务分块读取，默认图块缓存预算 256 MiB |
| 保存完整原始模型 | 约 1.42 GiB；本地导入复制时另外预留约 1.7 GiB 可用空间 |
| 完整采集，1024 tokens | 快照约 8.9 GiB；采集前至少预留 16 GiB 可用磁盘空间；建议 8 GiB 以上可用内存 |
| 检查点采集 | 存储主要由完整权重及选层数据构成；上下文和所选层影响实际大小 |

上下文支持 16–2048 tokens，Attention 矩阵的存储随上下文长度平方增长。
实际采集耗时取决于 CPU、线程设置和磁盘速度。

## 数值显示

权重按 `[out_features, in_features]` 存储，线性运算为 `XWᵀ`。
`h` 表示查询头，`g` 表示共享 KV 头；编号从 0 开始。
BF16 在 NPY 中保存为 uint16 原始位型，查看器按 BF16 解码。

- **Blue / Red**：低值蓝、高值红；对称色标下 0 为浅色。
- **Indigo**：低值浅、高值深，适合观察非负量和概率。
- **Mean**：缩小区域内有限数的均值，观察整体趋势。
- **Max abs**：取绝对值最大的原始元素并保留符号，观察离群值。
- **Signed Log**：有符号的 log1p 显示，刻度仍标注原始数值。

自动色标使用全量统计，权重和有符号张量以 `±max(abs)` 覆盖数值范围。
统计排除 causal mask 及 NaN/Inf；方差采用总体方差。显示选项不改变原始数据。

## 项目内容与开发

```text
frontend/          前端 TypeScript / CSS 源码及运行时图标字体
web/               已构建界面，日常使用无需安装前端开发依赖
tensorscope/       本地查看服务、张量读取、统计和模型文件管理
scripts/           运行环境安装、模型准备、BF16 采集及快照审计
config/            默认配置和固定模型文件 SHA256 清单
data/snapshots/    随项目附带的 Block 00 预览，以及用户生成的快照
data/datasets/     固定 WikiText-2 test 分片
data/models/       用户下载或导入的完整模型
tests/             数值、接口和交互逻辑测试
reports/           发行内容清单和验证记录
THIRD_PARTY/       原始模型许可、模型卡与数据来源说明
.runtime/          Windows 私有运行依赖；首次运行时由安装器生成
```

Git 源码包含预览、标准测试分片、源码和预构建界面。
`.runtime`、`node_modules`、完整模型、用户生成的快照及运行日志由 `.gitignore` 排除。
安装器使用临时目录下载依赖，结束后清理安装缓存。

前端开发使用 `npm ci`、`npm run build` 和 `npm run test:frontend`。
后端开发在独立 Python 环境安装 `requirements-dev.txt`，运行 `python -m pytest tests -q`。
运行 `python scripts/validate_snapshot.py --hashes` 可核对预览的文件哈希、
BF16 位型、张量形状、共享权重切片和 Attention mask。

## 许可与来源

项目源码采用 [MIT License](LICENSE)。附带的 Qwen3 权重片段、WikiText 文本、
图标字体和运行依赖保留各自许可证，见 [THIRD_PARTY.md](THIRD_PARTY.md)。
模型和语料的固定 revision、文件 SHA256 以及预览来源记录随项目提供。
