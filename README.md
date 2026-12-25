# 数字碎片考古 · Digital-Fragment-Reconstruction

从不规则透明碎片或矩形碎片中自动寻找接缝、恢复相对位姿，并重建未知数量的原图。项目包含可直接运行的 Vue 3 + FastAPI 本地工作台、命令行重建入口、模型训练与实验脚本。

## 主要功能

- **多种拼装方案**：像素差贪心（A）、CNN 贪心（B）、CNN 全局一致性（C）和轮廓 + CNN + 纹理的融合方案（E），工作台一次运行四种方案并给出推荐。
- **本地 Web 工作台**：图库、上传与切片、重建、结果对比、接缝检查、历史任务和结果下载。
- **规则与不规则切片**：支持网格切片和按轮廓生成不规则碎片，可打乱顺序、随机旋转。
- **模型训练中心**：支持数据集检查、训练、暂停与恢复、校准、隔离启用和回滚。
- **实验中心与评测**：支持 COCO 数据集检索、批量对照、指标图表和案例复查。
- **可选的内容识别**：YOLO、OCR 和 CLIP 本地推理，需额外安装依赖并放置模型权重。

## 环境要求

- Python 3.10 及以上，推荐 3.12（本项目在 Python 3.12.4 上验证）。
- Node.js 22.12 及以上（仅构建 Web 前端需要）。
- GPU 为可选项。没有 NVIDIA GPU 时使用 CPU 也能完成重建，只是速度较慢。

## 快速开始

```powershell
git clone https://github.com/348927842/Digital-Fragment-Reconstruction.git
cd Digital-Fragment-Reconstruction
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cd web
npm ci
npm run build
cd ..
.\start.cmd
```

启动后打开 <http://127.0.0.1:8080/>。工作台使用哈希路由，主要页面为：

- `#/reconstruction`：重建工作台
- `#/comparison`：算法评估
- `#/experiments`：实验中心
- `#/history`：历史任务
- `#/training`：模型训练中心

Linux / macOS 下，激活虚拟环境并构建前端后，可直接启动：

```bash
python -m uvicorn backend.api:app --host 127.0.0.1 --port 8080
```

### 使用 GPU

先按 [PyTorch 官方安装说明](https://pytorch.org/get-started/locally/) 安装与本机 CUDA 匹配的 PyTorch，再执行 `python -m pip install -r requirements.txt`。程序会优先使用可用的 CUDA 设备，也可通过环境变量 `CV_DEVICE` 指定 `auto`、`cpu` 或 `cuda`。Windows 下已配置好 CUDA 虚拟环境时，也可以使用 `start-gpu.cmd`。

## 命令行重建

不启动 Web 也可以直接运行内置示例：

```powershell
python -m backend.reconstruction run --folder assets/example --output user_data/cli_result --device cpu
```

输出目录中包含透明 PNG 结果、`groups.json`、`merges.json` 和总览文件。内置示例共 38 张碎片，默认模型位于 `assets/model.pt`。

## 运行测试

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q tests
```

前端类型检查与生产构建：

```powershell
cd web
npm ci
npm run build
```

## 目录结构

```text
backend/        FastAPI 服务、图像匹配、拼装、评分与模型管理
frontend/       Streamlit 对照入口
training/       数据集准备、模型训练、校准、评测与实验脚本
tests/          Python 回归测试
web/            Vue 3 + TypeScript + Vite 前端
assets/         部署权重、内置示例及回归测试数据
app.py          Streamlit 入口
start.cmd       Windows 通用启动脚本
start-gpu.cmd   Windows CUDA 启动脚本
download_vision_models.py  下载可选内容识别权重
```

## 数据与模型说明

仓库已包含主流程运行所需的：

- `assets/model.pt`：默认部署模型；
- `assets/example/`：38 片内置示例；
- `assets/regression.json` 与 `assets/comparison/`：回归测试与内置真值案例；
- `assets/comparison_thresholds.json`：对照阈值配置。

以下内容不随仓库提交，运行时由程序生成或需自行准备：

- `dataset/`：训练数据、COCO 数据集等；
- `models/`：训练产生的权重、检查点和日志；
- `user_data/`：上传图片、图库、任务和重建输出；
- `evaluations/`：评测和实验输出；
- `docs/`、`report_assets/`：实验报告、截图等材料；
- `assets/vision/`：不提交到仓库，但已发布到 GitHub Release，可通过脚本下载。

训练中心的数据集和模型均为空时属于正常状态，不影响重建主流程。新增训练数据后可参考 `training/` 中的脚本入口；COCO 离线实验需要将数据放在 `dataset/coco2017/`。

### 可选：启用内容识别

内容识别不是重建主流程所必需。需要时先安装依赖，并下载约 150 MB 的模型权重：

```powershell
python -m pip install -r requirements-vision.txt
python download_vision_models.py
```

脚本会把以下文件下载到 `assets/vision/`，并校验 SHA-256；已经存在且校验通过的文件会自动跳过：

```text
yolo11n.pt
tokenizer.json
vision_model_quantized.onnx
text_model_quantized.onnx
```

也可以从 [vision-models-v1 Release](https://github.com/348927842/Digital-Fragment-Reconstruction/releases/tag/vision-models-v1) 手动下载这四个文件并放入 `assets/vision/`。

`tokenizer.json` 与两个 ONNX 文件来自 `Xenova/clip-vit-base-patch32` 的 ONNX 导出，`yolo11n.pt` 为 Ultralytics YOLO11n 权重。缺少这些文件时，识别接口会返回不可用信息，重建、下载和历史任务不受影响。

## Streamlit 对照入口（可选）

```powershell
python -m pip install "streamlit>=1.58,<2"
python -m streamlit run app.py
```

## 说明

- 项目默认模型和推理均在本地运行，不会上传图片到外部服务。
- 工作台最多接收 64 片输入；单次重建任务在后台队列中执行。
- 训练和校准会产生新的 `models/` 目录，建议使用独立输出目录并保留原始权重。
- 结果排序分仅用于同一任务内比较，不代表真实正确率；离线真值指标见 `training/` 中的评测脚本。
