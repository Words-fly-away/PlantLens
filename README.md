# 🌿 PlantLens — 20 类常见植物智能识别平台

<p align="center">
  <b>基于 EfficientNet-B0 与 ONNX Runtime 的轻量化植物识别软件（支持 FastAPI 全栈部署 &amp; GitHub Pages 浏览器零服务器离线体验）</b><br/><br/>
  🌐 <a href="https://words-fly-away.github.io/PlantLens/"><b>点击在线免费体验（GitHub Pages 零服务器版）</b></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Version-v2.4.0-emerald" alt="Version" />
  <img src="https://img.shields.io/badge/Model-EfficientNet--B0-10b981" alt="Model" />
  <img src="https://img.shields.io/badge/20--Plant%20Top--1-91.83%25-brightgreen" alt="Top-1" />
  <img src="https://img.shields.io/badge/ONNX%20CPU-11.92%20ms-blue" alt="Latency" />
  <img src="https://img.shields.io/badge/Tests-70%2F70%20Passed-success" alt="Tests" />
  <img src="https://img.shields.io/badge/License-MIT-slate" alt="License" />
</p>

---

## ✨ 项目亮点

- **20 种常见植物 + 2 类负类拒识**：覆盖银杏、桂花、月季、荷花、向日葵、蒲公英、白车轴草、绣球、广玉兰、常春藤、樱花、山茶花、杜鹃、睡莲、郁金香、薰衣草、紫藤、牵牛花、三角梅、鸡爪槭，同时内置「手机截图 / 非目标植物」双负类与置信度阈值（`0.60`）拒识机制。
- **双模式自动切换（零成本在线体验 + 全栈部署）**：
  - **GitHub Pages 在线版（`docs/`）**：浏览器通过 **ONNX Runtime Web (WASM)** 直接在本地执行推理，无需任何后端服务器；
  - **FastAPI 后端版（`api/`）**：CPU 单张推理仅 **11.92 ms**，支持并发限流、人工复核候选池与 Docker 一键部署。
- **完整功能闭环（F1–F11 全部落地）**：
  - **识别与百科（F1–F4）**：拍照/拖拽上传、256×256 归一化、20 类识别 + 负类拒识、完整植物百科卡片与通俗置信度说明；
  - **历史与统计（F5–F6）**：SQLite 持久化、按物种/关键词/日期筛选、单条删除、CSV 导出与日/物种统计看板；
  - **视觉记忆库与增量微调闭环（F7–F8）**：纠错自动上传脱敏原图 → 管理员后台（`admin.html`，bcrypt + 2 小时 JWT + RBAC）看图审核 → **通过即刻入视觉记忆库生效**，并支持一键导出 Colab 增量微调 ZIP 包、词条热维护、模型热切换与审计日志；
  - **同好社区与 UGC 合规（F10–F11）**：按物种/城市/季节标签发布与筛选公开观察、共同标签聊天室、敏感词自动拦截、一键举报/拉黑及后台下架审核。
- **70 条自动化测试全绿通过**：运行 `python -m unittest tests/test_plantlens.py -v` 一键验证推理、拒识、持久化、RBAC 越权、视觉记忆库与 UGC 合规。

---

## 📊 模型实测效果（基线 vs v5 升级版）

| 指标 | 旧基线（MobileNetV3-Small） | 新版 v5（EfficientNet-B0） | 提升 |
| :--- | :--- | :--- | :--- |
| 目标植物类别数 | 10 类（+2 负类） | **20 类（+2 负类）** | **+100%** |
| 独立测试集目标植物 Top-1 | 84.79% | **91.83%** | **+7.04 pp** |
| 全量测试集 Top-1（含负类合并） | 84.79% | **90.51%**（Top-5 **98.35%**） | **+5.72 pp** |
| ONNX `fp16` 模型体积 | 3.09 MB | **7.75 MB** | 轻量易部署 |
| CPU 单张推理延迟（2 线程） | 22.90 ms | **11.92 ms** | 远低于 1,500 ms 目标 |

![PlantLens v5 训练与测试评估看板](results/dashboard_v5.png)

---

## 🚀 快速启动

### 方式 1：Windows 一键启动（最简单）
```bat
git clone https://github.com/Words-fly-away/PlantLens.git
cd PlantLens
start.bat
```
启动后浏览器访问：**http://localhost:8000**

### 方式 2：Docker Compose 一键部署
```bash
docker compose up -d --build
```
访问 **http://localhost:8000**（健康检查：`GET /health`，API 文档：`GET /docs`）。

### 方式 3：手动运行 Python 后端
```bash
pip install -r api/requirements.txt
cd api
uvicorn main:app --host 0.0.0.0 --port 8000
```

### 方式 4：开启 GitHub Pages（零服务器在线体验）
在 GitHub 仓库的 **Settings → Pages → Build and deployment** 中：
- Source 选择 **Deploy from a branch**
- Branch 选择 **`main`**，目录选择 **`/docs`**，点击 Save
几分钟后访问 `https://words-fly-away.github.io/PlantLens/` 即可直接在线识图！

---

## 📁 目录结构

```text
PlantLens/
├── api/                    # FastAPI + ONNX Runtime CPU 推理服务
│   ├── main.py             # REST 接口与静态前端托管
│   ├── model.py            # ONNX 单例推理封装
│   ├── decision.py         # 阈值与负类拒识判定逻辑
│   ├── preprocess.py       # 统一 EXIF 纠正与 256×256 归一化
│   ├── classes.json        # 20 类植物百科与标签定义
│   └── model/              # efficientnet_b0_fp16.onnx (7.75 MB)
├── docs/                   # 前端页面 & GitHub Pages 静态离线推理版
│   ├── index.html          # 双模式自动切换 Web 应用
│   ├── data/               # 植物百科数据
│   └── models/             # efficientnet_b0_fp32.onnx (浏览器 WASM 版)
├── colab/                  # Google Colab GPU 一键拉数+训练+导出 Notebook
├── pipeline/               # 数据采集、清洗、划分、训练与量化脚本
├── deploy/                 # Nginx + systemd 生产部署模板
├── results/                # 实测指标 metrics_v5.json 与看板图
├── Dockerfile
├── docker-compose.yml
└── start.bat
```

## ⚠️ 免责声明
本平台输出的植物识别结论与百科内容**仅供科普与教学参考，请勿作为野外采食或入药依据**。

## 📄 开源协议
本项目代码采用 [MIT License](LICENSE) 开源；训练图像来源于 iNaturalist 开放许可（CC0 / CC-BY / CC-BY-NC）数据集。
