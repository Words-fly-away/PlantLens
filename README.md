# 🌿 PlantLens — 20 类常见植物智能识别与自主学习平台

<p align="center">
  <b>基于 EfficientNet-B0 与 ONNX Runtime 的轻量化全栈植物识别平台</b><br/>
  <sub>支持 GitHub Pages 零服务器浏览器离线推理 · Supabase Realtime 跨设备实时社区 · 陌生类别审核通过后自动联网爬百科与 Pl@ntNet 采图自主学习</sub><br/><br/>
  🌐 <a href="https://words-fly-away.github.io/PlantLens/"><b>点击在线免费体验（GitHub Pages 零服务器版 + 云端实时社区）</b></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Version-v2.6.0-emerald" alt="Version" />
  <img src="https://img.shields.io/badge/Model-EfficientNet--B0-10b981" alt="Model" />
  <img src="https://img.shields.io/badge/20--Plant%20Top--1-91.83%25-brightgreen" alt="Top-1" />
  <img src="https://img.shields.io/badge/ONNX%20CPU-11.92%20ms-blue" alt="Latency" />
  <img src="https://img.shields.io/badge/Realtime-Supabase-3ecf8e" alt="Supabase Realtime" />
  <img src="https://img.shields.io/badge/Tests-70%2F70%20Passed-success" alt="Tests" />
  <img src="https://img.shields.io/badge/License-MIT-slate" alt="License" />
</p>

---

## 📖 平台简介

**PlantLens** 是一套面向校园科普、自然观察与深度学习工程落地的**植物智能识别与持续进化软件平台**：

- **双运行模式自适应**：
  - **纯静态在线版（GitHub Pages `docs/`）**：浏览器通过 **ONNX Runtime Web (WASM)** 直接在本地加载 `efficientnet_b0_fp32.onnx` 完成识图，无需任何服务器；同时接入 **Supabase Realtime** 实现手机与电脑之间的公开观察与聊天室实时消息互通。
  - **全栈部署版（FastAPI `api/` + SQLite）**：CPU 单张推理均值仅 **11.92 ms**，完整提供 SQLite 识别历史持久化、bcrypt + 2 小时 JWT 的 RBAC 管理后台、人工审核视觉记忆库以及 **全自动联网自主学习引擎**。
- **20 类常见植物 + 2 类负类拒识**：覆盖银杏、桂花、月季、荷花、向日葵、蒲公英、白车轴草、绣球、广玉兰、常春藤、樱花、山茶花、杜鹃、睡莲、郁金香、薰衣草、紫藤、牵牛花、三角梅、鸡爪槭，并内置「手机截图 / 非目标植物」双负类与 `0.60` 置信度拒识保护，避免对未知照片胡乱报物种。

---

## 🖼️ 核心功能实景展示与讲解

### 1. 📸 智能拍照识别与百科联动（F1–F4）

支持拖拽、选图或手机拍照上传，自动完成 EXIF 方向纠正与 `256×256` 标准化推理。右侧实时展示**置信度百分比、Top-5 候选概率条、通俗置信度解释、科属/花期/形态特征/易混物种百科卡片**，以及「一键分享到同好社区」与「人工纠错反馈」入口；遇到非目标图像或低置信度样本时自动触发安全拒识。

![PlantLens 拍照识别主界面](docs/screenshots/01_recognize.png)

---

### 2. 📚 20 类常见植物百科图鉴

内置 20 类常见植物的离线/在线双模结构化百科图鉴，支持按**中文名、拉丁学名或科属关键词**即时检索，卡片展示花期、形态特征、易混物种辨析与典型生境，并附带安全科普提示。管理员可在后台对任意词条进行热维护修改，无需重启服务。

![PlantLens 20 类植物百科图鉴](docs/screenshots/02_encyclopedia.png)

---

### 3. 📊 统计看板与 🕘 识别历史持久化（F5–F6）

所有识别记录自动持久化写入 SQLite（静态版回退至浏览器 `localStorage`），提供按物种、关键词、日期区间筛选与 **一键导出 CSV**。统计看板实时汇总**累计识别次数、有效识别率、平均推理耗时、人工纠错反馈数**，并以可视化柱状图呈现高频识别物种分布与近 14 天趋势。

![PlantLens 统计看板](docs/screenshots/03_stats.png)

---

### 4. 💬 同好社区：公开观察墙 + 标签聊天室（F10–F11 · Supabase Realtime 跨设备互通）

- **左侧公开观察墙（F10）**：支持按 `#物种`、`#城市`、`#季节` 标签发布和组合筛选自然观察记录；识图完成后可一键带入物种与置信度打卡。
- **右侧共同标签交流室（F11）**：内置 `#全部交流`、`#银杏`、`#樱花`、`#荷花`、`#月季`、`#校园普查` 频道。线上 GitHub Pages 版已接入 **Supabase Postgres + RLS 安全策略 + Realtime WebSocket**，手机与电脑发出的观察和消息**无需刷新即可实时同步**。
- **UGC 安全合规**：内置敏感词自动拦截、一键举报入队列与本地拉黑作者保护。

![PlantLens 同好社区](docs/screenshots/04_community.png)

---

### 5. ✅ 管理员后台：人工审核通道、识别记录与 RBAC 安全管控（F7–F8）

访问 `/admin.html`（默认课程验收账号 `admin` / `PlantLens2026!`，受 bcrypt 哈希 + 2 小时 HS256 JWT + RBAC 权限保护，并内置 20 个普通内测账号 `tester01`–`tester20`）：

- **✅ 人工审核通道**：展示用户带原图（已自动剥离 EXIF）提交的纠错候选池，管理员点击 **「✅ 通过并写入记忆库」** 后，立即提取视觉+语义融合特征写入记忆库，下次识别同类照片秒级生效；同时支持 **📦 一键导出增量微调包 (ZIP)** 用于 Colab GPU 权重微调。
- **📋 识别记录 / 📖 词条热维护 / 🔄 模型热切换 / 🛡️ 审计日志 / 🚨 UGC 举报下架**：全链路运维能力集中在一个控制台内。

![PlantLens 管理员人工审核通道](docs/screenshots/05_admin_review.png)

---

### 6. 🤖 全自动联网自主学习引擎（审核触发 + 批量学习）

当用户在前台提交了**超出 20 类范围的陌生植物**（例如「梅花」「牡丹」），只要管理员在审核通道点击 **「✅ 通过并写入记忆库」**，或在 **🤖 自动学习引擎** 页签手动输入植物名，系统就会全自动完成 4 步闭环：

1. **联网爬百科**：调用中文维基百科 REST/MediaWiki API + GBIF 物种库自动解析规范拉丁学名、科属、花期与形态特征；
2. **Pl@ntNet 自动采图**：通过 GBIF 官方 Pl@ntNet Observations 数据集并行采集真实野外观测原图并去 EXIF 清洗；
3. **特征训练与自测验证**：提取 `EfficientNet-B0` 语义与视觉融合特征，计算**类原型质心**并执行 **80/20 留出集验证**，实时入库生效；
4. **持续进化**：识别到新学物种时自动展示刚爬取的百科卡片，且全部采集样本自动归入增量微调 ZIP 包。

![PlantLens 自动学习引擎](docs/screenshots/06_admin_autolearn.png)

### 7. 🔁 自动扩类与每日重训

管理员通过陌生植物纠错后，现有自动学习引擎会记录候选物种。Colab 入口在 [`colab/plantlens_auto_retrain.ipynb`](colab/plantlens_auto_retrain.ipynb)，可以读取这些候选，并从 Pl@ntNet/GBIF 获取照片、扩展类别、重训 EfficientNet-B0、验证后导出新 ONNX。

每日刷新全部类别可以运行：

```bash
python pipeline/auto_retrain.py --refresh-all --promote --device cuda
```

发布前会检查新旧类别指标，失败时保留旧模型并保存回滚副本。Linux 定时任务和 Windows `autoretrain.bat` 已包含在仓库中。

---

## 📊 模型与跨平台实测效果

### 1. 同源测试集升级对比（MobileNetV3-Small 基线 vs EfficientNet-B0 v5）

| 指标 | 旧基线（MobileNetV3-Small） | 新版 v5（EfficientNet-B0） | 提升 |
| :--- | :--- | :--- | :--- |
| 目标植物类别数 | 10 类（+2 负类） | **20 类（+2 负类）** | **+100%** |
| 独立测试集目标植物 Top-1 | 84.79% | **91.83%** | **+7.04 pp** |
| 全量测试集 Top-1（含负类合并） | 84.79% | **90.51%**（Top-5 **98.35%**） | **+5.72 pp** |
| ONNX `fp16` 模型体积 | 3.09 MB | **7.75 MB** | 轻量易部署 |
| CPU 单张推理延迟（2 线程） | 22.90 ms | **11.92 ms** | 远低于 500 ms 目标 |

![PlantLens v5 训练与测试评估看板](results/dashboard_v5.png)

### 2. Pl@ntNet 跨平台真实样本泛化测试（70 张零泄漏野外观测原图）

从与训练集（iNaturalist）完全隔离的 **Pl@ntNet** 平台实时采集 20 类目标植物各 3 张（60 张）+ 5 类非目标植物各 2 张（10 张）进行端到端实测（完整记录见 [`tests/plantnet_test_report.md`](tests/plantnet_test_report.md)）：

| 跨平台评测指标 | 实测结果 | 说明 |
| :--- | :---: | :--- |
| 20 类给出结果时的精准率（Precision） | **33/35 (94.3%)** | 60 张正类样本仅 2 张误判，拒识保护有效避免误报 |
| 20 类 Top-5 命中率 | **57/60 (95.0%)** | 跨平台特征泛化能力稳健 |
| 20 类原始 Top-1 准确率 | **43/60 (71.7%)** | 桂花、常春藤、樱花、鸡爪槭均 3/3 严格通过 |
| 非目标植物拒识拦截率（松树/橡树/芦荟/仙人掌/蕨类） | **9/10 (90.0%)** | 负类双通道有效拦截未知物种 |

---

## 🚀 快速启动

### 方式 1：公网在线免安装体验（直接发给别人使用，推荐）
任何人用手机或电脑直接打开：[**https://words-fly-away.github.io/PlantLens/**](https://words-fly-away.github.io/PlantLens/)
- 浏览器本地 ONNX 推理（零服务器、不用下载代码）+ **Supabase Realtime 跨设备实时社区**。

### 方式 2：Windows 一键启动全栈版（在自己电脑本地运行，含管理后台与自动学习）
```bat
git clone https://github.com/Words-fly-away/PlantLens.git
cd PlantLens
start.bat
```
- 识图前台：[`http://localhost:8000`](http://localhost:8000)（仅指当前运行该服务的电脑）
- 管理员后台：[`http://localhost:8000/admin.html`](http://localhost:8000/admin.html)（默认账号 `admin` / `PlantLens2026!`）
- > 💡 **说明**：`localhost` 只代表你自己的本机。若要在**同一 Wi-Fi / 校园网**内给他人访问管理后台，将 `localhost` 换成运行电脑的局域网 IP（如 `http://192.168.x.x:8000`）；若要**外网 24 小时访问**，请使用下方 Docker 部署到云服务器或容器平台。

### 方式 3：Docker Compose 一键部署
```bash
docker compose up -d --build
```
健康检查：`GET /health` · API 文档：`GET /docs`。

### 方式 4：运行 70 项自动化回归与安全测试
```bash
python -m unittest tests/test_plantlens.py -v
```

---

## 📁 目录结构

```text
PlantLens/
├── api/                        # FastAPI + ONNX Runtime + SQLite 全栈后端 (v2.6.0)
│   ├── main.py                 # REST 接口、RBAC 管理后台与静态托管
│   ├── autolearn.py            # 全自动联网爬百科 + Pl@ntNet 采图 + 特征训练引擎
│   ├── memory.py               # 视觉记忆库（Few-Shot 融合特征检索 & EXIF 剥离）
│   ├── db.py                   # SQLite 持久化（识别历史/反馈/用户/审计/社区/举报）
│   ├── auth.py                 # bcrypt + HS256 JWT 鉴权模块
│   ├── model.py                # ONNX 单例推理与热切换封装
│   ├── decision.py             # 阈值与负类拒识判定逻辑
│   ├── preprocess.py           # EXIF 纠正与 256×256 归一化
│   ├── classes.json            # 20 类植物百科与标签定义
│   └── model/                  # efficientnet_b0_fp16.onnx (7.75 MB)
├── docs/                       # 前端应用 & GitHub Pages 托管目录
│   ├── index.html              # 双模式主应用（ONNX Web + Supabase Realtime 社区）
│   ├── admin.html              # 管理员后台（审核/自动学习/识别记录/热维护/热切换）
│   ├── screenshots/            # GitHub README 功能实景截图
│   ├── data/                   # 植物百科 JSON
│   └── models/                 # efficientnet_b0_fp32.onnx (浏览器 WASM 版)
├── supabase/migrations/        # Supabase 社区建表、RLS 策略与 Realtime 迁移脚本
├── tests/                      # 70 条自动化回归测试 & Pl@ntNet 跨平台测试报告
├── colab/                      # Google Colab L4 GPU 一键拉数+训练+导出 Notebook
├── pipeline/                   # 数据采集、清洗、划分、训练与量化脚本
├── deploy/                     # Nginx + systemd 生产部署模板
├── results/                    # 实测指标 metrics_v5.json 与训练评估看板图
├── Dockerfile
├── docker-compose.yml
└── start.bat
```

---

## ⚠️ 免责声明
本平台输出的植物识别结论与百科内容**仅供科普与教学参考，请勿作为野外采食或入药依据**。

## 📄 开源协议
本项目代码采用 [MIT License](LICENSE) 开源；训练与评测图像来源于 iNaturalist 与 Pl@ntNet（GBIF）开放许可数据集。
