# PlantLens 跨平台测试记录（Pl@ntNet 真实样本评测）

- **测试时间**：2026-12-25 11:35:04
- **样本来源**：Pl@ntNet Observations（通过 GBIF 公开数据集 `7a3679ef-5582-4aaa-81f0-8c2545cafc81` 实时采集真实野外观测原图，与训练集 iNaturalist 完全跨平台隔离）
- **被测模型**：`EfficientNet-B0 (ONNX fp16, v5)` · 20 类植物 + 2 类负类 · 拒识阈值 `0.60`
- **数据写入**：已同步写入 PlantLens SQLite 识别历史表（`api/data/plantlens.db`，共新增 `70` 条记录）及 CSV 明细表（`tests/plantnet_test_records.csv`）

## 一、总体评测指标

| 指标项 | 实测结果 | 说明 |
| :--- | :---: | :--- |
| 采集样本总数 | **70 张** | 20 类目标植物 60 张 + 负类非目标植物 10 张 |
| 20 类严格识别通过率（未拒识且 Top-1 正确） | **33/60 (55.0%)** | 含阈值 0.60 拒识策略的端到端真实表现 |
| 20 类原始 Top-1 准确率（不含拒识） | **43/60 (71.7%)** | 模型最高概率候选命中率 |
| 20 类 Top-5 命中率 | **57/60 (95.0%)** | 正确答案进入前 5 候选比例 |
| 20 类触发保守拒识率 | **25/60 (41.7%)** | 置信度不足或触发负类拦截而转入「暂未识别」 |
| 非目标植物拒识拦截率（负类） | **9/10 (90.0%)** | 松树/橡树/芦荟/仙人掌/蕨类正确拦截比例 |
| 单张推理耗时（CPU） | **均值 83.35 ms / P95 103.90 ms** | 远优于课程设计 500 ms 目标 |

## 二、分物种测试表现（20 类）

| ID | 物种 | 样本数 | 严格通过 | Top-1 命中 | Top-5 命中 | 平均置信度 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 00 | 银杏 | 3 | 0/3 | 3/3 | 3/3 | 43.7% |
| 01 | 桂花 | 3 | 3/3 | 3/3 | 3/3 | 85.2% |
| 02 | 月季 | 3 | 0/3 | 0/3 | 2/3 | 40.9% |
| 03 | 荷花 | 3 | 2/3 | 2/3 | 3/3 | 68.9% |
| 04 | 向日葵 | 3 | 2/3 | 2/3 | 3/3 | 62.3% |
| 05 | 蒲公英 | 3 | 1/3 | 1/3 | 3/3 | 38.9% |
| 06 | 白车轴草 | 3 | 1/3 | 2/3 | 3/3 | 70.8% |
| 07 | 绣球 | 3 | 2/3 | 2/3 | 2/3 | 67.3% |
| 08 | 广玉兰 | 3 | 2/3 | 2/3 | 3/3 | 65.4% |
| 09 | 常春藤 | 3 | 3/3 | 3/3 | 3/3 | 90.1% |
| 10 | 樱花 | 3 | 3/3 | 3/3 | 3/3 | 81.5% |
| 11 | 山茶花 | 3 | 2/3 | 2/3 | 3/3 | 67.1% |
| 12 | 杜鹃 | 3 | 1/3 | 3/3 | 3/3 | 61.8% |
| 13 | 睡莲 | 3 | 1/3 | 1/3 | 3/3 | 35.3% |
| 14 | 郁金香 | 3 | 1/3 | 2/3 | 3/3 | 49.7% |
| 15 | 薰衣草 | 3 | 1/3 | 2/3 | 3/3 | 69.5% |
| 16 | 紫藤 | 3 | 2/3 | 2/3 | 2/3 | 78.9% |
| 17 | 牵牛花 | 3 | 2/3 | 3/3 | 3/3 | 61.0% |
| 18 | 三角梅 | 3 | 1/3 | 2/3 | 3/3 | 63.1% |
| 19 | 鸡爪槭 | 3 | 3/3 | 3/3 | 3/3 | 87.8% |

## 三、未通过 / 拒识样本明细（可用于人工审核纠错）

| 序号 | 真实物种 | 模型输出 | Top-1 候选 | 置信度 | 耗时(ms) | 判定原因 | Pl@ntNet 原图 |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| 1 | 银杏 | 暂未识别 | 银杏 | 57.5% | 76.5 | 最高植物类置信度 0.575 < 阈值 0.6 | [查看](https://bs.plantnet.org/image/o/083d14af1c979d830558c0db34fd3055521dec37) |
| 2 | 银杏 | 暂未识别 | 银杏 | 32.9% | 82.7 | 最高植物类置信度 0.329 < 阈值 0.6 | [查看](https://bs.plantnet.org/image/o/1d7709460ca34fa4a1e5f0d520e433e14d23440b) |
| 3 | 银杏 | 暂未识别 | 银杏 | 40.6% | 76.5 | 最高植物类置信度 0.406 < 阈值 0.6 | [查看](https://bs.plantnet.org/image/o/dc5cb5f79fae340495c86d1e3d7978b6527bfbc2) |
| 7 | 月季 | 暂未识别 | 山茶花 | 23.5% | 69.5 | 最高植物类置信度 0.235 < 阈值 0.6 | [查看](https://bs.plantnet.org/image/o/9a5f5c740052926c84a689d71318e133581fb4db) |
| 8 | 月季 | 暂未识别 | 非目标植物 | 55.2% | 82.8 | 负类占优（负类 0.57 ≥ 植物类 0.43），更像「非目标植物」 | [查看](https://bs.plantnet.org/image/o/77bbafe26aa75f8bbf3ecdde65059f8372586fdb) |
| 9 | 月季 | 暂未识别 | 山茶花 | 44.0% | 93.2 | 最高植物类置信度 0.440 < 阈值 0.6 | [查看](https://bs.plantnet.org/image/o/e59b6249107200cd9319e26c16f077f4a9dbe593) |
| 12 | 荷花 | 暂未识别 | 睡莲 | 35.6% | 77.8 | 最高植物类置信度 0.356 < 阈值 0.6 | [查看](https://bs.plantnet.org/image/o/3ebaac31a073cb048fc39de7f3b612ca16295b0e) |
| 13 | 向日葵 | 暂未识别 | 绣球 | 13.9% | 86.4 | 最高植物类置信度 0.139 < 阈值 0.6 | [查看](https://bs.plantnet.org/image/o/dad3a8fe740551e8b2295c5f662c676792075206) |
| 16 | 蒲公英 | 暂未识别 | 非目标植物 | 17.4% | 96.4 | 最高植物类置信度 0.174 < 阈值 0.6 | [查看](https://bs.plantnet.org/image/o/156010d1cc0636889ec6e2bed3d404e24f8a2c62) |
| 17 | 蒲公英 | 暂未识别 | 非目标植物 | 10.0% | 102.6 | 最高植物类置信度 0.100 < 阈值 0.6 | [查看](https://bs.plantnet.org/image/o/1c5b3c406981ab75d4345a1caa78267e13b9b9ee) |
| 19 | 白车轴草 | 暂未识别 | 白车轴草 | 52.1% | 83.1 | 最高植物类置信度 0.521 < 阈值 0.6 | [查看](https://bs.plantnet.org/image/o/f4efc7929e984b335c044c2b69d8c583c4625720) |
| 21 | 白车轴草 | 蒲公英 | 蒲公英 | 62.3% | 85.5 | 误判 | [查看](https://bs.plantnet.org/image/o/97c02a9505adf051317e2e443005cd80c2b24f94) |
| 22 | 绣球 | 暂未识别 | 月季 | 30.3% | 93.4 | 最高植物类置信度 0.303 < 阈值 0.6 | [查看](https://bs.plantnet.org/image/o/013681b80dc6ad6d3067c444cd69972acf089176) |
| 27 | 广玉兰 | 暂未识别 | 郁金香 | 20.4% | 71.8 | 最高植物类置信度 0.205 < 阈值 0.6 | [查看](https://bs.plantnet.org/image/o/037c0c0bbd96b2d9a0760760b6a81cab7bb477f3) |
| 36 | 山茶花 | 暂未识别 | 广玉兰 | 52.6% | 80.8 | 最高植物类置信度 0.527 < 阈值 0.6 | [查看](https://bs.plantnet.org/image/o/c0aa11858a3527c0681ffc984a9e33ce4c4f5807) |
| 37 | 杜鹃 | 暂未识别 | 杜鹃 | 43.6% | 76.1 | 最高植物类置信度 0.436 < 阈值 0.6 | [查看](https://bs.plantnet.org/image/o/2b49bb8e3a09f43e628030ac60493c7e48190c71) |
| 38 | 杜鹃 | 暂未识别 | 杜鹃 | 49.4% | 78.1 | 最高植物类置信度 0.494 < 阈值 0.6 | [查看](https://bs.plantnet.org/image/o/e13de92836626ad585ab4537342db1db59dc7524) |
| 41 | 睡莲 | 暂未识别 | 常春藤 | 26.6% | 76.8 | 最高植物类置信度 0.266 < 阈值 0.6 | [查看](https://bs.plantnet.org/image/o/a8d81b4bbfe1f570a428113e53f7f29a8ea9e3c9) |
| 42 | 睡莲 | 暂未识别 | 非目标植物 | 12.6% | 70.8 | 最高植物类置信度 0.126 < 阈值 0.6 | [查看](https://bs.plantnet.org/image/o/0c37d5624728f95f2f629cdc5246fd0e09342dc0) |
| 44 | 郁金香 | 暂未识别 | 郁金香 | 44.0% | 90.0 | 最高植物类置信度 0.440 < 阈值 0.6 | [查看](https://bs.plantnet.org/image/o/d847683d12a8e5dbe7b4de7046027f7b8f94a11b) |
| 45 | 郁金香 | 暂未识别 | 非目标植物 | 10.8% | 76.6 | 最高植物类置信度 0.108 < 阈值 0.6 | [查看](https://bs.plantnet.org/image/o/43343ddf4c003700410847054a2bbb1d7bcf2e70) |
| 46 | 薰衣草 | 暂未识别 | 非目标植物 | 64.5% | 72.9 | 负类占优（负类 0.66 ≥ 植物类 0.34），更像「非目标植物」 | [查看](https://bs.plantnet.org/image/o/a274a8bf81447eb54ab0bfccb42006dfc2973f38) |
| 48 | 薰衣草 | 暂未识别 | 薰衣草 | 44.4% | 80.5 | 最高植物类置信度 0.444 < 阈值 0.6 | [查看](https://bs.plantnet.org/image/o/abfa7c98198974481fa40f61fa7cca0ed27e0fa1) |
| 49 | 紫藤 | 桂花 | 桂花 | 70.5% | 73.3 | 误判 | [查看](https://bs.plantnet.org/image/o/c08ef180632c7d841948dff19f65be908997bd11) |
| 53 | 牵牛花 | 暂未识别 | 牵牛花 | 21.3% | 68.0 | 最高植物类置信度 0.213 < 阈值 0.6 | [查看](https://bs.plantnet.org/image/o/34f41c083aa16ad897e88b672b4c0163ff48cd87) |
| 55 | 三角梅 | 暂未识别 | 山茶花 | 55.8% | 79.1 | 最高植物类置信度 0.558 < 阈值 0.6 | [查看](https://bs.plantnet.org/image/o/6f43ae2630a127af16466d008cfe076c82841b76) |
| 56 | 三角梅 | 暂未识别 | 三角梅 | 46.4% | 77.6 | 最高植物类置信度 0.463 < 阈值 0.6 | [查看](https://bs.plantnet.org/image/o/5aee14ab530dac3001579f50cbd5b36e18bbebaf) |
| 65 | 非目标植物(橡树) | 银杏 | 银杏 | 78.8% | 93.0 | 误判 | [查看](https://bs.plantnet.org/image/o/ad389485828f1745ec9791f38035c43ab9871e52) |

## 四、完整逐条测试记录

| # | 类型 | 真实物种 | 系统输出 | 置信度 | 结果 | 耗时(ms) | 来源国家 | 原图链接 |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | 20类目标植物 | 银杏 | 暂未识别 | 57.5% | ⚠️ 拒识 | 76.5 | JP | [Pl@ntNet](https://bs.plantnet.org/image/o/083d14af1c979d830558c0db34fd3055521dec37) |
| 2 | 20类目标植物 | 银杏 | 暂未识别 | 32.9% | ⚠️ 拒识 | 82.7 | CN | [Pl@ntNet](https://bs.plantnet.org/image/o/1d7709460ca34fa4a1e5f0d520e433e14d23440b) |
| 3 | 20类目标植物 | 银杏 | 暂未识别 | 40.6% | ⚠️ 拒识 | 76.5 | CN | [Pl@ntNet](https://bs.plantnet.org/image/o/dc5cb5f79fae340495c86d1e3d7978b6527bfbc2) |
| 4 | 20类目标植物 | 桂花 | 桂花 | 83.7% | ✅ 通过 | 77.5 | IN | [Pl@ntNet](https://bs.plantnet.org/image/o/5c302bd3fac65de50f637b05399f50fce4c56d6a) |
| 5 | 20类目标植物 | 桂花 | 桂花 | 85.0% | ✅ 通过 | 86.4 | TW | [Pl@ntNet](https://bs.plantnet.org/image/o/42ec40aacc56b86b44cc69df166c58abb626ba38) |
| 6 | 20类目标植物 | 桂花 | 桂花 | 87.0% | ✅ 通过 | 68.9 | TH | [Pl@ntNet](https://bs.plantnet.org/image/o/e98bb4c02a7755e4adef1e71fd84a5e7bb6d20a8) |
| 7 | 20类目标植物 | 月季 | 暂未识别 | 23.5% | ⚠️ 拒识 | 69.5 | GR | [Pl@ntNet](https://bs.plantnet.org/image/o/9a5f5c740052926c84a689d71318e133581fb4db) |
| 8 | 20类目标植物 | 月季 | 暂未识别 | 55.2% | ⚠️ 拒识 | 82.8 | GR | [Pl@ntNet](https://bs.plantnet.org/image/o/77bbafe26aa75f8bbf3ecdde65059f8372586fdb) |
| 9 | 20类目标植物 | 月季 | 暂未识别 | 44.0% | ⚠️ 拒识 | 93.2 | GR | [Pl@ntNet](https://bs.plantnet.org/image/o/e59b6249107200cd9319e26c16f077f4a9dbe593) |
| 10 | 20类目标植物 | 荷花 | 荷花 | 94.4% | ✅ 通过 | 95.6 | IT | [Pl@ntNet](https://bs.plantnet.org/image/o/5b6e0f6ce34769cfe1cbadce1c0384acbcf1037d) |
| 11 | 20类目标植物 | 荷花 | 荷花 | 76.8% | ✅ 通过 | 78.3 | TH | [Pl@ntNet](https://bs.plantnet.org/image/o/3fc0c3c22289b2296cfe3941a1ea4aee66ba8fc5) |
| 12 | 20类目标植物 | 荷花 | 暂未识别 | 35.6% | ⚠️ 拒识 | 77.8 | IN | [Pl@ntNet](https://bs.plantnet.org/image/o/3ebaac31a073cb048fc39de7f3b612ca16295b0e) |
| 13 | 20类目标植物 | 向日葵 | 暂未识别 | 13.9% | ⚠️ 拒识 | 86.4 | FR | [Pl@ntNet](https://bs.plantnet.org/image/o/dad3a8fe740551e8b2295c5f662c676792075206) |
| 14 | 20类目标植物 | 向日葵 | 向日葵 | 79.7% | ✅ 通过 | 83.1 | CL | [Pl@ntNet](https://bs.plantnet.org/image/o/14f9f608799226e7043131adb21f7bbe029dd6e4) |
| 15 | 20类目标植物 | 向日葵 | 向日葵 | 93.3% | ✅ 通过 | 93.0 | US | [Pl@ntNet](https://bs.plantnet.org/image/o/c9fa4c1c79e4c6776230d50cb4594249b499e080) |
| 16 | 20类目标植物 | 蒲公英 | 暂未识别 | 17.4% | ⚠️ 拒识 | 96.4 | SE | [Pl@ntNet](https://bs.plantnet.org/image/o/156010d1cc0636889ec6e2bed3d404e24f8a2c62) |
| 17 | 20类目标植物 | 蒲公英 | 暂未识别 | 10.0% | ⚠️ 拒识 | 102.6 | SE | [Pl@ntNet](https://bs.plantnet.org/image/o/1c5b3c406981ab75d4345a1caa78267e13b9b9ee) |
| 18 | 20类目标植物 | 蒲公英 | 蒲公英 | 89.2% | ✅ 通过 | 85.7 | SE | [Pl@ntNet](https://bs.plantnet.org/image/o/e5c20607ee716e2c8065f548a7c4066e0113cf19) |
| 19 | 20类目标植物 | 白车轴草 | 暂未识别 | 52.1% | ⚠️ 拒识 | 83.1 | FR | [Pl@ntNet](https://bs.plantnet.org/image/o/f4efc7929e984b335c044c2b69d8c583c4625720) |
| 20 | 20类目标植物 | 白车轴草 | 白车轴草 | 98.0% | ✅ 通过 | 81.0 | FR | [Pl@ntNet](https://bs.plantnet.org/image/o/6408a733c82d4134b4a13f691dbf7829b8853e61) |
| 21 | 20类目标植物 | 白车轴草 | 蒲公英 | 62.3% | ❌ 误判 | 85.5 | CO | [Pl@ntNet](https://bs.plantnet.org/image/o/97c02a9505adf051317e2e443005cd80c2b24f94) |
| 22 | 20类目标植物 | 绣球 | 暂未识别 | 30.3% | ⚠️ 拒识 | 93.4 | NZ | [Pl@ntNet](https://bs.plantnet.org/image/o/013681b80dc6ad6d3067c444cd69972acf089176) |
| 23 | 20类目标植物 | 绣球 | 绣球 | 89.4% | ✅ 通过 | 84.6 | PT | [Pl@ntNet](https://bs.plantnet.org/image/o/250e8c249e21d02dafe5143201b97dbbcc9db5b1) |
| 24 | 20类目标植物 | 绣球 | 绣球 | 82.2% | ✅ 通过 | 103.9 | PT | [Pl@ntNet](https://bs.plantnet.org/image/o/d461cfb609507de43b03dabf99f3e0c920d73d5d) |
| 25 | 20类目标植物 | 广玉兰 | 广玉兰 | 93.8% | ✅ 通过 | 76.1 | US | [Pl@ntNet](https://bs.plantnet.org/image/o/a80b97bf41e952a5b647b8283ac99e5a3a89d162) |
| 26 | 20类目标植物 | 广玉兰 | 广玉兰 | 81.8% | ✅ 通过 | 82.0 | US | [Pl@ntNet](https://bs.plantnet.org/image/o/017c6a5895b18b2dcb43724e4d6cb3bb8f6be8de) |
| 27 | 20类目标植物 | 广玉兰 | 暂未识别 | 20.4% | ⚠️ 拒识 | 71.8 | US | [Pl@ntNet](https://bs.plantnet.org/image/o/037c0c0bbd96b2d9a0760760b6a81cab7bb477f3) |
| 28 | 20类目标植物 | 常春藤 | 常春藤 | 77.3% | ✅ 通过 | 82.4 | DE | [Pl@ntNet](https://bs.plantnet.org/image/o/14c68a2b2436d254fadd2bdf69983307ee57d2b4) |
| 29 | 20类目标植物 | 常春藤 | 常春藤 | 95.4% | ✅ 通过 | 69.6 | NL | [Pl@ntNet](https://bs.plantnet.org/image/o/4f60e45a2a77f3ce182a853e568df1a31aa269b5) |
| 30 | 20类目标植物 | 常春藤 | 常春藤 | 97.7% | ✅ 通过 | 72.8 | FR | [Pl@ntNet](https://bs.plantnet.org/image/o/b2e563a53c30115b02c687aeb0f0b78ba5cd5b69) |
| 31 | 20类目标植物 | 樱花 | 樱花 | 83.5% | ✅ 通过 | 98.2 | KR | [Pl@ntNet](https://bs.plantnet.org/image/o/16562568dad7f30da088fd2ad2c795451772f32c) |
| 32 | 20类目标植物 | 樱花 | 樱花 | 81.1% | ✅ 通过 | 117.3 | JP | [Pl@ntNet](https://bs.plantnet.org/image/o/48454033832f425fdb09c04cd37248a102a8418d) |
| 33 | 20类目标植物 | 樱花 | 樱花 | 79.8% | ✅ 通过 | 112.1 | US | [Pl@ntNet](https://bs.plantnet.org/image/o/aee6bcc1b145cfa414eb0269a3c5c8e33a787fbe) |
| 34 | 20类目标植物 | 山茶花 | 山茶花 | 62.3% | ✅ 通过 | 109.7 | JP | [Pl@ntNet](https://bs.plantnet.org/image/o/1459f97bc214fa98bd32ae64143a77b98acd47bb) |
| 35 | 20类目标植物 | 山茶花 | 山茶花 | 86.4% | ✅ 通过 | 74.1 | KR | [Pl@ntNet](https://bs.plantnet.org/image/o/44abeda2883f4e4d93ce99f4c63d0f60c7ddfc0d) |
| 36 | 20类目标植物 | 山茶花 | 暂未识别 | 52.6% | ⚠️ 拒识 | 80.8 | JP | [Pl@ntNet](https://bs.plantnet.org/image/o/c0aa11858a3527c0681ffc984a9e33ce4c4f5807) |
| 37 | 20类目标植物 | 杜鹃 | 暂未识别 | 43.6% | ⚠️ 拒识 | 76.1 | TW | [Pl@ntNet](https://bs.plantnet.org/image/o/2b49bb8e3a09f43e628030ac60493c7e48190c71) |
| 38 | 20类目标植物 | 杜鹃 | 暂未识别 | 49.4% | ⚠️ 拒识 | 78.1 | CN | [Pl@ntNet](https://bs.plantnet.org/image/o/e13de92836626ad585ab4537342db1db59dc7524) |
| 39 | 20类目标植物 | 杜鹃 | 杜鹃 | 92.5% | ✅ 通过 | 70.3 | KR | [Pl@ntNet](https://bs.plantnet.org/image/o/939c68e21705484eabde101268320f6026afb627) |
| 40 | 20类目标植物 | 睡莲 | 睡莲 | 66.8% | ✅ 通过 | 76.1 | ES | [Pl@ntNet](https://bs.plantnet.org/image/o/0a133ef1dbdd5565c0d298848af1a60691f8d186) |
| 41 | 20类目标植物 | 睡莲 | 暂未识别 | 26.6% | ⚠️ 拒识 | 76.8 | CL | [Pl@ntNet](https://bs.plantnet.org/image/o/a8d81b4bbfe1f570a428113e53f7f29a8ea9e3c9) |
| 42 | 20类目标植物 | 睡莲 | 暂未识别 | 12.6% | ⚠️ 拒识 | 70.8 | FR | [Pl@ntNet](https://bs.plantnet.org/image/o/0c37d5624728f95f2f629cdc5246fd0e09342dc0) |
| 43 | 20类目标植物 | 郁金香 | 郁金香 | 94.4% | ✅ 通过 | 71.4 | FR | [Pl@ntNet](https://bs.plantnet.org/image/o/6c610c509bb5b27d3864894365f25e9840fbf34a) |
| 44 | 20类目标植物 | 郁金香 | 暂未识别 | 44.0% | ⚠️ 拒识 | 90.0 | IT | [Pl@ntNet](https://bs.plantnet.org/image/o/d847683d12a8e5dbe7b4de7046027f7b8f94a11b) |
| 45 | 20类目标植物 | 郁金香 | 暂未识别 | 10.8% | ⚠️ 拒识 | 76.6 | FR | [Pl@ntNet](https://bs.plantnet.org/image/o/43343ddf4c003700410847054a2bbb1d7bcf2e70) |
| 46 | 20类目标植物 | 薰衣草 | 暂未识别 | 64.5% | ⚠️ 拒识 | 72.9 | ES | [Pl@ntNet](https://bs.plantnet.org/image/o/a274a8bf81447eb54ab0bfccb42006dfc2973f38) |
| 47 | 20类目标植物 | 薰衣草 | 薰衣草 | 99.5% | ✅ 通过 | 79.8 | IN | [Pl@ntNet](https://bs.plantnet.org/image/o/0175f9850858885d4a1e1c62436a2963458cc9b4) |
| 48 | 20类目标植物 | 薰衣草 | 暂未识别 | 44.4% | ⚠️ 拒识 | 80.5 | FR | [Pl@ntNet](https://bs.plantnet.org/image/o/abfa7c98198974481fa40f61fa7cca0ed27e0fa1) |
| 49 | 20类目标植物 | 紫藤 | 桂花 | 70.5% | ❌ 误判 | 73.3 | UZ | [Pl@ntNet](https://bs.plantnet.org/image/o/c08ef180632c7d841948dff19f65be908997bd11) |
| 50 | 20类目标植物 | 紫藤 | 紫藤 | 75.2% | ✅ 通过 | 71.1 | FR | [Pl@ntNet](https://bs.plantnet.org/image/o/4633fdf02ff22ca36c2466852b07f7bec223d91d) |
| 51 | 20类目标植物 | 紫藤 | 紫藤 | 90.9% | ✅ 通过 | 78.3 | FR | [Pl@ntNet](https://bs.plantnet.org/image/o/41b1ebebd997dddc2962fc44a18787730956bf1d) |
| 52 | 20类目标植物 | 牵牛花 | 牵牛花 | 72.3% | ✅ 通过 | 77.7 | AR | [Pl@ntNet](https://bs.plantnet.org/image/o/7e343410a1eddf8191d20be563484af4a329a5ee) |
| 53 | 20类目标植物 | 牵牛花 | 暂未识别 | 21.3% | ⚠️ 拒识 | 68.0 | ZA | [Pl@ntNet](https://bs.plantnet.org/image/o/34f41c083aa16ad897e88b672b4c0163ff48cd87) |
| 54 | 20类目标植物 | 牵牛花 | 牵牛花 | 89.5% | ✅ 通过 | 78.3 | ZA | [Pl@ntNet](https://bs.plantnet.org/image/o/88b48122b45b5f0e4bfe3eeb27b1166b33408347) |
| 55 | 20类目标植物 | 三角梅 | 暂未识别 | 55.8% | ⚠️ 拒识 | 79.1 | BR | [Pl@ntNet](https://bs.plantnet.org/image/o/6f43ae2630a127af16466d008cfe076c82841b76) |
| 56 | 20类目标植物 | 三角梅 | 暂未识别 | 46.4% | ⚠️ 拒识 | 77.6 | BR | [Pl@ntNet](https://bs.plantnet.org/image/o/5aee14ab530dac3001579f50cbd5b36e18bbebaf) |
| 57 | 20类目标植物 | 三角梅 | 三角梅 | 87.2% | ✅ 通过 | 77.0 | BR | [Pl@ntNet](https://bs.plantnet.org/image/o/82ac7b01de4cbd41f0fdcba9839697df82f9af20) |
| 58 | 20类目标植物 | 鸡爪槭 | 鸡爪槭 | 80.8% | ✅ 通过 | 84.6 | JP | [Pl@ntNet](https://bs.plantnet.org/image/o/7c792e9d1c10ed97936f743ae170e33ec25981b0) |
| 59 | 20类目标植物 | 鸡爪槭 | 鸡爪槭 | 87.3% | ✅ 通过 | 89.4 | US | [Pl@ntNet](https://bs.plantnet.org/image/o/ca56ae95bf29ca1feaae63ee7a9f587cc11987c0) |
| 60 | 20类目标植物 | 鸡爪槭 | 鸡爪槭 | 95.4% | ✅ 通过 | 92.2 | JP | [Pl@ntNet](https://bs.plantnet.org/image/o/25cbf2e3d436f7544b8abda71bd84a25c37c7d58) |
| 61 | 负类(非目标植物) | 非目标植物(仙人掌) | 暂未识别 | 64.5% | ✅ 通过 | 91.9 | ZA | [Pl@ntNet](https://bs.plantnet.org/image/o/e4b921e99b76734390bae8970c69921838a67e32) |
| 62 | 负类(非目标植物) | 非目标植物(仙人掌) | 暂未识别 | 54.8% | ✅ 通过 | 86.2 | FR | [Pl@ntNet](https://bs.plantnet.org/image/o/348f17c8f484cda978721bedde0b7ab751155c29) |
| 63 | 负类(非目标植物) | 非目标植物(松树) | 暂未识别 | 43.8% | ✅ 通过 | 79.1 | CH | [Pl@ntNet](https://bs.plantnet.org/image/o/79d22849b52187d218274a2ebac39110b40c794c) |
| 64 | 负类(非目标植物) | 非目标植物(松树) | 暂未识别 | 20.4% | ✅ 通过 | 95.6 | FR | [Pl@ntNet](https://bs.plantnet.org/image/o/ca490cb1b601d15852d9b4bcfca9a60f2b9251e9) |
| 65 | 负类(非目标植物) | 非目标植物(橡树) | 银杏 | 78.8% | ❌ 误判 | 93.0 | IT | [Pl@ntNet](https://bs.plantnet.org/image/o/ad389485828f1745ec9791f38035c43ab9871e52) |
| 66 | 负类(非目标植物) | 非目标植物(橡树) | 暂未识别 | 28.4% | ✅ 通过 | 97.3 | GB | [Pl@ntNet](https://bs.plantnet.org/image/o/ec358a5b19559abcbd062380cdd98490559b04b3) |
| 67 | 负类(非目标植物) | 非目标植物(芦荟) | 暂未识别 | 89.9% | ✅ 通过 | 82.3 | ES | [Pl@ntNet](https://bs.plantnet.org/image/o/81e2bad481e669e4cedefe218476f1df21b93b45) |
| 68 | 负类(非目标植物) | 非目标植物(芦荟) | 暂未识别 | 21.2% | ✅ 通过 | 86.2 | MA | [Pl@ntNet](https://bs.plantnet.org/image/o/c749eeb044eefe0325befd0bcae5d52b4b1800e4) |
| 69 | 负类(非目标植物) | 非目标植物(蕨类) | 暂未识别 | 13.6% | ✅ 通过 | 86.4 | ES | [Pl@ntNet](https://bs.plantnet.org/image/o/fb98bb40347ac45ebea4a86404646b0af4d42eb8) |
| 70 | 负类(非目标植物) | 非目标植物(蕨类) | 暂未识别 | 60.6% | ✅ 通过 | 79.2 | ES | [Pl@ntNet](https://bs.plantnet.org/image/o/4dda611c9ecc0ffd50ee8d7ff7e2f6b7cdc78877) |
