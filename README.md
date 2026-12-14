# HS2 FaceLab & BodyLab

![Game](https://img.shields.io/badge/Game-Honey%20Select%202-ff69b4)
![Plugin](https://img.shields.io/badge/BepInEx-5.4.21%2B-blue)
![Python](https://img.shields.io/badge/Python-3.10%2B-informational)
![Inference](https://img.shields.io/badge/Inference-CPU%20(ONNX%20%2B%20MediaPipe)-success)
![Version](https://img.shields.io/badge/Version-v3.1-brightgreen)

> **开发初衷**：深受 FDE 单图捏脸思路的启发，但原工具已长期停更，既缺少游戏内实机预览与对比，眼神、发型、贴图和身材也仍需大量手动精修——于是做了这套能直接在 HS2 编辑器里边看边调的实机闭环工具。

**HS2 FaceLab & BodyLab** 是一套面向 **Honey Select 2（HS2）** 的实机闭环捏人工具（桌面端 + CLI + BepInEx 插件）：直接驱动游戏内女性角色编辑器进行 Render-to-Photo 迭代，从单张正脸照片完成骨相、眼神、本机发型与头包脸比例、眉毛及亚光分区 UV 贴图的自动化还原；并支持在不改动已调好脸部数据与贴图的前提下，融合身材照片与目标身高（厘米）导出完整人物卡。

---

> [!IMPORTANT]
> ## ⚠️ 免责声明（Disclaimer）
>
> 1. **合法合规与肖像授权**：本工具仅限用于**个人单机角色创作、游戏研究与技术学习交流**。使用真实人像照片生成角色前，请务必确认已取得照片权利人合法授权；严禁将本工具或生成结果用于未经授权的他人肖像滥用、虚假信息传播、恶意伪造或其他任何违法违规用途。因使用本工具产生的一切法律风险与后果由使用者自行承担，开发者不承担任何连带责任。
> 2. **纯本地离线运行与开源边界**：所有图像处理、人脸特征提取与角色卡读写均在本地离线完成，**不会上传任何照片或角色卡**。本仓库**仅包含**源码、标定差分矩阵与文档；不包含 Honey Select 2 游戏本体文件、第三方插件 DLL、ONNX 模型权重、本机发型缓存 `models/hair_db.json` 或任何个人照片与人物卡文件。
> 3. **适用范围与效果预期（请务必阅读）**：
>    - **仅支持 HS2 女性角色卡（`sex = 1`）**；男性角色及部分修改幅度过大的第三方自定义头模可能无法完整适配（推荐使用官方 `headId = 1` 写实模板）。
>    - **照片质量要求**：请使用光线均匀、自然睁眼、表情平稳、正对镜头、尽量无厚重刘海/墨镜/手部遮挡的清晰单人正面照，且**人脸区域建议占整张照片面积 1/4 以上**；侧脸、仰俯大角度、严重模糊或过度美颜照片会明显降低还原精度。
>    - **无法保证 100% 像素级克隆**：受限于游戏 3D 拓扑、材质光照与发型库覆盖度，自动生成主要作为高相似起点与交互优选参考；如需更高神似度，请配合桌面端「九宫格挑脸 / 分部位锁定 / 专项微调」或进入游戏编辑器人工收尾。
> 4. **备份建议**：程序会在内部项目副本中操作，不会直接覆盖原卡；但仍建议在运行前自行保存编辑器中尚未导出的修改，并定期备份 `<HS2>/UserData/chara/female` 目录。

---

## ✨ 核心特性

### FaceLab V3.1（脸部还原工作流）
- **40 维骨相 + ABMX 闭环拟合**：以 FDE 205 维回归作为初值，结合 MediaPipe 40 维归一化几何与 `ArcFace_R50 + SFace` 双模型身份嵌入，在游戏实机镜头下进行信任盒正则化闭环优化（保留经典 9 宫格多选组合与“只调此处”局部精修）。
- **抗过曝闭环校准（Exposure Guard）**：自动校准 `skinColor` 与低油光肤质材质（`skinGloss <= 0.16`），防止编辑器强光下面部高光溢出与发白断层，同时校验颈部 ΔE 与泪沟色差守卫（`guardrail_accept`）。
- **写实眼神专项（Stage A）**：提取原照虹膜色板、瞳孔占比与角膜高光角位置，生成 `EyeUnder` 通道打包虹膜纹理；联合优选 `hlId` / `pupilW` / `whiteShadowScale` / 睫毛，并通过 `eyesstate` 校验眨眼（`100%/50%/0%`）与左右视线自然度。
- **本机全发型库检索与头包脸比例（Stage B）**：一次性实拍扫描本机 `300/301/302` 全部前/后/侧发及 Sideloader 发型（自动剔除缺图/穿模与重复项），按连续额前遮挡密度、眉区可见度与颈侧散发连通度匹配发型，协同调整 `headscale`（`cf_J_Head` 比例）、发色与发丝光泽/前后发束位移。
- **眉毛解耦与亚光分区 UV（Stage C）**：Harmony 前缀精确拦截 `KoiSkinOverlayX` 高光通道（`createCustomTex[1]`），`FaceUv` 投影基于实机 `SkinnedMeshRenderer.BakeMesh` 自动对齐 468 点三角剖分变形，支持 `EyebrowUnder` 解耦、额头刘海投影清除，以及 5 轮乘法亮度闭环与分区域透明度权重（皮肤 / 眼周 / 唇部 / 去阴影 / 眉毛）。
- **交互对比与阶段管控**：支持鼠标**悬停半脸滑帘对比**（1:1 瞳距对齐 + 全脸/眼部/鼻唇同步放大）、`0° / ±25° / +58°` 多角度预览切换，以及阶段开关、断点保存、回退重来。

### BodyLab（保头换身材 & 统一合并）
- **保留全部脸部与外观成果**：原样保留原卡（或 V3 导出卡）的 59 项面部滑块、眉毛参数、30 维面部 ABMX、`headscale`、`Hair` 组合及 `FaceOver / EyeUnder / EyebrowUnder` 贴图数据。
- **身高精确求解与身形闭环**：根据正面（及可选侧面）全身照分割轮廓拟合 29 项身体滑块及可选腿长/脊柱/肩宽 ABMX，并精确锁定目标身高（厘米）。
- **独立与一体双入口**：既可单独导入已有角色卡修改身材（`bodylab.py` / `body_fit.py`），也可直接在 FaceLab V3 内一键「身材融合导出 (BodyLab)」。

---

## 📦 环境要求与安装

### 1. 游戏端前置插件（Honey Select 2）

请确保 `<HS2>` 目录已正确安装以下插件生态组件：

| 组件 | 说明与用途 | 参考版本 |
| --- | --- | --- |
| **BepInEx** | Unity 插件宿主加载器 | `5.4.21+` |
| **HS2API (`IllusionModdingAPI`)** | 编辑器状态与 `ChaControl` 控制接口 | `1.35+` |
| **HS2ABMX (`KKABMX`)** | 脸部/身体骨骼扩展与 `headscale` 支撑 | `5.0.5+` |
| **HS2_OverlayMods (`KoiSkinOverlayX`)** | `FaceOver / EyeUnder / EyebrowUnder` UV 通道注入 | `6.1.1.0` |
| **Extended Save (`BepisPlugins`)** | `KKEx` 扩展数据读写与持久化保存 | `19.1+` |

#### 编译并安装本仓库插件
在同级目录存在 `HoneySelect 2` 游戏目录的前提下运行 [build.ps1](build.ps1)：
```powershell
powershell -ExecutionPolicy Bypass -File .\build.ps1
```
编译生成 `build/HS2.FaceLab.dll` 后，将其复制到 `<HS2>\BepInEx\Plugins\HS2.FaceLab.dll`。

### 2. Python 环境与外部模型权重

建议使用 **Python 3.10+** 安装依赖：
```bash
pip install PyQt5 opencv-contrib-python mediapipe numpy scipy pillow msgpack psutil
```

本仓库不包含第三方模型权重，需在本地自行准备以下文件：
1. **FDE ONNX 模型与统计表**：放入上层或对应路径，供 [engine/fde.py](engine/fde.py) 读取（`model.onnx`、`statistical_face_data.json`、`statistical_bone_data.json`、`parameter_flags.json`）。
2. **本地 CPU 人脸识别权重**（放入 `models/` 目录）：
   - `models/face_recognition_sface_2021dec.onnx`（OpenCV SFace）
   - `models/w600k_r50.onnx`（InsightFace ArcFace ResNet50）
3. **本机发型库初始化（首次使用 V3 发型匹配前运行一次）**：
   ```bash
   python -X utf8 tools/build_hair_db.py
   ```
   将在本地生成 `models/hair_db.json`（已被 `.gitignore` 忽略）。

---

## 🚀 使用指南

> **运行前准备**：可先启动 HS2 并停留在标题界面；也可以直接点击生成，程序将连接插件或以窗口模式自动拉起女性编辑器。**运行期间请勿手动点击游戏内编辑器界面**。

### 桌面端启动
```bash
# 人像脸部还原 + V3 全套精调 + 身材融合工作台
python -X utf8 facelab.py

# 独立身材拟合工作台（仅改身材、完整保头）
python -X utf8 bodylab.py
```

### 方式 A：一键 V3 全自动出卡（推荐）
1. 左侧点击 **「选择照片」**，导入单人正脸照（默认模板为官方 `head1_base` 写实底卡，可点「模板」切换自备模板）。
2. 点击 **「一键 V3 全自动」**，程序按序自动完成：`骨相基准 → 眼神专调 → 头型与本机发型 → 眉毛专调 → 分区减龄贴图`。
3. 生成结束后，开启顶部 **「悬停半脸对比」** 并移动光标对比左照右模（可用顶部下拉框切换 `全脸 / 眼部 / 鼻唇` 同步放大，或点「多角度预拍」查看 `0° / ±25° / +58°` 轮廓）。
4. 单选最满意的一张，点击右下角 **「满意并导出」**；如需继续拟合全身比例，点击左侧 **「身材融合导出 (BodyLab)」** 输入身高即可输出统一卡。

### 方式 B：九宫格交互挑脸与分部位锁定
1. 点击 **「生成新项目」**（或勾选「照片仅供对照，从模板开始」从现有卡起步）生成 9 张候选。
2. **分部位锁定（针对“某一部位已经像了，如何保留”）**：
   - 在九宫格选中**最像的一张**作为首选（可再点其它候选做参数混合）。
   - 若某个部位已经满意，滚动左栏到 **「下一轮锁定首选五官」**，勾选对应复选框（共 6 项：**`脸型`、`下巴`、`眼睛`、`眉毛`、`鼻子`、`嘴唇`**）后再点 **「生成下一轮」** 或 **「都不像」**。
   - **重要提示**：`脸型`（颧骨/面宽/两颊）与 `下巴`（下巴长度/尖窄/弧线）是**分开锁定**的；如果整体脸廓已满意，建议**同时勾选 `脸型` 和 `下巴`**（注意至少保留一个部位不勾选）。
   - **单部位微调快捷方式**：若只需调整某一个具体部位，**单选**首选卡后直接在右下角下拉框选 `眉眼联调 / 眼睑 / 虹膜 / 眉毛 / 鼻子 / 嘴唇`，点击 **「只调此处」**，程序会自动锁死其余所有部位。
3. **V3 专项手动收尾**：骨相定型后，确认左栏 **「锁定骨相」** 已勾选，可按需依次点击 **「眼神专调 / 头型发型 / 眉毛专调 / 分区贴图」**（支持调整下方 `皮肤 / 眼周 / 唇部 / 去阴影` 滑块，不满意可点 **「回退 V3 阶段」**）。

### 导入游戏使用
导出完成后点击对比页打开导出目录，将最终生成的人物卡 **`face_xxxxx.png`**（或身材融合后的 **`unified_body_xxxxx.png`**）复制到 `<HS2>/UserData/chara/female/` 即可在游戏内加载使用。  
*注：同目录带 `_reload` 后缀的文件仅为重载核验截图，不是人物卡。*

### 命令行 CLI
```bash
# V3 全自动生成（纯 3D Card A + 分区 UV Card B + 多角度实拍）
python -X utf8 face_auto.py --photo path/to/portrait.png

# V3 脸部 + BodyLab 统一合并导出（需配合全身照与目标身高 cm）
python -X utf8 face_auto.py --photo path/to/portrait.png --body-photo path/to/body.png --height 165.0

# 使用 V2 经典闭环流程
python -X utf8 face_auto.py --photo path/to/portrait.png --v2

# 独立对已有女性角色卡按照片+身高重构身材（默认锁定头身比严格保头）
python -X utf8 body_fit.py --card path/to/card.png --photo path/to/body.png --height 165.0 --abmx
```

---

## 🗂️ 目录结构

```text
HS2-FaceLab/
├─ plugin/                  # C# BepInEx 插件源码（FaceLab / Appearance / Body / Overlay / Render / Extras）
├─ engine/                  # 核心引擎（fde / face_v2 / face_overlay / eye_studio / hair_head / brow_studio / body_fit 等）
├─ tools/                   # HS2 通信客户端、二进制卡片读写、白名单/发型库扫描与端到端验证脚本
├─ models/                  # 本地标定矩阵（*.npz）与写实素材白名单（*.onnx 与 hair_db.json 已忽略）
├─ docs/                    # 交接文档、滑块说明与开发验证日志
├─ facelab.py / bodylab.py  # PyQt5 桌面端主程序入口
├─ face_auto.py / body_fit.py # 命令行自动化入口
└─ build.ps1                # 游戏插件（HS2.FaceLab.dll）本地编译脚本
```

---

## 🔧 常见问题与卸载

- **显存与硬件**：所有计算机视觉与人脸识别均运行于 CPU；实机在 RTX 3060 Laptop 6GB 环境下连接游戏运行时总显存约 `2.6 – 3.5 GiB`。
- **中断恢复**：V3 进度实时保存至项目目录 `v3_state.json`，桌面端启动时自动恢复上次项目，亦可点击「打开项目」加载 `project.json` 或回退到任意已完成的阶段/历史轮次。
- **彻底卸载**：关闭游戏后删除 `<HS2>\BepInEx\Plugins\HS2.FaceLab.dll` 即可，不会残留修改游戏本体文件或原始角色卡。

---

## 🙏 站在巨人的肩膀上（致谢与上游项目）

本项目的完成离不开以下优秀的开源项目、学术模型与 Honey Select 2 插件生态贡献者们的无私成果：

### 1. 人脸参数初始回归与统计规范
- **[ChasonJiang/Facial-Data-Extractor (FDE)](https://github.com/ChasonJiang/Facial-Data-Extractor)**（MIT）  
  提供单图到 HS2 的 205 维面部滑块 + 30 维 ABMX 骨骼 ONNX 回归模型（`model.onnx`）、归一化统计表（`statistical_face_data.json` / `statistical_bone_data.json` / `parameter_flags.json`）及 Crop 规范。本项目在 [engine/fde.py](engine/fde.py) 与 [engine/vision.py](engine/vision.py) 中仅依据其公开接口独立实现 CPU 侧 OpenCV DNN 推理，并在其初值上构建实机 Render-to-Photo 闭环优化（不分发其二进制或权重）。

### 2. Honey Select 2 插件生态与底层框架
- **[BepInEx/BepInEx](https://github.com/BepInEx/BepInEx)**（LGPL-2.1，v5.4.21） — Unity 插件宿主框架，支撑 `HS2.FaceLab.dll` 运行。
- **[pardeike/Harmony (HarmonyLib)](https://github.com/pardeike/Harmony)**（MIT） — 运行时 IL Patch 框架，用于 [plugin/Overlay.cs](plugin/Overlay.cs) 精准隔离 `KoiSkinOverlayX.Hooks.OverlayBlit` 高光通道，消除贴图油光与泛灰。
- **[IllusionMods/IllusionModdingAPI (HS2API / KKAPI)](https://github.com/IllusionMods/IllusionModdingAPI)**（LGPL-3.0，v1.35） — 提供 `MakerAPI` 编辑器接口与 `ChaControl` 控制能力。
- **[ManlyMarco/KKABMX (HS2ABMX)](https://github.com/ManlyMarco/KKABMX)**（GPL-3.0，v5.0.5） — 提供 `BoneController` 面部/身体骨骼修饰器及 `cf_J_Head` 头型比例缩放。
- **[IllusionMods/KK_Plugins — KoiSkinOverlayX (`HS2_OverlayMods`)](https://github.com/IllusionMods/KK_Plugins)**（GPL-3.0，v6.1.1.0） — 提供 `KoiSkinOverlayController` 多通道 UV 贴图注入接口（`FaceOver / FaceUnder / EyeUnder / EyebrowUnder` 等）。
- **[IllusionMods/BepisPlugins (`ExtensibleSaveFormat` / `Sideloader`)](https://github.com/IllusionMods/BepisPlugins)**（GPL-3.0，Extended Save 19.1） — 提供 `KKEx` 扩展块卡片持久化存储与 Sideloader 发型兼容性。
- **[jbevain/cecil (Mono.Cecil)](https://github.com/jbevain/cecil)**（MIT） — 游戏程序集只读审计，用于精确定位 `ChaControl`、`BlinkCtrl`、`OverlayBlit` 与 `ChaShader.PupilTex`。

### 3. 计算机视觉与本地 CPU 身份识别
- **[Google MediaPipe (`google-ai-edge/mediapipe`)](https://github.com/google-ai-edge/mediapipe)**（Apache-2.0） — 提供 478 点 Face Mesh（含虹膜中心与轮廓）及 Pose / Selfie Segmentation，用于几何比例测量、UV 三角剖分对齐、毛发遮挡分析与身材提取。
- **[InsightFace (`deepinsight/insightface`) — ArcFace ResNet50 (`w600k_r50.onnx`)](https://github.com/deepinsight/insightface)** — 提供 512 维身份嵌入（双模型权重 `0.60` 及低清超分身份门控 `>= 0.90`）；权重需自行下载，未随仓库分发。
- **[OpenCV (`opencv/opencv`) & OpenCV Zoo SFace (`opencv/opencv_zoo`)](https://github.com/opencv/opencv_zoo)**（Apache-2.0 / MIT） — 承担 CPU DNN 推理、LAB 色彩匹配、Sobel 局部梯度评估及 `FaceRecognizerSF`（权重 `0.40`）。

### 4. Python 桌面与基础科学计算库
- **PyQt5**（桌面 UI 与悬停半脸对比组件）、**NumPy & SciPy**（闭环正则化拟合）、**Pillow**（图像与卡片合成）、**msgpack-python**（人物卡二进制区块解析）、**psutil**（进程与显存读取）。
