# HS2 FaceLab (V3.1) & BodyLab

从单张正脸人像照片出发，直接在 **Honey Select 2（HS2）** 实机编辑器内进行**多阶段闭环写真度拟合**的桌面与 CLI 工具套件——包含骨相与 ABMX 骨骼拟合、写实 `EyeUnder` 虹膜/高光匹配、本机全发型库检索与 `headscale` 头包脸比例优化、眉毛解耦、抗过曝分区亚光 UV 烘培、悬停半脸对比界面，以及保头换身材的 **BodyLab** 统一合并导出。

## 站在巨人的肩膀上（致谢与上游项目）

本项目的实现深度依赖以下开源项目、模型与 Honey Select 2 插件生态，特此致谢并列出各自在本仓库中的实际作用：

### 1. 人脸参数初始回归与统计规范
- **[ChasonJiang/Facial-Data-Extractor (FDE)](https://github.com/ChasonJiang/Facial-Data-Extractor)**（MIT）  
  提供单图到 HS2 的 205 维面部滑块 + 30 维 ABMX 骨骼 ONNX 回归模型（`model.onnx`）、归一化统计表（`statistical_face_data.json` / `statistical_bone_data.json` / `parameter_flags.json`）与面部裁剪规范。本项目在 [engine/fde.py](engine/fde.py) 与 [engine/vision.py](engine/vision.py) 中仅依据其公开接口独立实现 CPU 侧 OpenCV DNN 推理，并在其初值基础上构建实机 Render-to-Photo 闭环优化（不分发其二进制或权重）。

### 2. Honey Select 2 插件生态与底层框架
- **[BepInEx/BepInEx](https://github.com/BepInEx/BepInEx)**（LGPL-2.1，v5.4.21）  
  Unity 插件注入与宿主框架，使插件 `HS2.FaceLab.dll` 得以在 `HoneySelect2.exe` 内挂载并响应编辑与拍照指令。
- **[pardeike/Harmony (HarmonyLib)](https://github.com/pardeike/Harmony)**（MIT）  
  运行时 IL Patch 框架，用于 [plugin/Overlay.cs](plugin/Overlay.cs) 精准拦截 `KoiSkinOverlayX.Hooks.OverlayBlit`，将叠加贴图从高光通道 `createCustomTex[1]`（`SkinCreateDetailTex`）隔离，消除塑料油光与 `FaceUnder` 泛灰问题。
- **[IllusionMods/IllusionModdingAPI (HS2API / KKAPI)](https://github.com/IllusionMods/IllusionModdingAPI)**（LGPL-3.0，v1.35）  
  提供 `KKAPI.Maker.MakerAPI` 编辑器状态监听与 `ChaControl` 角色生命周期接口。
- **[ManlyMarco/KKABMX (HS2ABMX)](https://github.com/ManlyMarco/KKABMX)**（GPL-3.0，v5.0.5）  
  提供 `BoneController` 面部/身体骨骼修改器及 `cf_J_Head` 头型比例缩放（`headscale`）。
- **[IllusionMods/KK_Plugins — KoiSkinOverlayX (`HS2_OverlayMods`)](https://github.com/IllusionMods/KK_Plugins)**（GPL-3.0，v6.1.1.0）  
  提供 `KoiSkinOverlayController` 多通道 UV 贴图注入接口（`FaceOver`、`FaceUnder`、`EyeUnder`、`EyeOver`、`EyebrowUnder`、`EyelineUnder`）。
- **[IllusionMods/BepisPlugins (`ExtensibleSaveFormat` / `Sideloader`)](https://github.com/IllusionMods/BepisPlugins)**（GPL-3.0，Extended Save 19.1）  
  支撑 `KKEx` 人物卡扩展数据持久化（保存 ABMX 与自定义 UV 贴图）及 Sideloader 发型目录兼容。
- **[jbevain/cecil (Mono.Cecil)](https://github.com/jbevain/cecil)**（MIT）  
  游戏程序集与插件 IL 只读审计工具，用于核验 `ChaControl`、`BlinkCtrl`、`OverlayBlit` 及 `ChaShader.PupilTex` 的实际材质/控制路径。

### 3. 计算机视觉与本地 CPU 身份识别模型
- **[Google MediaPipe (`google-ai-edge/mediapipe`)](https://github.com/google-ai-edge/mediapipe)**（Apache-2.0）  
  提供 478 点 Face Mesh（含虹膜中心与轮廓）以及 Pose / Selfie Segmentation，支撑 40 维人脸比例几何特征、BakeMesh 三角剖分 UV 对齐、头发与眉毛遮挡分割，以及 BodyLab 身材比例提取。
- **[InsightFace (`deepinsight/insightface`) — ArcFace ResNet50 (`w600k_r50.onnx`)](https://github.com/deepinsight/insightface)**  
  提供 512 维人脸身份特征嵌入（双引擎融合中权重 `0.60`，并用于低清放大 `ArcFace >= 0.90` 身份门控）；模型权重需本地自行准备，未随仓库分发。
- **[OpenCV (`opencv/opencv`) & OpenCV Zoo SFace (`opencv/opencv_zoo`)](https://github.com/opencv/opencv_zoo)**（Apache-2.0 / MIT）  
  负责全流程 CPU ONNX/DNN 推理、LAB 色彩迁移、Sobel 五官局部梯度相似度以及 `FaceRecognizerSF`（`face_recognition_sface_2021dec.onnx`，双引擎融合权重 `0.40`）。

### 4. Python 桌面与数据处理基础库
- **PyQt5**（桌面工作台、九宫格与悬停半脸滑帘对比 UI）、**NumPy & SciPy**（正则化最小二乘与渲染闭环优化）、**Pillow**（图像/人物卡合成与视觉对比图生成）、**msgpack-python**（HS2 人物卡二进制区块解析）、**psutil**（进程与显存监控）。

## 开源边界与隐私说明

- 本仓库**仅包含**自研 Python 引擎、C# BepInEx 插件源码、标定差分矩阵与文档。
- 游戏本体文件、第三方插件 DLL、ONNX 模型权重、本地发型扫描缓存 `models/hair_db.json`、个人照片与任何人物卡 PNG 均已通过 `.gitignore` 排除，不会提交到 GitHub。

---

# HS2 FaceLab · 本机使用指南

## 第一次使用

1. 双击 `Z:\01-illustarotor\HS2-FaceLab\FaceLab.exe`。可以先开 HS2，停在标题画面。若游戏尚未运行，生成时会自动以窗口模式启动并进入女性编辑器。开始前请另存自己尚未保存的编辑，避免插件数据丢失。
2. 点「选择照片」，用一张清晰、自然睁眼、正对镜头、无遮挡的单人照片。默认采用官方示例 02 的副本。点「模板」可换成自己的 HS2 女性卡或 FDE 卡。请只加载可信卡片。
3. 点「生成新项目」。等待九张游戏实拍预览。生成时保持游戏运行，不要切换场景或同时操作编辑器。若看不到左侧底部控件，请滚动左栏。
4. 先点最像的一张，继续点选可以组合，再点一次取消选中。点「生成下一轮」围绕首选变化。想保留某部位，先勾选对应锁定项，至少留一个区域可调。ABMX 微调默认关闭，可用于收尾。
5. 「都不像」扩大搜索，保留上一轮最佳。「上一轮」按分支返回，历史下拉框可以切换到其他已完成轮次。通过「打开项目」选择项目目录中的 project.json 续作。
6. 只选一张，点「满意并导出」。程序另存 PNG、切回模板、重新加载导出卡、读回参数并重拍。如果核验通过，会显示对比页。每次导出独立保存。
7. 从对比页打开导出目录。文件名为 face_ 加编号的 PNG 是人物卡，同名带 _reload 的 PNG 只是重载截图。将人物卡复制到 HS2 的 UserData\chara\female 中即可在游戏内选择。应用不会改写你的原卡。
8. 若有同一照片的既有 FDE 卡，可用「添加 FDE 对照卡」在同一相机下重拍对比。没有现成卡时，「FDE 基础参数」只代表模型前 54 项的初始结果。对比页可记录哪张更像、哪些区域需要改进。评价保存在本地，不会自动训练模型。

## 工作方式和限制

- 应用使用本机 A:\Anaconda 的 Python、PyQt5、OpenCV 和项目 vendor 内的 MediaPipe。FDE 模型直接从原目录读取，CPU 推理。游戏插件位于 HoneySelect 2\BepInEx\Plugins\HS2.FaceLab.dll。当前启动器针对这台机器，不是独立安装包。
- 默认模板做过双向滑块标定。自选模板没有匹配标定时只用 FDE 初值和人工优选。检测失败时可另选照片，或勾选「照片仅供对照」从已有卡开始，此时不会自动拟合照片。正面照片无法确定完整侧面轮廓。
- 锁定会保留本轮首选对应的参数，并用渲染后的关键点比例检查联动。头发、光影和表情可能影响判断。ABMX 仅微调六个面部骨骼的横向缩放，未覆盖所有第三方头模及外观插件。
- 应用不上传照片。工作目录 workspace\projects 存放照片副本、候选预览、参数及人物卡。workspace 中另有编辑器备份、渲染中间图及日志。Z 盘的访问权限和同步设置由本机决定。
- 生成中可取消，等待角色恢复完成。若中途强制关闭游戏或程序，重新启动后可打开上次已完成项目。最近一次运行前的备份为 workspace\backup_编号.png，带 _preview 的文件只是截图。未验证的失败结果不要作为成卡使用。
- 如需移除，请先关闭游戏，只移除自研的 HS2.FaceLab.dll。项目内 backup 保存开发前配置，不要将旧配置批量覆盖到后来自行调整过的游戏。
## 正脸眉眼拟合

新建非手动项目默认测量正脸眉眼并复拍验证。选中一张后，可从底部下拉框选择「眉眼联调」「眼睑」「虹膜」「眉毛」，再点击「只调此处」。勾选「放大眼部」对照，两侧都使用原图局部。鼠标停在候选上可查看参数和拟合误差。越小表示对应关键点越接近，不能代表真人相似度。
- 眼睑包含内外眼角、眼裂长度、开口和上下睑轮廓。双眼皮褶线的真实宽度和被刘海盖住的眉毛不能精确复原。
- 虹膜专调改变垂直位置与尺寸，保持眼睑不动。无独立横向滑块，联调中通过眼部旋转间接调整。每组虹膜需要重新加载卡片，耗时较长。
- 眉毛匹配眉头、眉峰、眉尾和眉眼间距，使用原眉型贴图的布局、缩放和倾斜。照片只用于测量，不直接替换皮肤纹理。
- 新副本 BrowEye-5021fcd 的历史第 04 至 07 项依次为眉眼联调、眉毛、眼睑、虹膜。第 07 项的 02 号为视线拟合预选。取舍由本人判断。

## v2 写实工作流、闭环贴图与悬停半脸对比

- 默认模板已切换为亚光写实底卡 `head1_base.png`（`headId=1`、`skinId=14`、`detailId=0`、`skinGloss=0.16`），首轮生成同步执行 40 维骨相闭环、写实素材快速协同搜索、`ArcFace_R50 + SFace` 3D 身份深度优化（需本地 `models/face_recognition_sface_2021dec.onnx` 与 `models/w600k_r50.onnx`）、闭环吸色与眉位拟合。
- 顶部勾选「悬停半脸对比」（默认开启）后，将鼠标移至九宫格任意候选图或「重载对比」右侧渲染图上，即可显示 1:1 瞳距对齐的左照片/右模型对比，横向移动光标可自由滑动分割线查看五官与轮廓偏差，候选标签与提示同步显示综合身份相似度（ArcFace + SFace）。
- 骨相确认后可单选一张按需运行底部按钮：「妆容优选」（写实白名单组合）、「深度精修」（42 滑块 + 8 ABMX 骨骼 + 5 眉位参数 + 写实素材全量深搜）、「贴图融合」（Harmony 隔离高光通道 + 闭环 LAB 去高光 UV 自适应烘培，支持 `FaceUnder` 底层与 `FaceOver` 无眉/含眉精融）。
- CLI 一键全流程（含纯 3D Card A、闭环贴图 Card B、`0°/±25°/+58°` 多视角实拍检查 `multi_angle_check.png` 与半脸对齐图 `half_split_check.png`）入口为 `face_auto.py`；保头换身材工具入口为 `BodyLab.exe` / `body_fit.py`。

## v3 全自动人像工作流、专项精调与 BodyLab 融合

- **一键 V3 全自动**：桌面端点击「一键 V3 全自动」或命令行运行 `python -X utf8 face_auto.py --photo <照片>`（默认走 V3；保留 `--v2` 兼容 V2 旧流程），按阶段依次执行：锁骨相基准 → 眼神专调（`EyeUnder` 通道虹膜纹理 + 亮度/高光/瞳孔尺寸与 `eyesstate` 眨眼视线校验）→ 本机发型库（`models/hair_db.json`，过滤 Sideloader 失效重复后检索 300/301/302 唯一可用发型）+ `headscale`（`cf_J_Head` 头身比例）与刘海/鬓角位置匹配 → 眉毛解耦（独立 `EyebrowUnder` 通道或自然眉型优选）→ 分区减龄贴图（排除眉毛区域、额头刘海投影清除、泪沟/鼻翼/嘴角提亮、颈部肤色 ΔE 自动衔接）。
- **专项面板与阶段回退**：左侧面板支持按阶段开关与「回退 V3 阶段」（状态自动保存于 `v3_state.json`，启动时自动恢复上次项目）；支持独立调节「皮肤 / 眼周 / 唇部 / 去阴影」滑块并点击「眼神专调 / 头型发型 / 眉毛专调 / 分区贴图」生成九宫格继续挑脸。
- **同步放大与多视角预览**：顶部下拉框支持「全脸 / 眼部 / 鼻唇」与参考照/悬停滑帘同步局部放大；点击「多角度预拍」可在 `0° 正脸 / +25° 右侧 / -25° 左侧 / +58° 大侧` 之间切换查看立体轮廓。
- **BodyLab 统一合并导出**：点击「身材融合导出 (BodyLab)」（或 CLI 传 `--body-photo <全身照> --height <身高cm>`），可在严格保留 V3 脸部滑块、ABMX、头型缩放、`EyeUnder` / `FaceOver` 贴图及统一肤色的前提下融合目标身材比例，导出完整单张人物卡。

