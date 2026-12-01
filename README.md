# MaterialLoop

MaterialLoop 是面向两套公开 T33 双组分蛋白质骨架的本地设计 Agent。原生 Windows 工作台将设计任务、三维结构、候选和日志放在同一窗口。用户可以直接浏览结构，也可以启动新的本地计算。

![MaterialLoop Studio 原生桌面工作台](studio/media/atlas.png)

## Windows 快速开始

1. 在 [Releases](https://github.com/jingxingwang4-droid/MaterialLoop/releases/latest) 下载 `MaterialLoop-Studio-Windows-x64.zip`，完整解压，双击 `MaterialLoop Studio.exe`。首次即可用组合、丝带、表面或球棍浏览内置结构。[三维切换演示](studio/media/transitions.mp4)
2. 点击「新建设计」，选择 T33-16.1 或 T33-17.1。CPU 模式生成序列。GPU 模式支持 Agent、规则反馈和固定策略，也会预测结构。
3. 首次点击「开始设计」时，可以选择「下载并准备」或指向已有的完整 `engine` 文件夹。CPU 模式仅获取序列设计所需依赖；完整 GPU 模式还会从官方来源下载 Boltz-2 和 ProtoCycle-7B 权重。初次准备需要联网，准备完成后可以离线计算。
4. 在「Agent → 工作台任务」查看每轮决策和进度。通过「查看本次候选」打开预测结构，「导出设计包」保存两条链的 FASTA、评分和已生成的 mmCIF。

三维图谱可用鼠标左键旋转、右键平移、滚轮缩放。数字键 1–4 切换结构表示。GPU 计算需要支持 CUDA 12.8 的 NVIDIA 驱动；CPU 序列设计与三维浏览可以独立使用。工作结果默认保存在 `%LOCALAPPDATA%\MaterialLoop Studio\workspace`。

## 程序结构

| 模块 | 作用 |
| --- | --- |
| [Agent 控制器](engine/src/materialloop/controller.py) | 组织设计轮次，读取上一轮状态，调用序列生成、结构预测与评价工具，并保存候选及决策轨迹。 |
| [动作与回退](engine/src/materialloop/policies.py) | 校验工具请求、可编辑残基和温度。无效请求按规则处理。 |
| [本地模型适配](engine/src/materialloop/) | 接入 ProtoCycle-7B、ProteinMPNN 和 Boltz-2。[权重来源与 SHA-256](engine/model-files.json) |
| [桌面工作台](studio/native_studio.py) | 原生 Qt 窗口、OpenGL 结构画布、任务和导出。 |
| [示例图谱](studio/gallery/) | 两套可交互的公开骨架、三个晶体参考，以及供界面浏览的示例任务和预测坐标。 |

## 从源码启动

在 Windows x64、Python 3.11 环境中，从仓库根目录运行：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r studio\requirements.txt
.\.venv\Scripts\python.exe studio\native_studio.py
```

源码模式默认读取 `studio/gallery`。如已有 Windows 发行包，可以用 `--engine "D:\MaterialLoop Studio\engine"` 指定其计算引擎，也可以在设计窗口里选择。发行包预置独立 Python，无需系统 Python 或 WSL。桌面 EXE 可用 `studio/release_tools/build_gui.py` 构建，程序包由 [Windows 打包脚本](tools/package_windows.py) 生成。

公开 T33 坐标来自 [Zenodo](https://doi.org/10.5281/zenodo.8278877)，晶体参考来自 RCSB PDB。第三方引擎与图标的许可文本随程序提供。[许可文本](licenses/)
