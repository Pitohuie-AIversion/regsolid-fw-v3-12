<h1 align="center">海底采油树参数化场景生成器</h1>

<p align="center">
  <strong>regsolid_fw v3.12</strong> &nbsp;·&nbsp; 面向外流场研究的设备建模、管线装配与几何校核
</p>

<p align="center">
  <a href="https://github.com/Pitohuie-AIversion/regsolid-fw-v3-12/raw/refs/heads/main/diagrams/subsea_tree_method.png"><strong>下载高清 PNG</strong></a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="https://github.com/Pitohuie-AIversion/regsolid-fw-v3-12/raw/refs/heads/main/diagrams/subsea_tree_method.drawio"><strong>下载可编辑 draw.io</strong></a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="#论文配图">矢量图与黑白版</a>
</p>

<p align="center">
  <a href="https://github.com/Pitohuie-AIversion/regsolid-fw-v3-12/raw/refs/heads/main/diagrams/subsea_tree_method.png">
    <img src="diagrams/subsea_tree_method.png" width="660" alt="设备参数、海床地形与管线布置经预处理、分级建模和场景装配后，依次检查场景约束与网格拓扑。任一检查失败则返回修正，两项均满足后输出 STL 网格、STEP 生成脚本与 COMSOL Java 源码。">
  </a>
</p>

<p align="center">
  <strong>图 1　海底采油树参数化场景生成与校核流程</strong><br>
  <em>Fig. 1. Workflow for parametric generation and geometric verification of subsea Christmas tree scenes.</em>
</p>

## 论文配图

| 图件 | 彩色排版 | 黑白印刷 |
| --- | :---: | :---: |
| **高清 PNG** · 3780 × 4067 px，600 dpi | [下载彩色 PNG](https://github.com/Pitohuie-AIversion/regsolid-fw-v3-12/raw/refs/heads/main/diagrams/subsea_tree_method.png) | [下载黑白 PNG](https://github.com/Pitohuie-AIversion/regsolid-fw-v3-12/raw/refs/heads/main/diagrams/subsea_tree_method_mono.png) |
| **矢量 SVG** · 适合缩放与排版 | [下载彩色 SVG](https://github.com/Pitohuie-AIversion/regsolid-fw-v3-12/raw/refs/heads/main/diagrams/subsea_tree_method.svg) | [下载黑白 SVG](https://github.com/Pitohuie-AIversion/regsolid-fw-v3-12/raw/refs/heads/main/diagrams/subsea_tree_method_mono.svg) |

**[下载论文流程图源文件（.drawio）](https://github.com/Pitohuie-AIversion/regsolid-fw-v3-12/raw/refs/heads/main/diagrams/subsea_tree_method.drawio)**　内含「彩色排版」和「黑白印刷」两个页签，可分别编辑文字、图形与连线。

若浏览器直接显示原图，可右键另存为。完整开发流程另见[四页开发流程图](diagrams/regsolid_v3_12_dev_flowchart.drawio)。

## 适用范围与验证状态

> **仅用于外流场简化模型、布置和数值研究。严禁用于制造、压力设计或 API 认证。**
>
> 管线端面为实心外轮廓，未表达内孔、密封或承压结构。所有工程阈值均为软件建议，须由工程需求方确认。

图 1 展示方法流程。当前开发副本仅完成静态阅读与实现，单元测试、G1–G7、STL 生成回读、STEP 实体、Java 编译、COMSOL batch 和 draw.io GUI 验证均为 **NOT_RUN**。未探测目标机工具或许可证。随包自评不能作为独立验收证据。

## 场景与接口

- 入口为 `SubseaSceneSpec.from_json_file` 和 `SubseaTreeSceneGenerator`。先调用 `build_and_validate(strict=False)` 读 `violations`、单位审计、管线两端见证和净空，再用 `export_bundle` 重新构建并审计。命令行保留 `list-assets`、`build`、`build-scene`、`build-field`、`sweep`、`import-cad`。
- 坐标为 ENU。JSON 长度支持 m、cm、mm，内部用 m，角度用度，Forchheimer 系数用 1/m。STL 本身无单位，本项目按 m 输出。STEP 生成脚本显式转换为 OCCT 的 mm，COMSOL 用 m。
- `configs/scenes/xmas_tree_cluster_scene.json` 含 7 件设备及 2 条管线，和 18 单元场地基准分开。场景工厂的中区半径为 26 m，使 PLEM 保留实体法兰并留下 LOD3 海缆保护堤。坡床示例的中区半径为 29 m，管汇转为 −45°。两例均待实测。
- `physical_mate` 需双方有实体端面。检查端口种类、方向、口径、管束数和两侧网格的五点局部见证。LOD3 代理无法证明实体连接。`reserved_layout` 只表示预留，默认阻断，显式允许后仍标为 `RESERVED`。
- 单件、场地和场景校验失败均不得发布本次正式几何。`--no-strict` 可返回诊断，失败仍退出 2。诊断保存在 `_diagnostics_failed/`，早期参数或程序错误可能仅有错误日志。每次使用空目录，失败不清理上次文件。场景分组 STL 在指定共面接合处去除内部端盖，逐件文件保留原端面。分组和逐件暂存后回读二流形与壳数。
- `scene_audit_report.json` 列出相对路径、`pipeline_connections`、`jumper_clearance_details`、`stl_readback` 和预算。生成的 `build_whole_field_step.py` 与 `BuildSubseaSceneCOMSOL.java` 仍须在目标机执行。`BuildWholeFieldCOMSOL.java` 保留给既有集成。

## 如何判读验收

目标机应具备 `pyproject.toml` 声明的 Python 环境。图谱和预览另需 matplotlib，完整模式另需 build123d、OCCT、COMSOL 编译与批处理环境及授权。请按[目标机复测步骤](docs/target_environment_validation.md)分别保存测试日志、台账和独立复核意见。

| 入口 | 退出 0 的含义 | 本轮记录 |
| --- | --- | --- |
| `python -m unittest discover -s tests -v` | 此次发现的测试成功，另查跳过项及发现数量 | NOT_RUN |
| `python verify_acceptance_v3_12.py --out validation_python` | Python 七关成功，全项仍为 NOT_RUN | NOT_RUN |
| `python verify_acceptance_v3_12.py --out validation_target --require-full` | 七关及 STEP、Java 编译、COMSOL 建模和网格均有本次成功证据 | NOT_RUN |

`all_7_gates_passed` 与 `python_7_gates_passed` 只描述 Python 层。完整自动化几何验收还须 `completed=true`、`execution_mode=REQUIRE_FULL`、无故障注入及 `full_target_engineering_acceptance_status=PASS`。台账保存在指定输出目录的 `run-*/acceptance_ledger_v3_12.json`。根目录同名文件为最近写入的快照。禁止用 `validation/` 中的说明模板判定放行。

[本轮静态证据与修改清单](docs/static_review.md) · [原生四页 draw.io](diagrams/regsolid_v3_12_dev_flowchart.drawio) · [流程图静态记录](docs/flowchart_validation_report.md) · [修复与回归矩阵](docs/regression_matrix.md) · [工程边界](docs/engineering_limitations.md) · [兼容说明](docs/compatibility_report.md)
