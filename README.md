# regsolid_fw v3.12 开发副本 · 海底采油树参数化场景

本副本只完成了静态阅读与实现。单元测试、G1–G7、STL 生成回读、STEP 实体、Java 编译、COMSOL batch 和 draw.io GUI 均为 **NOT_RUN**。未探测本机工具或许可证。随包自评不能作为本次或独立验收证据。

**仅用于外流场简化模型、布置和数值研究。严禁用于制造、压力设计或 API 认证。** 管线端面为实心外轮廓，未表达内孔、密封或承压结构。所有工程阈值均为软件建议，须由工程需求方确认。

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
