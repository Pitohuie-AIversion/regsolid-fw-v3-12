# 开发副本静态复核与文件清单

复核范围限于当前开发副本，未接触原始下载包。仅阅读源文件和资料、编辑文本、读取 XML 与 JSON 结构及计算文件摘要。未运行项目、导入模块、编译、执行测试或生成程序，未安装依赖或联网。没有目标机结果，也没有独立工程签认。

## 交付风险与实现依据

| 发现 | 当前可复查的证据 | 尚需目标机证实 |
| --- | --- | --- |
| 原验收脚本要求 batch 成功，但该层只有未运行与阻断路径。原台账将 G3–G5 排成 LBM、反演和场地 | [验收入口](../verify_acceptance_v3_12.py) 中 `_gate_3/4/5` 实为反演、C2、LBM。`run_gate_g7` 与 `summarize` 区分 Python 七关与外部三层。[取证实现](../src/regsolid_fw/target_evidence.py) 中 `run_external_checks` 在新目录启动目标机工具，`check_batch` 读取域 ID、网格数和 MPH | 工具版本、许可证、超时与失败路径、两种模式真实台账、日志及独立复开 |
| 默认 PLEM 到 ROI 距离约 25.74 m，旧中区半径 24 m 会把端面交给虚拟代理。整件最近距离也可能落在其他表面 | [场景](../src/regsolid_fw/scene_generator.py) 调整默认半径至 26 m。`_verify_compiled_pipeline_joints` 调用[五点双面探测](../src/regsolid_fw/port_audit.py)，保留面索引和位置。预留连接单独标记 | 测四端截面、斜向过渡、异径与错误口径、预算及实体壳数 |
| 单件流形无法证明共面拼接的分组 STL 合法。旧导出允许宽松模式留下失败几何 | [分组外表面](../src/regsolid_fw/assembly.py) 对见证面取局部轮廓差并重剖分，超过数值容差拒绝拼合。[场地导出](../src/regsolid_fw/field.py) 先暂存并回读，检查壳数与二流形 | 近重合坐标、微小三角形、GEOS 约束剖分、二进制精度与第三方网格查看器 |
| 交点或整体高度不足以刻画越界穿透和同一 XY 上的最小净空。缺失支承容易被掩盖 | [碰撞](../src/regsolid_fw/collision.py) 记录交段和区内外见证，`_compute_mesh_jumper_clearances` 分别测桥身和全管。[支承](../src/regsolid_fw/terrain.py) 对照离散海床和各支承中心 | 有限探针可能漏检，陡坡、埋深、连续地形与真实地基需另外核实 |
| STEP 脚本文本及 Java 类名检查无法证明尺寸正确或域选择有效 | [STEP](../src/regsolid_fw/backends/step_build123d.py) 比对实体数、体积、六端点及摘要。[Java](../src/regsolid_fw/backends/comsol_java.py) 输出命名域与实际域，场景模板在建网后保存 MPH | 验证 OCCT 裁剪、COMSOL 方法与属性、网格质量、峰值内存。求解另行评估 |

XML 静态清点见[流程图记录](flowchart_validation_report.md)。`configs/` 与 `validation/` 合计 18 份 JSON 可只读解析，未运行项目 schema。`tests/` 中按 `def test_` 文本清点为 133 个方法声明，其中新增五份测试文件共 43 个声明。该计数不能证明测试可发现或成功。

## 修改范围

以下对照副本原有 `SHA256SUMS` 列出摘要变化，前后各取 12 位定位。原清单是随包记录，未用于证明来源真实性。表外还新增本页并更新 [SHA256SUMS](../SHA256SUMS)，合计 44 个文件，其中 9 个新增。完整清单不收录摘要文件本身。

| 相对路径 | 操作 | 原清单前缀 | 本轮前缀 |
| --- | --- | --- | --- |
| `CHANGELOG.md` | 修改 | `8E02A4CEE47C` | `7C2D14956A3A` |
| `README.md` | 修改 | `5E20E1553A84` | `7E7870C5A017` |
| `configs/scenes/sloped_seabed_asymmetric_twin_jumper_scene.json` | 修改 | `07A9AF31ABA2` | `83C1592AFE02` |
| `configs/scenes/xmas_tree_cluster_scene.json` | 修改 | `2634C89BEAAD` | `0212DA3E43CD` |
| `diagrams/regsolid_v3_12_dev_flowchart.drawio` | 修改 | `25FCEF375E51` | `37092898B7ED` |
| `docs/compatibility_report.md` | 修改 | `40609C0FA642` | `193C3EA548C2` |
| `docs/engineering_limitations.md` | 修改 | `41727D51BD92` | `0F67D74D4758` |
| `docs/flowchart_validation_report.md` | 修改 | `C19DADFDD253` | `0ED1356A8797` |
| `docs/regression_matrix.md` | 修改 | `452496643453` | `C3BA5FA33AE0` |
| `docs/target_environment_validation.md` | 修改 | `44A44FCAB6C2` | `E4DCF9FAC9E9` |
| `scripts/generate_v3_12_demos_and_atlas.py` | 修改 | `5179B23CF0AA` | `1525CC16EC39` |
| `src/regsolid_fw/assembly.py` | 新增 | — | `75A010074D03` |
| `src/regsolid_fw/backends/comsol_java.py` | 修改 | `06762B7BB278` | `8464C7DA6313` |
| `src/regsolid_fw/backends/step_build123d.py` | 修改 | `0A566FC77A68` | `84E34EB6EC23` |
| `src/regsolid_fw/backends/stl_backend.py` | 修改 | `274265136560` | `0F758BD5F2A3` |
| `src/regsolid_fw/cli.py` | 修改 | `0C79CD84841F` | `A43FD85EC766` |
| `src/regsolid_fw/collision.py` | 修改 | `6C68F34BE49F` | `8FA6C7665DDA` |
| `src/regsolid_fw/components.py` | 修改 | `4DD4C8E4D11D` | `0230342F4852` |
| `src/regsolid_fw/field.py` | 修改 | `6E9422AD2B56` | `89122E2122C0` |
| `src/regsolid_fw/ir.py` | 修改 | `CF387F475345` | `221CC3AEC7ED` |
| `src/regsolid_fw/kernel_csg.py` | 修改 | `59481A9D85B9` | `C817FCBD5CF6` |
| `src/regsolid_fw/port_audit.py` | 新增 | — | `90F9CBB780F7` |
| `src/regsolid_fw/presets.py` | 修改 | `6BF02EC9DBBE` | `DC5C158DC3B5` |
| `src/regsolid_fw/registry.py` | 修改 | `F14BFD99D108` | `943D27DEBCD7` |
| `src/regsolid_fw/scene_generator.py` | 修改 | `084C20306785` | `073BFA188C5D` |
| `src/regsolid_fw/schema.py` | 修改 | `A752DCFA8DBD` | `01A16B8A8094` |
| `src/regsolid_fw/target_evidence.py` | 新增 | — | `8AB97BB43CCC` |
| `src/regsolid_fw/terrain.py` | 修改 | `CFD102941F43` | `CDA8433AC29F` |
| `tests/test_dev_acceptance.py` | 新增 | — | `68AA190F2A90` |
| `tests/test_dev_assembly.py` | 新增 | — | `CF49C8132AAF` |
| `tests/test_dev_backends.py` | 新增 | — | `6276CF3AC129` |
| `tests/test_dev_ports.py` | 新增 | — | `8224E663B618` |
| `tests/test_dev_spatial.py` | 新增 | — | `16064B516E31` |
| `tests/test_regsolid_framework.py` | 修改 | `8434F055ED71` | `958F37838E35` |
| `tests/test_subsea_scene_generator.py` | 修改 | `5183B245D156` | `BE4968E9D47C` |
| `tests/test_v3_12_codex_remediation.py` | 修改 | `B82D8B05D63E` | `C56E2F52F24C` |
| `validation/acceptance_ledger_v3_12.json` | 修改 | `33469EBACEE8` | `4F30A6674E6B` |
| `validation/backend_validation_matrix.json` | 修改 | `2D1D8EF67E88` | `C545663F1A2E` |
| `validation/execution_environment.json` | 修改 | `1784A8F601BA` | `A48FEEBFBF05` |
| `validation/geometry_audit_report.json` | 修改 | `F8C789D205D3` | `34D504DD6653` |
| `validation/test_results.txt` | 修改 | `E62227BB1C17` | `D900D3B80C2F` |
| `verify_acceptance_v3_12.py` | 修改 | `E128BF321215` | `9984663E06D0` |

所有运行项均为 **NOT_RUN**。[复测与取证步骤](target_environment_validation.md)须在授权后使用。所有工程阈值须由工程需求方确认。本外流场简化模型不可用于制造、压力设计或 API 认证。
