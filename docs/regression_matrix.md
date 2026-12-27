# 开发副本修复与回归矩阵

原矩阵把实现、自评和验证混在一起，并将 G3–G5 的职责、部分函数名及净空阈值写错。下表按现有代码重新定位。全部动态项目均为 **NOT_RUN**。测试列是计划核查位置，包含保留的旧功能和新增实现，不代表已经覆盖所有边界或取得独立证据。

`a01` 等编号指 `tests/test_v3_12_codex_remediation.py` 中的 `test_a01_*` 等方法。纯数字指 `test_regsolid_framework.py` 或 `test_subsea_scene_generator.py`。`dev_*` 指 `tests/test_dev_*.py`。源码相对 `src/regsolid_fw/`。

| 编号 | 静态核对与实现 | 复测入口及关键反例 |
| --- | --- | --- |
| P0-01 | `scene_generator._verify_compiled_pipeline_joints`、`port_audit.audit_port_mate` 测两侧指定端面，检查双向兼容、实际管束和虚拟端口 | c01–03、62、dev_ports。整机别处相触、法向反转、缺面或 LOD3 不得证明接合 |
| P0-02 | `verify_acceptance_v3_12.py` 聚合 G1–G7。`target_evidence.run_external_checks` 新增真实 batch 路径。旧分支无法产出完整模式所需的运行证据 | h01、dev_acceptance、逐关注入，实查无工具、超时、缺输出、错选区、旧证据及完整运行 |
| P0-03 | `field_gate_violations` 统一场地、场景、导出及 G6 基础检查。场景另加路由、接合及逐管净空 | f01、63、dev_spatial、G7 负例。检查诊断模式仍阻断，报告、预览和退出一致 |
| P1-01 | `terrain.py` 共用海床三角网和插值。`field.py` 记录修整前底面索引，复查最终网格、各支承和未舍入间隙 | d01、17、36、41、dev_spatial。查缺支承、跨坡及多孔埋入 |
| P1-02 | `kernel_csg.py` 保护旋转体及分带平面，`field.py` 输出地形放样刀具体 | b03、g01、dev_backends。核实薄特征和裁剪体，三后端离散不同 |
| P1-03 | `presets.py`、`components.py` 对齐 HXT、MANIFOLD、PLEM 法兰、别名与管汇支管。斜向管线按端面法向布置 | c01–02、dev_ports、dev_assembly。复核多别名复用、共面盖、异形端面 |
| P1-04 | `_compute_mesh_jumper_clearances` 按同一 XY 比对投影相交三角面。全管不得穿床，桥身另查海床和下方设备，端部豁免受限 | d02、33、36、dev_spatial。原陡坡场地作为穿床反例，另设抬高跨接管的候选正例 |
| P1-05 | `units.py` 处理显式长度、逆长度、角度及非有限值，核对 placement overrides | a01–03。逐项比对 m、cm、mm，默认 SI 值保持 |
| P1-06 | 显式阀、旧鼓包开关与水平圆柱分带见 `components.py`、`kernel_csg.py` | b01、dev_ports。对照轮廓，不沿用未验证的截面积误差声明 |
| P1-07 | `presets.py` 处理多管束和法兰开关，物理汇合端与主干管数分开核查 | b02、c02、dev_ports。斜接、不同高程、LOD2 和多管 |
| P1-08 | `collision.py` 横截交段与内部探针，授权区限制配对和空间范围 | e01–02、dev_spatial。平移方块、齐平接触、越过授权端面的穿透 |
| P1-09 | `validator.py` 最小特征代理。`backends/stl_backend.py`、`cli.py` 和 `field.py` 阻断无效导出。`assembly.py` 仅处理有见证的共面实心接合 | b04、f01、66、dev_assembly、dev_backends。核对失败时无本轮正式文件、二进制回读壳数和表面积 |
| P1-10 | `backends/comsol_java.py` 统一合法公开类名和动态密度，`field.py` 在几何完成后绑定命名域并检查实际施力域 | g02、66、dev_backends、dev_acceptance。真实编译、批处理与独立复开另验 |
| P1-11 | `backends/step_build123d.py` 共享 m→mm 转换和实体回读，`target_evidence.check_step` 交叉检查文件摘要、体积和尺度 | g01、dev_backends、dev_acceptance。实测四份 STEP，排查千倍误差 |
| P2-01 | `field.py` 16 单元、含海缆的 18 单元与场景工厂独立 | f02、17、G6 |
| P2-02 | 区分未指定场地与显式空列表 | f02，空列表应报错 |
| P2-03 | `cli.py` 地形覆盖保留 JSON 其余字段 | 49，复核非默认波幅和高程 |
| P2-04 | `BathymetryField.from_dict` 只转换显式量 | a01，复核省略项及平床默认 |
| P2-05 | `ir.ensure_unique_sanitized_stems` 拒绝同名或清洗后冲突 | f02，另查重复 ID |
| P2-06 | 场景、单件和场地文件清单保留相对路径，内存返回值供调用方使用 | f02、66、dev_backends，移动输出目录复查 |
| P2-07 | `importer.py` 处理长细 STL，输入可指定单位 | g03、G3、G7，人工核实长管及误分类 |
| P2-08 | `pyproject.toml` 要求 Shapely ≥2.1。共面重剖分需支持约束 Delaunay 的 GEOS | 23、45–46、dev_assembly，目标机核对版本和交叉轮廓 |
| CFD-07 | `cfd_harness.py` 床面反弹、偏航张量与质量漂移记录 | i01、G5。单独检查守恒和网格敏感性 |
| FLOW-09 | 原生 XML 四页区分场景检查、Python 七关与外部层 | i02、[图形人工复测](flowchart_validation_report.md) |

[详细命令、分层证据与退出码](target_environment_validation.md) · [工程限制与建议值](engineering_limitations.md)
