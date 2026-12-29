# 水下采油树知识库

[中文图谱](../subsea_scene_atlas_zh.md) · [本地交互版](../subsea_scene_atlas_zh.html) · [PDF 图册](../subsea_scene_atlas_zh.pdf) · [返回项目](../../README.md)

以 **SCN-015 水下生产簇** 为例。先在工况矩阵中看研究问题，再用索引里的模块编号找到井口、采油树、跨接管与管汇。进入具体几何快照后，才能判断场内设备是否真的有连线。七井双管汇有一条 TRUNK，六井示例仅有树到管汇的跨接管。

## 数据入口

| 文件 | 主键 | 用途 |
| --- | --- | --- |
| [模块目录](../../configs/production_tree_module_catalog.csv) | MOD-001 至 MOD-025 | 功能、概念端口、候选输入与输出。L0 至 L6 表示环境、完井、井口与树、井组、集输、控制、作业与保障 |
| [工况矩阵](../../configs/production_tree_scenario_matrix.csv) | SCN-001 至 SCN-024 | 陆地、平台和水下工况的研究计划、候选边界与风险。P0、P1 表示规划优先级 |
| [知识索引](atlas.json) | version、reviewed_on | 术语、系统路径、布局、项目、来源、几何覆盖状态与配置引用 |
| [集群快照](cluster_snapshots.json) | 相对于仓库根目录的配置路径 | 从已构建的几何审计中摘录位置、连接、计数及文件摘要 |
| [发布记录](publication.json) | 相对于仓库根目录的文件路径 | 一组图册与其输入文件的 SHA-256。文本将 CRLF 归一为 LF，二进制保持原样 |

CSV 的 comsol_model_family 在模块表用逗号分隔，在工况表用 + 分隔。M0 至 M6 的研究范围见索引 families。两张表是研究规划，不会作为 build-cluster 输入，也不证明存在可求解模型。模型族编号与设备名称分属不同字段。

## 查询与校验

在仓库根目录使用 Python 3.10 或以上版本。以下命令只用标准库，离线运行，无需原始构建目录。

~~~bash
python scripts/scene_knowledge.py
python scripts/scene_knowledge.py --find SCN-015
python scripts/scene_knowledge.py --find MOD-015
python scripts/scene_knowledge.py --find F-EAST
python scripts/build_scene_atlas.py
python -m unittest discover -s tests -p test_scene_knowledge.py -v
~~~

查询结果是 JSON 数组。模块附带关联工况，工况附带模块和已关联的几何配置，集群配置附带快照。交互版请在本地浏览器打开，保留相邻的 images 目录。点击“井位与连接”可切换集群，按线路种类筛选，再点选设备或用下拉框查看坐标、转角和相邻节点。

### 字段约定

- modules 下的 asset 表示有对应几何示例，proxy 表示局部外形或连接代理，concept 表示仅作概念说明。configs 列出可查的配置或配方。任何状态均不证明功能、压力等级或内流道。
- scenario_modules 记录工况与相关模块间的多对多关系。examples 将几何配置关联到布局和研究工况，scene_configs 单列旧版场景输入。negative 为 true 的故障用例预期被阻断。
- networks 描述典型功能路径，layouts 描述空间组织。projects 的 fact 为公开项目口径，modeling 为本库建模建议。refs 指向 sources。校验脚本检查来源编号与 URL 结构，资料内容和有效性仍须人工复核。
- 快照 units 中每个设备按 **[类型, x, y, z, 绕 Z 转角]** 排列，位置用米，角度用度。z 表示模型落座基准。每个 routes 条目按 **[线路编号, 类别, 端点一, 端点二]** 排列。端点顺序不规定流向。四井镜像场景 I-N、I-S 在场界截断，第二端为 null。
- paths_xyz_m 以线路编号为键，保存原始中心线的三维折点序列，单位为米。首尾与 routes 的端点顺序一致。俯视图展示 XY 投影，省略弯头圆角与高差。同一根管上竖直段的投影可能重合。
- step_solids 含海床。ports_checked 只统计连接设备的端点。checked_route_pairs 是线路两两组合数。required_route_clearance_m 是配置要求，不能当作实测距离。route_route_contacts 记录管线间接触。
- config_sha256、recipe_sha256 绑定配置及毫米配方，文本行尾归一为 LF。step_sha256 对应提取时的 STEP 字节，包含导出信息。重复建模的文件摘要可能不同，不能据此判断几何等效。

## 更新流程

1. 修改模块或工况时保留已有编号，新增记录分配新编号。同步修改索引及来源，更新 version 和 reviewed_on。旧版架构草稿和参数扫描计划不作为本索引的编号依据。
2. 如修改几何配置、树配方或建模代码，用对应代码重新构建所有受影响的场景。新增集群时，在 examples 登记配置路径、布局与工况。以下以十一井为例，每次选尚不存在的构建目录。

~~~bash
python -m pip install -e ".[occ]"
python -m regsolid_fw.cli build-cluster --config configs/regularized/cluster_relief.json --out dist/review-relief
python scripts/snapshot_cluster.py --config configs/regularized/cluster_relief.json --bundle dist/review-relief
python -m unittest discover -s tests -p test_cluster.py -k knowledge_snapshots -v
~~~

提取脚本核对配置、树原语、线路折点与端面位置、审计记录及 STEP 和逐件 STL 的哈希。它更新指定条目，不运行求解器。最后一条测试用当前布线代码重新计算全部快照的设备位姿、连接关系和三维折点，无需导出实体。若更换展示模型，应按[渲染说明](../../configs/regularized/README.md#多井场景)重新渲染并核对对应图片。完整的管径、弯曲半径和端面数据保存在构建目录的 cluster_ir.json。

3. 重新生成三种阅读版本，避免手改输出。生成需要本机 Chrome 浏览器和中文字体。以下包仅在生成时使用。

~~~bash
python -m pip install "markdown-it-py>=3" "playwright>=1.42"
python scripts/build_scene_atlas.py --write
python scripts/build_scene_atlas.py
~~~

4. 复核网页筛选、打印分页和外部引用。随同原始数据纳入更新后的图册与发布记录。目录中不包含本机模型、临时日志及锁文件。发布检查只核对版本一致性，不重新计算网格或流场。
