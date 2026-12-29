# dvxtReg1 单件重建

配方来自 HydroDisturb-Bench 的 dvxt_seated/regular/params.json，保留 98 行原始毫米数据。每行为名称、类型、x、y、z 和三个尺寸。Block 从最小角点起算，尺寸为长宽高。Cylinder、Cone 从底面中心沿 +Z 拉伸，尺寸为高度、底半径、顶半径。圆柱两半径须相同。修改时保留搭接。程序用内接盒连通性保守检查至少 1 mm 搭接，可能拒绝某些实际相交的构件。

在仓库根目录运行，每次选空目录。原件有四块 20 mm 顶板，以下命令仅对这次重建指定 20 mm。省略该选项时按默认 35 mm 校核并阻断该配方的导出。

~~~powershell
.\.venv\Scripts\python.exe -m regsolid_fw.regularized configs/regularized/dvxtReg1_mm.json --out dist/reg1 --min-feature-mm 20
~~~

输出 STL 按米解释。附带的 STEP Python 脚本需另外运行 build123d。此入口仅支持单件 LOD1，不自动推断端口、阻力系数或场景布置。IR 的阻力系数零值为占位值，不能用于多孔介质计算。未作 STEP 实体或水动力等效验收。

## 复现 dvxtReg1.step

原始 98 行配方与参考 STEP 存在 0.015019802 m³ 的缺失体积。dvxtReg1_step_mm.json 保留这 98 行，按原始 STEP 差集补入角柱、边梁、横梁及两处盖板。新增块体在原有材料内搭接。使用下列命令可直接生成 STEP，需安装可选依赖 occ，本机实测 gmsh 5.0.0。参考文件仅用于比较，不参与构建。

~~~powershell
.\.venv\Scripts\python.exe -m regsolid_fw.regularized configs/regularized/dvxtReg1_step_mm.json --out dist/reg1_step --min-feature-mm 20 --step
~~~

加上 `--reference-step "参考文件路径"` 会同时计算双向体积差。step_audit.json 中 original 是导出前的内存实体，readback 是导出的回读实体，reference 是用户参考文件。added_m3 表示新增体积，missing_m3 表示缺失体积。差异仅记录，不能根据进程退出码判定与参考一致。

本次对照中双向差集体积均为零，回读 529 面，参考 664 面。几何占据范围在该内核容差下吻合，已有按面编号绑定的选择需要复核。该结果不涵盖流场、端口或场景验收。

## 四井集群

在仓库根目录运行。建模需要 Python 包的 occ 可选依赖，已在 gmsh 5.0.0 验证。选择尚不存在的输出目录。

~~~powershell
.\.venv\Scripts\regsolid.exe build-cluster --config configs/regularized/cluster.json --out dist/four_well
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_cluster.py -v
~~~

设备位置、线路中心和半径以米计，树配方单独以毫米计。tree_half_spacing_xy 是距原点的半间距。支持修改备用井口列表、管汇外框、终端及控制单元横坐标、跨接管顶高与弯曲半径、外输管及控制缆走向参数。平海床顶面为 z=0。四棵树按两列镜像布置，东列绕竖轴转 180 度。树根埋入海床 25 mm，按实体切除。两根外来缆在场边截断。接口为假设的实心外轮廓接触，不代表法兰设计或实际设备端口。管汇、井口、终端和控制单元为本示例的库内 IR 模板。外框和管线部分尺寸由 JSON 控制，内部细节、接头位置及四井拓扑由模板规定。

## 多井场景

在仓库根目录运行 `python -m pip install -e ".[occ]"`，然后用同一 Python 环境执行以下命令。[十一井起伏海床](cluster_relief.json) 和 [三十一井自动布置](cluster_dense.json) 的效果见[场景展示](../../README.md#场景展示)。

~~~powershell
python -m regsolid_fw.cli build-cluster --config configs/regularized/cluster_relief.json --out dist/relief
python scripts/render_cluster.py dist/relief
python -m unittest tests.test_arbitrary_cluster tests.test_route_planner tests.test_smooth_terrain tests.test_cluster tests.test_regularized -v
~~~

每次建模指定一个尚不存在的目录。第二条命令可单独运行，若 Blender 未加入 PATH，用 `--blender` 指定可执行文件的完整路径。临时工作目录默认使用系统临时目录，遇到路径编码问题时可用 `--temp-root` 指定已有的纯 ASCII 路径。再次运行展示脚本会更新该目录的图片、GLB、BLEND 和渲染记录。

### 位置与设备

- 长度用米，平面原点在场地中心，正向角度绕 +Z 逆时针，单位为度。只有 `tree_recipe_mm` 指向的采油树配方用毫米。设备的局部坐标先绕自身原点旋转，再平移到指定位置。
- [按井数布置](cluster_auto.json) 通过 `well_count` 生成井位，`well_pitch_m` 默认 3。程序从场地内的候选网格中排除设备与管线禁入区，再依次选取距已选井最远的位置。扩大 `seabed_xyz` 的前两项可增加可用空间。第三项是最低海床控制点以下的底板厚度。
- [按坐标布置](cluster_relief.json) 使用非空 `wells_xy`，按输入顺序编号为 `XT-001`、`XT-002` 等。`well_yaw_deg` 按同一顺序给出每口井的转角。若同时提供井数和坐标，数量必须相符。井位和设备包络冲突会报出组件名。六井和十井示例的终端横坐标设为 9.7 m，留出东侧中间井的空间。
- `equipment` 列表替代旧模板的主管汇、终端和控制单元，可重复放置 `MANIFOLD`、`PLEM`、`UTA`、`WELLHEAD`。每项指定唯一 `id`、`kind`、`xy` 和可选 `yaw_deg`。管汇框架尺寸 `size_xyz` 默认取顶层 `manifold_xyz`。可继续使用 `spare_wells_xy` 追加备用井口。设备和管线 ID 以英文字母开头，仅用英文字母、数字、下划线和短横线，大小写不分。
- 导出时，采油树底部以井中心海床标高为基准，参考树根向下伸入 25 mm。其他设备保持水平，非平床下按局部高程范围生成一体式支座。实体设备切出对应海床凹槽。程序检查所有设备与海床的实际接触并禁止管线接触海床。

### 连线和避碰

可用 `tree_ports_xyz` 为全部采油树指定局部坐标系中朝上的候选端口，端口随井的朝向和高度变化。例如 `"tree_ports_xyz": [[0, 0, 3.487]]` 在本配方的中心立柱顶面使用一个端口。该立柱半径为 0.131 m，管半径应小于该值。端面必须能容纳管口并留出向上出管的路径，最终由实体检查判定。

1. 默认将每棵树接到平面距离最近的管汇。使用 `equipment` 或 `well_count` 时，默认还将每个 PLEM 和 UTA 接到最近管汇，可用 `connect_services` 控制。仅用旧式 `wells_xy` 参数的示例默认只连采油树。备用井口按需显式连接。
2. `connections` 可追加任意具备空闲端口的组件之间的线路。每条填写 `id`、`from`、`to` 和 `kind`。若指定 `auto_connect: false`，仅使用显式连接，每口井仍须有线路。管型 `jumper`、`flowline` 和 `control` 的 `radius` 是实心外轮廓半径，`bend` 是弯头中心线半径。当前简化端面支持半径至 0.18 m，弯曲半径必须更大。
3. 端口按总平面跨度最小分配。动态模式用管汇或 PLEM 顶部接线梁、UTA 顶面、井口帽和 dvxtReg1 顶板作简化接触面。树顶端口是外流场占位假设，未推断设备真实接口或内部流道。管汇按连线数增加接线梁，容量受框架尺寸和管径约束。容量不足时可加大管汇，或配置多个管汇并分配井组。
4. 动态场景里 `crest_z` 是管跨中心最低标高，实际高度还要容纳设备、海床、弯头和净空。`clearance_m` 默认 0.06 m。`keepouts_xy` 是贯穿各高度的矩形禁入区列表，每项为 `[xmin, ymin, xmax, ymax]`。平面搜索避开尚未连接的立管、已有线路和设备投影，并给圆弧留出空间。若同层无解，按 `jumper.height_layer_step_m` 的整倍数升高，默认 0.4 m，设为 0 禁用额外跨越。逐条布线不保证全局最优，找不到路线会携带线路 ID 拒绝导出。
5. 每个连接端面在中心及 95% 半径的四个位置，沿法向前后各偏移 0.2 mm 检查管线和设备的实体归属。所有实体对先用包围盒排除距离足够的对，再用 OCC 求距离及接触体积。接触容差为 0.001 mm，允许的数值交叠上限为 0.001 mm³。管间检查涵盖跨接管、外输管和控制缆。指定禁入区也逐条检查实体距离。

### 连续海床与输出

`terrain.mode` 支持平床 `flat`、斜床 `sloped` 和复合起伏 `undulating`。可组合 `datum_offset_z_m`、`slope_x`、`slope_y`、库内双山脊 `ridge_amp_m` 以及场地尺度的 `wave_amp_m`。局部 `gaussians` 每项用 `center_xy`、`sigma_xy`、正负 `height_m` 和可选 `yaw_deg` 描述峰谷。`waves` 每项用 `wavelength_m`、`amplitude_m` 和可选的 `yaw_deg`、`phase_deg` 描述定向波。短波或窄峰需要提高 `resolution`，两个方向分别为 2 至 160 个采样区间。缺省时兼容 `smooth_resolution`。设备标高与 OCC 使用同一插值 B 样条。STL 是该曲面的离散近似。

| 文件 | 内容 |
| --- | --- |
| `cluster_ir.json` | 树配方、设备原语、坐标与标高、连线折点、端口 |
| `cluster.step` | 毫米制独立实体，回读后核对实体数量和体积 |
| `*.stl` | 世界坐标按米解释，每件回读单壳封闭性及体积。起伏地形的 `BED_smooth.stl` 是 `BED.stl` 的相同副本，只导入一次 |
| `audit.json` | 配置、组件哈希、拓扑、实际接触与交叠、净空要求、禁入区距离、STEP 哈希 |
| `render_audit.json` | Blender 逐三角坐标核对、组件清单及相机覆盖范围 |
| `glb_readback.json` | 展示脚本独立回读 GLB，转换坐标轴后逐件核对 STL 三角面坐标、朝向与重复数 |
| `overview.png`、`detail.png`、`plan.png`、`cluster.glb`、`cluster.blend` | 由已审核 STL 生成的展示文件 |

`comsol_mesh_import.java` 和 `comsol_mesh_import_template.java` 是 HydroDisturb COMSOL MCP 的 `execute_java` 片段，需要预先存在的空白三维 `comp1/mesh1`。模板中将 `__OUTPUT_DIR__` 替换为存放组件的绝对路径，使用正斜杠。由 MCP 的 `output_model` 保存新文件。该流程只导入 STL 表面网格。早期 STEP 直接网格化曾出现相交边单元，当前的 STEP 回读、表面网格导入均不能证明外流场体网格或求解有效。
