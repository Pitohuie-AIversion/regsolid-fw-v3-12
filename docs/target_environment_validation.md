# 目标环境复测与取证

**仅供获得动态执行授权后的目标机使用。本文命令均未在本轮执行。** 先由工程负责人记录项目、版本、工况与批准的判据。另请未参与生成的复核人保管原始日志并按下列步骤抽查。自带测试、生成脚本写出的 JSON 与截图均不能单独证明工程合格。

## 1　固定输入与环境

在开发副本根目录、已有合规环境（完整测试含预览，需 matplotlib）中使用 PowerShell。每轮指定新目录。保存副本清单 `SHA256SUMS`、改动记录、原始输入、工具版本、Python 包与 GEOS/OCCT 构建、JDK、COMSOL 版本及模块、操作系统、CPU/内存与时间区间，勿记录密钥或许可证内容。核对实际加载路径指向本副本。先确认可执行文件来源及 COMSOL 授权，禁止复用旧产物。

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
$env:PYTHONIOENCODING = 'utf-8'
$run = Join-Path (Get-Location) ("retest-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $run
python -m unittest discover -s tests -v *> "$run\unittest.log"
$LASTEXITCODE | Set-Content "$run\unittest.exit"
python verify_acceptance_v3_12.py --out-dir "$run\python" *> "$run\python.log"
$LASTEXITCODE | Set-Content "$run\python.exit"
```

阅读完整日志，记录发现数、失败、错误和跳过原因。确认 `test_dev_*`、旧 01–68 系列和整改矩阵均被发现。对照本轮 `run_directory` 子目录与快照，核对 `completed`、输入摘要、环境、起止 UTC、`exit_code` 及每关的 `status` 和 `passed`。无法启动 Python 或未生成完整台账时记录环境阻断或异常，禁止借用旧台账。

| 关卡 | 源码要求与证据 |
| --- | --- |
| G1 | 9 类基础装备和两个扩展样本，各三种 LOD。查 33 份单壳、自交、开放边及单件验证，STEP AST 和 LOD3 Java 文本检查 |
| G2 | DVXT 的 32 个 Halton 样本，种子 2026。复核有效数和失败样本 |
| G3 | 合成 DVXT 经 CLI 反演，跨度 2.28 m、首翼 1.26 m，各允许 0.08 m 偏差。见 `logs/g3_import.*` |
| G4 | 5 个阻塞率下 C2x 严格递增，单位 1/m |
| G5 | D3Q19 代理。床面速度为 0、远尾流中心速度低于 0.85、三项 RMSE 分别至多 4%、6.5%、6.5%。质量漂移单列，无自动放行阈值 |
| G6 | 18 单元场地、4 个跨接管、默认 9 单元场景。检查拓扑、支承、碰撞、净空、预算、场地网格估算降幅 ≥70%、场地端部到设备投影间距 ≤1.5 m。另核实场景两条管线的四个局部接合 |
| G7 | 6 种 CLI、额外负例，单树与分组 STL 回读、STEP 脚本 AST 和 Java 类名与括号。保留 `g7-*/logs`、`out_build`、`out_scene`、`out_field`、`negative` 等。源代码检查无法证明编译或运行 |

上述阈值均为软件建议，工程方须按项目需求确认。七关不自动运行单元测试。图谱是补充材料，缺少绘图环境时检查 `atlas`。

## 2　验证失败路径与典型场景

```powershell
foreach ($i in 1..7) {
    python -O verify_acceptance_v3_12.py --out "$run\fail-$i" --inject-fail-gate "G$i" --require-full *> "$run\fail-$i.log"
    $LASTEXITCODE | Set-Content "$run\fail-$i.exit"
}
foreach ($cfg in Get-ChildItem .\configs\scenes\*.json) {
    $case = Join-Path $run $cfg.BaseName
    python -m regsolid_fw.cli build-scene --scene-config $cfg.FullName --no-preview --out $case *> "$case.log"
    $LASTEXITCODE | Set-Content "$case.exit"
}
python -m regsolid_fw.cli build-scene --scene-config .\configs\scenes\negative_validation_failure_injection_scene.json --no-preview --no-strict --out "$run\negative-loose" *> "$run\negative-loose.log"
$LASTEXITCODE | Set-Content "$run\negative-loose.exit"
```

- 每次注入预期退出 1，指定关为 FAIL，七关布尔均为 false，全项 FAIL，外部不运行。核对失败原因，不能用其他关的意外失败替代指定注入。正常模式和 `-O` 均应验证。
- 故障场景两种模式均应退出 2，输出目录只应有 `_diagnostics_failed/`。查看 `scene_failed_audit.json` 的非法碰撞、RESERVED 和超预算证据。四个其他示例为候选正例，逐一复查，若阻断先定位原因。
- 用独立网格查看器抽查默认场景两条管线的四个截面。核对 `local_face_from/to.samples` 三角面索引、两端相反法向、间隙、管束数、过渡管和遮挡物。对照逐件与分组 STL，确认共面区域没有内部盖面或泄漏，分组壳数符合连接图。斜坡检查最低点、桥身与全跨接管净空、设备上方净空及支承/埋入见证。对照场景坐标、米制尺寸和 LOD。全 LOD3 的实体连接应拒绝。
- 可另用 `python scripts/generate_v3_12_demos_and_atlas.py --out <新目录>` 检查预览与报告一致。图谱不充当验收台账。

## 3　实测 STEP 与 COMSOL

```powershell
python verify_acceptance_v3_12.py --require-full --timeout-s 3600 --out "$run\target" *> "$run\target.log"
$LASTEXITCODE | Set-Content "$run\target.exit"
```

超时针对每个子进程，按目标机能力设置。七关成功才进入外部层。查 G7 的 `backend_verification_layers`、`external_evidence`、`files_sha256` 和相应 `g7-*` 文件。记录命令、工作目录、退出码、原始 stdout/stderr、批日志、产物时间与 SHA-256。若版本需要不同命令或 Java API，保留失败证据并修正生成器或适配器后重新完整执行。

1. **STEP** 在 `out_build` 运行单树脚本，在 `out_scene` 运行 `build_whole_field_step.py`。共四份新 STEP 及对应 `.step.audit.json`。核对 import_step 回读的实体数、正体积、相对体积误差 ≤1e-5、六端点偏差 ≤0.001 m 和摘要。与 STL 跨度粗比取较大容差 0.01 m 或 2%。海床刀具体每边外延 1.5 m，只粗比 XY。另用独立 CAD 查看器量单树、法兰、世界坐标与海床裁剪，排除整体平移、错位和量纲异常。
2. **编译** 分别用 `comsolcompile` 编译 `Build_DVXT_DETAILED_01_LOD1.java` 和 `BuildSubseaSceneCOMSOL.java`。要求退出 0，两个同名新 class 含有效文件头。默认验收使用 `cross_version` 场景，项目指定版本和旧 `BuildWholeFieldCOMSOL.java` 另做集成复测。
3. **批处理** 在 `out_scene` 中调用 `comsol batch -inputfile BuildSubseaSceneCOMSOL.class -outputfile batch_out.mph -batchlog batch.log`。要求退出 0，日志中每个 LOD3 单元的 `REGSOLID_LOD3_BOUND` 力标签、命名选择和正域数与预期一致，逐项复核 `expected=[…]` 与 `actual=[…]` 的正域 ID 相同、无重复且各力之间互斥，`REGSOLID_MESH_ELEMENTS` 为正，`REGSOLID_MODEL_SAVED subsea_xmas_tree_scene.mph` 与新生成的非空同名模型一致。仅有 `batch_out.mph` 不够。出现异常、空选区、重叠施力域、超时、无标记或文件缺失，保留原件排查。
4. **独立复开** 从本轮路径重开 MPH，重建几何与网格。逐个高亮多孔域，对照命名域与 VolumeForce 实际域 ID，确认没有把海水、海床或实心障碍选入。记录流体连通、边界层、最差网格质量、实测单元数与峰值 RSS，并由复核人签名。求解、收敛、湍流模型与工况验证另立记录，自动化不运行 study。

## 4　判定与归档

状态优先级为 `FAIL > BLOCKED > NOT_RUN > PASS`。实际命令错误、超时、证据不符记 FAIL。要求执行但未找到工具，或缺少已验证的编译产物，相关层记 BLOCKED。未请求或前序 Python 失败而没有进入的外部层记 NOT_RUN。Java 编译失败时编译为 FAIL、batch 为 BLOCKED，总体为 FAIL。可在已授权的隔离环境验证工具缺失路径，不改主机工具或手工改台账。

验收脚本退出 1 表示执行或证据失败，完整模式的阻断或未运行退出 2。参数错误也可能退出 2，需区分日志。默认模式退出 0 只表示 Python 成功。全项需本次完整模式、无注入、完成标识、全部状态 PASS 且退出 0。独立归档测试日志、台账、命令、输入、输出、版本、摘要、网格复核和签认。任何项目未复核时明确列为待办，禁止以模板、模拟输出、历史日志或生成者自评替代。
