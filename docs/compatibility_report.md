# 接口兼容范围

按工作副本源码核对。本轮未读取或修改原始下载包，未进行跨版本 AST 比较、导入或执行。旧报告所称符号数和兼容比例未经复核。

- 保留 `regsolid_fw.__init__` 导出入口、`ir.anchors`、`ir.ports`、16/18 单元工厂、六个 CLI 子命令、`BuildWholeFieldCOMSOL.java` 及场景独立类。保留原 SI、角度和 ENU 约定。STL 输入可指定 m、cm、mm 或 auto。
- 保留 `--out-dir` 并接受 `--out`。默认只验 Python，`--require-full` 要求外部层。旧布尔 `all_7_gates_passed` 仅表示 Python 七关。新增状态和完整模式判据详见[复测手册](target_environment_validation.md)。产物隔离到每轮目录，读取方按 `run_directory` 定位。
- 失败的 `strict=False` 或 `--no-strict` 只允许诊断。缺少端面证据时网格间隙可为 JSON null。旧的全 LOD3 物理连接、重复设备端口或超预算布置可能被拒绝。预留布局需明确允许，仍不算物理连接。示例半径和管汇朝向的变更见 README。
- 逐件 STL 保留原面。已连接场景的分组实心 STL 去除共面接合处内部盖面，壳数按连接分组计算。单件和分组路径保留。STEP 按组合体输出。文件哈希随内容变化。
- 目标机应复跑旧配置、接口调用和现有下游读取器。重点检查新旧布尔、缺测值、相对路径、清洗后的 Java 类名和可选后端参数。运行兼容性仍为 NOT_RUN。
