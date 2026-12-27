# Changelog

## v3.12 开发副本 · 仅静态实现

- 统一 Python 七关状态、失败注入、独立运行目录和命令证据。完整模式增加 STEP 回读、Java 实际编译及 COMSOL 批处理取证。
- 收紧实体端面、口径、路由、三维冲突、支承、离床和预算检查。修正管汇和斜接法兰。分组 STL 去除接合处共面盖，回读失败隔离。
- 同步示例参数、回归用例、目标机手册、状态模板和四页原生流程图。单元测试及目标机验证均未执行。详见 [修复矩阵](docs/regression_matrix.md)。

以下为随包历史自述，未独立验证。旧文件位置、状态、数字与断言若有差异，以当前实现及本轮矩阵为准。

## [3.12.0] - 2026-12-27

### P0 Blocking Fixes
- **P0-01 (True Physical Port Mating)**: Added `SemanticPortSpec` (`ir.py`), `_emit_tiein_transition_segment` (`components.py`), collector headers, and flush mating flanges on `SPOOL_JUMPER` and `FLOWLINE_SPOOL`; implemented independent target-port 3D mesh joint verification (`CONNECTED` / `RESERVED` / `DISCONNECTED`) in `scene_generator.py`.
- **P0-02 (Real Independent Gate 7)**: Replaced hardcoded `G7 passed=True` with `verify_acceptance_v3_12.py` executing all 6 CLI subcommands (positive & negative exit codes) and recording separate backend statuses (`STATIC_ONLY`, `NOT_RUN`, `BLOCKED`).
- **P0-03 (Unified Scene Validation Policy & Dynamic Preview)**: Consolidated all 11 scene sub-gates under `SceneValidationPolicy` and made `render_scene_engineering_preview` 100% report-driven (rendering `FAIL` when any gate fails).

### P1 Core Geometry, Collision & Backend Fixes
- **P1-01**: Added `<= 0.35 m` `LOD-3` conformal seabed mesh subdivision and unrounded 7-decimal vertex+edge+barycenter gap auditing (`terrain.py`, `field.py`), eliminating the `11.897 mm` `BERM-UMB` chord gap.
- **P1-02**: Lowered default `plane_snap_tol_m` from `12 mm` to `0.5 mm`, protected frustum Z-planes (`kernel_csg.py`), added cross-backend consistency checks (`validator.py`), and added 3D lofted undulating seabed cutting in `build_whole_field_step.py`.
- **P1-03**: Added physical tie-in/header nozzles and flush flanges on `MANIFOLD` and `PLEM`, aligning `LOD-1/2` ports to `0.000 mm` flange face centers and documenting `LOD-3` proxy offsets.
- **P1-04**: Upgraded jumper clearance audit to use actual compiled 3D jumper mesh triangles against both seabed terrain and crossed underlying equipment meshes.
- **P1-05 & P2-04**: Created `units.py` dimension registry supporting `m/cm/mm`, inverse-length `1/m` (`forchheimer_c2_inv_m`), `SceneUnitPlacement.overrides`, explicit-key-only scaling, and `NaN`/`Inf` rejection.
- **P1-06**: Suppressed legacy lower-master-valve bluff spool when explicit valves are present, differentiated `gate`/`ball`/`choke` 3D valve silhouettes, and added 9-band midpoint-chord `horiz_cyl` primitives (`< 0.8%` area delta) across CSG, STEP, and COMSOL backends.
- **P1-07**: Implemented `1..4` multi-pipe bundles, functional `enable_end_flanges`, and unequal-elevation goosenecks on `FLOWLINE_SPOOL`.
- **P1-08**: Implemented diagonal-invariant Guigue–Devillers plane-straddle + 1D interval-clipping triangle intersection, `6x6x6` overlap-box probes, and `AuthorizedPortMateZone` classification (`collision.py`).
- **P1-09**: Implemented `measure_ir_and_mesh_min_feature_m` and pre-export gatekeeper blocking with `_diagnostics_failed/` quarantine (`stl_backend.py`, `scene_generator.py`).
- **P1-10**: Aligned COMSOL `.java` output filenames with `public class` identifiers, replaced broken mixed-`keep` fallback with `Copy` + `configureDifferenceConsumeBoth`, and replaced hardcoded `spf.rho` with dynamic `spfTag + ".rho"`.
- **P1-11**: Multiplied all `build123d` coordinates and dimensions by `U = float(M)` (`1000.0 mm/m`) for accurate SI-meter OpenCASCADE STEP exports and embedded `import_step` roundtrip verification.

### P2 & Specialized Audits
- **P2-01..P2-08**: Added `default_16unit_production_field()`, rejected empty `units=[]`, preserved terrain fields on CLI `build-field`, enforced unique sanitized file stems, removed absolute host paths from JSON reports, upgraded dirty STL importer (`--input-unit`, `50 m` flowline unit detection, all 9 archetypes), and bumped `shapely>=2.1.0` with GEOS triangulation fallback.
- **CFD & Flowchart**: Fixed `cfd_harness.py` `z=0` bounce-back mass conservation and yaw-rotated `3x3` `C2` tensor; rebuilt native 4-page `regsolid_v3_12_dev_flowchart.drawio`.
