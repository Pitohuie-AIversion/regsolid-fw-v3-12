"""Build the Chinese scene atlas from the knowledge index. Run from any directory."""

import argparse
import json
from collections import Counter
from html import escape
from pathlib import Path

from scene_knowledge import DATA, DOCS, STATUS, STEM, digest, file_path, load

ASSETS = Path(__file__).with_name("atlas")
MD, HTML, PDF = [DOCS / (STEM + suffix) for suffix in (".md", ".html", ".pdf")]
GITHUB = "https://github.com/Pitohuie-AIversion/regsolid-fw-v3-12/blob/main/"


def table(header, rows):
    def line(cells):
        return "| " + " | ".join(str(x).replace("|", r"\|") for x in cells) + " |"

    return "\n".join([line(header), line(["---"] * len(header)), *map(line, rows)])


def local(path, label=None):
    return f"[{label or Path(path).name}](../{path})"


def chunks(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def pages(data, snapshots, modules, scenarios):
    def refs(row):
        return " ".join(f"[{s}]({data['sources'][s]['url']})" for s in row["refs"])

    def page(title, *blocks):
        return "\n\n".join([f"## {title}", *blocks])

    examples = data["examples"]
    sources = data["sources"]
    pictures = [(k, v) for k, v in examples.items() if "image" in v]
    cover = pictures[0][1]
    yield "\n\n".join([
        "# 水下采油树场景图谱",
        f"知识库 v{data['version']}  ·  资料核对日期 {data['reviewed_on']}  ·  regsolid_fw",
        f"![{cover['name']}]({cover['image'].removeprefix('docs/')})",
        f"**{len(modules)} 个功能模块　/　{len(scenarios)} 个规划工况　/　{len(snapshots)} 组几何快照**",
        data["scope"],
        "从一口井出发，沿跨接管找到生产管汇，再追踪流体输往哪里、控制信号从哪里来。"
        "阅读时请区分井、管汇和备用井口。封面采用本仓库的十一井模型。",
        "[维护与字段说明](knowledge/README.md) · [机器可读索引](knowledge/atlas.json) · "
        "[几何快照](knowledge/cluster_snapshots.json) · [交互图册](" + HTML.name + ") · [PDF](" + PDF.name + ")",
    ])
    yield page("从井口到处理设施",
               "生产、注入和控制有不同的连接关系。下表的箭头表示典型功能路径。配置中的端点排列只描述几何连接。",
               table(["系统", "典型路径", "读图要点"],
                     [(r["name"], r["path"], r["note"] + refs(r)) for r in data["networks"]]),
               "### 如何辨认单棵树",
               "先看井口与油管挂，再看主阀、翼阀和跨接接口。双孔立式树的生产孔和环空孔纵向穿过树体。"
               "单孔立式方案的环空接口处理有别。典型卧式树将油管挂设在树内，阀组布置在侧向通道上。"
               "树帽位于上方，井口连接器位于下方。树型不能单靠模型高宽判断。" + refs({"refs": ["S2", "S4"]}),
               "### 怎样读懂简化模型",
               "用树体外廓、框架开口、法兰朝向和设备间隙分析外部绕流。"
               "一条实心外轮廓通过端面接触检查，只能说明几何相接。内孔连通、压力屏障、设备控制和水动力等效性需另行验证。")
    yield page("从独立井到多簇回接",
               "首先判断有无共用结构基盘，再判断各井接入管汇或沿线分支，最后确定接收设施。下列布局可以组合。",
               table(["布局", "如何辨认", "参数化时关注"],
                     [(r["name"], r["description"] + refs(r), r["modeling"]) for r in data["layouts"]]),
               "> 井对可以用两组井位描述。井数由 well_count 或 wells_xy 指定。equipment 列表放置管汇、管端、控制终端与井口。"
               "当前多井配置只演示独立井簇，没有共用模板和可清管内孔的验收记录。")
    yield page("真实项目与模型的尺度",
               "下表保留来源中的阶段和数量口径。最右栏是建模建议，示例代码未复建这些油气田。",
               table(["项目", "公开信息", "场景拆分建议"],
                     [(r["name"], r["fact"] + refs(r), r["modeling"]) for r in data["projects"]]),
               "### 井数相同也可能是不同场景",
               "例如 12 口开发井、3 个集中式井口设施和 1 座平台分别描述井、设施和接收端。"
               "直接设置 well_count 只会改变采油树数量。要表示不同生产中心，还要明确设备编号、井组归属与区间线路。" +
               refs({"refs": ["S24"]}))
    for part in chunks(list(modules), 7):
        rows = []
        for key in part:
            m, info = modules[key], data["modules"][key]
            links = " · ".join(local(p, Path(p).stem) for p in info["configs"])
            rows.append((f"**{key}**<br>{info['name']}<br>{m['module_name']}", m["function"],
                         info["note"] + refs(info), STATUS[info["status"]] + ("<br>" + links if links else "")))
        yield page(f"模块目录　{part[0]} 至 {part[-1]}",
                   "功能分类沿用" + local(data["catalogs"]["modules"], "模块目录") +
                   "。几何示例表示已有相应外形，局部简化表示仅覆盖部分结构，概念参考用于规划。来源支撑工程背景，仓库映射由本项目整理。",
                   table(["编号与模块", "功能范围", "结构、接口及边界", "仓库映射"], rows))
    for part in chunks(list(scenarios), 8):
        rows = []
        for uid in part:
            s = scenarios[uid]
            ids = "、".join(m.split("-")[1] for m in data["scenario_modules"][uid])
            rows.append((f"**{uid}**<br>{s['operation']}", s["environment"] + "<br>" + s["fluid_or_medium"],
                         s["comsol_model_family"] + "<br>" + ids, s["main_risks"].replace(";", "、")))
        yield page(f"工况规划　{part[0]} 至 {part[-1]}",
                   local(data["catalogs"]["scenarios"], "工况矩阵") +
                   "也收录陆地与平台场景。模型族及优先级均为研究计划。关联模块按 MOD 后的数字标识，不代表设备清单或求解结果。",
                   table(["工况与研究问题", "环境及介质", "模型族 / 模块号", "拟关注的风险"], rows),
                   "### 模型族",
                   "　 · 　".join(k + " " + v for k, v in data["families"].items()),
                   "> 可用 SCN 编号检索矩阵中的候选输入和输出。M 后面的编号在本表表示模型族，在七井配置中 M1 与 M2 是管汇名称。")
    rows, notes = [], []
    for key, row in examples.items():
        snap = snapshots[key]
        kinds = Counter(link[1] for link in snap["routes"])
        types = " / ".join(str(kinds[k]) for k in ("jumper", "flowline", "control"))
        gap = f"{snap['required_route_clearance_m'] * 1000:g}"
        rows.append((local(key, row["name"]), types, snap["ports_checked"], snap["step_solids"],
                     snap["checked_route_pairs"], gap))
        notes.append(f"- **{row['name']}**　{row['note']}")
    yield page("独立井簇的几何记录",
               "场景均关联 SCN-015。线路按跨接管 / 流线 / 控制线计数，端口只统计接在设备上的端点。实体数含海床。"
               "净空为路线间设定下限，单位 mm。0 表示没有额外的正净空要求。各组均未记录管线间接触。",
               table(["配置", "三类线路", "端口", "实体", "线路对", "设定净空"], rows),
               "### 读图提示", "\n".join(notes),
               "快照来自已有构建的几何审计。井数只计 DVXT。每组 n 条线路有 n(n−1)/2 对。场地高度以模型坐标系为准。")
    for key, row in pictures:
        cfg = json.loads(file_path(key).read_bytes())
        snap = snapshots[key]
        x, y = cfg["seabed_xyz"][:2]
        yield page(row["name"],
                   f"场地 {x:g} × {y:g} m　/　{len(snap['routes'])} 条线路　/　{snap['ports_checked']} 个检查端口　/　"
                   f"{snap['step_solids']} 个 STEP 实体",
                   f"![{row['name']}]({row['image'].removeprefix('docs/')})",
                   "橙色为跨接管，银色为流线，蓝色为控制线。几何来自库内模型，Blender 负责材质、照明、相机和展示导出。",
                   row["note"] + "　" + local(key, "查看配置"))
    legacy = []
    for key, row in data["scene_configs"].items():
        spec = json.loads(file_path(key).read_bytes())
        legacy.append((local(key, row["name"]), len(spec["units"]), len(spec["pipelines"]),
                       ("**预期阻断**　" if row["negative"] else "") + row["note"]))
    yield page("配置与复现入口",
               "以下是 build-scene 的输入样例。连接数按管束记录计，与 build-cluster 的独立路线数分开统计。"
               "此处只核对输入结构，不推断其运行结果。",
               table(["配置", "设备", "连接", "用途"], legacy),
               "### 从树配方到整场",
               "原始 dvxtReg1_mm 含 98 行。对照 STEP 的 dvxtReg1_step_mm 增补 5 个块体，集群使用后者的 103 行毫米配方。"
               "其余几何长度按米输入。先旋转再平移，正角绕 +Z 逆时针。平床、斜坡和起伏海床影响落座标高。",
               "### 构建与展示",
               "在仓库根目录执行。每次构建选尚不存在的目录。渲染另需 Blender 加入 PATH。",
               "~~~bash\npython -m pip install -e \".[occ]\"\n" +
               "\n".join(f"python -m regsolid_fw.cli build-cluster --config {k} --out dist/{Path(k).stem}\n"
                         f"python scripts/render_cluster.py dist/{Path(k).stem}" for k, _ in pictures) + "\n~~~",
               "构建输出 STEP、逐件 STL、cluster_ir.json 和 audit.json。展示脚本检查导入三角面并回读 GLB。"
               "配置与端口假设见" + local("configs/regularized/README.md", "参数说明") + "。")
    yield page("管路、海床与验证边界",
               "### 线路和落座",
               "静态布置保留外径、中心线、弯曲半径、端部方向、支撑与海床间隙。显式建模禁入区、跨越和悬空段。"
               "两条线路在俯视图相交时，需要三维实体距离才能判断净空。高度层间距是布线搜索参数。",
               "### 内部流动与供能",
               "规划时把生产、测试、注入、气举和化学剂通道分开。水下增压泵、压缩机和分离模块要另列进出口、旁通、"
               "供电及检修空间。流动保障还需要压力、温度、产量、流体组成和保温数据。" + refs({"refs":["S5","S6","S14"]}),
               "### 水动力和结构",
               table(["研究对象", "还需补充的证据", "公开范围"],
                     [(name, evidence, refs({"refs":[ref]})) for name, evidence, ref in [
                         ("环境载荷", "场地波浪、海流剖面与方向", "S11"),
                         ("在位稳定", "海床土质、管重、支承和水动力", "S9"),
                         ("自由跨距", "跨度、端部约束、波流及涡激振动响应", "S10"),
                         ("拖网干涉", "作业区域、接触和跨越工况", "S12")]]),
               "> 这里引用 DNV 公开范围说明，不采用未知的项目判据。快照不证明流体域网格、CFD 收敛、结构安全或制造合规。"
               "控制缆、立管、模板基盘、清管和流体内孔等细节须按研究目标另行核实。")
    for keys in chunks(list(sources), 13):
        yield page(f"来源与图示　{keys[0]} 至 {keys[-1]}",
                   "点击标题查看原文。资料用于解释系统和设备。各场景的具体坐标、数量和净空来自仓库配置及构建记录。",
                   table(["编号", "公开资料", "查阅位置或主题"],
                         [(k, f"[{sources[k]['title']}]({sources[k]['url']})", sources[k]["note"]) for k in keys]))


def render_html(sections, data, snapshots):
    from markdown_it import MarkdownIt

    renderer = MarkdownIt("commonmark").enable("table")
    body, navigation = [], []
    illustrated = {r["name"]: n for n, r in enumerate(data["examples"].values()) if "image" in r}
    for i, section in enumerate(sections, 1):
        title = escape(section.splitlines()[0].lstrip("# "))
        navigation.append(f'<option value="#p{i}">{i:02}　{title}</option>')
        body.append(f'<section id="p{i}">{renderer.render(section)}')
        if section.startswith("## 独立井簇"):
            body.append('<div id="network" class="screen"></div>')
        if title in illustrated:
            body.append(f'<figure data-scene="{illustrated[title]}"><svg viewBox="0 0 800 500" '
                        f'aria-label="{title}管线投影"></svg><figcaption><b>井位与管线俯视图</b>'
                        '<p>橙色为跨接管，绿色为流线，蓝色虚线为控制线。数字标识井号，空心点标识管线端点。</p>'
                        '按建模折点投影，省略圆角和高差。设备圆点仅表示位置。</figcaption></figure>')
        if section.startswith("## 模块目录") or section.startswith("## 工况规划"):
            body.append('<div class="searchable"></div>')
        if section.startswith("## 来源"):
            body.append('<div class="sources"></div>')
        body.append(f'<footer>SUBSEA　 /　REGSOLID　 ·　 v{data["version"]}<b>{i:02} / {len(sections)}</b></footer></section>')
    maps = []
    for key, row in data["examples"].items():
        cfg = json.loads(file_path(key).read_bytes())
        maps.append(dict(name=row["name"], size=cfg["seabed_xyz"][:2], units=snapshots[key]["units"],
                         routes=snapshots[key]["routes"], paths=snapshots[key]["paths_xyz_m"],
                         blocks=cfg.get("keepouts_xy", [])))
    payload = json.dumps(maps, ensure_ascii=False).replace("<", r"\u003c")
    css = (ASSETS / "reader.css").read_text(encoding="utf8")
    script = (ASSETS / "reader.js").read_text(encoding="utf8")
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>水下采油树场景图谱</title><style>{css}</style></head>
<body><nav class="screen"><select aria-label="跳到章节">{''.join(navigation)}</select>
<a href="#network">井位与连接</a><input type="search" placeholder="检索模块与工况，如 管汇" aria-label="检索模块与工况">
<output aria-live="polite"></output></nav>
<main>{''.join(body)}</main>
<script type="application/json" id="snapshots">{payload}</script>
<script>{script}</script></body></html>
"""


def export_pdf():
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 688, "height": 1016})
        page.emulate_media(media="print")
        page.goto(HTML.as_uri(), wait_until="load")
        # Keep local absolute paths out of the published PDF.
        page.evaluate("""base => {
            for (const a of document.links) {
                const href = a.getAttribute('href');
                if (href.startsWith('../configs/')) a.href = base + href.slice(3);
                else if (a.protocol === 'file:') a.removeAttribute('href');
            }
        }""", GITHUB)
        page.evaluate("Promise.all([...document.images].map(image => image.decode()))")
        if page.locator("figure svg:has(polyline)").count() != page.locator("figure").count():
            raise ValueError("Missing route diagram")
        heights = page.locator("section").evaluate_all("ss => ss.map(s => s.scrollHeight)")
        if max(heights) > 1018:
            raise ValueError(f"Content exceeds A4 print area: {heights}")
        page.pdf(path=str(PDF), print_background=True, prefer_css_page_size=True, outline=True)
        browser.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Rebuild Markdown, HTML and PDF with Chrome")
    args = parser.parse_args()
    bundle = load()
    data, snapshots = bundle[:2]
    sections = list(pages(*bundle))
    markdown = "<!-- Generated by scripts/build_scene_atlas.py -->\n\n" + "\n\n".join(sections) + "\n"
    # The publication receipt allows checkout-only checks without browser dependencies.
    receipt = DATA / "publication.json"
    inputs = [DATA / "atlas.json", DATA / "cluster_snapshots.json", *map(file_path, data["catalogs"].values()),
              *(file_path(r["image"]) for r in data["examples"].values() if "image" in r),
              ASSETS / "reader.css", ASSETS / "reader.js", Path(__file__).resolve(),
              Path(__file__).with_name("scene_knowledge.py").resolve(),
              *(file_path(k) for k in data["scene_configs"])]
    if args.write:
        html = render_html(sections, data, snapshots)
        MD.write_text(markdown, encoding="utf8", newline="\n")
        HTML.write_text(html, encoding="utf8", newline="\n")
        export_pdf()
    manifest = {p.relative_to(DOCS.parent).as_posix(): digest(p) for p in inputs + [MD, HTML, PDF]}
    if args.write:
        receipt.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8", newline="\n")
    if MD.read_text(encoding="utf8") != markdown or json.loads(receipt.read_bytes()) != manifest:
        parser.error("Stale publication. Run python scripts/build_scene_atlas.py --write")
    print(f"OK: {len(sections)} sections, Markdown/HTML/PDF and publication inputs match")


if __name__ == "__main__":
    main()
