from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "无线数字孪生项目代码说明_更新版.docx"
SCENE_IMAGE = ROOT / "artifacts" / "round1_scene.png"
ARCH_IMAGE = ROOT / "artifacts" / "model_architecture.png"

BLUE = "2E74B5"
DARK_BLUE = "1F4D78"
INK = "0B2545"
MUTED = "5E6872"
LIGHT_BLUE = "E8EEF5"
LIGHT_GRAY = "F2F4F7"
WHITE = "FFFFFF"
TABLE_WIDTH_DXA = 9360
TABLE_INDENT_DXA = 120


def set_run_font(run, size: float = 11, bold: bool = False, color: str = "000000", italic: bool = False) -> None:
    run.font.name = "Calibri"
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), "Calibri")
    run._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), "Calibri")
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = RGBColor.from_string(color)


def configure_style(style, size: float, color: str, before: float, after: float, line_spacing: float, bold: bool) -> None:
    style.font.name = "Calibri"
    style._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), "Calibri")
    style._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), "Calibri")
    style._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor.from_string(color)
    style.paragraph_format.space_before = Pt(before)
    style.paragraph_format.space_after = Pt(after)
    style.paragraph_format.line_spacing = line_spacing


def shade_cell(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = tc_pr.find(qn("w:shd"))
    if shading is None:
        shading = OxmlElement("w:shd")
        tc_pr.append(shading)
    shading.set(qn("w:fill"), fill)


def set_cell_margins(cell, top: int = 80, start: int = 120, bottom: int = 80, end: int = 120) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for name, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{name}"))
        if node is None:
            node = OxmlElement(f"w:{name}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    marker = OxmlElement("w:tblHeader")
    marker.set(qn("w:val"), "true")
    tr_pr.append(marker)


def set_table_geometry(table, widths: list[int]) -> None:
    if sum(widths) != TABLE_WIDTH_DXA:
        raise ValueError("Table widths must sum to 9360 DXA")
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    table.autofit = False
    tbl_pr = table._tbl.tblPr
    width = tbl_pr.find(qn("w:tblW"))
    if width is None:
        width = OxmlElement("w:tblW")
        tbl_pr.append(width)
    width.set(qn("w:w"), str(TABLE_WIDTH_DXA))
    width.set(qn("w:type"), "dxa")
    indent = tbl_pr.find(qn("w:tblInd"))
    if indent is None:
        indent = OxmlElement("w:tblInd")
        tbl_pr.append(indent)
    indent.set(qn("w:w"), str(TABLE_INDENT_DXA))
    indent.set(qn("w:type"), "dxa")
    grid = table._tbl.tblGrid
    for child in list(grid):
        grid.remove(child)
    for column_width in widths:
        grid_col = OxmlElement("w:gridCol")
        grid_col.set(qn("w:w"), str(column_width))
        grid.append(grid_col)
    for row in table.rows:
        for index, cell in enumerate(row.cells):
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_width = tc_pr.find(qn("w:tcW"))
            if tc_width is None:
                tc_width = OxmlElement("w:tcW")
                tc_pr.append(tc_width)
            tc_width.set(qn("w:w"), str(widths[index]))
            tc_width.set(qn("w:type"), "dxa")
            set_cell_margins(cell)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def add_table(doc: Document, headers: list[str], rows: list[list[str]], widths: list[int]):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    header = table.rows[0]
    set_repeat_table_header(header)
    for index, value in enumerate(headers):
        shade_cell(header.cells[index], LIGHT_BLUE)
        paragraph = header.cells[index].paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_after = Pt(0)
        set_run_font(paragraph.add_run(value), size=10, bold=True, color=INK)
    for values in rows:
        cells = table.add_row().cells
        for index, value in enumerate(values):
            paragraph = cells[index].paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.paragraph_format.line_spacing = 1.1
            set_run_font(paragraph.add_run(value), size=9.5)
    set_table_geometry(table, widths)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return table


def add_body(doc: Document, text: str, bold_lead: str | None = None) -> None:
    paragraph = doc.add_paragraph()
    if bold_lead and text.startswith(bold_lead):
        set_run_font(paragraph.add_run(bold_lead), bold=True, color=INK)
        set_run_font(paragraph.add_run(text[len(bold_lead) :]))
    else:
        set_run_font(paragraph.add_run(text))


def add_code(doc: Document, code: str) -> None:
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.left_indent = Inches(0.18)
    paragraph.paragraph_format.right_indent = Inches(0.18)
    paragraph.paragraph_format.space_before = Pt(3)
    paragraph.paragraph_format.space_after = Pt(7)
    paragraph.paragraph_format.line_spacing = 1.05
    p_pr = paragraph._p.get_or_add_pPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), LIGHT_GRAY)
    p_pr.append(shading)
    run = paragraph.add_run(code)
    run.font.name = "Consolas"
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), "Consolas")
    run._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), "Consolas")
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    run.font.size = Pt(8.8)


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    paragraph = doc.add_heading(text, level=level)
    paragraph.paragraph_format.keep_with_next = True


def add_picture_with_alt(paragraph, path: Path, width, title: str, description: str) -> None:
    picture = paragraph.add_run().add_picture(str(path), width=width)
    picture._inline.docPr.set("title", title)
    picture._inline.docPr.set("descr", description)


def add_page_number(paragraph) -> None:
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instruction = OxmlElement("w:instrText")
    instruction.set(qn("xml:space"), "preserve")
    instruction.text = " PAGE "
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend([begin, instruction, separate, text, end])
    set_run_font(run, size=9, color=MUTED)


def build_architecture_image() -> None:
    width, height = 1600, 460
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font_path = Path("C:/Windows/Fonts/arial.ttf")
    bold_path = Path("C:/Windows/Fonts/arialbd.ttf")
    font = ImageFont.truetype(str(font_path), 28)
    bold = ImageFont.truetype(str(bold_path), 30)
    small = ImageFont.truetype(str(font_path), 22)
    boxes = [
        (45, 110, 280, 330, "PLY map", "BEV 5 channels"),
        (340, 110, 590, 330, "Local map CNN", "96/128-D feature"),
        (650, 40, 900, 210, "Position encoder", "(x,y), range, angle\nFourier features"),
        (650, 250, 900, 420, "8 nearest anchors", "PCA scores, RMS\nand raw nearest H"),
        (960, 110, 1210, 330, "Residual head", "PCA residual, log RMS"),
        (1270, 110, 1555, 330, "PCA + raw residual", "H: 256 x 4 x 192"),
    ]
    fills = ["#E8EEF5", "#E9F3EF", "#F2F4F7", "#F2F4F7", "#FFF5D9", "#E8EEF5"]
    for box, fill in zip(boxes, fills):
        x1, y1, x2, y2, title, subtitle = box
        draw.rounded_rectangle((x1, y1, x2, y2), radius=12, fill=fill, outline="#4B6075", width=3)
        title_box = draw.textbbox((0, 0), title, font=bold)
        draw.text(((x1 + x2 - (title_box[2] - title_box[0])) / 2, y1 + 42), title, fill="#0B2545", font=bold)
        lines = subtitle.split("\n")
        for line_index, line in enumerate(lines):
            line_box = draw.textbbox((0, 0), line, font=small)
            draw.text(
                ((x1 + x2 - (line_box[2] - line_box[0])) / 2, y1 + 112 + line_index * 32),
                line,
                fill="#404A54",
                font=small,
            )

    def arrow(start, end):
        draw.line((start, end), fill="#2E74B5", width=7)
        ex, ey = end
        draw.polygon([(ex, ey), (ex - 18, ey - 12), (ex - 18, ey + 12)], fill="#2E74B5")

    arrow((280, 220), (340, 220))
    arrow((590, 220), (650, 335))
    draw.line(((775, 210), (775, 250)), fill="#2E74B5", width=7)
    draw.polygon([(775, 250), (763, 232), (787, 232)], fill="#2E74B5")
    arrow((900, 335), (960, 220))
    arrow((1210, 220), (1270, 220))
    ARCH_IMAGE.parent.mkdir(parents=True, exist_ok=True)
    image.save(ARCH_IMAGE)


def configure_document(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    styles = doc.styles
    configure_style(styles["Normal"], 11, "000000", 0, 6, 1.25, False)
    configure_style(styles["Heading 1"], 16, BLUE, 18, 10, 1.0, True)
    configure_style(styles["Heading 2"], 13, BLUE, 14, 7, 1.0, True)
    configure_style(styles["Heading 3"], 12, DARK_BLUE, 10, 5, 1.0, True)
    styles["Heading 1"].paragraph_format.keep_with_next = True
    styles["Heading 2"].paragraph_format.keep_with_next = True
    styles["Heading 3"].paragraph_format.keep_with_next = True

    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.LEFT
    header.paragraph_format.space_after = Pt(0)
    set_run_font(header.add_run("Physical AI Wireless Digital Twin  |  Code Guide"), size=9, color=MUTED)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer.paragraph_format.space_after = Pt(0)
    set_run_font(footer.add_run("Page "), size=9, color=MUTED)
    add_page_number(footer)


def build_document() -> None:
    build_architecture_image()
    doc = Document()
    configure_document(doc)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(88)
    kicker = doc.add_paragraph()
    kicker.alignment = WD_ALIGN_PARAGRAPH.CENTER
    kicker.paragraph_format.space_after = Pt(16)
    set_run_font(kicker.add_run("ROUND 1 / PHYSICAL AI"), size=11, bold=True, color=BLUE)
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_after = Pt(10)
    set_run_font(title.add_run("无线数字孪生信道生成"), size=28, bold=True, color=INK)
    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.paragraph_format.space_after = Pt(28)
    set_run_font(subtitle.add_run("项目代码说明与运行手册"), size=16, color=DARK_BLUE)
    lead = doc.add_paragraph()
    lead.alignment = WD_ALIGN_PARAGRAPH.CENTER
    lead.paragraph_format.space_after = Pt(70)
    set_run_font(
        lead.add_run("地图条件低秩复信道神经场  |  MIMO-OFDM  |  PAS / PDP / H 联合优化"),
        size=10.5,
        color=MUTED,
        italic=True,
    )
    metadata = doc.add_paragraph()
    metadata.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(metadata.add_run("适用配置：baseline_pca  |  生成日期：2026-08-03"), size=10, color=MUTED)
    doc.add_page_break()

    add_heading(doc, "1. 项目概览")
    add_body(
        doc,
        "目标：使用 Physical AI 神经网络学习 H=f(M,X)，由环境地图 M 和终端位置 X 生成复数 MIMO-OFDM 信道。项目不使用传统射线追踪；环境信息通过点云 BEV 特征进入神经网络。",
        "目标：",
    )
    add_table(
        doc,
        ["项目项", "已确认口径"],
        [
            ["有标签数据", "Round1_Train_Pos.npy 与 Round1_Train_Channel.npy，共 2000 点"],
            ["官方测试", "Round1_Test_Pos.npy，共 500 点，无公开信道真值"],
            ["输出", "Round1_Test_Channel.npy，complex64，形状 (500, 256, 4, 192)"],
            ["基站", "坐标 (50, 0, 25) m；地图与采样坐标完全对齐"],
            ["异常处理", "严格删除 16 条整信道全零样本；极弱但非零样本保留"],
            ["本地验证", "1984 个有效点固定划分为 1484 点训练、500 点验证"],
        ],
        [2200, 7160],
    )

    add_heading(doc, "2. 数据与空间结构")
    add_body(
        doc,
        "训练信道真实形状为 (2000,256,4,192)，数据类型为 complex64。256 个基站天线由 2 极化 x 16H x 8V 构成；4 个用户天线由 2 极化 x 1H x 2V 构成。扁平索引从外到内依次遍历极化、H、V，因此 V 是最内层。",
    )
    add_body(
        doc,
        "所有训练和测试位置的 z 都等于 1.5 m。二维采样点形成以基站为参考的扇形覆盖区，因此模型主要学习平面坐标、相对距离、方位角和局部建筑几何对信道的影响。",
    )
    if SCENE_IMAGE.exists():
        paragraph = doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.keep_with_next = True
        add_picture_with_alt(
            paragraph,
            SCENE_IMAGE,
            Inches(6.15),
            "Round 1 场景俯视图",
            "点云 BEV 与 2000 个训练位置、500 个测试位置及基站坐标的空间分布。",
        )
        caption = doc.add_paragraph()
        caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption.paragraph_format.space_after = Pt(8)
        set_run_font(caption.add_run("图 1  Round 1 点云 BEV、2000 个训练点、500 个测试点与基站位置"), size=9, color=MUTED, italic=True)

    add_heading(doc, "3. 模型架构")
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.keep_with_next = True
    add_picture_with_alt(
        paragraph,
        ARCH_IMAGE,
        Inches(6.35),
        "地图条件 PCA 锚点模型架构",
        "局部地图和位置编码结合八个最近锚点，经残差网络、PCA 解码与最近邻高频残差生成复信道。",
    )
    caption = doc.add_paragraph()
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(caption.add_run("图 2  地图条件低秩复信道神经场"), size=9, color=MUTED, italic=True)

    add_heading(doc, "3.1 地图编码", level=2)
    add_body(
        doc,
        "map_features.py 将二进制 PLY 点云按 1 m 网格投影为五通道 BEV：对数点密度、最大高度、平均高度、平均 |nz| 和垂直表面比例。每个采样位置提取 33 x 33 的局部 patch，由轻量 CNN 编码。这样既保留建筑遮挡信息，也避免每次训练直接读取 237 万点。",
    )
    add_heading(doc, "3.2 位置条件", level=2)
    add_body(
        doc,
        "PositionEncoder 使用归一化 (x,y,z)、相对基站距离、方位角正余弦以及多频 Fourier features。位置特征与局部地图特征拼接后进入残差 MLP，预测归一化 PCA 系数残差和样本对数 RMS。",
    )
    add_heading(doc, "3.3 复信道解码", level=2)
    add_code(doc, "H_pca = PCA_inverse(z_anchor + delta_z) * exp(log_rms)\nH_pred = H_pca + scaled(H_nearest - PCA(H_nearest))")
    add_body(
        doc,
        "最终 anchor 模型先对每条非零信道做 RMS 归一化，再使用固定 rank-128 PCA 基。模型从空间最近的 8 个训练锚点取 PCA 系数和幅度，并以最近原始复信道保留高频残差；地图 patch 分支预测低频残差与幅度修正。首个邻居权重固定为主锚点，避免复数相位平均造成抵消。",
    )

    add_heading(doc, "4. 本地评分与训练损失")
    add_table(
        doc,
        ["指标", "本项目实现", "聚合方式"],
        [
            ["C1 PAS", "沿扁平基站天线轴 (极化,H,V) 做一维正交 FFT，取功率谱后计算余弦相似度", "点位、子载波、用户天线平均"],
            ["C2 PDP", "沿 192 个子载波做正交 FFT，取功率谱后计算余弦相似度", "点位及所有收发天线平均"],
            ["C3 H", "全验证集合 sum|H'-H|^2 / sum|H|^2", "严格使用全局能量比"],
            ["总分", "0.4*C1 + 0.4*C2 + 0.2/(1+C3)", "与官方权重一致"],
        ],
        [1300, 5300, 2760],
    )
    add_body(
        doc,
        "余弦分母下限为 1e-30，避免小功率但正常的谱被错误截断。C3 使用验证集全局误差能量 / 目标能量；总分为 0.4*C1 + 0.4*C2 + 0.2/(1+C3)。训练使用归一化 PCA 系数均方误差和 log-RMS 损失。所有评分公式集中在 metrics.py。",
    )

    add_heading(doc, "5. 代码模块")
    add_table(
        doc,
        ["文件", "职责"],
        [
            ["wireless_dt/config.py", "读取 JSON 配置，解析 quick/full/smoke 参数与项目路径"],
            ["wireless_dt/data.py", "数组校验、严格全零检测、最远点采样、数据划分和 Dataset"],
            ["wireless_dt/map_features.py", "PLY 流式读取、BEV 构建、局部 patch 与场景绘图"],
            ["wireless_dt/model.py", "地图 CNN、Fourier 位置编码和基础复信道场模块"],
            ["wireless_dt/anchor_model.py", "8 邻居 PCA 锚点插值、地图条件残差与最近邻高频残差解码"],
            ["wireless_dt/anchor_training.py", "固定 1484/500 划分上的锚点模型训练、验证和 500 点推理"],
            ["wireless_dt/metrics.py", "PAS、PDP、全局 NMSE 与加权评分"],
            ["wireless_dt/losses.py", "稳健联合训练损失"],
            ["wireless_dt/training.py", "训练、验证、学习率调度、历史与最佳检查点"],
            ["wireless_dt/inference.py", "500 点分批推理、内存映射输出和提交格式强校验"],
            ["wireless_dt/evaluation.py", "对任意预测/真值 NPY 执行本地评分"],
            ["wireless_dt/cli.py", "prepare、knn、train-anchor、predict-anchor、evaluate 统一命令入口"],
            ["tests/test_core.py", "复数反向传播、评分恒等性、异常处理和 patch 边界测试"],
        ],
        [3000, 6360],
    )

    add_heading(doc, "6. 配置选择")
    add_table(
        doc,
        ["配置", "用途", "样本/秩", "建议"],
        [
            ["configs/smoke.json", "工程闭环", "小样本", "只用于接口测试"],
            ["configs/baseline_pca.json", "当前复现与最终模型", "1484 train / 500 val，PCA rank 128", "固定划分，使用 train-anchor"],
            ["configs/quick_500.json", "早期实验", "500 点子集", "不作为最终分数依据"],
        ],
        [2100, 2200, 2200, 2860],
    )
    add_body(
        doc,
        "项目检测到的 GPU 是 NVIDIA GeForce RTX 4080 Laptop GPU，显存约 12 GB。当前环境因 download.pytorch.org 连接超时，未能安装 CUDA wheel；已使用 CPU PyTorch 完成真实数据训练和推理验证。",
    )

    add_heading(doc, "7. 运行流程")
    add_heading(doc, "步骤 1：建立 CUDA 环境", level=2)
    add_code(
        doc,
        "uv venv .venv --python 3.12\n"
        ".\\.venv\\Scripts\\Activate.ps1\n"
        "uv pip install torch --index-url https://download.pytorch.org/whl/cu128\n"
        "uv pip install -e .",
    )
    add_heading(doc, "步骤 2：预处理与固定划分", level=2)
    add_code(doc, "python -m wireless_dt.cli prepare --config configs/baseline_pca.json")
    add_body(
        doc,
        "该命令生成 BEV 缓存、场景图和固定的 1484 train / 500 validation 划分，并严格去除 16 条全零信道。",
    )
    add_heading(doc, "步骤 3：复现 KNN 基线", level=2)
    add_code(doc, "python -m wireless_dt.cli knn --config configs/baseline_pca.json")
    add_heading(doc, "步骤 4：训练地图条件 PCA 锚点模型", level=2)
    add_code(doc, "python -m wireless_dt.cli train-anchor --config configs/baseline_pca.json `\n  --device cuda --epochs 50 --neighbors 8")
    add_body(
        doc,
        "最佳检查点保存在 artifacts/checkpoints/anchor/best.pt，历史记录保存在 artifacts/checkpoints/anchor/history.json。每 5 轮报告 C1、C2、C3 和总分。",
    )
    add_heading(doc, "步骤 5：生成官方提交文件", level=2)
    add_code(
        doc,
        "python -m wireless_dt.cli predict-anchor --config configs/baseline_pca.json `\n"
        "  --checkpoint artifacts/checkpoints/anchor/best.pt `\n"
        "  --output Round1_Test_Channel.npy --device cuda",
    )
    add_body(
        doc,
        "推理完成后程序会强制检查形状、complex64 类型和 NaN/Inf；测试点顺序严格保持 Round1_Test_Pos.npy 原始顺序。",
    )

    add_heading(doc, "8. 已完成的本地验证")
    add_table(
        doc,
        ["验证项", "结果"],
        [
            ["数据完整性", "3.93216 亿个复数均有限；严格识别 16 条全零信道"],
            ["自动化测试", "7 项 unittest 全部通过"],
            ["固定划分", "1984 个非零样本中 1484 train、500 validation"],
            ["KNN 基线", "C1=0.67374，C2=0.78657，C3=2.14004，总分=0.64782"],
            ["最终 anchor 模型", "C1=0.67355，C2=0.78583，C3=1.94230，总分=0.65173"],
            ["官方测试推理", "生成 (500,256,4,192) complex64；786,432,128 字节；全有限；平均功率 7.025566e-10"],
        ],
        [2800, 6560],
    )
    add_body(
        doc,
        "另有归一化 rank-128 PCA 重构 oracle 分数 0.72135，作为容量上限分析，不是提交模型。最终提交使用地图条件 PCA 锚点模型的 best.pt。",
    )

    add_heading(doc, "9. 后续实验顺序")
    add_table(
        doc,
        ["阶段", "操作", "通过条件"],
        [
            ["A", "固定同一 1484/500 划分和评分器", "所有模型可以直接比较"],
            ["B", "比较 PCA rank 128/192/256", "C1、C2 提升且 C3 不恶化"],
            ["C", "比较地图 patch 17/33/49 和 Fourier 频率", "多随机种子平均分高于 0.65173"],
            ["D", "尝试相位对齐的多锚点融合", "超过 1-NN 的 PAS/PDP，同时降低 C3"],
            ["E", "选定配置后用全部 1984 点重训", "提交文件的格式与数值检查全部通过"],
        ],
        [1100, 5200, 3060],
    )

    add_heading(doc, "10. 提交前检查")
    add_table(
        doc,
        ["检查", "要求"],
        [
            ["文件名", "Round1_Test_Channel.npy"],
            ["形状", "(500, 256, 4, 192)"],
            ["类型", "numpy complex64"],
            ["数值", "所有实部、虚部均为有限值"],
            ["点位顺序", "严格保持 Round1_Test_Pos.npy 原始行顺序"],
            ["模型来源", "使用正式多轮训练的 best.pt，不使用 smoke/单轮文件"],
        ],
        [2300, 7060],
    )

    doc.core_properties.title = "无线数字孪生信道生成项目代码说明"
    doc.core_properties.subject = "Physical AI MIMO-OFDM channel generation"
    doc.core_properties.author = "Project Team"
    doc.core_properties.keywords = "Physical AI, wireless digital twin, MIMO-OFDM, PAS, PDP"
    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    build_document()
