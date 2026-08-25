from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "五人算子分工与验收总表.docx"

BLUE = "2E74B5"
DARK_BLUE = "1F4D78"
INK = "0B2545"
MUTED = "667085"
HEADER_FILL = "E8EEF5"
LIGHT_FILL = "F4F6F9"
PASS_FILL = "EAF5EE"
PASS_TEXT = "25633B"
WHITE = "FFFFFF"
BORDER = "B8C4D1"


def set_run_font(run, size=11, bold=False, color="000000", ascii_font="Calibri"):
    run.font.name = ascii_font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = RGBColor.from_string(color)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.rFonts
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), ascii_font)
    rfonts.set(qn("w:hAnsi"), ascii_font)
    rfonts.set(qn("w:eastAsia"), "Microsoft YaHei")


def set_repeat_table_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=80, start=120, bottom=80, end=120):
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for side, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{side}"))
        if node is None:
            node = OxmlElement(f"w:{side}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_table_borders(table, color=BORDER, size=6):
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.find(qn("w:tblBorders"))
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        node = borders.find(qn(f"w:{edge}"))
        if node is None:
            node = OxmlElement(f"w:{edge}")
            borders.append(node)
        node.set(qn("w:val"), "single")
        node.set(qn("w:sz"), str(size))
        node.set(qn("w:color"), color)


def set_table_geometry(table, widths_dxa, indent_dxa=120):
    total = sum(widths_dxa)
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), str(total))
    tbl_w.set(qn("w:type"), "dxa")
    tbl_ind = tbl_pr.find(qn("w:tblInd"))
    if tbl_ind is None:
        tbl_ind = OxmlElement("w:tblInd")
        tbl_pr.append(tbl_ind)
    tbl_ind.set(qn("w:w"), str(indent_dxa))
    tbl_ind.set(qn("w:type"), "dxa")

    grid = table._tbl.tblGrid
    for child in list(grid):
        grid.remove(child)
    for width in widths_dxa:
        col = OxmlElement("w:gridCol")
        col.set(qn("w:w"), str(width))
        grid.append(col)

    for row in table.rows:
        for idx, cell in enumerate(row.cells):
            width = widths_dxa[idx]
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_w = tc_pr.find(qn("w:tcW"))
            if tc_w is None:
                tc_w = OxmlElement("w:tcW")
                tc_pr.append(tc_w)
            tc_w.set(qn("w:w"), str(width))
            tc_w.set(qn("w:type"), "dxa")
            cell.width = Inches(width / 1440)


def style_cell(cell, header=False, center=False, font_size=9, fill=None, color="000000"):
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    set_cell_margins(cell)
    if fill:
        set_cell_shading(cell, fill)
    for paragraph in cell.paragraphs:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.LEFT
        paragraph.paragraph_format.space_before = Pt(0)
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.paragraph_format.line_spacing = 1.15
        for run in paragraph.runs:
            set_run_font(run, font_size, header, color)


def set_paragraph_text(cell, text, *, bold=False, size=9, color="000000", center=False, code=False):
    p = cell.paragraphs[0]
    p.clear()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.15
    run = p.add_run(text)
    set_run_font(run, size=size, bold=bold, color=color, ascii_font="Consolas" if code else "Calibri")


def set_keep_with_next(paragraph):
    paragraph.paragraph_format.keep_with_next = True


def add_heading(doc, text, level=1, compact=False):
    p = doc.add_paragraph(style=f"Heading {level}")
    if compact:
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(6)
    p.add_run(text)
    set_keep_with_next(p)
    return p


def add_page_field(paragraph):
    run = paragraph.add_run()
    fld_char = OxmlElement("w:fldChar")
    fld_char.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend([fld_char, instr, separate, text, end])
    set_run_font(run, size=9, color=MUTED)


def configure_styles(doc):
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.25

    for name, size, color, before, after in (
        ("Heading 1", 16, BLUE, 18, 10),
        ("Heading 2", 13, BLUE, 14, 7),
        ("Heading 3", 12, DARK_BLUE, 10, 5),
    ):
        style = styles[name]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(color)
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    for name in ("List Bullet", "List Number"):
        style = styles[name]
        style.font.name = "Calibri"
        style.font.size = Pt(11)
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        style.paragraph_format.left_indent = Inches(0.375)
        style.paragraph_format.first_line_indent = Inches(-0.188)
        style.paragraph_format.space_after = Pt(4)
        style.paragraph_format.line_spacing = 1.25


def add_status_callout(doc):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.08)
    p.paragraph_format.right_indent = Inches(0.08)
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.line_spacing = 1.2
    p_pr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), PASS_FILL)
    p_pr.append(shd)
    borders = OxmlElement("w:pBdr")
    for edge in ("top", "left", "bottom", "right"):
        node = OxmlElement(f"w:{edge}")
        node.set(qn("w:val"), "single")
        node.set(qn("w:sz"), "8")
        node.set(qn("w:color"), "A9D6B5")
        node.set(qn("w:space"), "4")
        borders.append(node)
    p_pr.append(borders)
    r1 = p.add_run("总体状态：")
    set_run_font(r1, 11, True, PASS_TEXT)
    r2 = p.add_run("3 组 MatMul、4 组对齐卷积和 4 组非对齐卷积全部 PASS，逐元素 mismatch=0。")
    set_run_font(r2, 11, False, PASS_TEXT)


def add_assignment_table(doc):
    headers = ["人员", "分支", "任务", "算子文件路径", "验收"]
    rows = [
        ("成员1", "codex/member1-matmul", "MatMul\n3 组尺寸", "kuiloong-NN/test/software/app/operator_tasks/member1_matmul.cpp", "3/3 PASS"),
        ("成员2", "codex/member2-conv-aligned-p0", "对齐 Conv\np0s1 / p0s2", "kuiloong-NN/test/software/app/operator_tasks/member2_conv_aligned_p0.cpp", "2/2 PASS\nBUS 16/16"),
        ("成员3", "codex/member3-conv-aligned-p1", "对齐 Conv\np1s1 / p1s2", "kuiloong-NN/test/software/app/operator_tasks/member3_conv_aligned_p1.cpp", "2/2 PASS\nBUS 16/16"),
        ("成员4", "codex/member4-conv-unaligned-p0", "非对齐 Conv\np0s1 / p0s2", "kuiloong-NN/test/software/app/operator_tasks/member4_conv_unaligned_p0.cpp", "2/2 PASS\nBUS 10/16"),
        ("成员5", "codex/member5-conv-unaligned-p1", "非对齐 Conv\np1s1 / p1s2", "kuiloong-NN/test/software/app/operator_tasks/member5_conv_unaligned_p1.cpp", "2/2 PASS\nBUS 10/16"),
    ]
    table = doc.add_table(rows=1, cols=5)
    widths = [720, 1800, 1500, 3900, 1440]
    set_table_geometry(table, widths)
    set_table_borders(table)
    set_repeat_table_header(table.rows[0])
    for i, text in enumerate(headers):
        set_paragraph_text(table.rows[0].cells[i], text, bold=True, size=9, color=WHITE, center=True)
        set_cell_shading(table.rows[0].cells[i], BLUE)
        set_cell_margins(table.rows[0].cells[i], top=110, bottom=110)
        table.rows[0].cells[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    for row_idx, values in enumerate(rows):
        cells = table.add_row().cells
        for col_idx, value in enumerate(values):
            fill = LIGHT_FILL if row_idx % 2 else WHITE
            set_cell_shading(cells[col_idx], fill)
            set_paragraph_text(
                cells[col_idx], value, size=8.5,
                center=col_idx in (0, 2, 4), code=col_idx in (1, 3),
                color=PASS_TEXT if col_idx == 4 else "000000",
                bold=col_idx in (0, 4),
            )
            set_cell_margins(cells[col_idx], top=100, bottom=100)
            cells[col_idx].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    return table


def add_method_list(doc):
    items = [
        "使用固定数据生成方式，稀疏参考实现作为黄金结果。",
        "SAU 调用当前 Gemm_i8_unpadded_packedB / Conv2d，并与参考结果逐元素比较。",
        "以 rdcycle 记录 REF_CYCLES 与 SAU_CYCLES；REF_CYCLES 不代表优化 CPU kernel 性能。",
        "对齐输入 W=16；非对齐输入 W=10，物理行 pitch 补齐到 16 字节。",
        "所有任务必须输出 OPERATOR_TASK_FINAL PASS 才允许合入。",
    ]
    for idx, item in enumerate(items):
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.keep_with_next = idx < len(items) - 1
        run = p.add_run(item)
        set_run_font(run, 10.5)


def add_integration_steps(doc):
    items = [
        "Review 共享 operator_test_common.hpp 的数据布局、内存所有权和量化规则。",
        "先运行成员1的三组 MatMul，再按 p0s1、p0s2、p1s1、p1s2 运行卷积。",
        "卷积先验证对齐场景，再验证非对齐场景，以便定位 pitch 相关回归。",
        "保存各分支 gcc_backend.log，汇总周期、输出尺寸和 mismatch 数。",
        "五个分支全部 PASS 后再合并；任何 FAIL 都保留首 8 个 mismatch 日志。",
    ]
    for item in items:
        p = doc.add_paragraph(style="List Number")
        run = p.add_run(item)
        set_run_font(run, 10.5)


def add_results_table(doc):
    headers = ["任务", "配置", "输出", "REF_CYCLES", "SAU_CYCLES", "结果"]
    rows = [
        ("MatMul", "16×16×16", "16×16", "12,210", "52,982", "PASS"),
        ("MatMul", "32×64×32", "32×32", "80,018", "85,730", "PASS"),
        ("MatMul", "64×256×256", "64×256", "3,090,450", "475,912", "PASS"),
        ("对齐 Conv", "p0s1 / p0s2", "14×14 / 7×7", "129,974 / 33,878", "90,578 / 56,742", "PASS / PASS"),
        ("对齐 Conv", "p1s1 / p1s2", "16×16 / 8×8", "182,682 / 47,278", "42,760 / 64,750", "PASS / PASS"),
        ("非对齐 Conv", "p0s1 / p0s2", "14×8 / 7×4", "83,828 / 22,452", "221,356 / 213,742", "PASS / PASS"),
        ("非对齐 Conv", "p1s1 / p1s2", "16×10 / 8×5", "125,672 / 32,976", "242,748 / 236,210", "PASS / PASS"),
    ]
    table = doc.add_table(rows=1, cols=6)
    widths = [1350, 1500, 1500, 1800, 1800, 1410]
    set_table_geometry(table, widths)
    set_table_borders(table)
    set_repeat_table_header(table.rows[0])
    for idx, text in enumerate(headers):
        set_paragraph_text(table.rows[0].cells[idx], text, bold=True, size=8.5, color=WHITE, center=True)
        set_cell_shading(table.rows[0].cells[idx], DARK_BLUE)
        set_cell_margins(table.rows[0].cells[idx], top=70, bottom=70, start=120, end=120)
        table.rows[0].cells[idx].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    for row_idx, values in enumerate(rows):
        cells = table.add_row().cells
        for col_idx, value in enumerate(values):
            set_cell_shading(cells[col_idx], LIGHT_FILL if row_idx % 2 else WHITE)
            set_paragraph_text(
                cells[col_idx], value, size=8.2, center=True,
                color=PASS_TEXT if col_idx == 5 else "000000", bold=col_idx == 5,
            )
            set_cell_margins(cells[col_idx], top=45, bottom=45, start=120, end=120)
            cells[col_idx].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    return table


def build():
    doc = Document()
    configure_styles(doc)
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    header.paragraph_format.space_after = Pt(0)
    run = header.add_run("NPU Toolchain · 算子任务交付")
    set_run_font(run, 9, False, MUTED)

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer.paragraph_format.space_after = Pt(0)
    r = footer.add_run("第 ")
    set_run_font(r, 9, False, MUTED)
    add_page_field(footer)
    r = footer.add_run(" 页")
    set_run_font(r, 9, False, MUTED)

    title = doc.add_paragraph()
    title.paragraph_format.space_before = Pt(8)
    title.paragraph_format.space_after = Pt(4)
    title.paragraph_format.keep_with_next = True
    run = title.add_run("五人算子分工与验收总表")
    set_run_font(run, 24, True, INK)

    subtitle = doc.add_paragraph()
    subtitle.paragraph_format.space_after = Pt(14)
    subtitle.paragraph_format.keep_with_next = True
    run = subtitle.add_run("NPU_toolchain 项目 · 分支职责、文件路径、集成顺序与真实仿真结果")
    set_run_font(run, 11.5, False, MUTED)

    intro = doc.add_paragraph()
    intro.paragraph_format.space_after = Pt(10)
    run = intro.add_run("说明：")
    set_run_font(run, 10.5, True, DARK_BLUE)
    run = intro.add_run("“成员1～5”可替换为真实姓名；分支名、算子路径和验收口径保持不变。五个任务均基于同一 origin/main 基线和共享测试 harness。")
    set_run_font(run, 10.5)

    add_status_callout(doc)
    add_heading(doc, "一、人员分工与文件路径", 1)
    add_assignment_table(doc)

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run("各成员根目录说明文档：")
    set_run_font(r, 9.5, True, DARK_BLUE)
    r = p.add_run("成员1_MatMul算子说明.md；成员2_对齐卷积P0说明.md；成员3_对齐卷积P1说明.md；成员4_非对齐卷积P0说明.md；成员5_非对齐卷积P1说明.md。")
    set_run_font(r, 9.5)

    add_heading(doc, "二、统一实现与验收方法", 1)
    add_method_list(doc)

    add_heading(doc, "三、负责人集成顺序", 1, compact=True)
    add_integration_steps(doc)

    add_heading(doc, "四、实测结果汇总", 1, compact=True)
    add_results_table(doc)

    note = doc.add_paragraph()
    note.paragraph_format.space_before = Pt(7)
    note.paragraph_format.space_after = Pt(4)
    r = note.add_run("仿真环境：")
    set_run_font(r, 9.5, True, DARK_BLUE)
    r = note.add_run("本机 npu_toolchain:latest 环境中的交叉编译固件，使用 kuiloong-sim/main_config.py --case gcc_backend 运行真实 Python 仿真，不采用理论拍数。")
    set_run_font(r, 9.5)
    r = note.add_run("\n实现修复：")
    set_run_font(r, 9.5, True, DARK_BLUE)
    r = note.add_run("统一修正 stride=2、padding=0 的标准输出形状，并修复 W 非对齐输入的行尾补零问题。")
    set_run_font(r, 9.5)

    core = doc.core_properties
    core.title = "五人算子分工与验收总表"
    core.subject = "NPU_toolchain 五人分工、文件路径和仿真验收结果"
    core.author = "NPU_toolchain 项目组"
    core.keywords = "NPU, MatMul, Conv2D, 分工, 验收"
    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    build()
