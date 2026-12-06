"""Create the spoken Chinese manuscript matching content_tum.json (8m35s)."""
from pathlib import Path
import json
import re

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output' / 'presentation'
OUT.mkdir(parents=True, exist_ok=True)
data = json.loads((Path(__file__).parent / 'content_tum.json').read_text(encoding='utf-8'))
assert len(data) == 13 and sum(row['seconds'] for row in data) == 515
doc = Document(); sec = doc.sections[0]
sec.page_width = Inches(8.5); sec.page_height = Inches(11)
sec.top_margin = sec.bottom_margin = Inches(.65)
sec.left_margin = sec.right_margin = Inches(.8)
for name in ['Normal', 'Title', 'Subtitle', 'Heading 1', 'Heading 2']:
    style = doc.styles[name]
    style.font.name = 'Microsoft YaHei'; style.font.color.rgb = RGBColor(0, 0, 0)
    style.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'), 'Microsoft YaHei')
normal = doc.styles['Normal']; normal.font.size = Pt(11)
normal.paragraph_format.line_spacing = Pt(16); normal.paragraph_format.space_after = Pt(6)
snap = OxmlElement('w:snapToGrid'); snap.set(qn('w:val'), '0'); normal.element.get_or_add_pPr().append(snap)
doc.styles['Title'].font.size = Pt(20); doc.styles['Subtitle'].font.size = Pt(12)
heading = doc.styles['Heading 1']; heading.font.size = Pt(13)
heading.paragraph_format.space_before = Pt(12); heading.paragraph_format.space_after = Pt(6)

doc.add_paragraph('RGB-D 关键帧选择与三维重建汇报讲稿', 'Title')
doc.add_paragraph('13 页正文 · 8 分 35 秒（含 32 秒演示）', 'Subtitle')
doc.add_paragraph('逐页讲稿与幻灯片备注一致。时间包含换页、指图与视频播放，建议正式汇报前完整计时排练。')
doc.add_paragraph('建议分工：黄远森，第 1–5 页，2 分 50 秒；刘叙杨，第 6–9 页，3 分钟；袁业峰，第 10–13 页，2 分 45 秒。')
doc.add_paragraph('播放准备：提前打开 output/tum_demo/TUM真实场景演示.mp4；第 9 页切换播放器全屏播放，32 秒后返回第 10 页。视频为独立 MP4，幻灯片包含对应预览图。')
elapsed = 0
txt = ['RGB-D 关键帧选择与三维重建汇报讲稿', '13页 · 8分35秒，含32秒视频', '']
for i, row in enumerate(data):
    if i in [3, 6, 10]:
        doc.add_page_break()
    doc.add_paragraph(f"第 {i+1} 页  {row['title'] if i else '汇报开场'}", 'Heading 1')
    start = f'{elapsed//60:02d}:{elapsed%60:02d}'; elapsed += row['seconds']
    end = f'{elapsed//60:02d}:{elapsed%60:02d}'
    timing = f"{start}–{end}  |  {row['seconds']} 秒  |  {row['who']}"
    p = doc.add_paragraph(timing); p.runs[0].font.size = Pt(9); p.runs[0].font.color.rgb = RGBColor(90, 90, 90)
    if row.get('demo_seconds'):
        for part in row['note'].split('\n'):
            p = doc.add_paragraph(part)
            if part.startswith('【'):
                p.runs[0].bold = True
    else:
        sentences = [x for x in re.split(r'(?<=[。？！])', row['note']) if x]
        middle = max(1, len(sentences)//2)
        for part in [sentences[:middle], sentences[middle:]]:
            if part:
                doc.add_paragraph(''.join(part))
    txt += [f"第{i+1}页 {row['title']}", timing, row['note'], '']

appendix_start = len(doc.paragraphs)
doc.add_page_break(); doc.add_paragraph('答疑备忘', 'Heading 1')
questions = [
    ('现在能否说方法有效？', 'desk 的代理 F-score 有改善，选帧实现明显加速；但 room 并未稳定受益，两场景的留出深度检验均不及均匀抽帧。不能声称真实场景总体更准确或总流程一定更快。'),
    ('全帧参考为什么不是真值？', '它由同一批 300 输入帧融合，含共享的传感器和位姿误差。40 帧留出检验减少共享观测偏差，但仍不是独立扫描真值；相邻时刻还存在相关性。'),
    ('F-score 与留出比例怎样计算？', 'F-score 是点云准确率和完整率的调和平均，距离阈值 5 cm，评价前用 3 cm 体素下采样。留出比例为预测深度误差小于 5 cm 的像素数除以全部有效观测像素数，未覆盖像素记为未通过；MAE 只计有预测像素。'),
    ('完整轨迹是否包含原始视频所有时间？', '覆盖 RGB、深度与位姿在 30 ms 内可同步的首尾范围，desk 19.84 s，room 45.37 s。每场景均匀抽取 300 输入帧，另留 40 帧，文件互不重叠。原始无匹配观测的首尾时段不纳入。'),
    ('演示是否真实、是否实时？', '由项目保存的选帧记录重新融合得到，最终网格已与实验文件核对一致。每场景 12 秒过程回放和 4 秒旋转，合并 32 秒，无修补、无外部示范模型。这是离线回放，不代表实时吞吐。'),
    ('消融与加速有什么限制？', '移除评分项时剩余权重重新归一化，其他阶段仍保留部分相关信息。加速在本次 10 组实拍配置中索引和评分完全一致；计时为预热后 5 次中位数，不含评价与导出，不构成所有输入的等价性证明。'),
]
for q, answer in questions:
    p = doc.add_paragraph(); p.add_run(q).bold = True; doc.add_paragraph(answer)
doc.add_paragraph('文献、数据与原始记录', 'Heading 1')
for row in data:
    for ref in row.get('sources', '').split('\n'):
        if ref:
            p = doc.add_paragraph(ref); p.runs[0].font.size = Pt(8.5)
doc.add_paragraph('项目记录：EXPERIMENTS.md；output/tum_experiments/summary.json；各场景的 metrics.json、timing_runs.json、selection.json 和 mesh.ply。讲稿数据源：presentation/content_tum.json。')
for paragraph in doc.paragraphs[appendix_start:]:
    if paragraph.style.name != 'Heading 1':
        paragraph.paragraph_format.line_spacing = Pt(14)
        paragraph.paragraph_format.space_after = Pt(4)
        for run in paragraph.runs:
            if run.font.size is None:
                run.font.size = Pt(10)
footer = sec.footer.paragraphs[0]; footer.alignment = 2
footer.add_run('汇报讲稿  ')
field = OxmlElement('w:fldSimple'); field.set(qn('w:instr'), 'PAGE'); footer._p.append(field)
doc.core_properties.title = 'RGB-D 关键帧选择与三维重建汇报讲稿'
doc.core_properties.author = '黄远森 刘叙杨 袁业峰'
for part in [doc.styles.element, doc.element]:
    for border in list(part.iter(qn('w:pBdr'))):
        border.getparent().remove(border)
doc.save(OUT / '汇报讲稿_TUM实拍版.docx')
(OUT / '汇报讲稿_TUM实拍版.txt').write_text('\n'.join(txt), encoding='utf-8-sig')
print(f'{OUT / "汇报讲稿_TUM实拍版.docx"}: {elapsed} seconds, {sum(len(r["note"]) for r in data)} characters')
