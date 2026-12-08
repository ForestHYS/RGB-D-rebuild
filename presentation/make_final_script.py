"""Plain spoken manuscript: page markers and speech only."""
import json,re
from pathlib import Path
from docx import Document
from docx.shared import Mm,Pt,RGBColor
from docx.oxml.ns import qn
ROOT=Path(__file__).resolve().parents[1]
rows=json.loads((ROOT/'presentation/content_final.json').read_text(encoding='utf8'))
out=ROOT/'output/presentation_final';out.mkdir(parents=True,exist_ok=True)
text='\n\n'.join(f'（第{i+1}页）\n'+r['note'] for i,r in enumerate(rows))+'\n'
(out/'汇报讲稿.txt').write_text(text,encoding='utf8')
doc=Document();s=doc.sections[0];s.page_width=Mm(210);s.page_height=Mm(297)
s.top_margin=s.bottom_margin=Mm(20);s.left_margin=s.right_margin=Mm(23)
normal=doc.styles['Normal'];normal.font.name='Microsoft YaHei';normal.font.size=Pt(12)
normal.font.color.rgb=RGBColor(0,0,0);normal.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'Microsoft YaHei')
normal.paragraph_format.line_spacing=Pt(21);normal.paragraph_format.space_after=Pt(8)
for i,row in enumerate(rows):
 marker=doc.add_paragraph(f'（第{i+1}页）');marker.paragraph_format.keep_with_next=True
 marker.paragraph_format.space_before=Pt(7)
 doc.add_paragraph(row['note'])
doc.save(out/'汇报讲稿.docx')
assert [p.text for p in doc.paragraphs]==[x for i,r in enumerate(rows) for x in [f'（第{i+1}页）',r['note']]]
print('Saved manuscript: only11 page markers and spoken text.')
