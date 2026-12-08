# -*- coding: utf-8 -*-
"""Patch only the current ninth slide; preserve every other PPTX package member."""
import hashlib,json,copy
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile
from pptx import Presentation
from pptx.util import Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR
from lxml import etree

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'output/presentation_local/RGB-D重建汇报_本地版.pptx'
BUILD=ROOT/'tmp/slide9_metrics';BUILD.mkdir(parents=True,exist_ok=True)

def sha(data):return hashlib.sha256(data).hexdigest()
def px(v):return int(v*9525)

def main():
    original=SOURCE.read_bytes();original_hash=sha(original)
    backup=BUILD/f'before_{datetime.now():%Y%m%d_%H%M%S}.pptx';backup.write_bytes(original)
    p=Presentation(SOURCE);slide=p.slides[8];part=str(slide.part.partname).lstrip('/')
    texts=[s.text for s in slide.shapes if s.has_text_frame]
    assert any('74.76%' in t for t in texts) and any('F-score' in t for t in texts)
    names={'Definition: depth pass rate','Definition: F-score'}
    for shape in list(slide.shapes):
        if shape.name in names:shape._element.getparent().remove(shape._element)
    definitions=[
        ('Definition: depth pass rate','留出有效像素中，深度误差 <5 cm\n的比例；缺失预测计为失败。',900,380,310,33,11.5),
        ('Definition: F-score','5 cm 邻域下的精确率 P 与召回率 R：\nP：重建点被参考点匹配的比例；\nR：参考点被重建点覆盖的比例。\nF = 2PR / (P + R)\n参考：全 300 帧粗 TSDF 代理模型。',900,529,310,118,12.5)
    ]
    for name,value,x,y,w,h,size in definitions:
        sh=slide.shapes.add_textbox(px(x),px(y),px(w),px(h));sh.name=name
        tf=sh.text_frame;tf.clear();tf.word_wrap=True;tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0;tf.vertical_anchor=MSO_ANCHOR.TOP
        for i,line in enumerate(value.split('\n')):
            para=tf.paragraphs[0] if i==0 else tf.add_paragraph()
            para.space_before=Pt(0);para.space_after=Pt(0);para.line_spacing=1.05
            r=para.add_run();r.text=line;r.font.name='Microsoft YaHei';r.font.size=Pt(size);r.font.color.rgb=RGBColor.from_string('242424')
            etree.SubElement(r._r.get_or_add_rPr(),'{http://schemas.openxmlformats.org/drawingml/2006/main}ea',typeface='Microsoft YaHei')
    xml=etree.tostring(slide._element,encoding='UTF-8',xml_declaration=True,standalone=True)
    candidate=BUILD/'candidate.pptx'
    with ZipFile(backup) as zin,ZipFile(candidate,'w') as zout:
        zout.comment=zin.comment
        for info in zin.infolist():zout.writestr(copy.copy(info),xml if info.filename==part else zin.read(info.filename))
    with ZipFile(backup) as before,ZipFile(candidate) as after:
        assert before.namelist()==after.namelist()
        changed=[n for n in before.namelist() if before.read(n)!=after.read(n)]
        assert changed==[part],changed
    q=Presentation(candidate);assert len(q.slides)==len(p.slides)
    assert {s.name for s in q.slides[8].shapes if s.name in names}==names
    receipt=dict(source=str(SOURCE),source_sha256=original_hash,backup=str(backup),candidate=str(candidate),candidate_sha256=sha(candidate.read_bytes()),
        changed_package_members=changed,slide_count=len(p.slides),all_other_slide_media_notes_and_relationship_parts_byte_identical=True)
    (BUILD/'verification.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(receipt,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
