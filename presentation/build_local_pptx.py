# -*- coding: utf-8 -*-
"""Local editable PPTX with native embedded videos and expanded Poisson mathematics."""
import json,copy,hashlib
from pathlib import Path
from lxml import etree
from pptx import Presentation
from pptx.util import Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN,MSO_ANCHOR
from pptx.oxml.xmlchemy import OxmlElement

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/presentation_local';BUILD=OUT/'build'
P='670775';T='242424';B='326B9B'
NS={'a':'http://schemas.openxmlformats.org/drawingml/2006/main','p':'http://schemas.openxmlformats.org/presentationml/2006/main',
    'm':'http://schemas.openxmlformats.org/officeDocument/2006/math','a14':'http://schemas.microsoft.com/office/drawing/2010/main'}
def px(v):return int(v*9525)
def text(s,value,x,y,w,h,size=20,color=T,bold=False,font='Microsoft YaHei',align=PP_ALIGN.LEFT):
    shape=s.shapes.add_textbox(px(x),px(y),px(w),px(h));shape.name=value[:45]
    tf=shape.text_frame;tf.clear();tf.word_wrap=True;tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0
    tf.vertical_anchor=MSO_ANCHOR.MIDDLE
    for i,line in enumerate(value.split('\n')):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph();p.alignment=align
        r=p.add_run();r.text=line;r.font.name=font;r.font.size=Pt(size);r.font.bold=bold;r.font.color.rgb=RGBColor.from_string(color)
        r._r.get_or_add_rPr().append(etree.Element('{'+NS['a']+'}ea',typeface='Microsoft YaHei'))
    return shape

def clear_content(s,page,subtitle):
    for sh in list(s.shapes):
        sh._element.getparent().remove(sh._element)
    text(s,'背景与问题' if page==2 else '方法',54,27,1080,74,29,'FFFFFF')
    text(s,subtitle,60,144,1160,55,26,P,True)
    text(s,f'{page:02}',1175,653,45,25,11,align=PP_ALIGN.RIGHT)

def picture_contain(s,path,x,y,w,h):
    from PIL import Image
    with Image.open(path) as im:ratio=im.width/im.height
    ww=min(w,h*ratio);hh=ww/ratio
    return s.shapes.add_picture(str(path),px(x+(w-ww)/2),px(y+(h-hh)/2),px(ww),px(hh))

def equation(s,mathml,fallback,x,y,w,h,size=21):
    # Office-native editable math; PowerPoint uses the same OMML model as Word.
    transform=etree.XSLT(etree.parse('C:/Program Files/Microsoft Office/root/Office16/MML2OMML.XSL'))
    result=transform(etree.fromstring(('<math xmlns="http://www.w3.org/1998/Math/MathML">'+mathml+'</math>').encode()))
    eq=result.getroot()
    if eq.tag!='{'+NS['m']+'}oMath':eq=eq.find('.//{'+NS['m']+'}oMath')
    assert eq is not None
    sh=text(s,'',x,y,w,h,size,font='Cambria Math');sh.name='Equation: '+fallback
    paragraph=sh.text_frame.paragraphs[0]._p
    pr=paragraph.get_or_add_pPr();d=etree.SubElement(pr,'{'+NS['a']+'}defRPr',sz=str(size*100))
    etree.SubElement(d,'{'+NS['a']+'}latin',typeface='Cambria Math')
    a14=etree.SubElement(paragraph,'{'+NS['a14']+'}m',nsmap={'a14':NS['a14'],'m':NS['m']})
    a14.append(copy.deepcopy(eq))
    return sh

def add_video(s,path,poster,x,y,w,h,name):
    movie=s.shapes.add_movie(str(path),px(x),px(y),px(w),px(h),poster_frame_image=str(poster),mime_type='video/mp4')
    movie.name=name
    # python-pptx emits an empty r:id for the media action; action-only hyperlinks
    # need no relationship. Omit the empty optional attribute for package validity.
    rid='{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'
    for element in movie._element.iter():
        if element.get(rid)=='':del element.attrib[rid]
    # Explicit click-to-play: package video relationship embeds the actual bytes.
    return movie

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    prs=Presentation(BUILD/'base.pptx');assert len(prs.slides)==11
    s=prs.slides[1]
    clear_content(s,2,'RGB-D 重建：从彩色与深度到三维模型')
    intro=ROOT/'20c5a7de-650f-11eb-87d1-a69c0c5d9130.mp4'
    poster=ROOT/'output/presentation_final/assets/intro_video_poster.png'
    add_video(s,intro,poster,60,226,760,760*586/1078,'RGB-D introduction video')
    text(s,'RGB-D 人体重建与交互示例',60,646,760,30,16,align=PP_ALIGN.CENTER)
    text(s,'彩色＋深度输入',868,232,350,42,22,P,True)
    text(s,'外观与空间距离共同提供\n三维重建所需的观测。',868,282,350,75,19)
    text(s,'连续三维模型',868,382,350,42,22,P,True)
    text(s,'从序列中恢复几何形状，\n并进一步描述动态变化。',868,432,350,75,19)
    text(s,'现实应用',868,532,350,42,22,P,True)
    text(s,'数字人、增强现实、\n具身智能与空间建模。',868,582,350,75,19)
    s.notes_slide.notes_text_frame.text='引入视频：用户提供的 20c5a7de-650f-11eb-87d1-a69c0c5d9130.mp4；展示 RGB-D 人体重建和交互。不是本项目的实验输出。'
    s=prs.slides[7]
    clear_content(s,8,'受限 Poisson：由点与法线求连续隐式表面')
    text(s,'1  法线场拟合与采样点约束',60,220,700,38,21,P,True)
    text(s,'由点集 P 与法线插值得到向量场 V(x)。\n求解 χ，使其梯度贴合 V，并约束表面经过采样点。',60,264,715,63,18)
    equation(s,'<mrow><mi>E</mi><mo>(</mo><mi>χ</mi><mo>)</mo><mo>=</mo><msub><mo>∫</mo><mi>Ω</mi></msub><msup><mrow><mo>‖</mo><mo>∇</mo><mi>χ</mi><mo>−</mo><mi mathvariant="bold">V</mi><mo>‖</mo></mrow><mn>2</mn></msup><mi>d</mi><mi>x</mi></mrow>',
        'E(chi) = integral ||grad chi - V||^2 dx',60,334,710,53,22)
    equation(s,'<mrow><mo>+</mo><mi>λ</mi><msub><mo>∑</mo><mrow><msub><mi>p</mi><mi>i</mi></msub><mo>∈</mo><mi>P</mi></mrow></msub><msup><mrow><mo>(</mo><mi>χ</mi><mo>(</mo><msub><mi>p</mi><mi>i</mi></msub><mo>)</mo><mo>−</mo><mi>c</mi><mo>)</mo></mrow><mn>2</mn></msup></mrow>',
        '+ lambda sum (chi(pi)-c)^2',90,385,670,54,22)
    text(s,'χ：隐式指示函数；V：法线场；c：等值面值。\nλ：采样点插值约束权重。无筛选项时 Δχ = ∇·V。',60,442,715,57,16)
    text(s,'2  提取等值面，并限制外推',60,516,700,37,21,P,True)
    text(s,'提取 χ(x)=c 的网格，先裁剪至输入点包围盒，\n再移除距精细 TSDF 点集超过 6 cm 的顶点及关联面。',60,556,715,61,18)
    equation(s,'<mrow><mi>d</mi><mo>(</mo><mi>v</mi><mo>,</mo><mi>P</mi><mo>)</mo><mo>=</mo><munder><mi>min</mi><mrow><mi>p</mi><mo>∈</mo><mi>P</mi></mrow></munder><mo>‖</mo><mi>v</mi><mo>−</mo><mi>p</mi><mo>‖</mo><mo>≤</mo><mn>0.06</mn><mtext> m</mtext></mrow>',
        'd(v,P) = min ||v-p|| <= 0.06 m',60,624,710,44,20)
    text(s,'精细 TSDF',841,218,365,31,18,B,True,align=PP_ALIGN.CENTER)
    picture_contain(s,ROOT/'output/presentation_final/assets/poisson_baseline.png',841,253,365,190)
    text(s,'受限 Poisson 补面',841,451,365,31,18,P,True,align=PP_ALIGN.CENTER)
    picture_contain(s,ROOT/'output/presentation_final/assets/poisson_adaptive.png',841,486,365,190)
    s.notes_slide.notes_text_frame.text='核心能量为 Screened Poisson 的简化表达，整体比例因子和采样权重并入 λ。法线场匹配项加离散采样值约束；不把筛选后的目标直接等同于无筛选 Poisson 方程。来源：https://hhoppe.com/proj/screenedpoisson/。支撑裁剪阈值沿用项目冻结的 0.06m。'
    # Replace the exported static poster on slide9 with a native embedded movie.
    s=prs.slides[8]
    for sh in list(s.shapes):
        if sh.shape_type==13 and abs(sh.left-px(60))<px(3) and abs(sh.top-px(215))<px(3):
            sh._element.getparent().remove(sh._element)
    add_video(s,ROOT/'output/presentation_final/room15_同步旋转对比.mp4',ROOT/'output/presentation_final/assets/room_comparison_120.png',60,215,800,450,'room15 synchronized comparison')
    final=OUT/'RGB-D重建汇报_含视频.pptx';prs.save(final)
    print('Saved local PPTX:',final,flush=True)
    # The spoken manuscript follows the same two requested content changes.
    content=json.loads((ROOT/'presentation/content_final.json').read_text(encoding='utf8'))
    content[1]['note']='先看这个 RGB-D 重建示例。上方是彩色和深度输入，下方是恢复出的三维人体模型，可以看到外观、几何与动作被结合起来。RGB-D 的彩色图描述表面外观，深度图提供空间距离；结合相机内参，可以把像素反投影为三维观测。这类技术可以用于数字人和动作交互，也能扩展到机器人空间感知与室内建模。接下来，我们把关注点放到场景重建：怎样从有限观测中生成覆盖更完整、几何更准确的模型。'
    content[7]['seconds']=65
    content[7]['note']='第三个模块是受限 Poisson 补面。输入是精细 TSDF 提取的点集和法线。首先，把离散法线插值为连续向量场，再寻找一个隐式函数，使函数梯度尽量贴合这个向量场。左侧第一个公式中的积分项就是梯度拟合误差；第二项是采样点上的插值约束，鼓励求出的等值面经过观测到的表面。这里的权重控制两类约束的平衡。求解之后，提取隐式函数等于指定等值面的网格。右侧上下两张图分别是补面前后结果。为了限制无观测区域的外推，我们先按输入点包围盒裁剪，再用最下面的最近邻距离条件，移除距离精细 TSDF 点集超过六厘米的顶点和关联三角形。补面能提高连续性，但也可能引入几何误差，因此需要结合后面的指标判断。'
    (OUT/'content_local.json').write_text(json.dumps(content,ensure_ascii=False,indent=2),encoding='utf8')
    script='\n\n'.join(f'（第{i+1}页）\n'+r['note'] for i,r in enumerate(content))+'\n'
    (OUT/'汇报讲稿.txt').write_text(script,encoding='utf8')
    from docx import Document
    from docx.shared import Mm,Pt as DocPt,RGBColor as DocRGB
    from docx.oxml.ns import qn
    doc=Document();sec=doc.sections[0];sec.page_width=Mm(210);sec.page_height=Mm(297);sec.top_margin=sec.bottom_margin=Mm(20);sec.left_margin=sec.right_margin=Mm(23)
    style=doc.styles['Normal'];style.font.name='Microsoft YaHei';style.font.size=DocPt(12);style.font.color.rgb=DocRGB(0,0,0)
    style.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'Microsoft YaHei');style.paragraph_format.line_spacing=DocPt(21);style.paragraph_format.space_after=DocPt(8)
    for i,row in enumerate(content):
        marker=doc.add_paragraph(f'（第{i+1}页）');marker.paragraph_format.keep_with_next=True;marker.paragraph_format.space_before=DocPt(7)
        doc.add_paragraph(row['note'])
    doc.save(OUT/'汇报讲稿.docx')

if __name__=='__main__':main()
