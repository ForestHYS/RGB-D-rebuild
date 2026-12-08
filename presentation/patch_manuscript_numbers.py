# -*- coding: utf-8 -*-
"""Preserve the user's current Word manuscript; patch quantities and slide9 speech."""
import re,json,hashlib,copy
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile
from lxml import etree

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/presentation_local'
BUILD=ROOT/'tmp/manuscript_numbers';BUILD.mkdir(parents=True,exist_ok=True)
W='http://schemas.openxmlformats.org/wordprocessingml/2006/main'
NS={'w':W};SPACE='{http://www.w3.org/XML/1998/namespace}space'
def sha(b):return hashlib.sha256(b).hexdigest()
def texts(p):return p.findall('.//w:t',NS)
def string(p):return ''.join(t.text or '' for t in texts(p))

def replace_span(p,start,end,value):
    nodes=texts(p);position=0;spans=[]
    for t in nodes:
        s=t.text or '';spans.append((t,position,position+len(s)));position+=len(s)
    affected=[item for item in spans if item[2]>start and item[1]<end]
    assert affected
    first=affected[0];last=affected[-1]
    prefix=(first[0].text or '')[:start-first[1]]
    suffix=(last[0].text or '')[end-last[1]:]
    first[0].text=prefix+value+(suffix if first[0] is last[0] else '')
    first[0].set(SPACE,'preserve')
    for t,_,_ in affected[1:]:t.text=suffix if t is last[0] else '';t.set(SPACE,'preserve')

def main():
    source=OUT/'汇报讲稿.docx';raw=source.read_bytes();stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    backup=BUILD/f'before_{stamp}.docx';backup.write_bytes(raw)
    oldtxt=OUT/'汇报讲稿.txt'
    (BUILD/f'before_{stamp}.txt').write_bytes(oldtxt.read_bytes())
    ppt=OUT/'RGB-D重建汇报_本地版.pptx';ppt_hash=sha(ppt.read_bytes())
    with ZipFile(source) as z:xml=etree.fromstring(z.read('word/document.xml'))
    paragraphs=xml.findall('w:body/w:p',NS);old=[string(p) for p in paragraphs]
    mapping={
        '百分之七十四点七六':'74.76%','百分之八十一点八五':'81.85%',
        '百分之八十七点零四':'87.04%','百分之八十点九三':'80.93%',
        '百分之八十点一九':'80.19%','百分之十五':'15%','百分之三十':'30%',
        '三百二十乘二百四十':'320×240','五十四点四六毫米':'54.46 mm','五十二点零八毫米':'52.08 mm',
        '七点零九个百分点':'7.09 个百分点','四十五帧':'45 帧','三百个':'300 个','九十个':'90 个',
        '一厘米':'1 cm','三厘米':'3 cm','五厘米':'5 cm','六厘米':'6 cm','九厘米':'9 cm',
        '第一个':'第1个','第二个':'第2个','第三个':'第3个','第一':'第1','第二':'第2','第三':'第3',
        '三个':'3个','两个':'2个','两种':'2种','两类':'2类','两条':'2条','两张':'2张','两档':'2档','两层':'2层','一张':'1张','一个':'1个'
    }
    pattern=re.compile('|'.join(re.escape(k) for k in sorted(mapping,key=len,reverse=True)))
    counts={}
    for p in paragraphs:
        before=string(p)
        for match in reversed(list(pattern.finditer(before))):
            counts[match[0]]=counts.get(match[0],0)+1
            replace_span(p,match.start(),match.end(),mapping[match[0]])
        assert string(p)==pattern.sub(lambda m:mapping[m[0]],before)
    marker=next(i for i,p in enumerate(paragraphs) if string(p)=='（第9页）')
    speech=paragraphs[marker+1];body=string(speech)
    assert body.startswith('先看 room 的15%预算。')
    definitions=('先说明2个评估指标。深度通过率衡量模型对留出观测的解释能力：预测深度与实测深度的绝对误差小于5 cm算通过，分母是全部有效实测像素，缺失预测算失败。'
        'F-score是三维几何精确率和召回率的调和平均。精确率看重建点是否接近参考点，召回率看参考点是否被重建结果覆盖，两者都使用5 cm距离阈值。参考是全300帧粗TSDF代理模型。')
    replace_span(speech,0,len('先看 room 的15%预算。'),definitions+'接着看 room 的15%预算。')
    new=[string(p) for p in paragraphs]
    assert [s for s in new if re.fullmatch(r'（第\d+页）',s)]==[s for s in old if re.fullmatch(r'（第\d+页）',s)]
    for i,(before,after) in enumerate(zip(old,new)):
        if i!=marker+1:assert after==pattern.sub(lambda m:mapping[m[0]],before)
    assert not re.search(r'百分之[零一二三四五六七八九十百]+|[零一二三四五六七八九十百]+点[零一二三四五六七八九]+|[一二三四五六七八九十百]+厘米', '\n'.join(new))
    candidate=BUILD/'candidate.docx'
    replacement=etree.tostring(xml,xml_declaration=True,encoding='UTF-8',standalone=True)
    with ZipFile(backup) as zin,ZipFile(candidate,'w') as zout:
        zout.comment=zin.comment
        for info in zin.infolist():zout.writestr(copy.copy(info),replacement if info.filename=='word/document.xml' else zin.read(info.filename))
    with ZipFile(backup) as a,ZipFile(candidate) as b:
        assert [n for n in a.namelist() if a.read(n)!=b.read(n)]==['word/document.xml']
    txt='\n\n'.join('\n'.join(new[i:i+2]) for i in range(0,len(new),2))+'\n'
    (BUILD/'candidate.txt').write_text(txt,encoding='utf8')
    receipt=dict(source=str(source),source_sha256=sha(raw),txt_source=str(oldtxt),txt_source_sha256=sha(oldtxt.read_bytes()),backup=str(backup),
        ppt_path=str(ppt),ppt_sha256=ppt_hash,candidate=str(candidate),candidate_sha256=sha(candidate.read_bytes()),
        number_replacements=sum(counts.values()),replaced_phrases=counts,page9=string(speech),preserved_user_edits=True,
        changed_docx_parts=['word/document.xml'],styles_headers_media_and_other_parts_unchanged=True)
    (BUILD/'verification.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf8')
    print('Patched',sum(counts.values()),'number occurrences; preserved current user-edited text and Word formatting.')
    print('第9页：'+string(speech))

if __name__=='__main__':main()
