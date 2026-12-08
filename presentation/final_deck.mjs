import fs from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
const ROOT=fileURLToPath(new URL('../',import.meta.url));
const A=ROOT+'output/presentation_final/assets/';
const P='#670775',B='#326B9B',T='#242424',LIGHT='#F5EFF6';
function tx(s,text,x,y,w,h,size=21,color=T,bold=false,align='left'){
 const z=s.shapes.add({geometry:'textbox',name:text.slice(0,35),position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 z.text=text;z.text.style={fontFamily:'Microsoft YaHei',fontSize:size+'pt',color,bold,alignment:align,verticalAlignment:'middle',insets:0,wrap:true};return z;
}
function box(s,x,y,w,h,fill=LIGHT,line=P){return s.shapes.add({geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:{fill:line,width:1}});}
function arrow(s,x,y,w=40,h=23){s.shapes.add({geometry:'rightArrow',position:{left:x,top:y,width:w,height:h},fill:P,line:{fill:'none',width:0}});}
function pic(s,path,x,y,w,h,alt){return s.images.add({path,position:{left:x,top:y,width:w,height:h},fit:'contain',alt});}
function table(s,values,x,y,w,h,widths,size=17){
 const t=s.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width:w,height:h,values,columnWidths:widths});
 t.borders.assign({fill:'#D6C7D9',width:.7,style:'solid'});
 for(let r=0;r<values.length;r++)for(let c=0;c<values[0].length;c++){
  const cell=t.getCell(r,c);cell.fill=r===0?P:r%2?'#FFFFFF':LIGHT;
  cell.text.style={fontFamily:'Microsoft YaHei',fontSize:size+'pt',color:r===0?'#FFFFFF':T,bold:r===0,verticalAlignment:'middle',insets:{left:10,right:8,top:7,bottom:7}};
 }
 return t;
}
function heading(s,section,title,page){tx(s,section,54,27,1080,74,29,'#FFFFFF');tx(s,title,60,144,1160,55,26,P,true);tx(s,String(page).padStart(2,'0'),1175,653,45,25,11,T,false,'right');}
function bullet(s,num,title,body,x,y,w){tx(s,num,x,y,52,48,31,P,true);tx(s,title,x+64,y,w-64,45,23,P,true);const b=tx(s,body,x+64,y+53,w-64,95,19);b.text.style={fontFamily:'Microsoft YaHei',fontSize:'19pt',color:T,alignment:'left',verticalAlignment:'top',insets:0,wrap:true};}
const sources={3:'Curless & Levoy, SIGGRAPH 1996: https://graphics.stanford.edu/papers/volrange/\nKinectFusion, ISMAR 2011: https://www.cs.jhu.edu/~misha/ReadingSeminar/Papers/Newcombe11.pdf\nVox-Fusion, ISMAR 2022: https://arxiv.org/abs/2210.15858\nKazhdan & Hoppe, TOG 2013: https://hhoppe.com/screenedpoisson.pdf'};
export async function author({presentation,input}){
 const content=JSON.parse(await fs.readFile(ROOT+'presentation/content_final.json','utf8'));
 const data=JSON.parse(await fs.readFile(ROOT+'presentation/data_final.json','utf8'));
 const old=JSON.parse(await fs.readFile(ROOT+'experiments/combined_selection_fine_results.json','utf8'));
 if(input.structure)presentation.slides.keep(Array.from({length:11},(_,i)=>i));
 for(let i=input.start;i<=input.end;i++){
  const s=presentation.slides.getItem(i),c=content[i];
  s.speakerNotes.text=c.note+'\n\n'+(sources[i]||'数据与实现：EXPERIMENTS.md；experiments/combined_completion_results.json；experiments/three_combined_results.json；config/pipeline.json。');
  if(i===0)continue;
  const snap=presentation.toSnapshot().slides[i];
  for(const type of ['shapes','images','tables','charts','widgets'])for(const el of snap[type]||[])presentation.delete(el.aid);
  s.setLayout(presentation.layouts.getById('/ppt/slideLayouts/slideLayout7.xml'));
  heading(s,c.section,c.title,i+1);
  if(i===1){
   pic(s,A+'room_rgb.png',60,226,270,203,'真实 room RGB 输入');
   pic(s,A+'room_depth.png',350,226,270,203,'对应深度图');
   arrow(s,642,305,48,28);
   pic(s,A+'intro_model.png',714,206,498,265,'由真实 RGB-D 生成的 room 模型');
   tx(s,'RGB：表面外观',60,440,270,35,18,B,true);tx(s,'Depth：空间距离',350,440,290,35,18,P,true);
   tx(s,'内参反投影＋位姿对齐 → 带颜色的三维网格',714,478,498,50,18,T);
   const apps=[['具身智能','空间地图支撑导航、避障与操作'],['增强现实','利用场景几何处理遮挡和碰撞'],['空间数字化','记录室内结构并支持测量与展示']];
   apps.forEach(([h,b],j)=>{tx(s,h,60+j*400,548,365,40,22,P,true);tx(s,b,60+j*400,591,360,52,18);});
  }
  if(i===2){
   bullet(s,'01','观测冗余','相邻视角存在大量重复。\n预算优先覆盖新区域。',60,232,360);
   bullet(s,'02','细节损失','粗体素限制局部细节。\n需更精细的表面表达。',460,232,360);
   bullet(s,'03','表面缺失','遮挡与空洞造成缺失。\n补面需约束错误外推。',860,232,360);
   box(s,60,459,1160,104,'#FFFFFF',P);
   tx(s,'研究目标',84,477,180,55,24,P,true);
   tx(s,'在固定融合帧数下，提高重建的覆盖程度与几何准确性。',267,475,919,60,24);
   tx(s,'统一输入、相机位姿和帧数预算，对比完整流程与均匀选帧＋普通重建。',60,590,1150,47,20);
  }
  if(i===3){
   table(s,[['相关工作','关键思想','在本项目中的应用'],['TSDF / KinectFusion\n1996 / 2011','多视角距离场累积融合','用精细体素保留表面结构'],['Vox-Fusion\n2022','关注新增几何观测与地图覆盖','构造输入视角的重投影覆盖目标'],['Screened Poisson\n2013','由点与法线恢复连续表面','补面后按观测支撑范围裁剪']],60,229,1160,325,[310,400,450],20);
   tx(s,'覆盖选择  →  精细融合  →  受限补面',60,586,1160,48,26,P,true,'center');
  }
  if(i===4){
   const steps=[['RGB-D＋位姿','统一像素与世界坐标'],['融合选帧','覆盖目标＋质量约束'],['精细 TSDF','1 cm 体素融合'],['受限 Poisson','连续表面＋支撑裁剪']];
   steps.forEach(([h,b],j)=>{const x=60+j*300;box(s,x,246,260,130,j?LIGHT:'#FFFFFF');tx(s,h,x+12,258,236,48,22,P,true,'center');tx(s,b,x+12,315,236,48,17,T,false,'center');if(j<3)arrow(s,x+270,299,24,22);});
   tx(s,'实验组 Adaptive',60,417,300,50,23,P,true);tx(s,'选出 K=⌈ρN⌉ 帧，串联三个模块生成最终网格。',365,417,840,50,21);
   tx(s,'对照组 Baseline',60,496,300,50,23,B,true);tx(s,'按时间均匀选择同样 K 帧，使用 3 cm 普通 TSDF。',365,496,840,50,21);
   tx(s,'相同输入与融合帧数，比较完整重建流程。',60,597,1150,42,22,P,true);
  }
  if(i===5){
   tx(s,'从均匀锚点出发，在时间区间内交换帧',60,222,1160,43,23,P,true);
   const baseline=old.metrics.find(r=>r.scene==='room'&&r.budget===.15&&r.method==='uniform_coarse').indices;
   const adaptive=old.metrics.find(r=>r.scene==='room'&&r.budget===.15&&r.method==='fusion_fine').indices;
   [['均匀',baseline,B],['融合',adaptive,P]].forEach(([label,ids,color],row)=>{const y=295+row*68;tx(s,label,60,y-8,105,42,19,color,true);box(s,180,y+13,1030,2,'#CCC4CE','#CCC4CE');ids.forEach(k=>box(s,180+k/299*1030,y,3,28,color,color));});
   tx(s,'aᵢⱼ：投影深度差小于 5 cm 时，对该观测的支持强度',60,418,1160,38,20,P,true);
   tx(s,'G(S) = Σⱼ [1 − exp(−Σᵢ∈ₛ aᵢⱼ / 0.5)]',60,457,1160,40,23,P,true);
   tx(s,'覆盖收益逐渐饱和',60,505,340,42,22,P,true);tx(s,'减少已充分观测区域的奖励。\n优先补充覆盖不足的观测。',60,550,340,83,18);
   tx(s,'质量约束',462,505,340,42,22,P,true);tx(s,'深度有效率与局部可靠率\n相对锚点最多降低 3 个百分点。',462,550,340,83,18);
   tx(s,'固定预算与轨迹覆盖',864,505,350,42,22,P,true);tx(s,'保留首尾、维持时间区间配额；本例两种方法均融合 45 帧。',864,550,350,83,18);
  }
  if(i===6){
   const grid=(x,y,n)=>{const side=240/n;for(let row=0;row<n;row++)for(let col=0;col<n;col++){const d=Math.hypot((col+.5)/n-.12,(row+.5)/n-.88)-.8;const fill=d<-.08?'#DBC8DF':d>.08?'#D5E4EF':'#A88AB4';box(s,x+col*side,y+row*side,side,side,fill,'#FFFFFF');}};
   tx(s,'普通 TSDF：3 cm',60,225,310,45,23,B,true,'center');tx(s,'精细 TSDF：1 cm',440,225,310,45,23,P,true,'center');
   grid(95,289,4);grid(475,289,12);arrow(s,366,391,52,28);
   tx(s,'同一物理区域，使用更密的体素表达表面',60,552,720,48,20,T,false,'center');
   tx(s,'多视角距离场融合',850,251,350,45,23,P,true);tx(s,'把观测到的截断表面距离累积到体素中，形成统一几何。',850,307,350,105,20);
   tx(s,'保留细节并输出法线',850,435,350,45,23,P,true);tx(s,'体素 1 cm，截断距离 9 cm。\n输出点与法线，供补面使用。',850,490,350,118,20);
  }
  if(i===7){
   pic(s,A+'poisson_baseline.png',60,225,510,300,'精细 TSDF 实际网格');pic(s,A+'poisson_adaptive.png',700,225,510,300,'受限 Poisson 后实际网格');arrow(s,605,360,50,28);
   tx(s,'精细 TSDF：局部表面与法线',60,530,510,45,20,B,true,'center');tx(s,'Poisson：连续表面＋支撑裁剪',700,530,510,45,20,P,true,'center');
   tx(s,'点＋法线恢复连续表面',60,601,365,44,20,P,true);
   tx(s,'裁剪至输入点包围盒',450,601,340,44,20,P,true);
   tx(s,'删除距输入点超过 6 cm 的顶点',825,601,390,44,19,P,true);
  }
  if(i===8){
   // A static poster remains visible in exports; the live widget contains the actual MP4.
   pic(s,A+'room_comparison_120.png',60,215,800,450,'room15输入视频与两模型同步旋转对比');
   tx(s,'5 cm 深度通过率',900,227,310,40,20,P,true);tx(s,'74.76% → 81.85%',900,277,310,51,25,P,true);tx(s,'+7.09 个百分点',900,335,310,44,22,P,true);
   tx(s,'F-score@5 cm',900,415,310,40,20,B,true);tx(s,'80.93% → 87.04%',900,464,310,51,25,B,true);
   tx(s,'300 输入 / 90 留出\n320×240 · 已知位姿',900,553,310,88,18);
   if(input.embedVideo){
    const video=(await fs.readFile(ROOT+'output/presentation_final/room15_同步旋转对比.mp4')).toString('base64');
    const poster=(await fs.readFile(A+'room_comparison_120.png')).toString('base64');
    const html=`<!doctype html><meta charset="utf-8"><style>html,body{margin:0;width:100%;height:100%;background:white}video{width:100%;height:100%;object-fit:contain}</style><video controls playsinline preload="metadata" poster="data:image/png;base64,${poster}" src="data:video/mp4;base64,${video}"></video>`;
    if(Buffer.byteLength(html)>5*1024*1024)throw Error('Video widget exceeds5MiB');
    s.widgets.add({name:'room15同步旋转视频',html,position:{left:60,top:215,width:800,height:450}});
   }
  }
  if(i===9){
   tx(s,'阶段对比 · room，15% 预算',60,223,550,45,22,P,true);
   const labels=['均匀＋普通 TSDF','融合选帧＋精细 TSDF','完整流程＋受限补面'];
   table(s,[['方法','深度通过率','F@5cm'],...data.room_ablation.map((r,k)=>[labels[k],(r.holdout_within_5cm*100).toFixed(2)+'%',(r.fscore_5cm*100).toFixed(2)+'%'])],60,287,550,265,[280,140,130],17);
   tx(s,'更多场景 · 两档预算平均提升',655,223,565,45,22,P,true);
   const names={room:'room',desk:'desk',fr1_xyz:'xyz',fr1_plant:'plant',fr3_office:'office'};
   const more=table(s,[['场景','深度提升 / 百分点','F提升 / 百分点'],...data.mean_results.map(r=>[names[r.scene],'+'+r.depth_pp.toFixed(2),'+'+r.fscore_pp.toFixed(2)])],655,287,565,300,[155,215,195],17);
   for(const col of [1,2])more.getCell(0,col).text.style={fontFamily:'Microsoft YaHei',fontSize:'16pt',color:'#FFFFFF',bold:true,verticalAlignment:'middle',insets:{left:10,right:8,top:7,bottom:7}};
   tx(s,'逐步加入模块，提高 room 的观测解释率。',60,585,550,65,19,P,true);
   tx(s,'均值取 15% / 30% 等权平均；\n深度检验与代理几何指标共同评价。',655,605,565,58,17);
  }
  if(i===10){
   bullet(s,'01','跨场景稳定性','收益因场景而异，继续将深度可靠性纳入覆盖目标。',60,238,1130);
   bullet(s,'02','错误补面与位姿误差','用多视角一致性抑制虚假表面，并验证定位误差下的重建表现。',60,379,1130);
   bullet(s,'03','计算与内存成本','复用投影特征、减少重复计算，结合并行处理控制开销。',60,520,1130);
  }
 }
}
