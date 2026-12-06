import fs from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
const ROOT=fileURLToPath(new URL('../',import.meta.url));
const A=ROOT+'output/tum_demo/';
const P='#670775',T='#242424',M='#555555';
const font={typeface:'Microsoft YaHei',fontSize:16,fill:'#333333'};
function tx(s,text,x,y,w,h,size=22,color=T,bold=false,align='left'){
 const z=s.shapes.add({geometry:'textbox',name:text.slice(0,30),position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 z.text=text;z.text.style={fontFamily:'Microsoft YaHei',fontSize:size+'pt',color,bold,alignment:align,verticalAlignment:'middle',insets:0,wrap:true};return z;
}
function pic(s,path,x,y,w,h,alt){s.images.add({path,position:{left:x,top:y,width:w,height:h},fit:'contain',alt});}
function table(s,values,x,y,w,h,widths,size=18){
 const t=s.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width:w,height:h,values,columnWidths:widths});
 t.borders.assign({fill:'#D8D0DC',width:.65,style:'solid'});
 for(let r=0;r<values.length;r++)for(let c=0;c<values[0].length;c++){const z=t.getCell(r,c);z.fill=r===0?P:r%2?'#FFFFFF':'#F2EEF3';z.text.style={fontFamily:'Microsoft YaHei',fontSize:size+'pt',color:r===0?'#FFFFFF':T,bold:r===0,verticalAlignment:'middle',insets:{left:12,right:10,top:8,bottom:8}};}
 return t;
}
function foot(s,text,n){tx(s,text,60,641,1100,38,12,M);tx(s,String(n).padStart(2,'0'),1180,646,40,28,12,M,false,'right');}
function row(data,method){return data.rows.find(r=>r.kind==='budget'&&r.budget===.15&&r.method===method);}
function budgetChart(s,data,left){
 s.charts.add('scatter',{position:{left,top:216,width:560,height:333},
  series:[['uniform','均匀','#4C78A8'],['motion','运动','#D98B39'],['adaptive','自适应',P]].map(([k,name,color])=>({name,xValues:[10,15,20,30,40],values:data.rows.filter(r=>r.kind==='budget'&&r.method===k).map(r=>r.fscore_5cm),line:{fill:color,width:2.5},marker:{symbol:'circle',size:6,fill:color}})),
  scatterOptions:{style:'lineWithMarkers'},hasLegend:true,legend:{position:'bottom',textStyle:font},
  xAxis:{min:10,max:40,majorUnit:10,numberFormatCode:'0',title:{text:'融合帧预算 (%)',textStyle:font},textStyle:font},
  yAxis:{min:.65,max:1,majorUnit:.1,numberFormatCode:'0.00',title:{text:'代理 F@5cm',textStyle:font},textStyle:font,majorGridlines:{fill:'#DED9E0',width:.7}},
  chartFill:'#FFFFFF',plotAreaFill:'#FFFFFF'});
}
export async function author({presentation,input}){
 const content=JSON.parse(await fs.readFile(ROOT+'presentation/content_tum.json','utf8'));
 const summary=JSON.parse(await fs.readFile(ROOT+'output/tum_experiments/summary.json','utf8'));
 for(let i=input.start;i<=input.end;i++){
  let s;if(i<presentation.slides.items.length)s=presentation.slides.getItem(i);else{s=presentation.slides.add();s.setLayout(presentation.layouts.getById('/ppt/slideLayouts/slideLayout7.xml'));}
  const c=content[i];
  if(i!==0){const snap=presentation.toSnapshot().slides[i];for(const type of ['shapes','images','charts','tables'])for(const el of snap[type]||[])presentation.delete(el.aid);tx(s,c.title,54,27,1090,74,29,'#FFFFFF');}
  s.speakerNotes.text=`第 ${i+1} 页 | ${c.seconds} 秒 | ${c.who}\n${c.note}\n\n来源：${c.sources||'本项目 EXPERIMENTS.md；output/tum_experiments/summary.json、各实验 selection.json 与 mesh.ply；rgbd_keyframes/selection.py。'}${i===8?'\n视频：project/output/tum_demo/TUM真实场景演示.mp4；独立 MP4，排练前打开播放器，播放后返回汇报。':''}`;
  if(i===0)continue;
  if(i===1){
   tx(s,'固定融合预算，保留有价值的观测',60,160,1110,55,27,P,true);
   pic(s,A+'desk_rgb.png',60,246,280,210,'TUM desk 实际 RGB 帧');pic(s,A+'desk_depth.png',365,246,280,210,'对应深度图');
   tx(s,'RGB：纹理与清晰度',60,476,280,42,18,M,false,'center');tx(s,'Depth：像素到表面的距离',350,476,310,42,18,M,false,'center');
   tx(s,'连续帧存在冗余\n\n均匀抽帧可能漏掉有效视角\n\n选帧本身也有计算成本',715,246,485,265,23);
   tx(s,'研究问题：同样的融合帧数，能否获得更好的质量与总耗时？',60,563,1150,55,24,P);
   foot(s,'实拍输入来自 TUM fr1/desk。当前资源约束以融合帧数表示。',i+1);
  }
  if(i===2){
   table(s,[['工作','相关思想','本项目的关系'],['Curless–Levoy 1996','多视角距离场融合','固定 TSDF 后端'],['KinectFusion 2011','相机跟踪与稠密融合','RGB-D 重建基础'],['ORB-SLAM2 2017','关键帧地图与冗余控制','关键帧思想参考']],60,174,1160,294,[300,400,460],20);
   tx(s,'项目定位：给定位姿，在固定帧预算内比较选帧策略',62,514,1150,56,25,P,true);
   tx(s,'可解释启发式，不训练网络；文献系统不作为本次运行基线',62,582,1150,42,20,M);
   foot(s,'完整文献信息与链接见本页演讲者备注及讲稿附录。',i+1);
  }
  if(i===3){
   tx(s,'01  同步 RGB-D 与位姿',60,164,355,48,23,P,true);tx(s,'02  评分与预算选帧',460,164,350,48,23,P,true);tx(s,'03  TSDF 融合',860,164,350,48,23,P,true);
   pic(s,A+'desk_rgb.png',60,239,155,150,'真实RGB');pic(s,A+'desk_depth.png',235,239,155,150,'真实深度');
   tx(s,'质量门控\n信息评分\n位姿与时间覆盖',470,240,335,145,23);pic(s,A+'desk_adaptive.png',835,225,385,285,'45帧实际TSDF网格');
   tx(s,'像素反投影 + 位姿变换\n对齐多帧三维观测',60,446,355,115,22);
   tx(s,'K = ⌈ρN⌉\nN：输入帧数\nρ：预算比例',460,433,350,145,22);
   tx(s,'固定 Open3D 后端\n输出点云与网格',860,523,350,82,20);
   foot(s,'当前范围：离线选帧与融合；使用已知位姿，不包含在线定位和回环。',i+1);
  }
  if(i===4){
   tx(s,'sᵢ = 0.4 mᵢ + 0.4 nᵢ + 0.2 qᵢ',60,160,1110,65,30,P,true);
   table(s,[['评分项','计算依据'],['运动 m','平移 / 8 cm、旋转 / 8° 的均值，上限 1'],['新颖度 n','(1 − 重叠率) × min(有效深度比例 / 0.6, 1)'],['质量 q','归一化清晰度与有效深度比例的均值']],60,247,825,281,[175,650],18);
   pic(s,A+'room_rgb.png',930,234,258,194,'TUM room RGB');pic(s,A+'room_depth.png',930,437,258,194,'TUM room 深度空洞');
   tx(s,'门控：清晰度 ≥ 10，深度有效率 ≥ 25%\n稀疏深度重投影估计重叠；参考帧按分数与间隔更新',60,552,825,75,18,M);
   foot(s,'清晰度采用灰度 Laplacian 方差，归一化目标 100；首尾帧保留。实拍实验未重新调权重。',i+1);
  }
  if(i===5){
   tx(s,'效用 = 0.55 × 评分 + 0.30 × 位姿覆盖 + 0.15 × 时间覆盖',60,155,1160,65,23,P,true);
   pic(s,ROOT+'output/tum_experiments/selection_timeline.png',70,230,1140,344,'真实desk和room的45帧选帧时间分布');
   tx(s,'保留首尾帧，迭代补充覆盖不足的视角',60,589,1140,38,22);
   foot(s,'位姿距离按 8 cm / 8° 归一化并截断到 1；时间间隔除以 N−1。当前为离线预算方法。',i+1);
  }
  if(i===6){
   table(s,[['设置','TUM fr1/desk + fr1/room'],['输入 / 留出','每场景 300 / 40 帧，320 × 240'],['有效轨迹跨度','desk 19.84 s；room 45.37 s'],['重建参数','体素 3 cm；截断 9 cm；深度上限 4 m'],['预算与基线','10 / 15 / 20 / 30 / 40%；均匀、运动、自适应'],['补充验证','消融、随机 5 种子、留出深度、计时复测']],60,172,790,365,[210,580],18);
   pic(s,A+'desk_rgb.png',901,167,290,218,'desk实际桌面场景');pic(s,A+'room_rgb.png',901,402,290,218,'room实际房间场景');
   tx(s,'冻结评分参数；所有方法共享相同输入与真值位姿',60,563,805,60,21,P,true);
   foot(s,'覆盖同步后完整有效轨迹，包含首尾有效帧；原始缺少匹配深度或位姿的时间段不纳入。',i+1);
  }
  if(i===7){
   tx(s,'desk：15% 预算 +6.02 个百分点',60,156,570,52,23,P,true);tx(s,'room：15% 预算 −1.61 个百分点',670,156,550,52,23,P,true);
   budgetChart(s,summary.desk,55);budgetChart(s,summary.room,660);
   tx(s,'0.8567 → 0.9169',120,565,450,42,24,P,true,'center');tx(s,'0.8288 → 0.8126',735,565,420,42,24,T,true,'center');
   foot(s,'300 帧模型为代理参考；差值按未舍入数计算。desk 40% 运动基线只选到 100 帧（上限 120）。',i+1);
  }
  if(i===8){
   tx(s,'desk · 桌面近景',60,154,550,45,24,P,true);tx(s,'room · 房间结构',665,154,550,45,24,P,true);
   pic(s,A+'desk_poster.png',55,210,565,318,'desk输入和实际自适应模型，视频终帧');pic(s,A+'room_poster.png',660,210,565,318,'room输入和实际自适应模型，视频终帧');
   tx(s,'32 秒演示：RGB / 深度输入 → 45 帧逐步融合 → 模型旋转',60,559,1160,53,24,P,true);
   foot(s,'配套视频：TUM真实场景演示.mp4。画面为实际输出；离线过程回放，不代表实时性能。',i+1);
  }
  if(i===9){
   const vals=[['场景','方法','代理 F@5cm ↑','留出 5cm 内 ↑','MAE mm ↓']];
   for(const name of ['desk','room'])for(const method of ['uniform','adaptive']){const r=row(summary[name],method);vals.push([name,method==='uniform'?'均匀':'自适应',r.fscore_5cm.toFixed(4),r.holdout_within_5cm.toFixed(4),(r.holdout_mae_m*1000).toFixed(1)]);}
   table(s,vals,60,178,1160,286,[175,225,250,260,250],21);
   tx(s,'desk 留出比例 −2.35 个百分点；room −9.81 个百分点',60,502,1160,55,25,P,true);
   tx(s,'当前证据不支持“自适应方法整体更准确”',60,575,1160,44,24);
   foot(s,'40 个留出视角；未覆盖像素记为未通过。MAE 仅在覆盖像素上计算，覆盖率与全预算结果见报告。',i+1);
  }
  if(i===10){
   const variants=[['完整方法','adaptive'],['去质量评分 / 门控','no_quality'],['去新颖度评分','no_novelty'],['去运动评分','no_motion_score'],['只按分数选帧','score_only']];
   table(s,[['15% 预算变体','desk F@5cm','room F@5cm'],...variants.map(([label,key])=>[label,...['desk','room'].map(name=>{const r=key==='adaptive'?row(summary[name],key):summary[name].rows.find(x=>x.method===key);return r.fscore_5cm.toFixed(4);})])],60,180,760,336,[340,210,210],19);
   tx(s,'desk：覆盖选择有收益\n\nroom：移除运动评分反而更好\n\n固定权重存在跨场景失配',875,197,350,300,22,P,true);
   tx(s,'随机 5 种子 F@5cm：desk 0.7993 ± 0.0139；room 0.7465 ± 0.0265',60,553,1150,56,20);
   foot(s,'剩余权重重新归一化。各阶段仍共享位姿/深度信息；± 为种子间样本标准差，非泛化置信区间。',i+1);
  }
  if(i===11){
   const methods=[['全 300 帧','all'],['均匀 45 帧','uniform'],['自适应 45 帧 · 优化前','adaptive_before'],['自适应 45 帧 · 优化后','adaptive_after']];
   table(s,[['选帧 + 重建合计','desk / s','room / s'],...methods.map(([label,key])=>[label,...['desk','room'].map(n=>summary[n].timing.find(x=>x.method===key).total_seconds_median.toFixed(3))])],60,173,770,305,[390,190,190],20);
   tx(s,'选帧耗时 ↓约 80%',886,181,330,72,27,P,true);tx(s,'复用深度与参考点\n\n最近距离增量更新\n\nO(NK²) → O(NK)',886,280,330,235,22);
   tx(s,'10 组真实序列检查：选帧索引与评分不变',60,514,780,51,23,P,true);
   tx(s,'减少融合帧数，不自动等于总流程更快',60,577,1140,48,25);
   foot(s,'预热 1 轮后交替顺序复测 5 次，取中位数；不含评价、导出与渲染。N 为候选数，K 为选帧数。',i+1);
  }
  if(i===12){
   table(s,[['已经确认','仍需解决','优先改进'],['真实数据流程与演示','跨场景收益不稳定','均匀覆盖作为保底'],['desk 代理指标改善','留出一致性仍落后','按新增表面选帧'],['选帧实现显著加速','总成本优势不稳定','独立验证序列调参']],60,180,1160,330,[386,387,387],22);
   tx(s,'评价质量收益，也评价泛化能力和选帧自身成本',60,552,1160,60,27,P,true,'center');
   foot(s,'研究边界：两个实拍场景、已知位姿、低分辨率；暂无独立扫描真值、动态场景或多机器验证。',i+1);
  }
 }
 return {slides:presentation.slides.items.length,updated:[input.start,input.end],seconds:content.reduce((a,x)=>a+x.seconds,0)};
}
