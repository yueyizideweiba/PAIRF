from pathlib import Path
import os,json,subprocess
root=Path(os.environ['D'])
items=[
('carla/merge','并线制动','为什么尾车提前了 0.60 秒制动？','CARLA 0.9.15　·　Town10HD_Opt　·　六车闭环','前车 F 并入后在 2.25 秒制动。加入新增风险项 P，自车 E 的首次明显制动由 3.30 秒提前到 2.70 秒。后车 R 和尾车 T 依次响应，两车的制动时刻也都提前了 0.60 秒。','7.10 秒，上排尾车追尾，下排两车还相隔 2.23 米。后车自行跟驰。直接计入邻车风险也得到相同制动指令。'),
('carla/queue','队列急停','车队末端的间距从何时开始改变？','CARLA 0.9.15　·　Town10HD_Opt　·　六车闭环','前车 F 在 1.50 秒急刹。计入 P 后，自车 E 从 1.80 秒开始制动，比上排早 0.90 秒。后车 R 和尾车 T 的明显制动也各提前 0.90 秒。','6.40 秒，上排尾车追尾，下排净距为 1.87 米。两组自车均无接触。直接计入邻车风险也能得到相同动作。'),
('carla/cross','路口横穿','同一辆横穿车，三次接触如何发生？','CARLA 0.9.15　·　Town10HD_Opt　·　六车闭环','上排自车滑行，在 3.85 秒碰到横穿车，5.10 秒被后车追尾，6.35 秒尾车撞上后车。下排自车在 0.60 秒开始制动，横穿车先行，十秒内无接触。','这里比较滑行与自车纵向避撞。移除 P 后下排仍能避撞。'),
('real/round','环岛入口','前车与后车的接近峰值相差多久？','rounD　·　录像 21　·　帧 21145–21328','自车 556 跟随货车 555 驶入环岛，后车 557 接近。按每帧实测位置查询，货车的风险场暴露值在第 21232 帧达到峰值，后车的峰值晚了 1.56 秒。','实测轨迹按半速回放。底色表示假设从该处直行三秒的接近程度。应在黄车中心读数，暖色范围不能当作事故地点。'),
('real/junction','转弯交会','同一路口，哪辆车与自车更接近？','inD　·　录像 15　·　帧 6728–6865','95 号车转弯、96 号车直行时，自车 97 的车速从 3.40 降至约 0.77 米每秒。侧栏给出两辆车各自的风险场暴露值。','实测轨迹按半速回放。每个时刻重新预测，数值随车辆相对位置和速度改变。实测轨迹无法单独确定驾驶人的减速原因。'),
('real/merge','匝道汇入','暖色区域经过时，自车是否处于风险中？','exiD　·　录像 20　·　帧 7550–7749','起初 442 号车沿行进方向领先自车 450 约 5.3 米，随后两车并行、再拉开距离。445 号车附近也有暖色，但它在自车实测位置的暴露值始终小于 0.001。','实测轨迹按半速回放。底色是两个关注对象的较大暴露值，没有碰撞概率含义。'),
('real/sidepass','转向幅度','晚 0.40 秒制动，为什么小幅转向不够了？','exiD　·　录像 78　·　帧 12025–12100','首行为实测运动。下三行固定货车 432 的实测位置，自车 434 以相同强度制动，分别不转向、小幅转向和大幅转向。延迟 1.10 秒时，前两种在 2.12 和 2.80 秒相交，大幅转向最小投影间隙为 0.80 米。','固定邻车轨迹的假设回放。将延迟缩短到 0.70 秒，小幅转向也能分离。实测两车全程无接触。')]
for name,*_ in items:
 for ext in ['png','gif','mp4']:assert (root/(name+'.'+ext)).is_file()
txt="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PAIRF ｜ 多车交互中的风险转移</title>
<style>
*{box-sizing:border-box} body{font:16px/1.75 system-ui,"Noto Sans CJK SC",sans-serif;color:#172f40;background:#f5f6f3;margin:0}
main{max-width:1200px;padding:18px 4% 32px;margin:auto}.eyebrow{display:flex;gap:16px;flex-wrap:wrap;align-items:center;border-bottom:1px solid #bdc9c8;padding:0 0 12px}.eyebrow strong{font:700 25px Georgia;letter-spacing:.08em;margin-right:auto}.eyebrow a,a{color:#106356;text-underline-offset:4px}
h1{font:600 clamp(26px,3.2vw,43px)/1.32 SimSun,serif;margin:26px 0 10px}p{margin:6px 0 16px}nav{display:flex;flex-wrap:wrap;overflow:auto;gap:6px;border-bottom:1px solid #bccbc9}button{font:inherit;white-space:nowrap;border:0;padding:9px 17px;color:#405365;background:none;cursor:pointer}button[aria-pressed=true]{color:#fff;background:#165b5b}button[aria-pressed=false]:hover{background:#dae9e8}section{display:grid;grid-template-columns:minmax(0,3fr) minmax(240px,1.1fr);align-items:start;margin:24px auto;gap:24px}video{display:block;width:100%;max-height:67vh;background:#122738}h2{font:600 23px/1.5 SimSun,serif;margin:8px 0 16px}aside{font-size:15px}small{color:#456477;font-size:14px;line-height:1.7;display:block}.downloads{display:flex;gap:18px;align-items:center;flex-wrap:wrap;margin:14px 0}.downloads button{border:1px solid #aac0bf;padding:2px 10px}footer{border-top:1px solid #bec8cb;padding-top:15px;font-size:14px;color:#415765} @media(max-width:820px){section{grid-template-columns:1fr;gap:2px}.eyebrow{font-size:14px}main{padding:16px}nav button{font-size:14px;padding:8px 10px}}
.picker{display:grid;grid-template-columns:auto 1fr;align-items:center;gap:4px 22px}.picker span{font-size:14px;color:#455f6c}nav{gap:1px}nav button{padding:5px 14px;font-size:16px}section{grid-template-columns:minmax(0,2.5fr) minmax(245px,1fr)}@media(max-width:820px){section{grid-template-columns:1fr}.picker{gap:4px 6px}.picker span,nav button{font-size:13px}nav button{padding:5px}} </style><main><div class="eyebrow"><strong>PAIRF</strong><a href="integrated.pdf">论文 · 15 页</a><a href="compact.pdf">论文 · 10 页</a><a href="复核说明.md">实验说明</a></div>
<h1>自车避开了冲突，风险会转给谁？</h1><p>先看 CARLA 闭环中的制动传递，再对照自然驾驶轨迹中随车流变化的风险场。</p><div class="picker"><span>CARLA 闭环</span><nav></nav><span>实测轨迹</span><nav></nav><span>反事实回放</span><nav></nav></div>
<section><div><video playsinline controls loop muted preload="metadata"></video><div class="downloads"><button id="restart">从头播放</button><button id="slow">慢放 ×0.5</button><a id="gif" download>下载 GIF</a><a id="mp4" download>下载 MP4</a><a id="png" target="_blank">关键帧</a></div></div>
<aside><small id="source"></small><h2></h2><p id="summary"></p><small id="note"></small></aside></section>
<footer>三个闭环案例均取自 CARLA 相机。自车只控制纵向制动，后车自行响应，碰撞由传感器记录。三个实测片段采用原始底图和 25 Hz 轨迹，每帧刷新预测。最后一段使用实测货车轨迹检验假设动作。展示片段按现象选取，统计结果见论文。公开使用前请核对数据集影像及衍生视频许可。<br><a href="carla/README.md">仿真条件</a>　<a href="real/README.md">录像及原始帧号</a>　<a href="public/README.md">公开基准复核</a></footer></main>
<script>
const entries=DATA;const $=s=>document.querySelector(s); const v=$('video');
function playClip(){
  const clip=v.src;
  v.play().catch(error=>{
    if(clip!==v.src || error.name==='AbortError' || error.name==='NotAllowedError')return;
    document.querySelector('#note').textContent='当前浏览器无法播放此视频，请使用下方的 GIF 或 MP4 链接。';
  });
}
function show(i,play){const [path,label,title,src,summary,note]=entries[i];v.pause();v.poster=path+'.png';v.src=path+(v.canPlayType('video/mp4; codecs="avc1.42E01E"')?'.mp4':'.webm');v.playbackRate=1;$('#slow').textContent='慢放 ×0.5';$('h2').textContent=title;$('#source').textContent=src;$('#summary').textContent=summary;$('#note').textContent=note;for (let ext of ['gif','mp4','png'])$('#'+ext).href=path+'.'+ext;document.querySelectorAll('nav button').forEach((b,j)=>b.setAttribute('aria-pressed',i===j));if(play)playClip();}
entries.forEach((row,i)=>{const btn=document.createElement('button');btn.textContent=row[1];btn.onclick=()=>show(i,true);document.querySelectorAll('nav')[i<3?0:i<6?1:2].appendChild(btn)});
$('#restart').onclick=()=>{v.currentTime=0;playClip()};$('#slow').onclick=()=>{v.playbackRate=v.playbackRate===1 ? 0.5 : 1;$('#slow').textContent=v.playbackRate===1?'慢放 ×0.5':'恢复 ×1';playClip()};show(0,!matchMedia('(prefers-reduced-motion: reduce)').matches);
</script></html>"""
(root/'index.html').write_text(txt.replace('DATA',json.dumps(items,ensure_ascii=False)))
