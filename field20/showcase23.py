from pathlib import Path
import os,json,subprocess
root=Path(os.environ['D'])
items=[
('carla/carla','CARLA  ·  追尾','制动时机如何传到车队末端','Town10HD  ·  车载动力学与俯视相机','自车 E 接近静止的 F。上排自车先滑行 0.60 秒再制动，尾车 T 在 4.25 秒追尾 R。下排按四种跟车延迟的平均新增风险选动作，自车从起点制动，同一时刻两后车还相隔 1.91 米。','仅比较纵向制动。为避免天桥遮挡，按相同参数在同镇另一段道路重演。'),
('media/follow','路口  ·  跟驰','横移少 0.60 米，后车继续跟随自车','四车闭环  ·  后车主动避让  ·  893','左侧自车横移 2.39 米，后车更换跟驰目标。右侧横移 1.79 米，后车仍跟随自车。4.96 秒时，左侧后车已与横穿车接触，右侧两车投影间隙为 7.72 米。','两组只改变是否计入新增风险项。车身轮廓按仿真尺寸绘制，镜头同步推近。'),
('media/release','路口  ·  再起步','相同的初始转向，不同的制动时机','四车闭环  ·  观察后起步  ·  363','两边起步时选中相同的偏转。右侧自车在转向期间减速，横穿车辆观察到速度下降后重新起步，先于后车穿过冲突区域。左侧两车在 4.92 秒首次接触。','仿真器按各车观测独立更新速度。自车没有向横穿车发送指令。'),
('media/junction','路口  ·  交叉','自车已经驶过，后车仍可能发生碰撞','四车闭环  ·  交叉通行  ·  772','左侧后车在 4.40 秒接触横穿车辆。右侧自车减小横移并调整制动，两辆邻车的投影间隙全程为正，最小值 0.87 米。','首个接触时左侧定格，右侧继续至 5 秒。底图按仿真道路尺寸绘制。'),
('media/waymo','Waymo  ·  交会','一次提案变化如何影响后续车流','BehaviorBench  ·  PPO 背景  ·  7839','在同一幅 Waymo 道路矢量地图上，两个自车方案于 1.6 秒首次分歧。共同有效时段内，自车中心的最大位置差为 8.73 米。两次均到达且未接触。','此例展示提案选择的作用。道路几何来自原记录，车辆轨迹来自闭环仿真。')]
for name,*_ in items:
 for ext in ['png','gif','mp4']:assert (root/(name+'.'+ext)).is_file()
txt="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PAIRF ｜ 多车交互中的风险转移</title>
<style>
*{box-sizing:border-box} body{font:16px/1.75 system-ui,"Noto Sans CJK SC",sans-serif;color:#172f40;background:#f5f6f3;margin:0}
main{max-width:1200px;padding:18px 4% 32px;margin:auto}.eyebrow{display:flex;gap:16px;flex-wrap:wrap;align-items:center;border-bottom:1px solid #bdc9c8;padding:0 0 12px}.eyebrow strong{font:700 25px Georgia;letter-spacing:.08em;margin-right:auto}.eyebrow a,a{color:#106356;text-underline-offset:4px}
h1{font:600 clamp(26px,3.2vw,43px)/1.32 SimSun,serif;margin:26px 0 10px}p{margin:6px 0 16px}nav{display:flex;flex-wrap:wrap;overflow:auto;gap:6px;border-bottom:1px solid #bccbc9}button{font:inherit;white-space:nowrap;border:0;padding:9px 17px;color:#405365;background:none;cursor:pointer}button[aria-pressed=true]{color:#fff;background:#165b5b}button[aria-pressed=false]:hover{background:#dae9e8}section{display:grid;grid-template-columns:minmax(0,3fr) minmax(240px,1.1fr);align-items:start;margin:24px auto;gap:24px}video{display:block;width:100%;max-height:67vh;background:#122738}h2{font:600 23px/1.5 SimSun,serif;margin:8px 0 16px}aside{font-size:15px}small{color:#456477;font-size:14px;line-height:1.7;display:block}.downloads{display:flex;gap:18px;align-items:center;flex-wrap:wrap;margin:14px 0}.downloads button{border:1px solid #aac0bf;padding:2px 10px}footer{border-top:1px solid #bec8cb;padding-top:15px;font-size:14px;color:#415765} @media(max-width:820px){section{grid-template-columns:1fr;gap:2px}.eyebrow{font-size:14px}main{padding:16px}nav button{font-size:14px;padding:8px 10px}}
</style><main><div class="eyebrow"><strong>PAIRF</strong><a href="integrated.pdf">论文 · 15 页</a><a href="compact.pdf">论文 · 10 页</a><a href="复核说明.md">实验说明</a></div>
<h1>自车避开了冲突，风险会转给谁？</h1><p>保持相同初态和邻车响应规则，只改变自车的决策。观察后车、横穿车与尾车在同一时刻的位置。</p><nav></nav>
<section><div><video playsinline controls loop muted preload="metadata"></video><div class="downloads"><button id="restart">从头播放</button><button id="slow">慢放 ×0.5</button><a id="gif" download>下载 GIF</a><a id="mp4" download>下载 MP4</a><a id="png" target="_blank">关键帧</a></div></div>
<aside><small id="source"></small><h2></h2><p id="summary"></p><small id="note"></small></aside></section>
<footer>四车仿真按车身投影间隙判定首次接触。CARLA 采用碰撞传感器，Waymo 场景按模拟器事件计数。展示案例按机制选择，统计结果见论文表 5、表 6 及讨论。全部实验仅控制自车。</footer></main>
<script>
const entries=DATA;const $=s=>document.querySelector(s); const v=$('video');
function show(i,play){const [path,label,title,src,summary,note]=entries[i];v.pause();v.poster=path+'.png';v.src=path+(v.canPlayType('video/mp4; codecs="avc1.42E01E"')?'.mp4':'.webm');v.playbackRate=1;$('#slow').textContent='慢放 ×0.5';$('h2').textContent=title;$('#source').textContent=src;$('#summary').textContent=summary;$('#note').textContent=note;for (let ext of ['gif','mp4','png'])$('#'+ext).href=path+'.'+ext;document.querySelectorAll('nav button').forEach((b,j)=>b.setAttribute('aria-pressed',i===j));if(play)v.play().catch(()=>{});}
entries.forEach((row,i)=>{const btn=document.createElement('button');btn.textContent=row[1];btn.onclick=()=>show(i,true);$('nav').appendChild(btn)});
$('#restart').onclick=()=>{v.currentTime=0;v.play()};$('#slow').onclick=()=>{v.playbackRate=v.playbackRate===1 ? 0.5 : 1;$('#slow').textContent=v.playbackRate===1?'慢放 ×0.5':'恢复 ×1';v.play()};show(0,!matchMedia('(prefers-reduced-motion: reduce)').matches);
</script></html>"""
(root/'index.html').write_text(txt.replace('DATA',json.dumps(items,ensure_ascii=False)))
