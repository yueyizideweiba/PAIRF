from pathlib import Path
import json
specs=[
 ('left','Town01','无保护左转','E 等待第二辆对向车通过，随后左转。蓝车 R 与自车选择不同出口。',120,'停车让行',205,'前后车分流'),
 ('occluded','Town01','厢式车后行人横穿','第 1.8 秒，行人进入 E 的几何视野。第 2.75 秒起，R 也响应了行人的位置和速度。',60,'后车开始让行',205,'双向恢复通行'),
 ('merge','Town02','汇入后制动','E 进入主路后再次减速，后车 R 驶往另一出口。第 8.95 秒起，末车 T 根据行人位置制动。11.65 秒后，T 与对向车 D 的投影包围盒短暂相交，物理传感器没有报告接触。',182,'末车响应行人',320,'完成通行'),
]
s="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>路口交互实验 · PAIRF</title>
<style>
*{box-sizing:border-box}body{background:#f7f7f3;color:#152e3b;font:17px/1.7 'Noto Serif CJK SC','Songti SC',SimSun,serif;margin:0}
main{max-width:1140px;margin:auto;padding:2.5rem 4%}header{border-bottom:1px solid #bdc9c9;padding-bottom:1.5rem}
nav{display:flex;gap:1.4rem;flex-wrap:wrap;padding-bottom:2rem}nav a,a{color:#006459;text-decoration-thickness:1px;text-underline-offset:.32rem}nav strong{margin-right:auto}
small{font:600 .8rem/1.3 system-ui;color:#236359;letter-spacing:.12em}h1{font-size:clamp(1.75rem,4.5vw,3.1rem);line-height:1.3;margin:.35em 0}
h2{margin:0;font-size:clamp(1.6rem,3.5vw,2.1rem)}p{margin:.5em 0 1.2em;max-width:50em}
article{padding:2.8em 0;border-bottom:1px solid #bdc9c9}video,img{max-width:100%;display:block;width:100%;background:#152e3b}
.links{display:flex;gap:1.25rem;align-items:center;flex-wrap:wrap;margin:1em 0;font-size:1rem}
button{background:transparent;color:#164c5a;border:1px solid #60848e;font:inherit;cursor:pointer;padding:.25em .7em;border-radius:.25em}
button:hover{background:#deedeb}summary{cursor:pointer;margin:1em 0;color:#0f5555}section{display:grid;grid-template-columns:1fr 1fr;gap:12px}
figure{margin:0;font-size:.95em}footer{padding:2em 0 4em}footer p{font-size:.95em}small span{color:#b04520}
</style><main><header><nav><strong>PAIRF　/　路口实验</strong><a href="#timing">时机对照</a><a href="#left">左转</a><a href="#occluded">遮挡</a><a href="#merge">汇入</a><a href="#data">试验记录</a></nav>
<small>CARLA 0.9.15　/　18 s　/　20 Hz</small><h1>后车何时会自己刹车？</h1>
<p>在两张地图上，让自车与不同方向的来车和行人相遇。黄车 E 由避撞决策器控制。蓝车 R、青车 T 以及其他行驶车辆沿各自的路线运动，分别检查前车、交叉来车与行人。</p>
<p>下列画面来自 CARLA 同步俯视相机。先观察自车制动时机如何影响两辆邻车的通行顺序，再查看三个路口交互过程。</p></header>
<div id="timing" style="padding:2em 0"><small>配对试验　/　Town01</small><h2>自车停在几乎相同的位置，为何邻车结局不同？</h2>
<p>两边都只控制自车 E。左侧只考虑立即制动，右侧另有短暂滑行后制动的选择。两个候选集使 E 以不同速度接近路口，直行车 B 对 E、右转车 C 的让行时机也随之变化。</p>
<video controls playsinline preload="metadata" poster="frames/timing225.jpg" src="timing.mp4"></video>
<div class="links"><a href="timing.mp4" download>下载 MP4</a><a href="timing.gif">GIF 动图</a><a href="frames/timing225.jpg">11.25 秒关键帧</a><a href="example/left1/101full.mp4">即时制动原片</a><a href="example/left1/111full.mp4">增加延后候选原片</a></div>
<p>11.25 秒，左侧 B 和 C 接触。右侧 B 等待 C 先通过，两车此时净距 1.01 m。两边的 E 都未在 18 秒内通过，右侧将观察期延至 28 秒后，E 在 24.70 秒通过。此例来自同一路口的一组初态，差异由候选时机产生。</p>
<hr><p>以下三段展示由主画面跟随自车，右侧保留固定全景与速度记录。三段展示中仅查自车与完整策略的轨迹完全相同，可在各段下方核对未经标注的对照录像。</p></div>"""
for i,(name,town,title,desc,t1,cap1,t2,cap2) in enumerate(specs):
 s+=f'''<article id="{name}"><small><span>0{i+1}</span>　/　{town}</small><h2>{title}</h2>
 <p>{desc}</p>
 <video preload="metadata" controls playsinline poster="frames/{name}{t1}.jpg" src="{name}.mp4"></video>
 <div class="links"><button data-time="{t1/20}">{t1/20:.2f} s　{cap1}</button><button data-time="{t2/20}">{t2/20:.2f} s　{cap2}</button>
 <a href="{name}.mp4" download>下载 MP4</a><a href="{name}.gif">GIF 动图</a><a href="frames/{name}.png">论文关键帧</a></div>
 <details><summary>同步核对原始相机与逐帧记录</summary><section>'''
 for mode,label in [('ego','仅查自车'),('full','完整决策')]:
  s+=f'''<figure><video muted preload="metadata" src="camera/{name}0/111{mode}.mp4"></video>
  <figcaption>{label}　<a href="camera/{name}0/111{mode}.json.gz">传感器日志</a></figcaption></figure>'''
 s+='''</section><div class="links"><button data-op="play">同步播放</button><button data-op="stop">暂停</button><button data-op="restart">回到开头</button></div></details></article>'''
s+='''<footer id="data"><h2>如何区分自车作用和背景车响应</h2><p>四组独立测试中，关闭背景车的行人预测，保持自车算法、初态和跟驰逻辑不变。两组遮挡横穿试验均出现对向车与行人接触。两组汇入试验均未发生接触，保留行人预测时，末车速度最多分别降低 1.33 和 1.77 m/s。该试验检验背景控制器的响应能力。</p>
<p>另六组初态的正交比较中，完整策略和三个同条件对照均有五组在 18 秒内无接触通过，另有一组左转未完成。邻车风险在 366 次决策中的 13 次随候选而变，未改变实际选择。</p>
<div class="links"><a href="results.csv">66 次闭环记录</a><a href="paired.csv">逐场景对照</a><a href="agency.csv">背景车消融</a><a href="README.md">方法及失败记录</a></div></footer>
<script>
document.querySelectorAll('article').forEach(article=>{
 const main=article.querySelector('video'), pair=Array.from(article.querySelectorAll('details video'));
 article.querySelectorAll('button[data-time]').forEach(el=>el.onclick=()=>{main.pause();main.currentTime=Number(el.dataset.time);main.scrollIntoView({behavior:'smooth',block:'center'})});
 const halt=()=>pair.forEach(v=>v.pause());
 article.querySelector('details').ontoggle=e=>{if(!e.target.open)halt()};
 article.querySelectorAll('button[data-op]').forEach(el=>el.onclick=()=>{
  const op=el.dataset.op;
  if(op==='play'){main.pause();pair[1].currentTime=pair[0].currentTime;pair.forEach(v=>v.play())}
  else{halt();if(op==='restart')pair.forEach(v=>v.currentTime=0)}
 });
 pair[0].ontimeupdate=()=>{if(Math.abs(pair[0].currentTime-pair[1].currentTime)>.08)pair[1].currentTime=pair[0].currentTime};
 main.onplay=halt;
});
</script></main></html>'''
Path('index.html').write_text(s)
