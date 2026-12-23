from pathlib import Path
data=[
 ("middle","前车骤停，为什么向右绕行",90,[('1.00','前车开始急刹'),('1.50','自车开始转向'),('2.25','左后车也在制动'),('3.05','左移后被追及'),('4.50','保持车道时追尾')],
 '三种策略前 1.50 秒的观测完全一致。前车 X 在 1.00 秒急刹，0.50 秒后，自车 E 与 X 只剩 6.85 米。左后车 Y 比 E 快 5.3 米/秒，第一秒内还没有碰到左移的 E。随后 Y 也制动，仍在 3.05 秒追及 E。右图中 E 向右变道并减速，跟在慢车 A 后方。'),
 ("merge","支路汇入后急刹",90,[('1.90','汇入后急刹'),('2.50','不同换道决策'),('3.25','右后车制动'),('3.70','右移后被追及')],
 'X 从支路并入 E 正前方后急刹。中图 E 在 2.50 秒开始右移，右后方的 Y 已在追近，3.25 秒执行紧急制动。Y 与 E 在 3.70 秒接触。左右两列都在车道内制动，E 与 X 的最小车身净距为 3.89 米。'),
 ("crossing","横穿车加速后减速",90,[('1.75','横穿车加速通过'),('3.00','自车开始左移'),('3.75','邻车减速'),('4.15','侧面接触')],
 '三列都先减速。X 加速进入路口后又减速，E 需要重新估计它的通过时间。中图 E 在 3.00 秒向左避让，左后车 Y 即使制动仍发生侧碰。保留原车道配合制动已能避开 X。'),
 ("left","对向左转时的通行距离与余量",83,[('1.50','来车驶入左转弯道'),('2.75','开始向左移'),('4.15','从来车后方通过'),('6.65','比较行驶距离')],
 'X 左转时先加速再减速。三组均未碰撞。中、右两列在同一时刻选择向左移动，E 沿道路前进 55.48 米，比原车道内制动多前进 7.60 米，但与 Y 的最近间距缩小至 0.32 米。此例说明通行效率不能代替安全余量。')]
top='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CARLA · 同一险情下的三种自车决策</title>
<style>body{margin:0;color:#15364b;background:#f4f6f7;font:18px/1.7 SimSun,"Songti SC",serif}main{max-width:1180px;margin:auto;padding:2.2vw 3vw;}header{margin:12px 0 18px;}nav{display:flex;flex-wrap:wrap;gap:.25em 1.2em;}main a{color:#145471}video{width:100%;display:block;background:#162e42;margin:15px 0}section{padding:2vw;background:white;border-top:3px solid #146162;margin:2em 0}h1{font-size:clamp(1.55em,4vw,2.3em);margin:.2em 0}h2{margin:0;font-size:1.36em}p{margin:.9em 0}.muted{color:#486678}button{padding:.3em .7em;background:#e6f0ee;border:1px solid #b9d2ce;margin:.25em 0;font:inherit;font-size:.95em;cursor:pointer;color:#16494c}button:hover{background:#174948;color:white}.top{font-size:.87em;text-transform:uppercase;letter-spacing:.12em;color:#206258}</style>
<main id="start"><header><div class="top">CARLA 0.9.15　·　Town05　/　车辆动力学闭环</div><h1>同一险情下的三种自车决策</h1>
<p>仅控制黄色自车 E。红色 X 为主要威胁，蓝色 Y 在相邻车道。三列模拟从相同的六车状态出发，其余车辆按相同规则独立跟驰和让行。</p>
<p>（a）只在原车道内制动。（b）对 X 预测 4.2 秒，对其他车检查 1 秒。（c）检查所有车辆未来 4.2 秒的运动，并对新增风险评分。三列均每 0.25 秒更新。换道开始后继续调整车速。</p>
<p class="muted">影片以半速播放。点击时间标签可逐一定位关键帧。发生接触的列在首碰时定格，原始录像保留全程。以下四例用以解释机动，不计入独立测试的 32 组初态。</p>
<nav>'''
top+=''.join(f'<a href="#{n}">{i+1:02d} {title}</a>' for i,(n,title,*_) in enumerate(data))
top+='''</nav></header><nav><a href="comparison.png">论文配图</a><a href="demo.csv">四例逐项数据</a><a href="trial_table.csv">32 组闭环对照</a><a href="same_initial.csv">自车指令与背景差异</a><a href="video_verification.csv">逐帧复验</a></nav>'''
for j,(n,title,shot,stamps,txt) in enumerate(data):
 top+=f'''<section id="{n}"><h2>{j+1:02d}　{title}</h2><video controls playsinline preload="none" poster="frames/{n}_{shot:03d}.jpg" src="{n}.mp4"></video><div>'''
 top+=' '.join(f'<button type="button" data-frame="{s}">{s} s　{note}</button>' for s,note in stamps)
 top+=f'''</div><p>{txt}</p><nav><a href="{n}.mp4">MP4</a><a href="{n}.gif">GIF</a><a href="frames/{n}_{shot:03d}.jpg">关键帧</a>'''
 top+=''.join(f'<a href="camera/{n}/{m}.mp4">（{letter}）相机原片</a>' for m,letter in zip(['brake','one','full'],'abc'))
 top+='''<a href="#start">回到顶部</a></nav></section>'''
top+='''</main><script>for(const b of document.querySelectorAll("button")){b.addEventListener("click",()=>{const v=b.closest("section").querySelector("video");v.pause();v.currentTime=Number(b.dataset.frame)*2+.02})}</script></html>'''
Path('index.html').write_text(top)
