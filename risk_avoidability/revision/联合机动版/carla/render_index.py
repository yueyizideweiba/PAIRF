from pathlib import Path
import html
import pandas as pd
data=pd.read_csv('examples.csv')
pages=[]
for name,title,desc in [
('left','对向左转与并行车','巡航时自车 E 与对向左转的 X 相交。仅检查 X 会立即制动左移，在进入路口前与 Y 侧碰。多车重选先让 Y 行驶至前方，2.00 s 才开始左移。'),
('crossing','横穿路口','X 横穿路口，左侧车道已有 Y。多车策略沿原车道减速，在 X 通过后驶出路口。'),
('merge','支路转弯汇入','支路车 X 左转汇入自车前方。仅查 X 时选择右移，Y 已在右侧并行。多车策略减速跟驰，保持原车道。'),
('middle','三车道受阻','X 是停止的故障车，左侧 Y 与自车并行，右前方 A 行驶较慢。单目标向左避让与 Y 侧碰。多车策略向右换道并减速，跟到 A 后方。')]:
    z=data[data.scene==name].set_index('mode')
    f=z.loc['full']
    links='　'.join(f'<a href="camera/{name}/{m}.mp4">{n}原片</a>' for m,n in [('normal','巡航'),('one','单目标'),('full','多车')])
    pages.append(f"""<section id="{name}"><h2>{title}</h2><p>{desc}</p>
    <video preload="none" controls playsinline loop poster="frames/{name}_043.jpg" src="{name}.mp4"></video>
    <p>巡航首碰 {z.loc['normal','first']:.2f} s　单目标首碰 {z.loc['one','first']:.2f} s　多车策略自车最小净距 {f.ego_gap:.2f} m，{f.passage:.2f} s 过线。</p>
    <nav><a href="{name}.mp4">MP4</a>　<a href="{name}.gif">GIF</a>　<a href="frames/{name}_043.jpg">关键帧</a>　{links}</nav></section>""")
head='''<!DOCTYPE html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CARLA 六车交互避撞</title>
<style>body{background:#eef2f5;color:#15324a;margin:0;font:18px/1.65 SimSun,"Songti SC",serif}main{max-width:1120px;margin:0 auto;padding:2vw}section{margin:1.8em 0;background:white;padding:1.7vw;border-top:3px solid #396581}nav{color:#185778}a{color:#07567a}h1,h2{margin:0 0 .6em}video{width:100%;display:block}b{color:#97521e}</style>
<main><h1>只控制自车，能否避开两种冲突？</h1>
<p>同一初态、同一道路和同一邻车响应规律。CARLA 0.9.15 的 Town05，六车物理仿真。<b>黄色 E 为自车</b>。红色 X 是巡航时的首个预测威胁，蓝色 Y 是并行车。行驶中的邻车按自己的驾驶规则观察、跟驰和让行。</p>
<p>三列从同一时刻播放。为显示首次碰撞，左、中列分别在首次接触时定格。右列继续播放至 6.75 s。全部原片均保留碰撞后的车辆运动。下方四例仅作机制演示，不代表真实事故发生率或独立测试的成功率。</p>
<nav><a href="#left">对向左转</a>　<a href="#crossing">横穿</a>　<a href="#merge">汇入</a>　<a href="#middle">受阻</a>　<a href="comparison.png">论文配图</a>　<a href="confirm_table.csv">16 组确认结果</a>　<a href="mixed_table.csv">24 组异步到达</a>　<a href="guard_counts.csv">二次让行复验</a>　<a href="README.md">方法说明</a></nav>'''
Path('index.html').write_text(head+''.join(pages)+'</main></html>')
