from PIL import Image, ImageDraw, ImageFont, ImageOps
import os
root = r'F:\StudyFile\research\risk_avoidability\docs\paper\figures'
items = [
    ('fig1_framework.png', 'Fig. 1'),
    ('fig2_qtp.png', 'Fig. 2'),
    ('fig3_outofmode.png', 'Fig. 3'),
    ('fig4_field.png', 'Fig. 4'),
    ('fig5_friction.png', 'Fig. 5'),
    ('fig6_phases.png', 'Fig. 6'),
    ('fig7_online.png', 'Fig. 7'),
    ('fig8_coverage.png', 'Fig. 8'),
    ('fig9_strong_roc.png', 'Fig. 9'),
    ('fig10_timeline.png', 'Fig. 10'),
    ('fig11_case.png', 'Fig. 11'),
    ('fig12_gate.png', 'Fig. 12'),
]
cols, rows = 3, 4
cell_w, cell_h = 900, 690
margin = 30
bg = '#F4F7FA'
out = Image.new('RGB', (cols*cell_w + (cols+1)*margin, rows*cell_h + (rows+1)*margin), bg)
draw = ImageDraw.Draw(out)
try:
    font = ImageFont.truetype(r'C:\Windows\Fonts\msyh.ttc', 40)
except Exception:
    font = ImageFont.load_default()
for i, (name, label) in enumerate(items):
    r, c = divmod(i, cols)
    x = margin + c*(cell_w+margin)
    y = margin + r*(cell_h+margin)
    draw.rounded_rectangle((x, y, x+cell_w, y+cell_h), radius=18, fill='white', outline='#D6DEE6', width=2)
    draw.text((x+24, y+14), label, fill='#17324D', font=font)
    im = Image.open(os.path.join(root, name)).convert('RGB')
    im = ImageOps.contain(im, (cell_w-56, cell_h-100), Image.LANCZOS)
    ox = x + (cell_w - im.width)//2
    oy = y + 82 + (cell_h - 96 - im.height)//2
    out.paste(im, (ox, oy))
out.save(os.path.join(root, 'overview_all_12.png'), optimize=True)
print('wrote overview', out.size)
