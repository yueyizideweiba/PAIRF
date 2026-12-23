"""Point the two archived source pages at the new films without rewriting frozen files."""
from html.parser import HTMLParser
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


class LinkCheck(HTMLParser):
    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name in ('poster', 'href', 'src') and value and not value.startswith('#'):
                if not (HERE / value.split('#')[0].split('?')[0]).is_file():
                    raise FileNotFoundError(value)


def emit(page, content):
    LinkCheck().feed(content)
    (HERE / page).write_text(content, encoding='utf8')


def main():
    src = (ROOT / 'carla/index.html').read_text(encoding='utf8')
    src = src.replace('href="comparison.png">论文配图', 'href="../figures/sequence.png">论文图 9</a><a href="../figures/junction.png">论文图 10')
    src = re.sub(r'(href=")(camera/|[a-z_]+\.csv")', r'\1../carla/\2', src)
    for name in ('middle', 'merge', 'crossing', 'left'):
        src = re.sub(f'frames/{name}_[0-9]+.jpg', f'three_{name}.jpg', src)
        src = src.replace(f'"{name}.', f'"three_{name}.')
    src = src.replace('1.75', '0.60').replace('横穿车加速通过', '横穿车开始加速')
    src = src.replace('data-frame="1.50">1.50 s　来车驶入左转弯道', 'data-frame="0.60">0.60 s　左转车开始加速')
    src = src.replace('自车开始转向', '自车选择机动').replace('前车骤停', '前车急刹')
    src = src.replace('右图中 E', '（c）中 E').replace('中图 E', '（b）中 E')
    src = src.replace('左右两列', '（a）与（c）').replace('中、右两列', '（b）与（c）')
    src = src.replace('第一秒内还没有碰到左移的 E', '短时检查中未与 E 相交')
    src = src.replace('三列模拟从相同的六车状态出发', '三次仿真从相同的六车状态出发')
    src = src.replace('</header>', '<a href="../archive.html#middle">三策略对照</a></header>')
    emit('originals.html', src)

    src = (ROOT / 'crash/deepaccident/media/index.html').read_text(encoding='utf8')
    src = src.replace('"Town0', '"deep_Town0')
    src = src.replace('动作重选选择', '自车重选后采用')
    src = src.replace('</body>', '<p><a href="../archive.html#Town04_2_34_a">逐帧回放</a> · <a href="../crash/deepaccident/direction_results.csv">全部试验结果</a></p></body>')
    emit('replay.html', src)


if __name__ == '__main__':
    main()
