"""配图文案的中英双语开关。

用法刻意做成"文案留在调用点"而不是集中式 key 字典：

    from experiments.viz import i18n
    i18n.set_lang("zh")
    ax.set_title(i18n.T("Latest response point", "最晚响应点"))

好处是改版面时不用在两个文件之间来回跳，也不会出现"字典里有 key、图上没用到"
的死文案。代价是同一句话若在多处出现要写两遍 —— 实际只有少数几句（相态名、
数据集名）会重复，为此提供了 `PHASE` / `DS` 两个小表。

数学符号（$P_{hit}$、$\\varepsilon$ 等）在两种语言下保持一致，不翻译。
"""
from __future__ import annotations

LANG = "en"


def set_lang(lang: str) -> str:
    """设定当前语言，返回规范化后的值。"""
    global LANG
    lang = (lang or "en").lower()
    if lang not in ("en", "zh"):
        raise ValueError("lang 必须是 en 或 zh：%r" % (lang,))
    LANG = lang
    return LANG


def T(en: str, zh: str) -> str:
    """按当前语言取文案。"""
    return zh if LANG == "zh" else en


def suffix() -> str:
    """输出文件名后缀，例如 `fig_framework_zh.png`。"""
    return "_" + LANG


def is_zh() -> bool:
    return LANG == "zh"


# ---------------------------------------------------------------- 复用小表

_PHASE = {
    "safe":       ("Safe", "安全"),
    "warning":    ("Warning", "预警"),
    "occurrence": ("Unavoidable", "不可规避"),
    "danger":     ("Danger", "危险"),
    "impact":     ("Impact", "已接触"),
}

_SCENE = {
    "highD": ("highD (motorway)", "highD（高速公路）"),
    "inD":   ("inD (urban intersection)", "inD（城市交叉口）"),
    "rounD": ("rounD (roundabout)", "rounD（环岛）"),
    "exiD":  ("exiD (merge / diverge)", "exiD（匝道汇入汇出）"),
}


def phase(key: str) -> str:
    en, zh = _PHASE.get(str(key).lower(), (str(key), str(key)))
    return T(en, zh)


def scene(key: str) -> str:
    en, zh = _SCENE.get(str(key), (str(key), str(key)))
    return T(en, zh)


# ---------------------------------------------------------------- 常用短语
# 只收录在三张以上图里重复出现的短语；一次性文案直接写在调用点。

def t_time_s() -> str:
    return T("Time (s)", "时间 (s)")


def t_risk() -> str:
    return T("Quantified risk", "量化风险")


def t_ego() -> str:
    return T("ego", "主车")


def t_surrounding() -> str:
    return T("Surrounding vehicle", "周围车辆")


def t_comfort_set() -> str:
    return T("comfort set", "舒适集")


def t_emergency_set() -> str:
    return T("emergency set", "紧急集")
