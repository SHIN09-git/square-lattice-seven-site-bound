"""Plot the exact S/Q samples as a two-page vector research diagram."""
from io import BytesIO
import os
from pathlib import Path

import fitz
from fontTools import subset
from fontTools.ttLib import TTFont
from atlas_checks import views, energies, pair

W, H = 760, 1000
BG, INK, SLATE = 'FBFAF6', '0F2E37', '456068'
HIGH, LOW = '164853', 'E9E6DC'
GOLD, RED, BLUE, ACCENT = 'FFC554', 'C0392A', '17666A', '924216'
RULE = 'D2D8D4'
doc = fitz.open()
texts = []
chars = {'N': set(), 'B': set(), 'T': set()}


def rgb(s):
    return tuple(int(s[i:i+2], 16)/255 for i in (0, 2, 4))


def box(x, y, w, h, fill):
    page.draw_rect(fitz.Rect(x, y, x+w, y+h), color=None, fill=rgb(fill))


def line(x, y, xx, yy, color=RULE, weight=1):
    page.draw_line((x, y), (xx, yy), color=rgb(color), width=weight)


def text(x, y, value, size, face='N', color=INK, align='left', max_width=None):
    chars[face].update(value)
    texts.append((page.number, x, y, value, size, face, color, align, max_width))


def axes(n, tag):
    global page
    page = doc.new_page(width=W, height=H)
    box(0, 0, W, H, BG)
    text(44, 48, 'SHIN09     /     AI FOR MATERIALS', 13, 'B', BLUE)
    text(716, 48, tag, 14, 'B', SLATE, 'right')
    line(44, 65, 716, 65)
    line(44, 942, 716, 942)
    text(44, 967, '连续二维周期模型   ·   研究证明稿，非材料实测   ·   contrast-reversal', 13, color=SLATE)
    text(716, 967, f'{n}  /  2', 13, 'B', BLUE, 'right')


def stamp(grid, x, y, width, route=None, color=None):
    n = len(grid)
    u = width/n
    box(x, y, width, width, LOW)
    shape = page.new_shape()
    for i, row in enumerate(grid):
        p = 0
        while p < n:
            if row[p] != 1:
                p += 1
                continue
            r = p+1
            while r < n and row[r] == 1:
                r += 1
            shape.draw_rect(fitz.Rect(x+p*u, y+i*u, x+r*u, y+(i+1)*u))
            p = r
    shape.finish(color=None, fill=rgb(HIGH))
    shape.commit()
    if route:
        points = [(x+(j+0.5)*u, y+(i+0.5)*u) for i, j in route]
        sides = [(x, points[0][1]), (x+width, points[-1][1])] if color == GOLD else [
            (points[0][0], y), (points[-1][0], y+width)]
        page.draw_polyline([sides[0], *points, sides[1]], color=rgb(color),
                           width=u*.64, lineCap=0, lineJoin=1)
    if n <= 5:
        for i in range(n+1):
            line(x+i*u, y, x+i*u, y+width, BG, .9)
            line(x, y+i*u, x+width, y+i*u, BG, .9)


def s_page():
    (a, b), (p, q), examples = views()
    axes(1, '样品 S   /   贯通与阻断')
    text(44, 121, '看完每个 4×4 小窗，还是漏掉了路', 36, 'T', max_width=675)
    text(44, 161, '两张 60×60 周期图，深浅两相各占一半。滑动小窗，越过边界就从对侧接上。', 17)
    text(44, 188, '每种图样出现的次数都一样。任选五个位置，整体平移后数配色，也分不出两图。', 17)
    text(44, 232, '图 0    高导相横向贯通', 19, 'B')
    text(392, 232, '图 1    低导相纵向贯通', 19, 'B')
    stamp(a, 44, 248, 324, p, GOLD)
    stamp(b, 392, 248, 324, q, RED)
    box(44, 593, 14, 14, HIGH)
    text(68, 606, '高导相', 15, 'B')
    box(143, 593, 14, 14, LOW)
    text(167, 606, '低导相', 15, 'B')
    text(716, 606, '黄、红线各举一条贯通路，并非电流分布。', 15, 'N', SLATE, 'right')
    box(44, 630, 672, 137, INK)
    text(67, 666, '当两相的导电率为 1 和百万分之一', 17, 'N', 'DAEAE7')
    text(66, 729, '超过 868 倍', 43, 'B', 'FFD082')
    text(407, 669, '图 0 的有效导电率  >  0.028475', 17, 'B', BG)
    text(407, 702, '图 1 的有效导电率  <  0.00003279', 17, 'B', BG)
    text(407, 738, '倍数是数学下界，不是测量值。', 15, 'N', 'DAEAE7')
    text(44, 814, '窗口再大一格，就能分出两图', 22, 'B')
    stamp(examples[0], 44, 836, 76)
    stamp(examples[1], 392, 836, 76)
    text(136, 856, '4×4   /   这个图样各有 4 次', 16, 'B')
    text(136, 887, '出现过的 2,186 种图样', 15, color=SLATE)
    text(136, 909, '在两图中次数相同。', 15, color=SLATE)
    text(484, 856, '5×5   /   图 0 有，图 1 无', 16, 'B')
    text(484, 887, '两侧各有 1,044 个起点', 15, color=SLATE)
    text(484, 909, '找不到同图样的配对。', 15, color=SLATE)


def q_page():
    energies()
    a, b = pair('Q')
    axes(2, '样品 Q   /   排序翻转')
    text(44, 121, '调低浅色相的导电率，排名翻转一次', 36, 'T', max_width=680)
    text(44, 161, '这是另一对样品。它们的 4×4 小窗和所有五点配色统计仍然相同。', 17)
    text(44, 188, '固定图案不动，深色相的导电率始终为 1。', 17)
    stamp(a, 44, 218, 199)
    stamp(b, 256, 218, 199)
    text(144, 446, '图 0', 17, 'B', INK, 'center')
    text(356, 446, '图 1', 17, 'B', INK, 'center')
    text(486, 253, '比的是谁排在前面', 19, 'B')
    for y, s in enumerate(['两图的导电率都随浅色相', '变差而降低，但降幅不同。', '两条曲线只在内部相交', '一次。交点附近的差别', '非常小。']):
        text(486, 291+y*28, s, 17, color=SLATE)
    line(44, 470, 716, 470)
    text(44, 514, '两相反差   =   高导相导电率 ÷ 低导相导电率', 19, 'B')
    text(44, 554, '图 1 较强', 17, 'B', ACCENT)
    text(716, 554, '图 0 较强', 17, 'B', BLUE, 'right')

    def pos(r):
        return 52+656*(r-8)/10

    x = pos(12.011)
    box(52, 573, x-52, 12, 'D99255')
    box(x, 573, 708-x, 12, BLUE)
    for i in (8, 9, 10, 12, 14, 16, 18):
        line(pos(i), 587, pos(i), 596, SLATE, 1)
        text(pos(i), 616, str(i), 14, 'B' if i in (9, 16) else 'N', INK, 'center')
    line(x, 555, x, 588, INK, 2)
    text(x, 549, '约 12.011 倍', 17, 'B', INK, 'center')
    text(44, 656, '交点落在 12.010 到 12.012 倍之间。色带只表示排序，不表示差值大小。', 16, color=SLATE)
    box(44, 686, 324, 142, 'F3EBE1')
    box(392, 686, 324, 142, 'E0EBE8')
    text(63, 721, '9 : 1     图 1 略强', 22, 'B', ACCENT)
    text(411, 721, '16 : 1     图 0 反超', 22, 'B', BLUE)
    for x, rows in ((63, ['图 0   约 0.322070', '图 1   约 0.322076', '图 1 领先约百万分之 5.61']),
                    (411, ['图 0   约 0.234668', '图 1   约 0.234644', '图 0 领先约百万分之 24.02'])):
        for j, value in enumerate(rows):
            text(x, 754+j*27, value, 16, 'B' if j == 2 else 'N')
    text(44, 868, '为什么可以说“只换一次”？', 18, 'B')
    text(44, 897, '先用连续电势把各取样点的真值夹住，再对取样点之间的整段差值和交点附近', 16)
    text(44, 922, '的斜率作界。上面两组数只用来说明差距，不靠两次取样判断交点数。', 16)


def font_data(key, charset):
    names = {'N': 'NotoSansCJK-Regular.ttc', 'B': 'NotoSansCJK-Bold.ttc',
             'T': 'NotoSerifCJK-Bold.ttc'}
    root = Path(os.environ.get('CJK_DIR', '/usr/share/fonts/opentype/noto'))
    font = TTFont(root/names[key], fontNumber=2, recalcTimestamp=False)
    assert not ({ord(c) for c in charset}-font.getBestCmap().keys())
    options = subset.Options(retain_gids=True)
    s = subset.Subsetter(options)
    s.populate(text=''.join(sorted(charset)))
    s.subset(font)
    out = BytesIO()
    font.save(out)
    return out.getvalue()


def save():
    path = Path('contrast-atlas.pdf')
    data = {k: font_data(k, v) for k, v in chars.items()}
    fonts = {k: fitz.Font(fontbuffer=v) for k, v in data.items()}
    for k, raw in data.items():
        for pg in doc:
            pg.insert_font(fontname='FC'+k, fontbuffer=raw)
    for i, x, y, s, size, k, color, align, cap in texts:
        width = fonts[k].text_length(s, fontsize=size)
        if cap and width > cap:
            size *= cap/width
            width = cap
        x -= {'left': 0, 'right': 1, 'center': .5}[align]*width
        assert x >= 30 and x+width <= W-30, (x, width, s)
        doc[i].insert_text((x, y), s, fontsize=size, fontname='FC'+k, color=rgb(color))
    doc.set_metadata({'title': '五点统计相同，导电率为何不同？'})
    doc.save(path, garbage=4, deflate=True, no_new_id=True)
    doc.close()
    with fitz.open(path) as check:
        for p, term in zip(check, ('超过 868 倍', '调低浅色相')):
            assert term.replace(' ', '') in p.get_text().replace(' ', '')
            p.get_pixmap(matrix=fitz.Matrix(1.5, 1.5)).save(f'contrast-atlas-{p.number+1}.png')
    print(path, path.stat().st_size)


if __name__ == '__main__':
    s_page()
    q_page()
    save()
