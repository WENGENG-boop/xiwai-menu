"""把候选行读成文字, 再归到早/中/晚餐。

单字结果有歧义时靠两样东西定夺: 字宽是否均匀, 以及菜名语料里的字与字搭配。
"""
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from . import layout
from .glyph import INK, Glyphs, normalize

TOPK = 36
START = -1
PUNCT = set(",、:.")
THIN = set("AB0123456789()/")
DIGIT = set("0123456789")
NOTES = ("小初中", "高中", "备用", "不辣", "微辣")


class Lang:
    """字二元模型, ^ 为词首 $ 为词尾。"""

    def __init__(self, path=Path(__file__).with_name("dishes.txt")):
        text = re.sub(r"^#.*$", "", path.read_text("utf8"), flags=re.M)
        self.words = set(text.split())
        uni, bi, ctx = Counter(), Counter(), Counter()
        extra = ["早餐", "中餐", "午餐", "晚餐"] * 6 + ["汤品", "菜单", "星期一", "周一"]
        for w in text.split() + extra:
            s = "^" + w + "$"
            for a, b in zip(s, s[1:]):
                bi[a, b] += 1; ctx[a] += 1; uni[b] += 1
        self.uni, self.bi, self.ctx = uni, bi, ctx
        self.total = sum(uni.values())
        self.memo = {}

    def __call__(self, a, b):
        k = (a, b)
        if k not in self.memo:
            u = (self.uni[b] + .02) / (self.total + 80)
            lam = self.ctx[a] / (self.ctx[a] + 3.)
            self.memo[k] = math.log(lam * self.bi[a, b] / max(self.ctx[a], 1) + (1 - lam * .85) * u)
        return self.memo[k]


@dataclass(eq=False)
class Text:
    text: str               # 空格表示两道菜之间的分隔
    conf: float             # 平均每字的把握, 0~1
    marks: list             # 每个非空格字: (字, 把握, 起点, 终点)
    line: layout.Line
    score: float = 0.
    shaky: bool = False     # 把握偏低, 网页上会标出来

    @property
    def box(self):
        return self.line.box


def _cuts(a, S):
    """可能的字间切点: 空白列, 以及粘连处的投影低谷。返回 [(左段终点, 右段起点)]"""
    col = (a > INK).sum(0)
    ink = np.flatnonzero(col)
    if not len(ink):
        return []
    runs = np.split(ink, np.flatnonzero(np.diff(ink) > 1) + 1)
    segs = []
    for r in runs:
        x0, x1 = int(r[0]), int(r[-1]) + 1
        if x1 - x0 > 1.12 * S:                       # 连笔或斜体, 在低谷处补切点
            p = a[:, x0:x1].sum(0)
            last = x0
            for k in range(int(.3 * S), x1 - x0 - int(.3 * S)):
                w = p[max(0, k - 2):k + 3]
                if p[k] == w.min() and p[k] < .30 * S and x0 + k - last > .2 * S:
                    segs.append((last, x0 + k)); last = x0 + k
            segs.append((last, x1))
        else:
            segs.append((x0, x1))
    return segs


class Reader:
    LM_W, CHAR_COST, BEAM, ROUNDS = 1.3, .35, 12, 1

    def __init__(self):
        self.g, self.lm = Glyphs(), Lang()
        self.cache, self.shared, self.rows = {}, {}, {}
        ch = self.g.chars
        self.common = np.array([self.lm.uni[c] > 0 or c in THIN or c in PUNCT for c in ch])
        self.is_p = np.array([c in PUNCT for c in ch])
        self.is_t = np.array([c in THIN for c in ch])

    def line(self, ln):
        rows = np.flatnonzero((ln.alpha > INK).any(1))
        if not len(rows):
            return None
        H = rows[-1] - rows[0] + 1
        # 字宽未必等于字高 (隶书偏宽), 试几种, 取总分最高的读法
        tries = [self._decode(ln, H, H * r) for r in ((1., 1.3) if ln.alpha.shape[1] > H else (1.,))]
        tries = [t for t in tries if t]
        return max(tries, key=lambda t: t.score) if tries else None

    def _cells(self, ln, S):
        """切分并投影到特征空间。和自适应无关, 所以两遍识别共用。"""
        key = round(S)
        if key in ln.cache:
            return ln.cache[key]
        a, segs = ln.alpha, _cuts(ln.alpha, S)
        n = len(segs)
        res = None
        if 0 < n <= 90:
            cells, spans = [], []
            for i in range(n):
                for j in range(i, min(n, i + 6)):
                    x0, x1 = segs[i][0], segs[j][1]
                    if j > i and (x1 - x0 > 1.22 * S or segs[j][0] - segs[j - 1][1] > .42 * S):
                        break
                    c = a[:, x0:x1]
                    z = normalize(c.T if ln.vertical else c)
                    if z is not None:
                        ys = np.flatnonzero((c > INK).any(1))
                        cells.append(z); spans.append((i, j, x1 - x0, ys[-1] - ys[0] + 1))
            if cells:
                res = segs, spans, self.g.project(cells)
        ln.cache[key] = res
        return res

    def _decode(self, ln, H, S):
        got = self._cells(ln, S)
        if not got:
            return None
        segs, spans, X = got
        n = len(segs)
        L = self.g.logp(X)
        if np.median(L.max(1)) < -48:
            return None
        gaps = [segs[k + 1][0] - segs[k][1] for k in range(n - 1)]
        med = max(float(np.median(gaps)) / S, 0) if len(gaps) > 3 else .12
        by_start, vis = defaultdict(list), {}
        for (i, j, w, h), lp in zip(spans, L):
            if ln.vertical:
                w, h = h, w
            big = max(w, h) / S
            lp = lp.copy()
            if big < .5:
                lp[~self.is_p] -= 6
            else:
                lp[self.is_p] -= 8
                if w > .8 * S:
                    lp[self.is_t] -= 5
            top = np.argpartition(lp, -5)[-5:]
            lc = np.where(self.common, lp, -1e9)             # 菜名里出现过的字多留一些候选, 交给语料定夺
            top = np.union1d(top, np.argpartition(lc, -TOPK)[-TOPK:])
            adv = max((segs[j][1] - segs[i][0]) / H, .45)
            by_start[i].append((j, top, lp[top]))
            vis[i, j] = lp[top] * adv - self.CHAR_COST
        # 束搜索: 每个切点保留若干 (总分, 末字, 回溯)
        beams = [[] for _ in range(n + 1)]
        beams[0] = [(0., START, None, None)]
        for i in range(n):
            if not beams[i]:
                continue
            at = {}
            for s in beams[i]:                           # 末字相同的只留最好的
                if s[1] not in at or s[0] > at[s[1]][0]:
                    at[s[1]] = s
            keep = beams[i] = sorted(at.values(), key=lambda s: -s[0])[:self.BEAM]
            base = np.array([s[0] for s in keep])[:, None]
            rows = np.stack([self._row(s[1]) for s in keep])
            ends = np.array([self._row(s[1])[-1] for s in keep])[:, None]
            g = gaps[i - 1] / S - med if i else 0
            for j, top, lp in by_start[i]:
                a1 = base + self.LM_W * rows[:, top] - self.LM_W * 6 * max(0, g - .22)
                k = a1.argmax(0); s1 = a1[k, np.arange(len(top))]; sp = np.zeros(len(top), bool)
                if i and g > .04:
                    a2 = base + self.LM_W * (ends + self._row(START)[top] - 9 * max(0, .25 - g) - .4)
                    k2 = a2.argmax(0); s2 = a2[k2, np.arange(len(top))]
                    sp = s2 > s1; k = np.where(sp, k2, k); s1 = np.maximum(s1, s2)
                s1 = s1 + vis[i, j]
                for m in np.argsort(-s1)[:self.BEAM]:
                    beams[j + 1].append((float(s1[m]), int(top[m]), (i, int(k[m])),
                                         (self.g.chars[top[m]], float(lp[m]), bool(sp[m]), segs[i][0], segs[j][1])))
        if not beams[n]:
            return None
        end = max(beams[n], key=lambda s: s[0] + self.LM_W * self._row(s[1])[-1])
        score = end[0] + self.LM_W * self._row(end[1])[-1]
        out = []
        while end[2]:
            out.append(end[3]); end = beams[end[2][0]][end[2][1]]
        out.reverse()
        # 斜体海报的菜名间隔很窄: 只要那里比一般字距略宽, 且两边各自都是完整菜名, 就断开
        cut, start = set(), 0
        for k in range(1, len(out)):
            if out[k][2]:
                start = k
            stop = next((m for m in range(k + 1, len(out)) if out[m][2]), len(out))
            chars = "".join(o[0] for o in out)
            left = chars[start:k]
            if (k - start >= 3 and out[k][3] - out[k - 1][4] > (med + .04) * S and left in self.lm.words
                    and chars[start:stop] not in self.lm.words
                    and any(chars[k:m] in self.lm.words for m in range(k + 3, stop + 1))):
                cut.add(k); start = k
        text, marks = "", []
        out = [(c, lp, sp or k in cut, x0, x1) for k, (c, lp, sp, x0, x1) in enumerate(out)]
        for c, lp, sp, x0, x1 in out:
            text += (" " if sp else "") + c
            marks.append((c, math.exp(lp / 14), x0, x1))
        han = [m[1] for m in marks if m[0] not in PUNCT]
        return Text(text, float(np.mean(han)) if han else 0., marks, ln, score)

    def _row(self, i):
        """字 i (START 表示词首) 后面接每个字的语料得分, 最后一格是词尾。"""
        if i not in self.rows:
            a = "^" if i == START else self.g.chars[i]
            self.rows[i] = np.array([self._join(a, b) for b in self.g.chars + "$"])
        return self.rows[i]

    def _join(self, a, b):
        """标点、括号、AB 两侧视为词边界。"""
        da, db = a in DIGIT, b in DIGIT
        if da or db:
            return -1. if (da or a in "^年月") and (db or b in "$年月日号") else -7.
        pa, pb = a in PUNCT or a in THIN, b in PUNCT or b in THIN
        if pb and b != "$":
            return (self.lm(a, "$") if a != "^" and not pa else 0) * .5 - 2.0
        if pa:
            return -.5 if b == "$" else self.lm("^", b)
        return self.lm(a, b)

    def header(self, ln):
        """这一行像不像 早餐/中餐/午餐/晚餐 (可带括号)。返回 (每字对数似然, 哪一餐) 或 None。"""
        rows = np.flatnonzero((ln.alpha > INK).any(1))
        if not len(rows) or ln.alpha.shape[1] > 6.5 * ln.alpha.shape[0]:
            return None
        S = rows[-1] - rows[0] + 1
        got = self._cells(ln, S)
        if not got or len(got[0]) > 24:
            return None
        segs, spans, X = got
        L, ix, best = self.g.logp(X), self.g.index, None
        rel = L - .5 * L.max(1, keepdims=True)               # 与该位置最像的字相比, 差距要小
        for a, (i, j, w, h) in enumerate(spans):
            for b, (k, l, w2, h2) in enumerate(spans):
                if k <= j or segs[k][0] - segs[j][1] > 1.1 * S or min(w, w2, h, h2) < .5 * S:
                    continue
                # 标题两边除了括号不能再有别的字
                left, right = segs[i][0] - segs[0][0], segs[-1][1] - segs[l][1]
                if max(left, right) > .8 * S or (k > j + 1 and segs[k - 1][1] - segs[j + 1][0] > .4 * S):
                    continue
                for c, meal in (("早", "breakfast"), ("中", "lunch"), ("午", "lunch"), ("晚", "dinner")):
                    s = rel[a, ix[c]] + rel[b, ix["餐"]] - (left + right) / S
                    if best is None or s > best[0]:
                        best = (float(s), meal)
        return best

    # ---------- 整张海报 ----------
    def lines(self, path):
        path = Path(path)
        if path not in self.cache:
            rgb = np.asarray(Image.open(path).convert("RGB"))
            self.cache[path] = layout.find_lines(rgb)
        return self.cache[path]

    def texts(self, path):
        """-> ([Text], {餐: (似然, 外框)})"""
        lines = self.lines(path)
        found, heads = [], {}
        for ln in lines:
            t = self.line(ln)
            if t and t.conf > .06:
                found.append(t)
            h = self.header(ln)
            if h and h[0] > -26 and (h[1] not in heads or h[0] > heads[h[1]][0]):
                heads[h[1]] = (h[0], ln.box)
        self.cache[Path(path)] = [ln for ln in lines if any(t.line is ln for t in found) or self.header(ln)]
        return self._select(found, [b for _, b in heads.values()]), heads

    def _shared(self, paths):
        """这一周各张海报里, 每个标题最常见的位置。"""
        seen = defaultdict(list)
        for p in paths:
            for k, (s, b) in self.texts(p)[1].items():
                seen[k].append((s, b))
        out = {}
        for k, v in seen.items():
            out[k] = max(v, key=lambda t: (sum(_gap(t[1], o[1]) == 0 for o in v), t[0]))[1]
        return out

    def adapt(self, paths):
        """同一篇文章的海报字体相同: 用第一遍里整道菜都对得上语料的字形当样本。"""
        self.g.adapt([], "")
        paths = [Path(p) for p in paths]
        self.cache = {p: v for p, v in self.cache.items() if p in paths}
        self.shared = {}
        for _ in range(self.ROUNDS):
            got = defaultdict(list)
            for p in paths:
                for t in self.texts(p)[0]:
                    pos = 0
                    for w in t.text.split(" "):
                        for m in re.finditer(r"[\u4e00-\u9fff]+", w):
                            ks = t.marks[pos + m.start():pos + m.end()]
                            if len(ks) >= 3 and m[0] in self.lm.words:
                                for c, conf, x0, x1 in ks:
                                    a = t.line.alpha[:, x0:x1]
                                    got[c].append((conf, normalize(a.T if t.line.vertical else a)))
                        pos += len(w)
            best = [(c, z) for c, v in got.items() for _, z in sorted(v, key=lambda t: -t[0])[:4]]
            self.g.adapt([z for _, z in best], [c for c, _ in best])
        self.shared = self._shared(paths)
        return len(got)

    FLOOR = .3

    def _select(self, found, heads=()):
        """横竖、不同颜色层会给出重叠的读法, 留下总把握最大的。"""
        def value(t):
            lm = np.mean([self.lm(a, b) for a, b in zip("^" + t.text, t.text + "$") if a != " " and b != " "] or [-9])
            return sum(m[1] - .1 for m in t.marks) * min(2., math.exp((lm + 5) / 2.5))
        found = [t for t in found if re.search(r"[AB\u4e00-\u9fff]", t.text) and (t.conf > self.FLOOR or t.text in ("A", "B") or (t.conf > .13 and value(t) > .25))]
        found.sort(key=value, reverse=True)
        # 正文是横排还是竖排, 整张一起投票; 单字 (如 A / B) 不参与
        vote = {False: 0., True: 0.}
        for t in found:
            if len(t.marks) > 1:
                vote[t.line.vertical] += value(t)
        way = vote[True] > vote[False]
        found = [t for t in found if t.line.vertical == way or t.text in ("A", "B")]
        keep = [Text("", 0, [], layout.Line(None, b, False, ())) for b in heads]
        for t in found:
            x0, y0, x1, y1 = t.box
            area = (x1 - x0) * (y1 - y0)
            for k in keep:
                a0, b0, a1, b1 = k.box
                w, h = min(x1, a1) - max(x0, a0), min(y1, b1) - max(y0, b0)
                if w > 0 and h > 0 and w * h > .3 * min(area, (a1 - a0) * (b1 - b0)):
                    break
            else:
                keep.append(t)
        return keep[len(heads):]


def _gap(a, b):
    dx = max(a[0] - b[2], b[0] - a[2], 0)
    dy = max(a[1] - b[3], b[1] - a[3], 0)
    return math.hypot(dx, dy)


def _clean(s):
    return re.sub(r"^[,、:.()/]+|[,、:.(/]+$", "", s)


def dishes(text, shaky=False):
    """'上海炒面(小初中) 炒酱' -> [{'name','note'}]"""
    out = []
    for part in re.split(r"[ ,、.]+", text):
        for p in part.split("/") if "/" in part else [part]:
            p = _clean(p)
            note = ""
            for n in NOTES:
                m = re.search(r"[(/]?" + n + r"\)?$", p)
                if m:
                    note, p = n, _clean(p[:m.start()])
                    break
            p = p.replace("(", "").replace(")", "")
            if len(p) >= 2 and not re.search(r"[0-9]月|星期|好好吃饭|快乐成长|^[A-Z0-9一,]+$", p):
                out.append({"name": p, "note": note, **({"unsure": 1} if shaky else {})})
            elif note and out and not p:
                out[-1]["note"] = note
    return out


def menu(reader, path):
    """-> ({'breakfast':[组], 'lunch':[组], 'dinner':[组]}, 平均把握, 全部文字)"""
    body, found = reader.texts(path)
    ts = body
    heads = {k: b for k, (_, b) in found.items()}
    if len(heads) < 2:                                   # 标题几乎都没认出: 同一周版式相同, 借别的几张的位置
        heads = {**reader.shared, **heads}
    if "lunch" not in heads and "lunch" in reader.shared:   # 中餐天天有, 没找到标题一定是漏认
        heads["lunch"] = reader.shared["lunch"]
    # 没有标题 = 当天没有这一餐 (周五常常没有晚餐), 记为 None; 有标题但没读出菜则是空列表
    res = {k: [] if k in heads else None for k in ("breakfast", "lunch", "dinner")}
    if not heads:
        return dict.fromkeys(res, []), 0., ts
    top = min(b[1] for b in heads.values())
    body = [t for t in body if (t.box[1] + t.box[3]) / 2 > top and t.conf > (.08 if t.text in ("A", "B") else .13)]
    typical = np.median([t.conf for t in body if len(t.marks) > 2] or [0])
    # 插图误读成的"字"把握明显偏低; 但紧挨着正常菜名的行留下, 宁可有错字也不漏菜
    good = [t for t in body if t.conf > .5 * typical or t.text in reader.lm.words or t.text in ("A", "B")
            or (t.conf > .27 and len(re.findall(r"[\u4e00-\u9fff]", t.text)) > 2)]
    body = good + [t for t in body if t not in good and len(t.marks) > 1
                   and any(_gap(t.box, g.box) < .9 * min(t.box[3] - t.box[1], t.box[2] - t.box[0])
                           and .75 < (t.box[3] - t.box[1]) / (g.box[3] - g.box[1]) < 1.33 for g in good)]
    for t in body:
        t.shaky = t.conf < .62 * typical
    # 挨得近的行先聚成块, 再整块归给上方最近的标题 (竖排时单列会离错误的标题更近)
    par = list(range(len(body)))

    def find(a):
        while par[a] != a:
            a = par[a]
        return a

    for i, a in enumerate(body):
        for j in range(i):
            b = body[j]
            s = min(min(a.box[2] - a.box[0], a.box[3] - a.box[1]), min(b.box[2] - b.box[0], b.box[3] - b.box[1]))
            if a.line.vertical and b.line.vertical and _gap(a.box, b.box) < .8 * s:
                par[find(i)] = find(j)
    blocks = defaultdict(list)
    for i, t in enumerate(body):
        blocks[find(i)].append(t)
    owned = defaultdict(list)
    tags = [t for t in body if t.text in ("A", "B")]
    mid = lambda b: (b[0] + b[2]) / 2
    if sum(t.line.vertical for t in body) > len(body) / 2 and tags:
        # 竖排且有 A/B: 每列归最近的标签 (或早餐这种没有标签的标题), 标签再归它的标题
        own = {id(t): min((k for k in heads if k != "breakfast"), key=lambda k: abs(mid(heads[k]) - mid(t.box)), default="lunch") for t in tags}
        spots = [(mid(t.box), own[id(t)]) for t in tags] + [(mid(b), k) for k, b in heads.items() if k not in own.values()]
        for t in body:
            owned[min(spots, key=lambda s: abs(s[0] - mid(t.box)))[1]].append(t)
        blocks = {}
    for bl in blocks.values():
        x0, y0 = min(t.box[0] for t in bl), min(t.box[1] for t in bl)
        x1 = max(t.box[2] for t in bl)

        def cost(h):
            a0, b0, a1, b1 = h
            dy = y0 - b1
            if dy < -.6 * (b1 - b0):
                return 1e9
            return max(dy, 0) + .8 * max(x0 - a1, a0 - x1, 0) + .35 * abs((x0 + x1 - a0 - a1) / 2)
        meal = min(heads, key=lambda k: cost(heads[k]))
        if cost(heads[meal]) < 420:
            owned[meal] += bl
    conf = []
    for meal, ls in owned.items():
        groups = _groups(ls)
        res[meal] = [g for g in groups if g["items"]]
        conf += [m[1] for t in ls for m in t.marks]
    return res, float(np.mean(conf)) if conf else 0., ts


def _groups(ls):
    """按 A/B 套餐分组, 组内按阅读顺序。"""
    if sum(t.line.vertical for t in ls) > len(ls) / 2:
        labels = sorted((t for t in ls if t.text in ("A", "B")), key=lambda t: t.box[0])
        cols = sorted((t for t in ls if t.text not in ("A", "B")), key=lambda t: -t.box[0])
        gs = [{"set": t.text, "items": [], "cx": (t.box[0] + t.box[2]) / 2} for t in labels] or [{"set": "", "items": [], "cx": 0}]
        for t in cols:
            cx = (t.box[0] + t.box[2]) / 2
            min(gs, key=lambda g: abs(g["cx"] - cx))["items"] += dishes(t.text, t.shaky)
        for g in gs:
            del g["cx"]
        return gs
    rows = []
    for t in sorted(ls, key=lambda t: t.box[1] + t.box[3]):
        cy, h = (t.box[1] + t.box[3]) / 2, t.box[3] - t.box[1]
        if rows and abs(rows[-1][0] - cy) < .45 * h:
            rows[-1][1].append(t)
        else:
            rows.append((cy, [t]))
    gs = [{"set": "", "items": []}]
    for _, r in rows:
        for t in sorted(r, key=lambda t: t.box[0]):
            for piece in re.split(r"(?:(?<=^)|(?<= ))([AB])(?=$|[^AB])", t.text):
                if piece in ("A", "B"):
                    gs.append({"set": piece, "items": []})
                else:
                    gs[-1]["items"] += dishes(piece, t.shaky)
    return gs
