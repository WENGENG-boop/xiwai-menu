"""版面分析: 从海报里找出候选文字行。

海报每周换模板, 所以不写死坐标: 文字总是单一颜色的, 先按主色分层,
每层求连通域, 把大小相近、挨在一起的连成行。竖排把图转置后走同一条路。
"""
from dataclasses import dataclass, field

import numpy as np

PAD = 4
MAXC = 64           # 比这更大的连通域是底板或插图


@dataclass
class Line:
    alpha: np.ndarray       # 0..1 的字形灰度, 永远是"沿阅读方向为横轴"
    box: tuple              # 在原图里的 x0,y0,x1,y1
    vertical: bool
    color: tuple
    cache: dict = field(default_factory=dict)


def palette(rgb, limit=16):
    """图中的主要颜色。"""
    q = (rgb >> 4).astype(np.int32)
    key = (q[..., 0] << 8 | q[..., 1] << 4 | q[..., 2]).ravel()
    n = np.bincount(key, minlength=4096)
    # 只统计平坦像素: 文字和色块内部是纯色, 食物照片到处是纹理, 不让它占名额
    f = rgb.astype(np.int16)
    flat = np.zeros(rgb.shape[:2], bool)
    flat[:, 1:-1] = (abs(f[:, 1:-1] - f[:, :-2]).max(-1) < 9) | (abs(f[:, 1:-1] - f[:, 2:]).max(-1) < 9)
    s = np.stack([np.bincount(key, rgb[..., c].ravel(), 4096) for c in range(3)], 1)
    left = np.bincount(key, flat.ravel(), 4096)
    out = []
    while len(out) < limit:
        k = int(left.argmax())
        if left[k] < rgb.shape[0] * rgb.shape[1] * 4e-4:
            break
        c = s[k] / n[k]
        out.append((left[np.linalg.norm(s / np.maximum(n, 1)[:, None] - c, axis=1) < 52].sum(), c))
        near = np.linalg.norm(s / np.maximum(n, 1)[:, None] - c, axis=1) < 52
        left[near] = 0

    def blend(i):
        """抗锯齿过渡色: 落在另外两种主色的连线中段, 而且像素更少。"""
        ni, c = out[i]
        others = [o for j, o in enumerate(out) if j != i and o[0] > ni * .55]
        for x, (_, a) in enumerate(others):
            for _, b in others[:x]:
                d = np.linalg.norm(a - b)
                da, db = np.linalg.norm(a - c), np.linalg.norm(b - c)
                if da + db < 1.02 * d and min(da, db) > .12 * d and d > 120:
                    return True
        return False

    return [(c, n) for i, (n, c) in enumerate(out) if not blend(i)]


def components(mask):
    """八连通域 -> (标号图, 外框数组[x0,y0,x1,y1], 面积)。按行程做并查集。"""
    H, W = mask.shape
    d = np.diff(np.pad(mask, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    ry, rs = np.nonzero(d == 1)
    re_ = np.nonzero(d == -1)[1]
    n = len(ry)
    if not n:
        return np.zeros((0, 4), int), np.zeros(0, int), (ry, rs, re_, np.zeros(0, int))
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    first = np.searchsorted(ry, np.arange(H + 1)).tolist()
    S, E = rs.tolist(), re_.tolist()
    for y in range(1, H):
        i, i1, j, j1 = first[y - 1], first[y], first[y], first[y + 1]
        while i < i1 and j < j1:
            if S[i] <= E[j] and S[j] <= E[i]:
                a, b = find(i), find(j)
                if a != b:
                    parent[max(a, b)] = min(a, b)
            if E[i] < E[j]:
                i += 1
            else:
                j += 1
    root = np.array([find(i) for i in range(n)])
    _, lab = np.unique(root, return_inverse=True)
    m = lab.max() + 1
    box = np.empty((m, 4), int)
    box[:, 0] = W; box[:, 1] = H; box[:, 2:] = 0
    np.minimum.at(box[:, 0], lab, rs); np.minimum.at(box[:, 1], lab, ry)
    np.maximum.at(box[:, 2], lab, re_); np.maximum.at(box[:, 3], lab, ry + 1)
    area = np.bincount(lab, re_ - rs, m).astype(int)
    return box, area, (ry, rs, re_, lab)


def chain(box):
    """把上下对齐、左右挨着的连通域连成行, 返回每个连通域的行号。"""
    n = len(box)
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    x0, y0, x1, y1 = box.T
    h = y1 - y0
    size = np.maximum(h, np.minimum(x1 - x0, 40))
    order = np.argsort(x0)
    X0 = x0[order]
    for i in range(n):
        big = max(size[i], 14)
        lo, hi = np.searchsorted(X0, [x0[i], x1[i] + 60])
        js = order[lo:hi]
        js = js[js != i]
        if not len(js):
            continue
        ov = np.minimum(y1[i], y1[js]) - np.maximum(y0[i], y0[js])
        gap = x0[js] - x1[i]
        lim = np.maximum(big, size[js])
        ok = (ov > .5 * np.minimum(h[i], h[js])) & (gap < 1.2 * lim) & (lim < 2.6 * np.maximum(np.minimum(big, size[js]), 10))
        for j in js[ok]:
            a, b = find(i), find(j)
            if a != b:
                parent[max(a, b)] = min(a, b)
    return np.array([find(i) for i in range(n)])


def _dilate(m):
    p = np.pad(m, 1)
    h, w = m.shape
    out = np.zeros_like(m)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            out |= p[dy:dy + h, dx:dx + w]
    return out


def _lines_of(mask, dist, color, vertical):
    box, area, (ry, rs, re_, lab) = components(mask)
    if not len(box):
        return
    w, h = box[:, 2] - box[:, 0], box[:, 3] - box[:, 1]
    keep = (w <= MAXC) & (h <= MAXC) & (area >= 3)
    idx = np.flatnonzero(keep)
    if not 1 <= len(idx) <= 6000:
        return
    b = box[idx]
    grp = chain(b)
    H, W = mask.shape
    for g in np.unique(grp):
        m = grp == g
        bb = b[m]
        x0, y0, x1, y1 = bb[:, 0].min(), bb[:, 1].min(), bb[:, 2].max(), bb[:, 3].max()
        lh, lw = y1 - y0, x1 - x0
        if not 11 <= lh <= 66 or lw < 5 or lw > 34 * lh:
            continue
        ids = np.zeros(len(box), bool); ids[idx[m]] = True
        # 只留属于这一行的连通域, 去掉邻近插图; 四周多留 PAD 像素给下面的生长
        Y0, X0, Y1, X1 = max(y0 - PAD, 0), max(x0 - PAD, 0), min(y1 + PAD, H), min(x1 + PAD, W)
        own = np.zeros((Y1 - Y0, X1 - X0), bool)
        for r in np.flatnonzero(ids[lab]):
            own[ry[r] - Y0, rs[r] - X0:re_[r] - X0] = True
        dd = dist[Y0:Y1, X0:X1]
        halo = _dilate(_dilate(own))
        far = dd[~halo]
        bg = float(np.median(far)) if len(far) > 10 else 150.
        if bg < 45:                                    # 和背景几乎同色: 水印、噪点
            continue
        a = np.clip(1 - dd / min(bg, 260), 0, 1)
        # 宋体、隶书的细横只是一条淡灰线: 从实笔画出发, 沿着偏淡的像素长过去
        faint = (a > .2) & ~(mask[Y0:Y1, X0:X1] & ~own)
        for _ in range(9):
            nxt = own | (_dilate(own) & faint)
            if nxt.sum() == own.sum():
                break
            own = nxt
        a = a * _dilate(own)
        tight = (int(x0), int(y0), int(x1), int(y1))
        if vertical:
            tight = (tight[1], tight[0], tight[3], tight[2])
        yield Line(a.astype(np.float32), tight, vertical, tuple(int(v) for v in color))


def find_lines(rgb):
    """rgb: (H,W,3) uint8 -> [Line]"""
    f = rgb.astype(np.float32)
    colors = palette(rgb)
    out = []
    big = rgb.shape[0] * rgb.shape[1] * .03
    for c, _ in colors:
        dist = np.sqrt(((f - c) ** 2).sum(-1))
        near = min([np.linalg.norm(c - o) for o, k in colors if o is not c and k > big] or [200])     # 只需避开大面积底色
        mask = dist < np.clip(near * .55, 40, 110)
        out += _lines_of(mask, dist, c, False)
        out += _lines_of(mask.T, dist.T, c, True)
    return out
