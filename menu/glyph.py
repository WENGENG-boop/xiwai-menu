"""单字识别器 (自己写的, 只依赖 numpy + Pillow 的读图/缩放)。

  归一化到 48x48  ->  8 方向梯度直方图 8x8 网格 (512 维)
  ->  LDA 降维     ->  与每个字的多个原型比距离
"""
from pathlib import Path

import numpy as np
from PIL import Image

N, GRID, DIRS = 48, 8, 8
INK = .22             # 细横往往很淡, 门槛高了会把 干/丁/广 的横裁掉
MODEL = Path(__file__).resolve().parent.parent / "data" / "glyphs.npz"


def normalize(a):
    """a: 0..1 的灰度字形。裁到墨迹, 保留部分长宽比后居中放进 NxN。返回 None 表示空白。"""
    ink = a > INK
    ys, xs = np.flatnonzero(ink.any(1)), np.flatnonzero(ink.any(0))
    if not len(ys):
        return None
    a = a[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
    h, w = a.shape
    full = N - 6
    r = min(h, w) / max(h, w)
    short = max(3, round(full * r ** .6))          # 扁的字拉开一点, 但 "一" 仍然是扁的
    nh, nw = (full, short) if h >= w else (short, full)
    im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((nw, nh), Image.BICUBIC)
    out = np.zeros((N, N), np.float32)
    y, x = (N - nh) // 2, (N - nw) // 2
    out[y:y + nh, x:x + nw] = np.asarray(im, np.float32) / 255
    return out


def _pool():
    c = (np.arange(GRID) + .5) * N / GRID - .5
    w = np.exp(-(np.arange(N)[None] - c[:, None]) ** 2 / (2 * (N / GRID * .55) ** 2))
    return (w / w.sum(1, keepdims=True)).astype(np.float32)


POOL = _pool()


def features(batch):
    """batch: (B,N,N) -> (B,512)"""
    b = np.pad(batch, ((0, 0), (1, 1), (1, 1)))
    # 先轻微平滑, 让 20px 小字和高清字体的边缘接近
    b = (np.roll(b, 1, 1) + 2 * b + np.roll(b, -1, 1)) / 4
    b = (np.roll(b, 1, 2) + 2 * b + np.roll(b, -1, 2)) / 4
    gx = b[:, 1:-1, 2:] - b[:, 1:-1, :-2]
    gy = b[:, 2:, 1:-1] - b[:, :-2, 1:-1]
    mag = np.hypot(gx, gy)
    ang = (np.arctan2(gy, gx) / (2 * np.pi) * DIRS) % DIRS
    lo = np.floor(ang).astype(np.int8) % DIRS
    fr = ang - np.floor(ang)
    out = np.empty((len(batch), DIRS, GRID, GRID), np.float32)
    for d in range(DIRS):
        m = mag * ((lo == d) * (1 - fr) + ((lo + 1) % DIRS == d) * fr)
        out[:, d] = POOL @ m.astype(np.float32) @ POOL.T
    f = np.sqrt(out.reshape(len(batch), -1))
    return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-6)


class Glyphs:
    def __init__(self, path=MODEL):
        z = np.load(path)
        self.chars = "".join(z["chars"])
        self.index = {c: i for i, c in enumerate(self.chars)}
        self.mean, self.W = z["mean"], z["W"]
        self.P = z["protos"].astype(np.float32)      # (M, D)
        self.owner = z["owner"]                      # (M,) 每个原型属于哪个字, 已按字排序
        self.pp = (self.P ** 2).sum(1)
        self.starts = np.flatnonzero(np.r_[True, self.owner[1:] != self.owner[:-1]])
        self.scale = float(z["scale"])
        self.extra = None

    def project(self, cells):
        return (features(np.stack(cells)) - self.mean) @ self.W

    def adapt(self, cells, chars):
        """加入本周海报上的真实字形 (同一款字体), 传空则清除。"""
        self.extra = (self.project(cells), np.array([self.index[c] for c in chars])) if len(cells) else None

    def logp(self, x):
        """project() 的结果 -> (B, 字数) 的对数似然 (最像为接近 0 的负数)。"""
        d = (x ** 2).sum(1)[:, None] + self.pp[None] - 2 * x @ self.P.T
        d = np.minimum.reduceat(d, self.starts, axis=1)
        if self.extra:
            e, own = self.extra
            de = (x ** 2).sum(1)[:, None] + (e ** 2).sum(1)[None] - 2 * x @ e.T
            np.minimum.at(d.T, own, de.T)
        return -d / self.scale
