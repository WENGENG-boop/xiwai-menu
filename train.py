"""训练单字识别器: 用本机字体 + fonts/ 里的开源字体渲染字形, 提特征, 做 LDA, 存原型。

    python train.py            # 约一两分钟, 产出 data/glyphs.npz
只有换字体或加字时才需要重跑; 每周更新菜单不需要训练。
"""
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from menu import glyph

ROOT = Path(__file__).resolve().parent
WIN = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
DIM = 180


def charset():
    text = (ROOT / "menu" / "dishes.txt").read_text("utf8")
    text = re.sub(r"^#.*$", "", text, flags=re.M)
    food = {c for c in text if "\u4e00" <= c <= "\u9fff"}
    level1 = {bytes([h, l]).decode("gb2312", "ignore") for h in range(0xB0, 0xD8) for l in range(0xA1, 0xFF)}
    extra = "早中午晚餐星期周一二三四五六日号年月略芫荽蛏蛤蜊鲫鲈鳜鳕鲅鲢鳙虾蟹蚝蚬螺鳝鳗鲍鲜鱿莜荞藜莴苣苋芥芹蕨芡菱茭荠茴茼蒿芋薏薯蓣菇菌蘑耳椰榴莲荔枝芒柚柿橄榄榛杏仁核桃腩腱腿胗肫脯肚肠肝腰蹄爪翅膀卤焗焖煨炖烩熘溜爆炝煸炸烤熏蒸煮涮烫拌酿酥脆糯粽糍粑糕饼馍馕饺馄饨烧卖粢羹汤粥粉丝麸腐竹豉酱醋椒蒜葱姜韭茄瓜笋藕"
    common = food | set(extra)
    return "".join(sorted(common | {c for c in level1 if c})) + "AB0123456789()/,、:.", common


def sources():
    """[(名字, 能返回某个字用哪个字体文件的函数, 字重)]"""
    out = []
    for name, idx in [("msyh.ttc", 0), ("msyhbd.ttc", 0), ("msyhl.ttc", 0), ("simhei.ttf", 0), ("simkai.ttf", 0),
                      ("simfang.ttf", 0), ("simsun.ttc", 0), ("Deng.ttf", 0), ("Dengb.ttf", 0)]:
        if (WIN / name).exists():
            out.append((name, [str(WIN / name)], None))
    for name, wts in [("NotoSansSC-VF.ttf", (300, 500, 800)), ("NotoSerifSC-VF.ttf", (400, 900))]:
        if (WIN / name).exists():
            out += [(f"{name}@{w}", [str(WIN / name)], w) for w in wts]
    fonts = ROOT / "fonts"
    if fonts.exists():
        for d in sorted(fonts.iterdir()):
            files = sorted(map(str, d.glob("*.ttf"))) if d.is_dir() else [str(d)] if d.suffix in (".ttf", ".otf") else []
            if files:
                out.append((d.name, files, None))
    return out


def outline(im):
    """描边空心字: 有的海报标题是这种。"""
    big = im.filter(ImageFilter.MaxFilter(7))
    return ImageChops.subtract(big, im)


def render(job):
    (name, files, wt), chars, seed = job
    rng = np.random.default_rng(seed)
    fonts = []
    for f in files:
        t = ImageFont.truetype(f, 72)
        if wt:
            t.set_variation_by_axes([wt])
        fonts.append(t)
    where = {}
    if len(fonts) > 1:                                   # npm 上的中文字体被切成很多小文件
        for i, f in enumerate(files):
            for c in Path(f + ".txt").read_text("utf8"):
                where.setdefault(c, i)
    blank = bytes(fonts[0].getmask("\U000F1234"))
    X, y = [], []
    for ci, c in enumerate(chars):
        if len(fonts) > 1 and c not in where:
            continue
        t = fonts[where.get(c, 0)]
        im = Image.new("L", (110, 110))
        ImageDraw.Draw(im).text((55, 55), c, font=t, fill=255, anchor="mm")
        if not im.getbbox() or bytes(t.getmask(c)) == blank:
            continue
        for k in range(4):
            v = im
            if k:                                        # 倾斜 / 拉伸 / 旋转 / 粗细
                sh, sx, ro = rng.uniform(-.12, .28), rng.uniform(.88, 1.14), rng.uniform(-.05, .05)
                v = v.transform(v.size, Image.AFFINE, (sx, sh, 55 - 55 * sx - 55 * sh, ro, 1, -55 * ro), Image.BILINEAR)
                r = rng.random()
                if r < .3: v = v.filter(ImageFilter.MaxFilter(3))
                elif r < .4: v = v.filter(ImageFilter.MinFilter(3))
            s = (.30, .24, .36, .62)[k]                  # 海报上的字只有 17~40 像素, 先缩小再归一化
            v = v.resize((round(110 * s),) * 2, Image.LANCZOS)
            g = glyph.normalize(np.asarray(v, np.float32) / 255)
            if g is not None:
                X.append(g); y.append(ci)
        if c in "早中午晚餐":
            v = outline(im).resize((44, 44), Image.LANCZOS)
            X.append(glyph.normalize(np.asarray(v, np.float32) / 255)); y.append(-ci)          # 负号: 单独成原型
    F = np.concatenate([glyph.features(np.stack(X[i:i + 512])) for i in range(0, len(X), 512)])
    return name, F.astype(np.float16), np.array(y, np.int32)


def main():
    t0 = time.time()
    (chars, common), src = charset(), sources()
    print(len(chars), "字 x", len(src), "字体")
    Fs, ys, src_id = [], [], []
    with ProcessPoolExecutor(min(6, os.cpu_count())) as ex:
        for i, (name, F, y) in enumerate(ex.map(render, [(s, chars, i) for i, s in enumerate(src)])):
            Fs.append(F); ys.append(y); src_id.append(np.full(len(y), i))
            print(f"  {name}: {len(y)}  {time.time() - t0:.0f}s", flush=True)
    F, y, sid = np.concatenate(Fs), np.concatenate(ys), np.concatenate(src_id)
    del Fs
    hollow = y < 0
    Fh, yh = F[hollow].astype(np.float32), -y[hollow]
    F, y, sid = F[~hollow], y[~hollow], sid[~hollow]
    C, D = len(chars), F.shape[1]
    cnt = np.bincount(y, minlength=C)
    mean = np.zeros(D); mu = np.zeros((C, D)); St = np.zeros((D, D))
    for i in range(0, len(F), 20000):
        f = F[i:i + 20000].astype(np.float64)
        mean += f.sum(0); St += f.T @ f; np.add.at(mu, y[i:i + 20000], f)
    mean /= len(F); mu /= np.maximum(cnt, 1)[:, None]
    St = St / len(F) - np.outer(mean, mean)
    m = (mu - mean) * np.sqrt(cnt / len(F))[:, None]
    Sb = m.T @ m
    Sw = St - Sb + np.eye(D) * np.trace(St) / D * .02
    e, U = np.linalg.eigh(Sw)
    white = U / np.sqrt(e)                                # 类内散度白化后, 取类间散度最大的方向
    e2, V = np.linalg.eigh(white.T @ Sb @ white)
    W = (white @ V[:, ::-1][:, :DIM]).astype(np.float32)
    # 菜名常用字: 每款字体一个原型; 其余的字按字体大类合并, 省时间也少抢答案
    kind = np.array([0 if re.match(r'msyh|simhei|Deng|NotoSans', s[0]) else 1 if re.match(r'sim|NotoSerif', s[0]) else 2 for s in src])
    rare = np.array([c >= '\u4e00' and c not in common for c in chars])
    key = y.astype(np.int64) * len(src) + np.where(rare[y], kind[sid], sid)
    uk, inv, n = np.unique(key, return_inverse=True, return_counts=True)
    P = np.zeros((len(uk), DIM), np.float32)
    for i in range(0, len(F), 20000):
        np.add.at(P, inv[i:i + 20000], (F[i:i + 20000].astype(np.float32) - mean.astype(np.float32)) @ W)
    P /= n[:, None]
    owner = np.r_[uk // len(src), yh]
    P = np.concatenate([P, (Fh - mean.astype(np.float32)) @ W])
    o = np.argsort(owner, kind="stable")
    P, owner = P[o], owner[o]
    np.savez(glyph.MODEL, chars=np.array(list(chars)), mean=mean.astype(np.float32), W=W,
             protos=P.astype(np.float16), owner=owner.astype(np.int32), scale=np.float32(2 * 8))
    print(f"完成 {time.time() - t0:.0f}s, {glyph.MODEL.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    sys.exit(main())
