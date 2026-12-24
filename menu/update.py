"""查官网 -> 有新菜单就下载、识别 -> 写 site/menu.json。可反复运行, 没变化时不做重活。"""
import datetime as dt
import hashlib
import json
import re
import threading
from pathlib import Path

from . import crawl

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "site" / "menu.json"
_lock = threading.Lock()


def engine():
    """识别器版本: 算法、字形库或语料改动后, 旧海报会自动重新识别。"""
    h = hashlib.sha1()
    for p in ("menu/glyph.py", "menu/layout.py", "menu/read.py", "menu/dishes.txt", "data/glyphs.npz"):
        h.update((ROOT / p).read_bytes())
    return h.hexdigest()[:12]


def load():
    try:
        return json.loads(OUT.read_text("utf8"))
    except (OSError, ValueError):
        return {"engine": "", "checked": None, "articles": []}


def save(data):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), "utf8")
    tmp.replace(OUT)


def poster_date(texts, near):
    """标题日期和图片数对不上时, 从海报自己的文字里读日期。"""
    for t in texts:
        m = re.search(r"(\d{1,2})月(\d{1,2})", t.text.replace(" ", ""))
        if m:
            try:
                return min((dt.date(near.year + k, int(m[1]), int(m[2])) for k in (-1, 0, 1)),
                           key=lambda d: abs((d - near).days))
            except ValueError:
                pass
    return None


def read_article(reader, art, log):
    from .read import menu
    days, paths = [], {}
    for i, url in enumerate(art["images"]):
        try:
            paths[i] = crawl.poster(url)
        except OSError as e:
            if getattr(e, "code", 0) != 404:
                raise                                   # 网络问题: 整篇留到下次再试, 不存半成品
            log(f"  海报 404, 跳过: {url}")
    for i, path in paths.items():
        if i % 5 == 0 or i == min(paths):                # 每 5 张 (一周) 是同一套字体, 一起自适应
            reader.adapt([p for k, p in paths.items() if k // 5 == i // 5])
        url = art["images"][i]
        meals, conf, texts = menu(reader, path)
        date = art["dates"][i] if art["dates"] else poster_date(texts, art["published"])
        if not date:
            log(f"  无法确定日期, 跳过: {url}")
            continue
        days.append({"date": date.isoformat(), "poster": "posters/" + path.name, "conf": round(conf, 3), "meals": meals})
        log(f"  {date} 把握 {conf:.2f} " + " ".join(f"{k}:{sum(len(g['items']) for g in v) if v is not None else '无'}" for k, v in meals.items()))
    return days


def update(pages=1, log=print):
    with _lock:
        data, eng = load(), engine()
        old = {a["did"]: a for a in data["articles"]}
        found = [m for p in range(1, pages + 1) for m in crawl.list_menus(p)]
        reader, changed, failed = None, 0, 0
        for n, (did, title) in enumerate(found):
            have = old.get(did)
            fresh = have and have["engine"] == eng
            if fresh and n >= 3:                         # 最近三篇每次都复查, 防止学校事后换图
                continue
            try:
                art = crawl.article(did)
                if fresh and have["images"] == art["images"]:
                    continue
                if reader is None:
                    from .read import Reader
                    reader = Reader()
                log(f"识别 {did} {title}")
                days = read_article(reader, art, log)
            except Exception as e:                       # 一篇出错不影响其他篇, 旧数据保留
                failed += 1
                log(f"  失败, 下次重试: {did} {type(e).__name__} {e}")
                continue
            old[did] = {"did": did, "title": art["title"], "published": art["published"].isoformat(), "url": art["url"],
                        "images": art["images"], "engine": eng, "days": days}
            changed += 1
            data["articles"] = sorted(old.values(), key=lambda a: -a["did"])
            save(data)
        data["checked"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")
        save(data)
        log(f"检查完成: 列表 {len(found)} 篇, 更新 {changed}, 失败 {failed}")
        return changed, failed
