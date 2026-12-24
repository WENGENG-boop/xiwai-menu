"""西外官网爬虫。

入口: /index.php?ac=Article&at=List&tid=178&pageid=N   (关于西外 > 校园公告)
文章: /index.php?ac=Article&at=Read&did=XXXX           (标题形如 12月21日——12月25日校一周菜单)
正文只有图片: 每天一张海报, 没有任何文字菜单。
"""
import datetime as dt
import html
import http.client
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = "https://www.xw.sjedu.cn"
LIST = BASE + "/index.php?ac=Article&at=List&tid=178&pageid={}"
READ = BASE + "/index.php?ac=Article&at=Read&did={}"
CACHE = Path(__file__).resolve().parent.parent / "site" / "posters"

PAUSE, _last = 1.5, 0.

TITLE = re.compile(r"(\d{1,2})月(\d{1,2})日\s*[—\-－~～至]+\s*(\d{1,2})月(\d{1,2})日.*菜单")


def get(url, tries=4):
    """串行、每次至少隔 PAUSE 秒。握手失败会重试; 官网返回 4xx/5xx (508 是它的限流) 就立刻停手, 等下一轮。"""
    global _last
    for n in range(tries):
        time.sleep(max(0, _last + PAUSE - time.monotonic()))
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                return r.read()
        except urllib.error.HTTPError:
            raise
        except (OSError, http.client.HTTPException):
            if n == tries - 1:
                raise
            time.sleep(3 * (n + 1))
        finally:
            _last = time.monotonic()


def list_menus(page=1):
    """返回 [(did, 标题)], 最新的在前。"""
    text = get(LIST.format(page)).decode("utf-8", "replace")
    out = {}
    for did, inner in re.findall(r'<a[^>]*at=Read&(?:amp;)?did=(\d+)"[^>]*>(.*?)</a>', text, re.S):
        title = html.unescape(re.sub(r"<[^>]+>", "", inner)).strip()
        if TITLE.search(title):
            out[int(did)] = title
    return list(out.items())


def dates_for(title, published, count):
    """标题里没有年份, 用离发布日期最近的那一年补上; 再把日期和图片一一对应。

    对不上数量时返回 None, 由调用方改用海报上识别到的日期。
    """
    m1, d1, m2, d2 = map(int, TITLE.search(title).groups())
    start = min((dt.date(y, m1, d1) for y in (published.year - 1, published.year, published.year + 1)),
                key=lambda d: abs((d - published).days))
    end = dt.date(start.year + (m2 < m1), m2, d2)
    days = [start + dt.timedelta(i) for i in range((end - start).days + 1)]
    for cand in (days, [d for d in days if d.weekday() < 5]):
        if len(cand) == count:
            return cand
    return None


def article(did):
    """返回 {did,title,published,url,images,dates}"""
    text = get(READ.format(did)).decode("utf-8", "replace")
    body = text[text.index("bg2_con"):]
    title = re.sub(r"<[^>]+>", "", re.search(r"<h3[^>]*>(.*?)</h3>", body, re.S).group(1)).strip()
    published = dt.date.fromisoformat(re.search(r"\d{4}-\d{2}-\d{2}", body).group(0))
    images = [BASE + s if s.startswith("/") else s
              for s in re.findall(r'<img[^>]+src="([^"]*upfile/[^"]+)"', body)]
    return {"did": did, "title": title, "published": published, "url": READ.format(did),
            "images": images, "dates": dates_for(title, published, len(images))}


def poster(url):
    """下载一张海报, 本地缓存。官网上有些图本身就 404, 会抛 HTTPError。"""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / url.rsplit("/", 1)[1]
    if not path.exists() or not path.stat().st_size:
        tmp = path.with_suffix(".part")
        tmp.write_bytes(get(url))
        tmp.replace(path)
    return path
