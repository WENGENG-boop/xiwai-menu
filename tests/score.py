"""对照人工抄写的答案打分。  python tests/score.py tests/truth_dev.txt [-v]"""
import difflib
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "2"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from menu import read  # noqa: E402

POSTERS = ROOT / "site" / "posters"


def week_of(prefix):
    """同一篇文章的海报: 前后紧挨着上传的 5 张 (同一天上传多篇时按 5 张一组)。"""
    fs = sorted(p for p in POSTERS.glob(prefix[:8] + "*") if p.stat().st_size)
    i = next(k for k, p in enumerate(fs) if p.name.startswith(prefix))
    return fs[i // 5 * 5:i // 5 * 5 + 5]


def load(path):
    out, cur = {}, None
    for ln in Path(path).read_text("utf8").splitlines():
        if ln[:1].isdigit():
            cur = out[ln.strip()] = {}
        elif ln[:2] in ("b ", "l ", "d "):
            cur[{"b": "breakfast", "l": "lunch", "d": "dinner"}[ln[0]]] = ln[2:].split()
    return {k: v for k, v in out.items() if v}


def run(job):
    week, items = job
    r = read.Reader()
    r.adapt(week)
    res = []
    for prefix, truth in items:
        got = read.menu(r, next(p for p in week if p.name.startswith(prefix)))[0]
        for meal, want in truth.items():
            res.append((prefix, meal, want, [d["name"] for g in got[meal] or [] for d in g["items"]]))
    return res


def main():
    t0 = time.time()
    jobs = {}
    for k, v in load(sys.argv[1]).items():
        w = week_of(k)
        jobs.setdefault(tuple(w), []).append((k, v))
    n = hit = chars = err = extra = 0
    with ProcessPoolExecutor(6) as ex:
        for res in ex.map(run, jobs.items()):
            for prefix, meal, want, got in res:
                left = list(got)
                miss = []
                for w in want:
                    n += 1; chars += len(w)
                    if w in left:
                        hit += 1; left.remove(w)
                    else:
                        miss.append(w)
                for w in miss:                           # 剩下的找最像的算错字数
                    best = max(left, key=lambda g: difflib.SequenceMatcher(None, w, g).ratio(), default="")
                    same = sum(b.size for b in difflib.SequenceMatcher(None, w, best).get_matching_blocks())
                    err += max(len(w), len(best)) - same if same else len(w)
                    if same:
                        left.remove(best)
                    if "-v" in sys.argv:
                        print(f"  {prefix} {meal[:3]} {w} -> {best if same else '(漏)'}")
                extra += len(left)
                if left and "-v" in sys.argv:
                    print(f"  {prefix} {meal[:3]} 多出 {left}")
    print(f"菜名全对 {hit}/{n} = {hit / n:.1%}   字准确率 {1 - err / chars:.1%}   多出 {extra}   {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
