# 西外菜单

把学校官网每周的菜单海报自动变成文字网页。非学校官方项目。

GitHub Actions 每 3 小时查一次官网，有新菜单就识别并发布到 GitHub Pages（见 `.github/workflows/update.yml`）。下面是在自己电脑上运行的方法。

    .venv\Scripts\python.exe server.py

打开 http://127.0.0.1:8765 。程序开着时每 2 小时查一次官网，有新菜单就下载、识别、更新，网页会自己刷新。

| 用途 | 命令 |
|---|---|
| 同一 Wi-Fi 下手机也能看 | `server.py --host 0.0.0.0` |
| 只更新一次就退出（给计划任务用） | `server.py --once` |
| 补抓更多历史 | `server.py --once --pages 3` |
| 测识别准确率 | `python tests/score.py tests/truth_test.txt -v` |

## 官网入口

- 列表：`https://www.xw.sjedu.cn/index.php?ac=Article&at=List&tid=178&pageid=1`（校园公告）
- 文章：`https://www.xw.sjedu.cn/index.php?ac=Article&at=Read&did=8254`，标题形如“12月21日——12月25日校一周菜单”
- 正文是每天一张海报图，没有文字，也没有数据接口。

官网会限流（返回 508）。爬虫串行、每次至少隔 1.5 秒，遇到错误停手，半小时后再试。

## 识别算法（只用 numpy 和 Pillow，没有 OCR 库或在线服务）

1. `menu/layout.py`：按颜色分层，求连通域，连成横行或竖列。
2. `menu/glyph.py`：每个字取 8 方向梯度特征，LDA 降维，与字形库比距离。
3. `menu/read.py`：切分有多种可能时，用菜名语料选最通顺的读法；再按“早/中/午/晚餐”标题的位置归类。
4. 自适应：同一周的海报字体相同，先认出的菜名会当作这款字体的样本，再读第二遍。

## 认错了怎么办

把正确的菜名加进 `menu/dishes.txt`，下次检查时会自动重新识别列表第一页的菜单。
如果某个字在字形库里没有，再运行一次 `train.py`（约一分钟，用本机 Windows 字体，也可以把开源中文字体放进 `fonts/`）。

## 数据

`site/menu.json` 是结果，`site/posters/` 是海报缓存。`site/` 是纯静态目录，可以直接放到任何静态托管上。
