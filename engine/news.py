"""Get one day's news from the Free Press Journal, an Indian daily.

Uses the dated sitemap the site publishes for programs, obeys robots.txt, waits
between requests and reads only the articles it needs. The text is cached in
data/news/ on this machine and is not part of the repo: puzzles carry a link to
the story, not the story.
"""
import html
import json
import random
import re
import time
import urllib.request
import urllib.robotparser

from .config import ARTICLES_PER_TOPIC, NEWS_DIR

SITE = "https://www.freepressjournal.in"
AGENT = "crossword-engine/1.0"
SECTIONS = {
    "sports": ["sports"],
    "entertainment": ["entertainment"],
    "current_affairs": ["india", "business", "tech", "world"],
}
SKIP = re.compile(r"live-(updates|streaming|score)|horoscope|photos|in-pics|watch-video|lottery|when-and-where|"
                  r"wishes|quotes|panchang|numerology|web-stor", re.I)
_robots = None


def _get(url):
    global _robots
    if _robots is None:
        _robots = urllib.robotparser.RobotFileParser()
        _robots.parse(_fetch(SITE + "/robots.txt").splitlines())
    if not _robots.can_fetch(AGENT, url):
        raise PermissionError("robots.txt does not allow " + url)
    return _fetch(url)


def _fetch(url):
    time.sleep(1.5)
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": AGENT}), timeout=40) as r:
        return r.read().decode("utf-8", errors="replace")


def _clean(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s))).strip()


def _article(url, day):
    page = _get(url)
    meta = None
    for block in re.findall(r'<script[^>]*application/ld\+json[^>]*>(.*?)</script>', page, re.S):
        try:
            d = json.loads(block, strict=False)
        except ValueError:
            continue
        for x in d if isinstance(d, list) else [d]:
            if x.get("@type") == "NewsArticle":
                meta = x
    story = re.search(r'<article id="fjp-article"[^>]*>(.*?)</article>', page, re.S)
    if not meta or not story or meta["datePublished"][:10] != day:
        return None
    # paragraphs only: the metadata copy of the text has headlines of other stories mixed into it
    paras = [_clean(x) for x in re.findall(r"<p[^>]*>(.*?)</p>", story.group(1), re.S)]
    paras = [x for x in paras if x and not re.match(r"(Also|Read|Watch|Must) (Read|Watch|Also|More)\b|\(Except for|Disclaimer|"
                                                    r"To get details on|(The )?(author|writer) is", x, re.I)]
    h1 = re.search(r"<h1[^>]*>(.*?)</h1>", page, re.S)        # keeps the apostrophes that the metadata loses
    title = _clean(h1.group(1)) if h1 and len(_clean(h1.group(1))) > 20 else _clean(html.unescape(meta["headline"]))
    body = " ".join(paras)
    return {"title": title, "body": body, "url": url, "date": day} if len(body) > 700 else None


def load(day):
    path = NEWS_DIR / f"{day}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    urls = re.findall(r"<loc>\s*(?:<!\[CDATA\[)?\s*(\S+?)\s*(?:\]\]>)?\s*</loc>", _get(f"{SITE}/sitemap/sitemap-daily-{day}.xml"))
    articles = []
    for topic, sections in SECTIONS.items():
        lists = []
        for s in sections:
            mine = [u for u in urls if u.startswith(f"{SITE}/{s}/") and not SKIP.search(u)]
            random.Random(day + s).shuffle(mine)          # a fair sample of the day, same every time
            lists.append(mine)
        picked, looked = [], 0
        while len(picked) < ARTICLES_PER_TOPIC and any(lists) and looked < 3 * ARTICLES_PER_TOPIC:
            for l in lists:                                # take turns, so no section takes over
                if l and len(picked) < ARTICLES_PER_TOPIC:
                    looked += 1
                    a = _article(l.pop(0), day)
                    if a and not any(_same(a, b) for b in articles + picked):
                        picked.append({**a, "topic": topic})
        if len(picked) < 5:
            raise SystemExit(f"{day}: only {len(picked)} {topic} articles found")
        articles += picked
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(articles, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{day}: {len(articles)} articles", flush=True)
    return articles


def _names(a):
    """The four names a story is mostly about."""
    count = {}
    for w in re.findall(r"(?<=[a-z,] )[A-Z][a-z]{3,}", a["body"]):
        count[w] = count.get(w, 0) + 1
    return set(sorted(count, key=lambda w: (-count[w], w))[:4]) - {"India", "Indian", "Mumbai", "Delhi", "December"}


def _same(a, b):
    """Two reports of one story: they share a name in the headline and most of their main names."""
    x, y = _names(a), _names(b)
    in_titles = [w for w in x & y if w.lower() in a["title"].lower() and w.lower() in b["title"].lower()]
    return len(x & y) >= 3 or (len(x & y) >= 2 and bool(in_titles))
