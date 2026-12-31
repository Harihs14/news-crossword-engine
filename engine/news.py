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
NOTE = re.compile(r"\(Except for the headline.*?\)|\(?Disclaimer:.*$|To get details on exclusive.*$", re.S)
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


def _article(url, day):
    page = _get(url)
    for block in re.findall(r'<script[^>]*application/ld\+json[^>]*>(.*?)</script>', page, re.S):
        try:
            d = json.loads(block, strict=False)
        except ValueError:
            continue
        for x in d if isinstance(d, list) else [d]:
            if x.get("@type") == "NewsArticle" and x.get("articleBody"):
                clean = lambda s: re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html.unescape(s))).strip()
                body = clean(NOTE.sub("", html.unescape(x["articleBody"])))
                title = clean(x["headline"])
                if x["datePublished"][:10] == day and len(body) > 700:
                    return {"title": title, "body": body, "url": url, "date": day}
    return None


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
                    if a and not any(_same(a["title"], b["title"]) for b in picked):
                        picked.append({**a, "topic": topic})
        if len(picked) < 5:
            raise SystemExit(f"{day}: only {len(picked)} {topic} articles found")
        articles += picked
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(articles, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{day}: {len(articles)} articles", flush=True)
    return articles


def _same(a, b):
    """Two reports of one story."""
    words = lambda s: {w for w in re.findall(r"[a-z]{4,}", s.lower())}
    x, y = words(a), words(b)
    return len(x & y) >= 0.5 * min(len(x), len(y))
