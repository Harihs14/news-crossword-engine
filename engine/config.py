"""Fixed settings. Nothing in here changes between rounds."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NEWS_DIR = ROOT / "data" / "news"
RUNS_DIR = ROOT / "runs"

SIZE = 9
WORDS = 8
TARGET = (5, 6)                       # words each persona should solve
TOPICS = ("sports", "entertainment", "current_affairs")
DEPTHS = ("headline", "body")         # is the answer visible in a headline, or only inside an article?
STYLES = ("plain", "tricky")          # does the clue restate the news, or make you think?

# The player's rules come straight from the brief.
PERSONAS = {
    "sports_fan": {"reads": "sports", "limit": 3, "who": "a sports fan who follows cricket, football and other sports"},
    "entertainment_fan": {"reads": "entertainment", "limit": 4, "who": "an entertainment fan who follows films, music and celebrities"},
    "current_affairs_fan": {"reads": "current_affairs", "limit": 6, "who": "a current affairs fan who follows politics, business and tech"},
}

CREATOR_MODEL = os.environ.get("CREATOR_MODEL", "gemma3:4b-it-qat")     # writes the clues; "claude:sonnet" also works
PLAYER_MODEL = "llama3.2:latest"       # a different model, so the player does not think like the setter
ARTICLES_PER_TOPIC = 8
ARTICLE_CHARS = 2400                   # how much of a long article is read, by creator and player alike
