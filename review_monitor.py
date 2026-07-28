#!/usr/bin/env python3
"""
review_monitor.py

Monitors two Trustpilot business-review pages (SeekingArrangements and
Reflex Media) and syncs new reviews into a Notion database.

Environment variables (all required):
    NOTION_TOKEN               - Notion integration token
    NOTION_DATABASE_ID         - Target Notion database ID
    SEEKING_REVIEWS_URL        - Trustpilot business-review page for SeekingArrangements
    REFLEX_MEDIA_REVIEWS_URL   - Trustpilot business-review page for Reflex Media

Notion database properties expected (exact names/types):
    Review    - title
    Date      - date
    Source    - select
    URL       - url
    Rating    - number
    Sentiment - select
    Topic     - multi_select

Behavior notes:
    - Only publicly accessible pages are fetched; robots.txt is checked
      before every request, and CAPTCHA / login / anti-bot challenges are
      never bypassed - the script logs and skips instead.
    - A polite randomized delay is applied between requests.
    - Each source is paginated independently until reviews older than the
      12-month window are encountered, or there are no more pages.
    - Notion is queried before every insert so re-runs only add new reviews.
    - A single failed review never stops the run; it is logged as an error
      and processing continues.
"""

import os
import re
import sys
import time
import random
import hashlib
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional, List
from urllib.parse import urljoin, urlparse
from urllib import robotparser

import requests
from bs4 import BeautifulSoup

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

NOTION_TOKEN = os.environ.get("NOTION_TOKEN")
NOTION_DATABASE_ID = os.environ.get("NOTION_DATABASE_ID")
SEEKING_REVIEWS_URL = os.environ.get("SEEKING_REVIEWS_URL")
REFLEX_MEDIA_REVIEWS_URL = os.environ.get("REFLEX_MEDIA_REVIEWS_URL")

NOTION_API_VERSION = "2022-06-28"
NOTION_API_BASE = "https://api.notion.com/v1"

REVIEW_WINDOW_DAYS = 365
REQUEST_DELAY_MIN = 3.0
REQUEST_DELAY_MAX = 6.0
REQUEST_TIMEOUT = 20
USER_AGENT = "Mozilla/5.0 (compatible; ReviewMonitorBot/1.0; +https://example.com/bot-info)"

SOURCES = {
    "seeking": {
        "brand": "SeekingArrangements",
        "notion_source": "Trustpilot — SeekingArrangements",
        "url": SEEKING_REVIEWS_URL,
    },
    "reflex": {
        "brand": "Reflex Media",
        "notion_source": "Trustpilot — Reflex Media",
        "url": REFLEX_MEDIA_REVIEWS_URL,
    },
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("review_monitor")


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class Review:
    source_brand: str
    notion_source: str
    title: str
    text: str
    published_at: datetime
    rating: Optional[int]
    reviewer_name: str
    review_url: Optional[str]
    review_id: Optional[str]
    identifier: str = field(init=False)

    def __post_init__(self):
        if self.review_url:
            self.identifier = self.review_url
        elif self.review_id:
            self.identifier = self.review_id
        else:
            self.identifier = generate_fallback_id(
                self.source_brand, self.reviewer_name, self.published_at, self.text
            )


def generate_fallback_id(brand: str, reviewer: str, published_at: Optional[datetime], text: str) -> str:
    payload = "|".join([
        brand or "",
        reviewer or "",
        published_at.isoformat() if published_at else "",
        text or "",
    ]).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def stored_identifier(review: Review) -> str:
    """Value actually written to (and queried against) the Notion URL property."""
    if is_valid_url(review.identifier):
        return review.identifier
    return f"urn:review-hash:{review.identifier}"


def is_valid_url(value: str) -> bool:
    try:
        parsed = urlparse(value)
        return parsed.scheme in ("http", "https") and bool(parsed.netloc)
    except Exception:
        return False


# ---------------------------------------------------------------------------
# robots.txt handling
# ---------------------------------------------------------------------------

_robots_cache = {}


def is_allowed(url: str) -> bool:
    parsed = urlparse(url)
    base = f"{parsed.scheme}://{parsed.netloc}"
    if base not in _robots_cache:
        rp = robotparser.RobotFileParser()
        rp.set_url(urljoin(base, "/robots.txt"))
        try:
            rp.read()
        except Exception as exc:
            log.warning("Could not read robots.txt for %s (%s); assuming disallowed", base, exc)
            _robots_cache[base] = None
        else:
            _robots_cache[base] = rp
    rp = _robots_cache[base]
    if rp is None:
        return False
    return rp.can_fetch(USER_AGENT, url)


def polite_delay():
    time.sleep(random.uniform(REQUEST_DELAY_MIN, REQUEST_DELAY_MAX))


# ---------------------------------------------------------------------------
# Fetching + parsing Trustpilot pages
# ---------------------------------------------------------------------------

def fetch_page(url: str) -> Optional[str]:
    if not is_allowed(url):
        log.warning("Blocked by robots.txt, skipping: %s", url)
        return None

    headers = {"User-Agent": USER_AGENT}
    try:
        resp = requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT)
    except requests.RequestException as exc:
        log.error("Request failed for %s: %s", url, exc)
        return None

    if resp.status_code in (401, 403):
        log.warning("Access blocked (status %s) for %s; skipping, no bypass attempted", resp.status_code, url)
        return None
    if resp.status_code == 429:
        log.warning("Rate limited (429) for %s; backing off", url)
        time.sleep(15)
        return None
    if resp.status_code != 200:
        log.warning("Non-200 status %s for %s", resp.status_code, url)
        return None

    lowered = resp.text.lower()
    if "captcha" in lowered or "are you human" in lowered or "access denied" in lowered:
        log.warning("CAPTCHA / anti-bot challenge detected at %s; skipping (no bypass attempted)", url)
        return None

    return resp.text


def parse_reviews_from_html(html: str, brand: str, notion_source: str) -> List[Review]:
    """
    Parses Trustpilot review cards from a business-review page.

    Selectors target Trustpilot's typical review-card markup. Trustpilot
    periodically changes its markup, so selectors include fallbacks; if
    Trustpilot restructures the page significantly, these may need updating.
    """
    soup = BeautifulSoup(html, "html.parser")
    reviews = []

    cards = soup.select("article[data-service-review-card-paper]")
    if not cards:
        cards = soup.select("[data-review-card]")
    if not cards:
        cards = soup.select("article")

    for card in cards:
        try:
            review = parse_single_card(card, brand, notion_source)
            if review:
                reviews.append(review)
        except Exception as exc:
            log.error("Failed to parse one review card: %s", exc)
            continue

    return reviews


def parse_single_card(card, brand: str, notion_source: str) -> Optional[Review]:
    title_el = card.select_one("[data-service-review-title-typography]") or card.select_one("h2")
    title = title_el.get_text(strip=True) if title_el else ""

    text_el = card.select_one("[data-service-review-text-typography]") or card.select_one("p")
    text = text_el.get_text(strip=True) if text_el else ""

    time_el = card.select_one("time")
    published_at = None
    if time_el and time_el.get("datetime"):
        published_at = parse_datetime(time_el["datetime"])
    if published_at is None:
        # Without a reliable date we cannot evaluate the 12-month window,
        # so skip rather than guess.
        return None

    rating = None
    rating_el = card.select_one("[data-service-review-rating]")
    if rating_el and rating_el.get("data-service-review-rating"):
        try:
            rating = int(rating_el["data-service-review-rating"])
        except (TypeError, ValueError):
            rating = None
    if rating is None:
        img_el = card.select_one("img[alt*='Rated']")
        if img_el and img_el.get("alt"):
            match = re.search(r"Rated (\d)", img_el["alt"])
            if match:
                rating = int(match.group(1))

    reviewer_el = (
        card.select_one("[data-consumer-name-typography]")
        or card.select_one(".consumer-information__name")
        or card.select_one("[data-consumer-name-username-typography]")
    )
    reviewer_name = reviewer_el.get_text(strip=True) if reviewer_el else "Anonymous"

    review_url = None
    review_id = None
    link_el = card.select_one("a[href*='/reviews/']")
    if link_el and link_el.get("href"):
        review_url = urljoin("https://www.trustpilot.com", link_el["href"])
        match = re.search(r"/reviews/([a-zA-Z0-9]+)", review_url)
        if match:
            review_id = match.group(1)

    return Review(
        source_brand=brand,
        notion_source=notion_source,
        title=title,
        text=text,
        published_at=published_at,
        rating=rating,
        reviewer_name=reviewer_name,
        review_url=review_url,
        review_id=review_id,
    )


def parse_datetime(raw: str) -> Optional[datetime]:
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def find_next_page_url(html: str, current_url: str) -> Optional[str]:
    soup = BeautifulSoup(html, "html.parser")
    next_el = (
        soup.select_one("a[aria-label='Next page' i]")
        or soup.select_one("a[name='pagination-button-next']")
        or soup.select_one("a[data-pagination-button-next-link]")
    )
    if next_el and next_el.get("href"):
        return urljoin(current_url, next_el["href"])
    return None


# ---------------------------------------------------------------------------
# Sentiment classification (transparent, rating + keyword based)
# ---------------------------------------------------------------------------

POSITIVE_WORDS = {
    "great", "excellent", "amazing", "love", "wonderful", "happy", "helpful",
    "easy", "fast", "friendly", "recommend", "satisfied", "good", "best",
    "pleased", "smooth", "trustworthy", "genuine",
}
NEGATIVE_WORDS = {
    "scam", "fraud", "terrible", "awful", "worst", "horrible", "fake",
    "bot", "bots", "unsafe", "disappointed", "refuse", "refund", "cancel",
    "cancelled", "cancellation", "suspend", "suspended", "banned", "rude",
    "unresponsive", "slow", "overcharged", "stole", "stolen", "hidden fees",
    "bug", "broken", "harassment", "predatory",
}


def classify_sentiment(review: Review) -> str:
    text_lower = f"{review.title} {review.text}".lower()
    pos_hits = sum(1 for w in POSITIVE_WORDS if w in text_lower)
    neg_hits = sum(1 for w in NEGATIVE_WORDS if w in text_lower)

    rating_bucket = None
    if review.rating is not None:
        if review.rating >= 4:
            rating_bucket = "positive"
        elif review.rating == 3:
            rating_bucket = "neutral"
        else:
            rating_bucket = "negative"

    if rating_bucket == "positive" and neg_hits:
        return "Mixed"
    if rating_bucket == "negative" and pos_hits:
        return "Mixed"
    if rating_bucket is None and pos_hits and neg_hits:
        return "Mixed"

    if rating_bucket == "positive":
        return "Positive"
    if rating_bucket == "negative":
        return "Negative"
    if rating_bucket == "neutral":
        if pos_hits and not neg_hits:
            return "Positive"
        if neg_hits and not pos_hits:
            return "Negative"
        return "Neutral"

    if pos_hits and not neg_hits:
        return "Positive"
    if neg_hits and not pos_hits:
        return "Negative"
    return "Neutral"


# ---------------------------------------------------------------------------
# Topic classification (transparent keyword rules)
# ---------------------------------------------------------------------------

TOPIC_KEYWORDS = {
    "Pricing or membership": {
        "price", "pricing", "expensive", "cost", "membership", "subscription",
        "premium", "plan", "credits", "package",
    },
    "Billing or cancellation": {
        "billing", "bill", "charge", "charged", "refund", "cancel",
        "cancellation", "cancelled", "auto-renew", "autorenew", "invoice",
    },
    "Account suspension": {
        "suspend", "suspended", "suspension", "banned", "ban", "locked",
        "deactivated", "disabled account",
    },
    "Verification": {
        "verification", "verify", "verified", "id check", "photo verification",
        "background check",
    },
    "App or website experience": {
        "app", "website", "site", "bug", "glitch", "crash", "loading",
        "interface", "notifications",
    },
    "Customer support": {
        "support", "customer service", "response time", "unresponsive",
        "agent", "representative", "help desk", "customer care",
    },
    "Fake profiles or bots": {
        "fake profile", "fake profiles", "bot", "bots", "catfish",
        "spam profile", "fake account", "fake accounts",
    },
    "Scams or fraud": {
        "scam", "scammed", "fraud", "fraudulent", "phishing", "stole",
        "stolen", "extort",
    },
    "User quality": {
        "quality of users", "low quality", "member quality", "type of people",
    },
    "Dating experience": {
        "date", "dating", "match", "matched", "chemistry", "chat",
        "conversation", "relationship",
    },
    "Safety": {
        "safety", "unsafe", "dangerous", "harassment", "threat", "stalker",
        "safe",
    },
    "Privacy": {
        "privacy", "personal information", "leaked", "confidential",
        "exposed",
    },
    "Success story": {
        "married", "engaged", "found love", "success story", "met my",
        "changed my life",
    },
    "Employment or workplace": {
        "employee", "employer", "workplace", "management", "manager",
        "salary", "coworker", "colleagues", "office culture", "hr",
        "hired", "interview process", "work culture", "layoff", "fired",
        "toxic workplace", "job",
    },
    "Corporate reputation": {
        "corporate", "executives", "ceo", "leadership", "business practices",
        "reputation",
    },
}

# Topics that describe a customer/member experience rather than an employee
# experience. Used to keep the two apart on Reflex Media reviews.
CUSTOMER_FACING_TOPICS = {
    "Dating experience", "User quality", "Success story",
    "Fake profiles or bots", "Pricing or membership",
    "Billing or cancellation", "Account suspension", "Verification",
    "App or website experience", "Customer support", "Scams or fraud",
    "Safety", "Privacy",
}


def classify_topics(review: Review) -> List[str]:
    text_lower = f"{review.title} {review.text}".lower()
    matched = []
    for topic, keywords in TOPIC_KEYWORDS.items():
        if any(kw in text_lower for kw in keywords):
            matched.append(topic)

    is_reflex = review.source_brand == "Reflex Media"
    has_employment = "Employment or workplace" in matched

    if is_reflex and has_employment:
        # An employment-oriented review should not simultaneously carry
        # customer/product topics; keep the two categories separate so
        # workplace feedback doesn't dilute member/customer-experience
        # reporting (and vice versa).
        matched = [t for t in matched if t == "Employment or workplace" or t not in CUSTOMER_FACING_TOPICS]

    if not matched:
        matched = ["Other"]

    return matched


# ---------------------------------------------------------------------------
# Notion integration
# ---------------------------------------------------------------------------

def notion_headers():
    return {
        "Authorization": f"Bearer {NOTION_TOKEN}",
        "Notion-Version": NOTION_API_VERSION,
        "Content-Type": "application/json",
    }


def notion_find_existing(identifier_value: str) -> bool:
    """Checks Notion for an existing record whose URL property matches identifier_value."""
    url = f"{NOTION_API_BASE}/databases/{NOTION_DATABASE_ID}/query"
    payload = {
        "filter": {
            "property": "URL",
            "url": {"equals": identifier_value},
        },
        "page_size": 1,
    }
    resp = requests.post(url, headers=notion_headers(), json=payload, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    data = resp.json()
    return bool(data.get("results"))


def notion_create_review(review: Review, sentiment: str, topics: List[str], identifier_value: str):
    url = f"{NOTION_API_BASE}/pages"
    properties = {
        "Review": {"title": [{"text": {"content": (review.title or "(untitled)")[:2000]}}]},
        "Date": {"date": {"start": review.published_at.date().isoformat()}},
        "Source": {"select": {"name": review.notion_source}},
        "URL": {"url": identifier_value},
        "Sentiment": {"select": {"name": sentiment}},
        "Topic": {"multi_select": [{"name": t} for t in topics]},
    }
    if review.rating is not None:
        properties["Rating"] = {"number": review.rating}

    payload = {
        "parent": {"database_id": NOTION_DATABASE_ID},
        "properties": properties,
        "children": build_review_body(review),
    }

    resp = requests.post(url, headers=notion_headers(), json=payload, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def build_review_body(review: Review):
    return [
        {
            "object": "block",
            "type": "paragraph",
            "paragraph": {
                "rich_text": [{"type": "text", "text": {"content": f"Reviewer: {review.reviewer_name}"}}]
            },
        },
        {
            "object": "block",
            "type": "paragraph",
            "paragraph": {
                "rich_text": [{"type": "text", "text": {"content": (review.text or "")[:2000]}}]
            },
        },
    ]


# ---------------------------------------------------------------------------
# Per-source processing
# ---------------------------------------------------------------------------

@dataclass
class SourceStats:
    label: str
    pages_processed: int = 0
    reviews_discovered: int = 0
    reviews_in_window: int = 0
    duplicates_skipped: int = 0
    notion_records_created: int = 0
    errors: int = 0


def process_source(config: dict) -> SourceStats:
    brand = config["brand"]
    notion_source = config["notion_source"]
    stats = SourceStats(label=notion_source)

    start_url = config["url"]
    if not start_url:
        log.error("No URL configured for %s; skipping this source", brand)
        stats.errors += 1
        return stats

    cutoff = datetime.now(timezone.utc) - timedelta(days=REVIEW_WINDOW_DAYS)
    current_url = start_url

    while current_url:
        log.info("[%s] Fetching page: %s", brand, current_url)
        html = fetch_page(current_url)
        stats.pages_processed += 1

        if html is None:
            stats.errors += 1
            break

        reviews = parse_reviews_from_html(html, brand, notion_source)
        stats.reviews_discovered += len(reviews)

        if not reviews:
            log.info("[%s] No reviews parsed on this page; stopping pagination", brand)
            break

        page_min_date = min(r.published_at for r in reviews)

        for review in reviews:
            if review.published_at < cutoff:
                continue
            stats.reviews_in_window += 1
            try:
                handle_single_review(review, stats)
            except Exception as exc:
                log.error("[%s] Failed to process review (%s): %s", brand, review.identifier, exc)
                stats.errors += 1
                continue

        if page_min_date < cutoff:
            log.info("[%s] Reached reviews older than the 12-month window; stopping pagination", brand)
            break

        next_url = find_next_page_url(html, current_url)
        if not next_url or next_url == current_url:
            log.info("[%s] No further pages found", brand)
            break

        current_url = next_url
        polite_delay()

    return stats


def handle_single_review(review: Review, stats: SourceStats):
    identifier_value = stored_identifier(review)

    exists = notion_find_existing(identifier_value)
    if exists:
        stats.duplicates_skipped += 1
        return

    sentiment = classify_sentiment(review)
    topics = classify_topics(review)
    notion_create_review(review, sentiment, topics, identifier_value)
    stats.notion_records_created += 1
    polite_delay()


# ---------------------------------------------------------------------------
# Summary reporting
# ---------------------------------------------------------------------------

def print_summary(all_stats: List[SourceStats]):
    print("\n" + "=" * 60)
    print("REVIEW MONITOR SUMMARY")
    print("=" * 60)

    totals = SourceStats(label="TOTAL")
    for stats in all_stats:
        print(f"\nSource: {stats.label}")
        print(f"  Pages processed:          {stats.pages_processed}")
        print(f"  Reviews discovered:       {stats.reviews_discovered}")
        print(f"  Reviews within 12 months: {stats.reviews_in_window}")
        print(f"  Duplicates skipped:       {stats.duplicates_skipped}")
        print(f"  Notion records created:   {stats.notion_records_created}")
        print(f"  Errors:                   {stats.errors}")

        totals.pages_processed += stats.pages_processed
        totals.reviews_discovered += stats.reviews_discovered
        totals.reviews_in_window += stats.reviews_in_window
        totals.duplicates_skipped += stats.duplicates_skipped
        totals.notion_records_created += stats.notion_records_created
        totals.errors += stats.errors

    print("\nCombined total:")
    print(f"  Pages processed:          {totals.pages_processed}")
    print(f"  Reviews discovered:       {totals.reviews_discovered}")
    print(f"  Reviews within 12 months: {totals.reviews_in_window}")
    print(f"  Duplicates skipped:       {totals.duplicates_skipped}")
    print(f"  Notion records created:   {totals.notion_records_created}")
    print(f"  Errors:                   {totals.errors}")
    print("=" * 60)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def validate_config():
    missing = [
        name for name, value in [
            ("NOTION_TOKEN", NOTION_TOKEN),
            ("NOTION_DATABASE_ID", NOTION_DATABASE_ID),
            ("SEEKING_REVIEWS_URL", SEEKING_REVIEWS_URL),
            ("REFLEX_MEDIA_REVIEWS_URL", REFLEX_MEDIA_REVIEWS_URL),
        ] if not value
    ]
    if missing:
        log.error("Missing required environment variables: %s", ", ".join(missing))
        sys.exit(1)


def main():
    validate_config()
    all_stats = [process_source(config) for config in SOURCES.values()]
    print_summary(all_stats)


if __name__ == "__main__":
    main()
