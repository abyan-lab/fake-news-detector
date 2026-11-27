"""Web scraping and article extraction utilities."""

import re
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

# Standard browser User-Agent for requests
REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

_URL_REGEX = re.compile(
    r"^(https?:\/\/)?"  # scheme
    r"(([a-zA-Z0-9-]+\.)+[a-zA-Z]{2,})"  # domain
    r"(:\d+)?"  # port
    r"(\/[^\s]*)?$",  # path
    re.IGNORECASE,
)


def is_url(text: str) -> bool:
    """
    Detects whether an input string is a valid web link or raw article text.
    
    Args:
        text: Input string (URL candidate or article text).
        
    Returns:
        True if string is a valid HTTP/HTTPS URL, False otherwise.
    """
    if not text or not isinstance(text, str):
        return False

    candidate = text.strip()

    # If it contains linebreaks or is very long, it's article text, not a single URL
    if "\n" in candidate or "\r" in candidate or len(candidate) > 2048:
        return False

    # Check against regex pattern
    if not _URL_REGEX.match(candidate):
        return False

    # Parse with urllib
    parsed = urlparse(candidate if candidate.startswith(("http://", "https://")) else f"http://{candidate}")
    if not parsed.scheme or parsed.scheme not in ("http", "https"):
        return False

    netloc = parsed.netloc.split(":")[0]
    if "." not in netloc:
        return False

    # Minimum validation on top-level domain
    tld = netloc.split(".")[-1]
    if len(tld) < 2 or not tld.isalpha():
        return False

    return True


def _fallback_bs4_extract(url: str) -> Dict[str, Any]:
    """Fallback parser using requests and BeautifulSoup4."""
    import requests
    from bs4 import BeautifulSoup

    target_url = url if url.startswith(("http://", "https://")) else f"https://{url}"
    response = requests.get(target_url, headers=REQUEST_HEADERS, timeout=12)
    response.raise_for_status()

    soup = BeautifulSoup(response.content, "html.parser")

    # Remove script, style, navigation, footer elements
    for elem in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
        elem.decompose()

    # Extract Title
    title = ""
    og_title = soup.find("meta", property="og:title")
    if og_title and og_title.get("content"):
        title = og_title["content"].strip()
    elif soup.title and soup.title.string:
        title = soup.title.string.strip()
    elif soup.find("h1"):
        title = soup.find("h1").get_text().strip()

    # Extract Authors
    authors: List[str] = []
    author_meta = soup.find("meta", attrs={"name": re.compile(r"author", re.I)})
    if author_meta and author_meta.get("content"):
        authors = [a.strip() for a in author_meta["content"].split(",") if a.strip()]

    # Extract Publish Date
    publish_date: Optional[str] = None
    date_meta = soup.find("meta", attrs={"property": re.compile(r"published_time|pubdate", re.I)}) or \
                soup.find("meta", attrs={"name": re.compile(r"date|publishdate|pubdate", re.I)})
    if date_meta and date_meta.get("content"):
        publish_date = str(date_meta["content"]).strip()
    else:
        time_tag = soup.find("time")
        if time_tag:
            publish_date = time_tag.get("datetime") or time_tag.get_text().strip()

    # Extract Text from paragraphs
    paragraphs = soup.find_all("p")
    extracted_paragraphs = [
        p.get_text().strip()
        for p in paragraphs
        if len(p.get_text().strip().split()) > 4
    ]
    text = "\n\n".join(extracted_paragraphs).strip()

    return {
        "title": title,
        "text": text,
        "authors": authors,
        "publish_date": publish_date,
        "source_url": target_url,
        "extractor": "beautifulsoup4_fallback",
    }


def extract_article(url: str) -> Dict[str, Any]:
    """
    Extracts article title, text, authors, and publish date from a URL.
    
    Uses `newspaper3k` as primary extractor and gracefully falls back
    to `requests` + `BeautifulSoup4` if newspaper3k fails, blocks, or returns empty text.
    
    Args:
        url: Web URL of the article.
        
    Returns:
        Dictionary containing extracted metadata and article body:
        {
            "title": str,
            "text": str,
            "authors": list,
            "publish_date": str or None,
            "source_url": str,
            "extractor": str,
            "success": bool,
            "error": str or None
        }
    """
    target_url = url.strip()
    if not target_url.startswith(("http://", "https://")):
        target_url = f"https://{target_url}"

    # 1. Try newspaper3k
    try:
        from newspaper import Article, Config

        config = Config()
        config.browser_user_agent = REQUEST_HEADERS["User-Agent"]
        config.request_timeout = 12

        article = Article(target_url, config=config)
        article.download()
        article.parse()

        # Check if newspaper extracted meaningful article text
        if article.text and len(article.text.strip().split()) >= 20:
            pub_date_str = str(article.publish_date) if article.publish_date else None
            return {
                "title": article.title or "",
                "text": article.text.strip(),
                "authors": list(article.authors or []),
                "publish_date": pub_date_str,
                "source_url": target_url,
                "extractor": "newspaper3k",
                "success": True,
                "error": None,
            }
    except Exception as np_err:
        pass  # Fall through to BeautifulSoup fallback

    # 2. Fallback to requests + BeautifulSoup4
    try:
        bs_result = _fallback_bs4_extract(target_url)
        if bs_result["text"] and len(bs_result["text"].split()) >= 10:
            return {
                **bs_result,
                "success": True,
                "error": None,
            }
        else:
            return {
                "title": bs_result.get("title", ""),
                "text": bs_result.get("text", ""),
                "authors": bs_result.get("authors", []),
                "publish_date": bs_result.get("publish_date"),
                "source_url": target_url,
                "extractor": "beautifulsoup4_fallback",
                "success": False,
                "error": "Extracted text content was too short or paywall/bot-block protected.",
            }
    except Exception as fallback_err:
        return {
            "title": "",
            "text": "",
            "authors": [],
            "publish_date": None,
            "source_url": target_url,
            "extractor": "failed",
            "success": False,
            "error": f"Failed to retrieve article: {str(fallback_err)}",
        }
