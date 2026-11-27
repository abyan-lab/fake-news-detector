"""Website credibility and domain trust analysis."""

import re
from typing import Any, Dict, List
from urllib.parse import urlparse

TRUSTED_DOMAINS = {
    "reuters.com",
    "bbc.com",
    "bbc.co.uk",
    "aljazeera.com",
    "apnews.com",
    "npr.org",
    "nytimes.com",
    "theguardian.com",
    "wsj.com",
    "bloomberg.com",
    "pbs.org",
    "cbsnews.com",
    "nbcnews.com",
}

BLACKLISTED_DOMAINS = {
    "infowars.com",
    "naturalnews.com",
    "beforeitsnews.com",
    "worldnewsdailyreport.com",
    "empirenews.net",
    "nationalreport.net",
    "huzlers.com",
}

HIGH_SPAM_TLDS = {
    "xyz", "click", "top", "buzz", "fit", "rest",
    "tk", "gq", "cf", "ml", "ga", "loan", "work"
}

KNOWN_NEWS_BRANDS = [
    "abcnews", "bbc", "cnn", "nytimes", "reuters", "foxnews",
    "theguardian", "apnews", "nbcnews", "cbsnews", "washingtonpost"
]


def _extract_domain(url: str) -> str:
    """Extract clean lowercase domain without 'www.' prefix."""
    candidate = url.strip()
    if not candidate.startswith(("http://", "https://")):
        candidate = f"https://{candidate}"
    parsed = urlparse(candidate)
    domain = parsed.netloc.split(":")[0].lower()
    if domain.startswith("www."):
        domain = domain[4:]
    return domain


def _is_trusted(domain: str) -> bool:
    """Check if domain is an established trusted outlet or official gov/edu."""
    if any(domain == td or domain.endswith(f".{td}") for td in TRUSTED_DOMAINS):
        return True
    # Official government or educational institutions
    parts = domain.split(".")
    if len(parts) >= 2:
        if parts[-1] in ("gov", "edu") or (len(parts) >= 3 and parts[-2] in ("gov", "edu")):
            return True
    return False


def _is_blacklisted(domain: str) -> bool:
    """Check if domain is on the known misinformation blacklist."""
    return any(domain == bd or domain.endswith(f".{bd}") for bd in BLACKLISTED_DOMAINS)


def _detect_spoofing_and_tld_risks(domain: str) -> tuple[int, List[str]]:
    """Detect deceptive double extensions, brand hijacking, excessive hyphens, and high-spam TLDs."""
    penalty = 0
    flags: List[str] = []

    parts = domain.split(".")
    tld = parts[-1] if parts else ""

    # 1. Deceptive double extension (e.g., abcnews.com.co, reuters.com.co)
    if domain.endswith((".com.co", ".net.co", ".org.co", ".news.co", ".co.com")):
        penalty += 30
        flags.append(
            f"Deceptive double extension detected ({domain}): Common impersonation tactic (-30 pts)."
        )

    # 2. Brand hijacking (e.g., abcnews-updates.com or bbc.suspicious.xyz)
    for brand in KNOWN_NEWS_BRANDS:
        if brand in domain and not _is_trusted(domain):
            penalty += 25
            flags.append(
                f"Potential brand spoofing detected: Domain references '{brand}' without verified ownership (-25 pts)."
            )
            break

    # 3. Excessive hyphens (e.g., breaking-news-daily-feed.com)
    main_name = parts[0] if parts else domain
    hyphen_count = main_name.count("-")
    if hyphen_count >= 2:
        penalty += 15
        flags.append(
            f"Excessive hyphens detected in domain ('{main_name}'): Characteristic of disposable clickbait domains (-15 pts)."
        )

    # 4. High-spam TLDs
    if tld in HIGH_SPAM_TLDS:
        penalty += 20
        flags.append(
            f"High-spam TLD detected (.{tld}): Frequently correlated with phishing and unmoderated content (-20 pts)."
        )

    return penalty, flags


def analyze_credibility(url: str) -> Dict[str, Any]:
    """
    Evaluates website credibility based on HTTPS status, domain authority,
    blacklists, domain spoofing patterns, and TLD reputation.
    
    Args:
        url: Full web URL or domain name.
        
    Returns:
        Dictionary containing:
        {
            "score": int (0-100),
            "status": "Trusted" | "Unverified" | "Suspicious",
            "domain": str,
            "https": bool,
            "flags": list[str]
        }
    """
    candidate = url.strip()
    is_https = candidate.lower().startswith("https://")
    domain = _extract_domain(candidate)

    score = 50
    flags: List[str] = []

    # 1. HTTPS Protocol Check (+15 / -15 pts)
    if is_https:
        score += 15
        flags.append("Secure connection: Website enforces HTTPS encryption (+15 pts).")
    else:
        score -= 15
        flags.append("Insecure connection: Website uses unencrypted HTTP protocol (-15 pts).")

    # 2. Blacklist Check (-45 pts)
    is_blacklisted_domain = _is_blacklisted(domain)
    if is_blacklisted_domain:
        score -= 45
        flags.append(
            f"Blacklisted domain: '{domain}' is cataloged on the active misinformation blacklist (-45 pts)."
        )

    # 3. Whitelist Check (+35 pts)
    is_trusted_domain = _is_trusted(domain)
    if is_trusted_domain:
        score += 35
        flags.append(
            f"Trusted domain: '{domain}' is a verified reputable news agency or institutional domain (+35 pts)."
        )

    # 4. Domain Spoofing & TLD Risk Checks
    spoof_penalty, spoof_flags = _detect_spoofing_and_tld_risks(domain)
    score -= spoof_penalty
    flags.extend(spoof_flags)

    # Clamp score to 0 - 100
    clamped_score = max(0, min(100, score))

    # Determine status
    if is_blacklisted_domain or spoof_penalty >= 30:
        status = "Suspicious"
    elif clamped_score >= 70:
        status = "Trusted"
    elif clamped_score <= 40:
        status = "Suspicious"
    else:
        status = "Unverified"

    return {
        "score": clamped_score,
        "status": status,
        "domain": domain,
        "https": is_https,
        "flags": flags,
    }
