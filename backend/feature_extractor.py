import re
from urllib.parse import urlparse

def extract_features(url: str):
    """
    Extract a few representative features from a URL.
    These should roughly align with the dataset’s features.
    """
    parsed = urlparse(url)
    features = {}

    # HTTPS presence
    features["use_of_https"] = 1 if parsed.scheme == "https" else 0

    # IP address in domain
    features["has_ip_address"] = 1 if re.match(r"^\d+\.\d+\.\d+\.\d+$", parsed.netloc) else 0

    # URL length category
    length = len(url)
    if length < 54:
        features["url_length"] = 0
    elif length <= 75:
        features["url_length"] = 1
    else:
        features["url_length"] = 2

    # Count dots
    features["dot_count"] = parsed.netloc.count(".")

    # '@' symbol in URL
    features["has_at_symbol"] = 1 if "@" in url else 0

    return features
