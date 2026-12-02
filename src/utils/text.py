import re


def tokenize_and_normalize(text):
    # Extract tokens (words, numbers, or measurements like 4.0mm / 4 mm)
    tokens = re.findall(r"\b\d+(?:\.\d+)?\s*[a-zA-Z]+\b|\b\w+\b", text.lower())

    normalized = []
    for token in tokens:
        # Remove spaces between number and unit (e.g., "4.0 mm" -> "4.0mm")
        token = re.sub(r"\s+", "", token)
        # Strip trailing .0s before units (e.g., "4.0mm" -> "4mm")
        token = re.sub(r"\.0+(?=[a-zA-Z])", "", token)
        normalized.append(token)

    return normalized


def calculate_match_score(query_tokens, target_tokens):
    if not query_tokens:
        return 0.0

    matches = sum(token in target_tokens for token in query_tokens)
    return matches / len(query_tokens)
