from dotenv import load_dotenv
from utils.text import calculate_match_score, tokenize_and_normalize

load_dotenv()

SEMANTIC_WEIGHT = 0.50
KEYWORD_WEIGHT = 0.50
EXACT_CODE_BONUS = 0.25
EXACT_NAME_BONUS = 0.125
BOTH_BONUS = 0.25
CONFIDENCE = 0.72

collection_name = "products"


def load_rows_qdrant(client):
    from main import ProductWithMeta

    payloads: list[ProductWithMeta] = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            limit=64,
            offset=offset,
            with_payload=True,
        )
        payloads.extend(
            ProductWithMeta.model_construct(**p.payload)
            for p in points
            if p.payload is not None
        )

        if offset is None:  # no more pages
            break
    return payloads


def rank(query, client, embeddings, k=10, vector=None):
    if k < 1 or not query.strip():
        return []

    if vector is None:
        vector = embeddings.embed_query(query)
    points = client.query_points(
        collection_name=collection_name,
        query=vector,
        using="dense",
        limit=10,
        with_payload=True,
    ).points
    semantic = {(point.payload or {}).get("id"): point.score for point in points}

    query_tokens = tokenize_and_normalize(query)
    asked = query.strip().lower()
    scored = []

    all_rows = load_rows_qdrant(client)

    for row in all_rows:
        name_match = calculate_match_score(query_tokens, row.name_tokens)
        code_match = calculate_match_score(query_tokens, row.code_tokens)

        # keyword average
        keyword = (name_match + code_match) / 2

        semantic_score = semantic.get(row.id) or 0.0
        if semantic_score < 0:
            semantic_score = 0.0

        score = SEMANTIC_WEIGHT * semantic_score + KEYWORD_WEIGHT * keyword
        code_exact = asked == row.code.strip().lower()
        name_exact = asked == row.name.strip().lower()
        if code_exact:
            score += EXACT_CODE_BONUS
        elif name_exact:
            score += EXACT_NAME_BONUS
        if semantic_score > 0 and keyword > 0:
            score += BOTH_BONUS
        if score <= 0:
            continue
        scored.append(
            {
                "id": row.id,
                "code": row.code.strip(),
                "name": row.name,
                "score": round(score, 4),
            }
        )

    scored.sort(key=lambda row: (-row["score"], row["id"]))
    return scored[:k]


def confident(hits):
    if not hits or hits[0]["score"] < CONFIDENCE:
        return False
    if len(hits) == 1:
        return True
    return hits[0]["score"] - hits[1]["score"] >= 0.05
