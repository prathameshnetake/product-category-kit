from typing import Annotated

from langchain.agents.middleware import AgentState
from typing_extensions import NotRequired


def keep_latest(current, update):
    return update


def remember_ids(current, update):
    merged = []
    seen = set()
    for batch in (current, update):
        if not batch:
            continue
        items = batch if isinstance(batch, list) else [batch]
        for value in items:
            if value and value not in seen:
                seen.add(value)
                merged.append(value)
    return merged


def add_shortlist_items(current, update):
    # {"replace": True, "items": [...]} clears the list and starts over.
    if isinstance(update, dict) and update.get("replace"):
        return list(update.get("items") or [])

    merged = []
    index = {}
    incoming = update if isinstance(update, list) else [update]
    for item in list(current or []) + incoming:
        if not item or "id" not in item:
            continue
        product_id = item["id"]
        quantity = int(item.get("quantity") or 1)
        if product_id in index:
            merged[index[product_id]]["quantity"] += quantity
            continue
        index[product_id] = len(merged)
        merged.append(
            {
                "id": product_id,
                "code": item.get("code", ""),
                "name": item.get("name", ""),
                "quantity": quantity,
            }
        )
    return merged


class CatalogState(AgentState):
    selected_product: NotRequired[Annotated[dict | None, keep_latest]]
    selectable_ids: NotRequired[Annotated[list[str], remember_ids]]
    shortlist: NotRequired[Annotated[list | None, add_shortlist_items]]
