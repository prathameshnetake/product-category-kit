import json
from typing import Annotated

from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState, ToolRuntime
from langgraph.types import Command, interrupt

from catalog.service import CatalogService, ProductNotFound
from main import app
from product_catalog_kit.search import confident, rank

catalog = CatalogService()
max_tool_chars = 2000


def as_text(payload):
    raw = json.dumps(payload)
    if len(raw) <= max_tool_chars:
        return raw
    return raw[: max_tool_chars - 3] + "..."


def short_row(row):
    return {
        "id": row["id"],
        "code": row.get("code"),
        "name": row.get("name"),
        "score": row.get("score"),
    }


def save(runtime, payload, **update):
    return Command(
        update={
            **update,
            "messages": [
                ToolMessage(content=as_text(payload), tool_call_id=runtime.tool_call_id)
            ],
        }
    )


@tool
async def search_products(query: str, runtime: ToolRuntime):
    """Search the catalog. Pass the user's words or a product code."""
    vector = await app.state.embeddings.aembed_query(query)
    hits = rank(query, app.state.client, app.state.embeddings, k=5, vector=vector)
    if not hits:
        return {
            "status": "no_results",
            "message": "I couldn't find that. Try a product code, or fewer words.",
        }

    if confident(hits):
        chosen = short_row(hits[0])
        return save(
            runtime,
            {"status": "auto_selected", "product": chosen},
            selected_product=chosen,
        )

    options = [short_row(row) for row in hits]
    choice = interrupt(
        {
            "status": "needs_clarification",
            "question": "Which product did you mean?",
            "options": options,
        }
    )
    picked = next((row for row in options if row["id"] == str(choice).strip()), None)
    if picked is None:
        return {
            "status": "error",
            "message": "Reply with one of the product ids from the list.",
            "options": options,
        }
    return save(
        runtime,
        {
            "status": "selected",
            "product": picked,
            "message": "Call get_product_details with this id.",
        },
        selected_product=picked,
    )


@tool
def get_product_details(product_id: str):
    """Load one product by id, after search has selected it."""
    try:
        row = catalog.get_product(product_id)
    except ProductNotFound:
        return {"status": "error", "message": f"No product with id {product_id}."}

    description = row.get("description") or ""
    if len(description) > 280:
        description = description[:277] + "..."
    return {
        "status": "ok",
        "id": row["id"],
        "code": str(row.get("code") or "").strip(),
        "name": row.get("name"),
        "category": row.get("category"),
        "price": row.get("price"),
        "currency": row.get("currency"),
        "uom": row.get("uom"),
        "stock": row.get("stock"),
        "description": description,
    }


@tool
def add_to_shortlist(
    product_id: str,
    quantity: int,
    state: Annotated[dict, InjectedState],
    runtime: ToolRuntime,
):
    """Add the selected product to the shortlist. Quantity must be at least 1."""
    if quantity < 1:
        return {
            "status": "error",
            "message": "Quantity has to be a whole number of at least 1.",
        }

    selected = state.get("selected_product") or {}
    if selected.get("id") != product_id:
        return {
            "status": "error",
            "message": "Search for the product first. I can only add the one that was selected.",
        }

    try:
        row = catalog.get_product(product_id)
    except ProductNotFound:
        return {"status": "error", "message": f"No product with id {product_id}."}

    item = {
        "id": row["id"],
        "code": str(row.get("code") or "").strip(),
        "name": row["name"],
        "quantity": quantity,
    }
    return save(runtime, {"status": "added", "item": item}, shortlist=[item])


@tool
def view_shortlist(state: Annotated[dict, InjectedState]):
    """Show the shortlist, with quantities already merged."""
    return {"status": "ok", "items": state.get("shortlist") or []}
