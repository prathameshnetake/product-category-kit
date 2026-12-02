from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver

from product_catalog_kit.middleware import keep_recent_messages
from product_catalog_kit.state import CatalogState
from product_catalog_kit.tools import (
    add_to_shortlist,
    get_product_details,
    search_products,
    view_shortlist,
)

model_name = "gemini-2.5-flash-lite"

system_prompt = """You help a buyer find products and keep a shortlist.

Call search_products for any product question. Do not guess a product id.
If search auto-selects a product, call get_product_details and answer from that.
If search asks the user to choose, do not ask a question of your own. The tool already did.
When the user replies with an id, call get_product_details for that id.
Call add_to_shortlist only for the selected product. Quantity must be at least 1.
Call view_shortlist when they ask what they have picked.
"""


def build_agent():
    model = ChatGoogleGenerativeAI(model=model_name, temperature=0)
    return create_agent(
        model,
        tools=[search_products, get_product_details, add_to_shortlist, view_shortlist],
        system_prompt=system_prompt,
        state_schema=CatalogState,
        middleware=[keep_recent_messages],
        checkpointer=MemorySaver(),
    )
