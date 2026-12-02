from utils.text import tokenize_and_normalize
from ast import List
from typing import Annotated
from pydantic import BaseModel, field_validator
import json
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, Request
from langgraph.types import Command
from qdrant_client import QdrantClient, models
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from uuid import NAMESPACE_DNS, uuid4, uuid5

from product_catalog_kit.search import rank

load_dotenv()


DATA_FILE_PATH = Path(__file__).parent / "data" / "products.json"


class Product(BaseModel):
    id: str
    code: str
    name: str
    category: str
    description: str
    price: float | None
    currency: str = ""
    uom: str
    stock: int | None = 0

    @field_validator("price")
    @classmethod
    def set_str_if_none(cls, price: float | None):
        if price:
            return price

        return "price not available"


class ProductWithMeta(Product):
    search_text: str
    name_tokens: list[str]
    code_tokens: list[str]


collection_name = "products"


def get_client(request: Request) -> QdrantClient:
    return request.app.state.client


def get_embeddings(request: Request) -> GoogleGenerativeAIEmbeddings:
    return request.app.state.embeddings


def get_agent(request: Request):
    return request.app.state.agent


class ChatRequest(BaseModel):
    message: str
    thread_id: str | None = None

    @field_validator("message")
    @classmethod
    def message_not_blank(cls, message: str) -> str:
        text = message.strip()
        if not text:
            raise ValueError("message is required")
        return text


class ChatResponse(BaseModel):
    thread_id: str
    status: str
    reply: str
    options: list[dict] | None = None
    shortlist: list[dict] = []
    selected_product: dict | None = None


def message_text(message) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text") or ""))
        return "".join(parts)
    return ""


def assistant_reply(messages) -> str:
    for message in reversed(list(messages or [])):
        if getattr(message, "type", None) != "ai":
            continue
        if getattr(message, "tool_calls", None):
            continue
        text = message_text(message).strip()
        if text:
            return text
    return ""


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("inside")
    client = QdrantClient(url="http://localhost:6333")
    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-2-preview", output_dimensionality=768
    )
    app.state.client = client
    app.state.embeddings = embeddings

    if not (client.collection_exists(collection_name)):

        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                "dense": models.VectorParams(size=768, distance=models.Distance.COSINE)
            },
        )

        client.create_payload_index(
            collection_name=collection_name,
            field_name="search_text",  # Target payload key
            field_schema=models.TextIndexParams(
                type=models.TextIndexType.TEXT,
                tokenizer=models.TokenizerType.WORD,
                scoring=True,  # Enables BM25 scoring on this payload field
            ),
            wait=True,
        )

    # add data
    print(DATA_FILE_PATH)

    with open(DATA_FILE_PATH) as f:
        products = []
        products_with_meta: list[ProductWithMeta] = []
        try:
            products = [Product.model_validate(item) for item in json.loads(f.read())]
        except Exception as e:
            print(e)
            raise Exception("Product loading failed")

        for product in products:
            search_text: str = (
                f"id: {product.id}, name {product.name}, description {product.description} price {product.price}"
            )

            name_tokens = tokenize_and_normalize(product.name)
            code_tokens = tokenize_and_normalize(product.code)

            products_with_meta.append(
                ProductWithMeta.model_construct(
                    search_text=search_text,
                    name_tokens=name_tokens,
                    code_tokens=code_tokens,
                    **product.model_dump(warnings="none"),
                )
            )

    app.state.catalog = [
        (product, set(product.code_tokens), set(product.name_tokens))
        for product in products_with_meta
    ]

    # Imported here so the tools can see this app instance.
    from product_catalog_kit.graph.agent import build_agent

    app.state.agent = build_agent()

    # insert into db

    # client.upsert(
    #     collection_name=collection_name,
    #     update_mode=models.UpdateMode.INSERT_ONLY,
    #     points=[
    #         models.PointStruct(
    #             id=uuid5(NAMESPACE_DNS, d.id),
    #             vector={"dense": embeddings.embed_query(d.search_text)},
    #             payload=d.model_dump(warnings="none"),
    #         )
    #         for d in products_with_meta
    #     ],
    #     wait=True,
    # )

    try:
        yield
    finally:
        client.close()
        print("shutdown")


app = FastAPI(lifespan=lifespan)


@app.get("/")
def main():
    return "Works"


@app.post("/chat", response_model=ChatResponse)
async def chat(body: ChatRequest, agent=Depends(get_agent)):
    thread_id = (body.thread_id or "").strip() or str(uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    # A paused search is waiting for a product id. Resume it instead of
    # starting a second turn on top of the interrupt.
    snapshot = await agent.aget_state(config)
    if snapshot.interrupts:
        await agent.ainvoke(Command(resume=body.message), config)
    else:
        await agent.ainvoke(
            {"messages": [{"role": "user", "content": body.message}]},
            config,
        )

    snapshot = await agent.aget_state(config)
    values = snapshot.values or {}
    shortlist = values.get("shortlist") or []
    selected = values.get("selected_product")

    if snapshot.interrupts:
        payload = snapshot.interrupts[0].value
        question = "Which product did you mean?"
        options = None
        if isinstance(payload, dict):
            question = str(payload.get("question") or payload.get("message") or question)
            options = payload.get("options")
        elif payload:
            question = str(payload)
        return ChatResponse(
            thread_id=thread_id,
            status="needs_clarification",
            reply=question,
            options=options,
            shortlist=shortlist,
            selected_product=selected,
        )

    return ChatResponse(
        thread_id=thread_id,
        status="ok",
        reply=assistant_reply(values.get("messages")),
        shortlist=shortlist,
        selected_product=selected,
    )


@app.get("/test")
def test(
    query: str,
    client: Annotated[QdrantClient, Depends(get_client)],
    embeddings: Annotated[GoogleGenerativeAIEmbeddings, Depends(get_embeddings)],
    k: int = 10,
):
    return rank(query, client, embeddings, k)
