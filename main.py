from utils.text import tokenize_and_normalize
from ast import List
from typing import Annotated
from pydantic import BaseModel, field_validator
import json
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, Request
from qdrant_client import QdrantClient, models
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from uuid import uuid5, NAMESPACE_DNS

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


@app.get("/test")
def test(
    query: str,
    client: Annotated[QdrantClient, Depends(get_client)],
    embeddings: Annotated[GoogleGenerativeAIEmbeddings, Depends(get_embeddings)],
    k: int = 10,
):
    return rank(query, client, embeddings, k)
