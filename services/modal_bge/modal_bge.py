import hmac
import os

import modal

MODEL_ID = "BAAI/bge-m3"
CACHE_DIR = "/cache/huggingface"

app = modal.App("tku-bge-m3-embed")
model_cache = modal.Volume.from_name(
    "tku-bge-model-cache",
    create_if_missing=True,
    version=2,
)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("FlagEmbedding>=1.3.5", "fastapi[standard]")
    .env({"HF_HOME": CACHE_DIR})
)


@app.cls(
    image=image,
    cpu=4,
    memory=8192,
    scaledown_window=600,
    secrets=[modal.Secret.from_name("bge-embed-auth")],
    volumes={CACHE_DIR: model_cache},
)
class BGEM3Service:
    @modal.enter()
    def load_model(self):
        from FlagEmbedding import BGEM3FlagModel

        self.model = BGEM3FlagModel(MODEL_ID, use_fp16=False)
        model_cache.commit()

    @modal.asgi_app()
    def web(self):
        from fastapi import FastAPI, HTTPException, Request

        api = FastAPI()

        @api.post("/")
        async def embed(request: Request):
            expected = f"Bearer {os.environ['BGE_ENDPOINT_API_KEY']}"
            supplied = request.headers.get("authorization", "")
            if not hmac.compare_digest(supplied, expected):
                raise HTTPException(status_code=401, detail="Unauthorized")

            try:
                payload = await request.json()
            except ValueError as exc:
                raise HTTPException(status_code=400, detail="Invalid JSON") from exc

            texts = payload.get("texts") if isinstance(payload, dict) else None
            if (
                not isinstance(texts, list)
                or not 1 <= len(texts) <= 8
                or any(not isinstance(text, str) for text in texts)
            ):
                raise HTTPException(
                    status_code=400,
                    detail="Expected 1 to 8 strings in 'texts'.",
                )

            encoded = self.model.encode(
                texts,
                batch_size=len(texts),
                max_length=8192,
                return_dense=True,
                return_sparse=False,
                return_colbert_vecs=False,
            )
            vectors = [
                [float(value) for value in vector] for vector in encoded["dense_vecs"]
            ]
            if len(vectors) != len(texts) or any(
                len(vector) != 1024 for vector in vectors
            ):
                raise HTTPException(
                    status_code=500,
                    detail="Model returned vectors with an unexpected shape.",
                )
            return {"embeddings": vectors}

        return api
