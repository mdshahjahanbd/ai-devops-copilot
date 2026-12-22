import os
import time

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

load_dotenv()

OLLAMA_HOST = os.getenv(
    "OLLAMA_HOST",
    "http://127.0.0.1:11434"
).rstrip("/")

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")

app = FastAPI(
    title="AI DevOps Copilot",
    description="Local LLM API powered by Ollama and Qwen",
    version="0.1.0"
)


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=10000)
    max_tokens: int = Field(default=150, ge=1, le=2048)
    temperature: float = Field(default=0.2, ge=0, le=2)


@app.get("/")
async def root():
    return {
        "application": "AI DevOps Copilot",
        "status": "running"
    }


@app.get("/health")
async def health():
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(
                f"{OLLAMA_HOST}/api/tags"
            )
            response.raise_for_status()
            models = response.json().get("models", [])

        model_available = any(
            model.get("name") == OLLAMA_MODEL
            for model in models
        )

        return {
            "api_status": "healthy",
            "ollama_status": "connected",
            "model": OLLAMA_MODEL,
            "model_available": model_available
        }

    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Ollama unavailable: {str(exc)}"
        )


@app.post("/generate")
async def generate(request: GenerateRequest):
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": request.prompt,
        "stream": False,
        "think": False,
        "options": {
            "num_predict": request.max_tokens,
            "temperature": request.temperature
        }
    }

    start_time = time.perf_counter()

    try:
        async with httpx.AsyncClient(timeout=180.0) as client:
            response = await client.post(
                f"{OLLAMA_HOST}/api/generate",
                json=payload
            )
            response.raise_for_status()
            result = response.json()

    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Ollama inference failed: {str(exc)}"
        )

    elapsed = time.perf_counter() - start_time

    return {
        "model": result.get("model"),
        "prompt": request.prompt,
        "response": result.get("response"),
        "metrics": {
            "total_seconds": round(elapsed, 3),
            "prompt_tokens": result.get("prompt_eval_count"),
            "generated_tokens": result.get("eval_count"),
            "generation_seconds": round(
                result.get("eval_duration", 0) / 1_000_000_000,
                3
            )
        },
        "done": result.get("done")
    }
