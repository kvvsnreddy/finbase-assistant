import logging
from contextlib import asynccontextmanager
from dotenv import load_dotenv
load_dotenv()
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from app import rag

state, memory = {}, {}

@asynccontextmanager
async def lifespan(_):
    state["retriever"] = rag.Retriever()
    yield

app = FastAPI(title="FinBase Customer Support Assistant", lifespan=lifespan)

class Chat(BaseModel):
    question: str = Field(min_length=2, max_length=500)
    conversation_id: str = Field(default="default", max_length=64)

@app.post("/api/chat")
def chat(body: Chat):
    history = memory.get(body.conversation_id, [])
    try:
        result = rag.answer(state["retriever"], body.question.strip(), history)
    except Exception:
        logging.exception("chat failed")
        raise HTTPException(503, "The assistant is unavailable right now. Please try again.")
    if len(memory) > 500: memory.clear()
    memory[body.conversation_id] = (history + [result["query"]])[-4:]
    return result

@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(state["retriever"].chunks)}

@app.get("/")
def home():
    return FileResponse(rag.ROOT / "static" / "index.html")
