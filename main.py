import asyncio
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from langchain_groq import ChatGroq
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
)

app = FastAPI()

# -----------------------------
# CORS
# -----------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# LLM
# -----------------------------
llm = ChatGroq(
    groq_api_key="ur_groq_api_key",
    model_name="llama-3.1-8b-instant",
    streaming=True,
)

# -----------------------------
# MEMORY
# -----------------------------
chat_history = []

# -----------------------------
# REQUEST BODY
# -----------------------------
class Message(BaseModel):
    text: str

# -----------------------------
# CHAT ROUTE
# -----------------------------
@app.post("/chat")
async def chat(message: Message):

    # Store user message
    chat_history.append(
        HumanMessage(content=message.text)
    )

    async def generate():

        full_response = ""

        # STREAM TOKENS
        async for chunk in llm.astream(chat_history):

            token = chunk.content or ""

            full_response += token

            await asyncio.sleep(0.03)

            yield token

        # Store AI response in memory
        chat_history.append(
            AIMessage(content=full_response)
        )

    return StreamingResponse(
        generate(),
        media_type="text/plain"
    )