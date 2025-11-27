from fastapi import FastAPI
from pydantic import BaseModel
from app.models.sentiment_model import SentimentAnalyzer
from app.chatbot.logic import generate_reply

app = FastAPI(
    title="Sentiment-Aware Chatbot API",
    description="FastAPI backend with PyTorch sentiment model and simple chatbot logic.",
    version="1.0.0",
)


class SentimentRequest(BaseModel):
    text: str


class SentimentResponse(BaseModel):
    sentiment: str
    score: float


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    reply: str
    sentiment: str
    score: float


sentiment_analyzer = SentimentAnalyzer()


@app.get("/")
def root():
    return {"message": "Sentiment-aware chatbot API is running."}


@app.post("/predict_sentiment", response_model=SentimentResponse)
def predict_sentiment(payload: SentimentRequest):
    sentiment, score = sentiment_analyzer.predict(payload.text)
    return SentimentResponse(sentiment=sentiment, score=score)


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest):
    sentiment, score = sentiment_analyzer.predict(payload.message)
    reply = generate_reply(payload.message, sentiment)
    return ChatResponse(reply=reply, sentiment=sentiment, score=score)
