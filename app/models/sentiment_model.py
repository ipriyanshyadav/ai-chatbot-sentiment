import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import os


class SentimentAnalyzer:
    def __init__(self, model_name: str = None):
        if model_name is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            model_name = os.path.join(base_dir, "..", "models", "imdb-sentiment-model")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

        self.id2label = self.model.config.id2label

    @torch.no_grad()
    def predict(self, text: str):
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=256,
        ).to(self.device)

        outputs = self.model(**inputs)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1)[0]

        pred_id = torch.argmax(probs).item()
        pred_label = self.id2label[pred_id].lower()
        confidence = probs[pred_id].item()
        if confidence < 0.6:
            sentiment = "neutral"
        else:
            sentiment = pred_label

        return sentiment, float(confidence)
