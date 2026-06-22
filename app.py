"""Minimal Gradio interface for TakeMeter — stretch feature (deployed interface)."""
import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

MODEL_DIR = "fine_tuned_model"
LABEL_NAMES = ["analysis", "hot_take", "reaction"]

tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_DIR)
model = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()

def classify(text):
    if not text.strip():
        return "Please enter a comment.", {}
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        out = model(**enc)
    probs = torch.softmax(out.logits, dim=-1)[0]
    pred_id = probs.argmax().item()
    label = LABEL_NAMES[pred_id]
    conf = {LABEL_NAMES[i]: float(probs[i]) for i in range(3)}
    return f"**{label}** ({probs[pred_id]:.1%} confidence)", conf

if __name__ == "__main__":
    try:
        import gradio as gr
        iface = gr.Interface(
            fn=classify,
            inputs=gr.Textbox(label="NBA Reddit Comment", lines=4,
                              placeholder="Paste an NBA Reddit comment here..."),
            outputs=[
                gr.Markdown(label="Prediction"),
                gr.Label(label="Confidence Scores"),
            ],
            title="TakeMeter",
            description="Classify NBA Reddit discourse: analysis, hot_take, or reaction.",
            examples=[
                ["LeBron's true shooting percentage this season is 62.1%, top 10 all-time for a wing player his age. The declining narrative ignores that his shot selection has significantly improved since 2020."],
                ["Curry is the greatest shooter who ever lived and it's not even close. Anyone who disagrees hasn't watched basketball."],
                ["LETS GOOOOO that dunk was absolutely insane I cannot believe what I just saw!!"],
            ],
        )
        iface.launch()
    except ImportError:
        print("Install gradio: pip install gradio")
        print("Then run: python app.py")
