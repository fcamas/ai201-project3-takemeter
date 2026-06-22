"""Fine-tune distilbert-base-uncased on labeled NBA Reddit data."""
import os, json, csv, random
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    get_linear_schedule_with_warmup,
)

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

LABEL2ID = {"analysis": 0, "hot_take": 1, "reaction": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
MODEL_NAME = "distilbert-base-uncased"
MAX_LEN = 128
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5

def load_csv(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["label"] in LABEL2ID:
                rows.append((r["text"].strip(), LABEL2ID[r["label"]]))
    return rows

def split_data(rows):
    random.shuffle(rows)
    n = len(rows)
    train_end = int(0.70 * n)
    val_end = int(0.85 * n)
    return rows[:train_end], rows[train_end:val_end], rows[val_end:]

class TextDataset(Dataset):
    def __init__(self, items, tokenizer):
        self.items = items
        self.tokenizer = tokenizer
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        text, label = self.items[i]
        enc = self.tokenizer(text, truncation=True, padding="max_length",
                             max_length=MAX_LEN, return_tensors="pt")
        return {k: v.squeeze(0) for k, v in enc.items()}, torch.tensor(label)

def evaluate(model, loader, device):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for batch, labels in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            p = out.logits.argmax(-1).cpu().numpy()
            preds.extend(p); trues.extend(labels.numpy())
    return np.array(preds), np.array(trues)

def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    rows = load_csv("data/labeled_data.csv")
    print(f"Total examples: {len(rows)}")
    train, val, test = split_data(rows)
    print(f"Train: {len(train)}  Val: {len(val)}  Test: {len(test)}")

    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_NAME)
    train_ds = TextDataset(train, tokenizer)
    val_ds   = TextDataset(val,   tokenizer)
    test_ds  = TextDataset(test,  tokenizer)

    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE)
    test_dl  = DataLoader(test_ds,  batch_size=BATCH_SIZE)

    model = DistilBertForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=3,
        id2label=ID2LABEL, label2id=LABEL2ID
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    total_steps = len(train_dl) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, 0, total_steps)

    print(f"\nFine-tuning {MODEL_NAME} for {EPOCHS} epochs (lr={LR}, batch={BATCH_SIZE})...")
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for batch, labels in train_dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = labels.to(device)
            out = model(**batch, labels=labels)
            loss = out.loss
            loss.backward()
            optimizer.step(); scheduler.step(); optimizer.zero_grad()
            total_loss += loss.item()

        val_preds, val_trues = evaluate(model, val_dl, device)
        val_acc = accuracy_score(val_trues, val_preds)
        print(f"  Epoch {epoch+1}/{EPOCHS}  loss={total_loss/len(train_dl):.4f}  val_acc={val_acc:.3f}")

    print("\n--- Test Set Evaluation (fine-tuned) ---")
    test_preds, test_trues = evaluate(model, test_dl, device)
    test_acc = accuracy_score(test_trues, test_preds)
    label_names = [ID2LABEL[i] for i in range(3)]
    report = classification_report(test_trues, test_preds, target_names=label_names, output_dict=True)
    cm = confusion_matrix(test_trues, test_preds)

    print(f"Accuracy: {test_acc:.3f}")
    print(classification_report(test_trues, test_preds, target_names=label_names))
    print("Confusion matrix (rows=true, cols=pred):")
    print(f"{'':12}", "  ".join(f"{n:10}" for n in label_names))
    for i, row in enumerate(cm):
        print(f"{label_names[i]:12}", "  ".join(f"{v:10}" for v in row))

    # Save model
    os.makedirs("fine_tuned_model", exist_ok=True)
    model.save_pretrained("fine_tuned_model")
    tokenizer.save_pretrained("fine_tuned_model")
    print("\nModel saved to fine_tuned_model/")

    # Collect wrong predictions with confidence
    model.eval()
    wrong = []
    all_texts_test = [test[i][0] for i in range(len(test))]
    idx = 0
    with torch.no_grad():
        for batch, labels in test_dl:
            batch_texts = all_texts_test[idx:idx+len(labels)]
            b = {k: v.to(device) for k, v in batch.items()}
            out = model(**b)
            probs = torch.softmax(out.logits, dim=-1).cpu().numpy()
            preds_b = out.logits.argmax(-1).cpu().numpy()
            for j, (pred, true, prob) in enumerate(zip(preds_b, labels.numpy(), probs)):
                if pred != true:
                    wrong.append({
                        "text": batch_texts[j],
                        "true_label": ID2LABEL[true],
                        "predicted_label": ID2LABEL[pred],
                        "confidence": float(prob[pred])
                    })
            idx += len(labels)

    # Sample classifications (first 5 test examples)
    samples = []
    idx2 = 0
    with torch.no_grad():
        for batch, labels in test_dl:
            b = {k: v.to(device) for k, v in batch.items()}
            out = model(**b)
            probs = torch.softmax(out.logits, dim=-1).cpu().numpy()
            preds_b = out.logits.argmax(-1).cpu().numpy()
            for j in range(len(labels)):
                if idx2 >= 5: break
                samples.append({
                    "text": all_texts_test[idx2],
                    "true_label": ID2LABEL[labels[j].item()],
                    "predicted_label": ID2LABEL[preds_b[j]],
                    "confidence": float(probs[j][preds_b[j]])
                })
                idx2 += 1
            if idx2 >= 5: break

    results = {
        "finetuned": {
            "accuracy": test_acc,
            "per_class": {k: v for k, v in report.items() if k in label_names},
            "confusion_matrix": cm.tolist(),
            "label_names": label_names,
            "wrong_predictions": wrong[:10],
            "sample_classifications": samples,
        }
    }

    # Merge with baseline if exists
    if os.path.exists("evaluation_results.json"):
        with open("evaluation_results.json") as f:
            existing = json.load(f)
        existing.update(results)
        results = existing

    with open("evaluation_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Results saved to evaluation_results.json")

if __name__ == "__main__":
    main()
