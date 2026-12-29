"""Fine tune BERT once, OUTSIDE the DVC pipeline, and record it in MLflow."""
import hydra
import mlflow
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import set_seed
from plots import confusion_png
from tracking import run_tags, setup_mlflow

SETTINGS = {"checkpoint": "bert-base-uncased", "max_len": 256, "batch_size": 16,
            "epochs": 3, "learning_rate": 2e-5}


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg):
    set_seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    labels = list(cfg.data.labels)
    df = pd.read_csv(cfg.data.raw)      
    #same seed and size as the pipeline.
    train, test = train_test_split(df, test_size=cfg.test_size, random_state=cfg.seed)

    tokenizer = AutoTokenizer.from_pretrained(SETTINGS["checkpoint"])
    model = AutoModelForSequenceClassification.from_pretrained(
        SETTINGS["checkpoint"], num_labels=len(labels)).to(device)

    def batches(frame, shuffle):
        rows = list(zip(frame[cfg.data.text_column],
                        frame[cfg.data.label_column].map(labels.index)))

        def collate(batch):     #turn a list of (text, label) into tensors
            texts, targets = zip(*batch)
            encoded = tokenizer(list(texts), truncation=True, padding=True,
                                max_length=SETTINGS["max_len"], return_tensors="pt")
            encoded["labels"] = torch.tensor(targets)
            return encoded

        return DataLoader(rows, batch_size=SETTINGS["batch_size"],
                          shuffle=shuffle, collate_fn=collate)

    setup_mlflow(cfg)
    with mlflow.start_run(run_name="bert"):
        mlflow.set_tags({**run_tags(cfg), "model": "bert"})
        mlflow.log_params({**SETTINGS, "seed": cfg.seed, "test_size": cfg.test_size})
        optimiser = torch.optim.AdamW(model.parameters(), lr=SETTINGS["learning_rate"])
        model.train()
        for epoch in range(SETTINGS["epochs"]):
            for step, batch in enumerate(batches(train, True)):
                loss = model(**batch.to(device)).loss    #forward pass
                loss.backward()                          #compute the corrections
                optimiser.step()                         #apply them
                optimiser.zero_grad()                    #reset for the next batch
            mlflow.log_metric("train_loss", loss.item(), step=epoch)

        model.eval()
        predicted, actual = [], []
        with torch.no_grad():                            
            for batch in batches(test, False):
                actual += batch.pop("labels").tolist()
                predicted += model(**batch.to(device)).logits.argmax(1).cpu().tolist()
        metrics = {"accuracy": accuracy_score(actual, predicted),
                   "macro_f1": f1_score(actual, predicted, average="macro")}
        mlflow.log_metrics(metrics)
        confusion_png([labels[i] for i in actual],     
                      [labels[i] for i in predicted],   
                      labels, "bert", "confusion_bert.png")
        mlflow.log_artifact("confusion_bert.png")       
        print(metrics)


if __name__ == "__main__":
    main()
