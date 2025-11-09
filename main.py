from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
import numpy as np
import pandas as pd
import kagglehub
import os
import torch

# Download dataset
print("Downloading dataset...")
path = kagglehub.dataset_download("clmentbisaillon/fake-and-real-news-dataset")
print("Dataset downloaded to:", path)

# Load datasets
fake = pd.read_csv(os.path.join(path, "Fake.csv"))
true = pd.read_csv(os.path.join(path, "True.csv"))

# Add label
fake['label'] = 0
true['label'] = 1

# Combine data
data = pd.concat([fake[['text', 'label']], true[['text', 'label']]], axis=0)
data = data.sample(frac=1).reset_index(drop=True)

# Convert to HuggingFace Dataset
dataset = Dataset.from_pandas(data)

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

def preprocess_function(examples):
    return tokenizer(examples['text'], truncation=True, padding=True, max_length=256)

tokenized_dataset = dataset.map(preprocess_function, batched=True)
tokenized_dataset = tokenized_dataset.train_test_split(test_size=0.2)

# Load model
model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)

# Training arguments
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=2,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    save_steps=500,
    logging_dir="./logs",
    logging_steps=10,
)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["test"]
)

# Train
trainer.train()

# Save model & tokenizer
model.save_pretrained("./bert_model")
tokenizer.save_pretrained("./bert_model")

print("✅ BERT model saved successfully!")
