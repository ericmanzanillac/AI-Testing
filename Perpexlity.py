from transformers import GPT2Tokenizer, GPT2LMHeadModel
import torch
import math

# Cargar el modelo y el tokenizer
model_name = "gpt2"
model = GPT2LMHeadModel.from_pretrained(model_name)
tokenizer = GPT2Tokenizer.from_pretrained(model_name)

# Asegurar que el modelo esté en modo evaluación
model.eval()

# Texto de ejemplo
text = "How many stars are in the sky?"
inputs = tokenizer(text, return_tensors="pt")
input_ids = inputs["input_ids"]

# Calcular la pérdida (loss)
with torch.no_grad():
    outputs = model(input_ids, labels=input_ids)
    loss = outputs.loss

# Calcular perplexity
perplexity = torch.exp(loss)
print(f"Perplexity: {perplexity.item()}")