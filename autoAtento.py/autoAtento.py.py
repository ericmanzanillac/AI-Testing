
import torch
from transformers import BertTokenizer, BertModel

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertModel.from_pretrained("bert-base-uncased", output_attentions=True)

sentence = "Un gato está sentado a la sombra abajo de un árbol"
tokens = tokenizer(sentence, return_tensors="pt")

with torch.no_grad():
    outputs = model(**tokens)

attentions = outputs.attentions  # Matrices de atención de cada capa
print(attentions[-1])  # Atención en la última capa