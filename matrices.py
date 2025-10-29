import matplotlib.pyplot as plt
from transformers import BertTokenizer, BertModel
import torch

# Cargar el modelo y el tokenizer
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertModel.from_pretrained("bert-base-uncased", output_attentions=True)

# Texto de ejemplo
texto = "Ana come anacondas con la Gioconda"

# Tokenizar el texto
inputs = tokenizer(
    texto, return_tensors="pt", padding=True, truncation=True, max_length=512
)

# Obtener las atenciones
with torch.no_grad():
    outputs = model(**inputs)
    attentions = outputs.attentions

# Extraer una matriz de atención específica
attention_matrix = (
    attentions[-1][0][0].cpu().numpy()
)  # Última capa, primera cabeza de atención

plt.figure(figsize=(10, 8))
plt.imshow(attention_matrix, cmap="viridis")
plt.colorbar()
plt.title("Matriz de Atención de BERT")
plt.xlabel("Tokens de Entrada")
plt.ylabel("Tokens de Salida")
plt.show()
tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
print(tokens)
