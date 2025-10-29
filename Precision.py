# Paso 1: Definimos nuestro valores
TP = 70
FN = 10
FP = 15
TN = 5

# Paso 2: Calcular las métricas
precisión = TP / (TP + FP)
recall = TP / (TP + FN)
f1_score = 2 * (precisión * recall) / (precisión + recall)


# Paso 3: Imprimimos resultados
print(f"Precisión: {precisión:.2f}")
print(f"Recall:{recall:.2f}")
print(f"F1 Score:{f1_score:.2f} ") 