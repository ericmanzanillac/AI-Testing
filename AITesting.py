from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

# Cargar dataset
data = load_iris()
X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, test_size=0.2, random_state=42)

# Entrenar modelo supervisado
model = LogisticRegression()
model.fit(X_train, y_train)

# Predecir y evaluar
accuracy = model.score(X_test, y_test)
print(f"Precisión del modelo: {accuracy:.2f}")