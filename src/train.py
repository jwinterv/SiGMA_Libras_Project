import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
import joblib

# Caminho para os dados
DATA_PATH = '../data/hand_gestures.csv'

# Carregar os dados
print("Carregando os dados...")
df = pd.read_csv(DATA_PATH)

# Separar os dados em features (X) e labels (y)
X = df.drop('label', axis=1)  # Features são todas as colunas, exceto 'label'
y = df['label']               # Labels é a coluna 'label'

print(f"Shape dos dados de features (X): {X.shape}")
print(f"Shape dos rótulos (y): {y.shape}")

# Pré-processamento dos rótulos
print("\nPré-processando os rótulos...")
label_encoder = LabelEncoder()
encoded_labels = label_encoder.fit_transform(y)
one_hot_labels = to_categorical(encoded_labels)

# Mapeamento dos rótulos
label_mapping = {index: label for index, label in enumerate(label_encoder.classes_)}
print("Mapeamento de rótulos:", label_mapping)

# Dividir os dados em conjuntos de treino e teste
print("\nDividindo os dados em conjuntos de treino e teste...")
X_train, X_test, y_train, y_test = train_test_split(X, one_hot_labels, test_size=0.2, random_state=42)

# Construir o modelo MLP
print("Construindo o modelo MLP...")
model = Sequential()
model.add(Dense(128, activation='relu', input_shape=(X_train.shape[1],)))
model.add(Dropout(0.2))
model.add(Dense(64, activation='relu'))
model.add(Dropout(0.2))
model.add(Dense(len(label_mapping), activation='softmax'))

# Compilar o modelo
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Exibir um resumo da arquitetura do modelo
model.summary()

# Treinar o modelo
print("\nIniciando o treinamento do modelo...")
model.fit(X_train, y_train, epochs=50, batch_size=32, validation_data=(X_test, y_test))

# Avaliar a precisão nos dados de teste
print("\nAvaliando o modelo...")
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Precisão do modelo nos dados de teste: {accuracy * 100:.2f}%")

# Salvar o modelo treinado
print("\nSalvando o modelo...")
model.save('../models/gesture_recognizer_mlp.h5')

# Salvar o label encoder
joblib.dump(label_encoder, '../models/label_encoder.joblib')

print("Treinamento concluído. O modelo e o mapeamento de rótulos foram salvos.")