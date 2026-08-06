from pathlib import Path
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

# Detectar se está rodando no Google Colab
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / 'data' / 'hand_gestures.csv'
MODEL_DIR = PROJECT_ROOT / 'models'

# Criar pasta de modelos se não existir
MODEL_DIR.mkdir(exist_ok=True)

# Carregar dados
print("Carregando os dados...")
df = pd.read_csv(DATA_PATH)

# Separar features e labels
X = df.drop('label', axis=1)
y = df['label']

print(f"Shape dos dados de features (X): {X.shape}")
print(f"Shape dos rótulos (y): {y.shape}")

# Pré-processamento dos rótulos
print("\nPré-processando os rótulos...")
label_encoder = LabelEncoder()
encoded_labels = label_encoder.fit_transform(y)
one_hot_labels = to_categorical(encoded_labels)

# Mapeamento de rótulos
label_mapping = {index: label for index, label in enumerate(label_encoder.classes_)}
print("Mapeamento de rótulos:", label_mapping)

# Divisão treino / teste
print("\nDividindo os dados em conjuntos de treino e teste...")
X_train, X_test, y_train, y_test = train_test_split(
    X,
    one_hot_labels,
    test_size=0.2,
    random_state=42
)

# Construção do modelo
print("Construindo o modelo MLP...")

model = Sequential([
    Dense(128, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.2),
    Dense(64, activation='relu'),
    Dropout(0.2),
    Dense(len(label_mapping), activation='softmax')
])

# Compilação
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Resumo da arquitetura
model.summary()

# Treinamento
print("\nIniciando o treinamento do modelo...")
model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_test, y_test)
)

# Avaliação
print("\nAvaliando o modelo...")
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Precisão do modelo nos dados de teste: {accuracy * 100:.2f}%")

# Salvar modelo
print("\nSalvando o modelo...")

MODEL_PATH = MODEL_DIR / "gesture_recognizer_mlp.h5"
ENCODER_PATH = MODEL_DIR / "label_encoder.joblib"

model.save(MODEL_PATH)
joblib.dump(label_encoder, ENCODER_PATH)

print("Modelo salvo em:", MODEL_PATH)
print("Encoder salvo em:", ENCODER_PATH)

print("Treinamento concluído.")
