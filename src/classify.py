import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import joblib

# Carregar o modelo e o label encoder
print("Carregando o modelo de IA e o mapeamento de rótulos...")
model = tf.keras.models.load_model('../models/gesture_recognizer_mlp.h5')
label_encoder = joblib.load('../models/label_encoder.joblib')

# Mapear os rótulos de volta para as letras
labels_map = {index: label for index, label in enumerate(label_encoder.classes_)}
print("Mapeamento de rótulos carregado:", labels_map)

# Importar a função de normalização (certifique-se de que o arquivo 'preprocess.py' está na pasta 'src')
from preprocess import normalize_landmarks

# Inicializar o MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.8,
    min_tracking_confidence=0.8
)
mp_drawing = mp.solutions.drawing_utils

# Inicializar a câmera
cap = cv2.VideoCapture(0)

print("\nPronto para classificar gestos. Pressione 'q' para sair.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        continue

    frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    predicted_gesture = "Nenhum"
    prediction_confidence = 0.0

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Desenhar as landmarks na imagem
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Normalizar os dados da mão
            normalized_landmarks = normalize_landmarks(hand_landmarks)

            if normalized_landmarks:
                # Converter os dados para o formato que o modelo espera
                input_data = np.array(normalized_landmarks).reshape(1, -1)

                # Fazer a previsão
                predictions = model.predict(input_data)

                # Obter a classe prevista e a confiança
                predicted_class_index = np.argmax(predictions)
                predicted_gesture = labels_map[predicted_class_index]
                prediction_confidence = predictions[0][predicted_class_index] * 100

    # Exibir o resultado na tela
    cv2.putText(frame, f'Previsao: {predicted_gesture}', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(frame, f'Confianca: {prediction_confidence:.2f}%', (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)

    cv2.imshow('SiGMA - Reconhecedor de Gestos', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()