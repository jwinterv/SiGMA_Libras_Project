import cv2
import mediapipe as mp
import csv
from pathlib import Path
from preprocess import normalize_landmarks

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / 'data' / 'hand_gestures.csv'

# Inicializa o MP
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1, # uma mao por vez
    min_detection_confidence=0.8, # só detecta mao com uma certeza de 80%
    min_tracking_confidence=0.8 # Só faz o tracking da mão com uma certeza de 80%
)

cap = cv2.VideoCapture(0)

# Variáveis de controle de estado
capturing = False
current_label = ''
captured_count = 0

# Abre o arquivo CSV no modo 'append' (a+) para adicionar novas linhas
# A opção newline='' é para evitar linhas em branco entre os dados
with DATA_PATH.open('a+', newline='') as f:
    writer = csv.writer(f)

    # Define os cabeçalhos do CSV (apenas se o arquivo estiver vazio)
    if f.tell() == 0:
        header = ['label'] + [f'landmark_{i}_{coord}' for i in range(21) for coord in ['x', 'y', 'z']]
        writer.writerow(header)

    # Inicia o loop para ler os frames
    while True:
        success, frame = cap.read()
        # Sucess armazena se a leitura foi efetiva ou não
        # Frame armazena o quadro da captura

        if not success:
            continue

        # Espelha a imagem (mais natural para gestos)
        frame = cv2.flip(frame, 1)

        # O opencv trabalha com BGR, porém o mediapipe com RGB
        # O frame_rgb é a variavel que sera utilizada pelo Mediapipe
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # results é um objeto que irá armazenar as informações da mão
        results = hands.process(frame_rgb)

        # Pega a tecla pressionada
        key = cv2.waitKey(1) & 0xFF

        # Lógica de estados
        if not capturing:
            # Estado de espera: exibe a mensagem para o usuário
            cv2.putText(frame, "Pressione uma tecla de 'A' a 'Z' para iniciar a captura.", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, "Pressione ' para sair.", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
                        cv2.LINE_AA)

            if ord('a') <= key <= ord('z'):
                current_label = chr(key).upper()
                capturing = True
                captured_count = 0
                print(f"Iniciando a captura para a letra '{current_label}'.")

        else:  # if capturing is True
            # Estado de captura: exibe o progresso e instruções de salvamento
            cv2.putText(frame, f"Capturando: {current_label} ({captured_count} salvos)", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, "Pressione BARRA DE ESPACO para salvar", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, "Pressione ESC para voltar", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
                        cv2.LINE_AA)

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Desenha as landmarks na imagem original (em BGR)
                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                    # Normaliza as landmarks
                    normalized_landmarks = normalize_landmarks(hand_landmarks)

                    # Salva os dados se a barra de espaço for pressionada
                    if key == ord(' '):
                        if normalized_landmarks:
                            data_to_save = [current_label] + normalized_landmarks
                            writer.writerow(data_to_save)
                            captured_count += 1
                            print(f"Dados da letra '{current_label}' salvos. Total: {captured_count}")

            # Volta para o estado de espera se a tecla ESC for pressionada
            if key == 27:  # 27 é o código ASCII para a tecla ESC
                capturing = False
                current_label = ''
                print("Retornando ao modo de espera.")

        cv2.imshow('SiGMA', frame)

        # Condição para sair do loop
        if cv2.waitKey(1) & 0xFF == ord('\''):
            break

# Libera a camera e fecha as janelas
cap.release()
cv2.destroyAllWindows()

