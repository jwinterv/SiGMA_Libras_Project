import math
import mediapipe as mp


def normalize_landmarks(hand_landmarks):
    """
    Normaliza as landmarks da mão para remover a dependência da posição e escala.
    A normalização é feita em relação à landmark do punho (ponto 0).
    A escala é normalizada pela distância entre o punho e a ponta do dedo médio (ponto 12).

    Args:
        hand_landmarks: Objeto mediapipe.framework.formats.landmark_list.NormalizedLandmarkList
                        contendo as 21 landmarks da mão.

    Returns:
        Uma lista de 63 valores (x, y, z para cada uma das 21 landmarks) normalizados.
    """
    if not hand_landmarks:
        return []

    # Extrai as coordenadas do punho (landmark 0) como ponto de referência
    wrist = hand_landmarks.landmark[0]

    # Extrai as coordenadas da ponta do dedo médio (landmark 12) para normalizar a escala
    middle_finger_tip = hand_landmarks.landmark[12]

    # Calcula a distância euclidiana entre o punho e a ponta do dedo médio
    # Essa distância será nosso fator de normalização da escala
    distance = math.sqrt(
        (middle_finger_tip.x - wrist.x) ** 2 +
        (middle_finger_tip.y - wrist.y) ** 2 +
        (middle_finger_tip.z - wrist.z) ** 2
    )

    # Evita divisão por zero
    if distance == 0:
        return []

    normalized_data = []
    for landmark in hand_landmarks.landmark:
        # Normaliza a posição em relação ao punho
        normalized_x = (landmark.x - wrist.x)
        normalized_y = (landmark.y - wrist.y)
        normalized_z = (landmark.z - wrist.z)

        # Normaliza a escala usando a distância punho-dedo médio
        normalized_data.append(normalized_x / distance)
        normalized_data.append(normalized_y / distance)
        normalized_data.append(normalized_z / distance)

    return normalized_data