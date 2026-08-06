import math

def normalize_landmarks(hand_landmarks):
    """
    Normaliza as landmarks da mão para remover dependência de posição e escala.

    Compatível com:
    - MediaPipe Solutions (hand_landmarks.landmark)
    - MediaPipe Tasks (lista de landmarks)

    A normalização é feita em relação ao punho (landmark 0) e
    a escala é ajustada pela distância entre o punho e a ponta
    do dedo médio (landmark 12).

    Args:
        hand_landmarks: Lista de 21 landmarks ou objeto NormalizedLandmarkList.

    Returns:
        Lista com 63 valores normalizados (x, y, z).
    """

    if not hand_landmarks:
        return []

    # Compatibilidade com as duas APIs do MediaPipe
    if hasattr(hand_landmarks, "landmark"):
        landmarks = hand_landmarks.landmark  # API antiga
    else:
        landmarks = hand_landmarks  # MediaPipe Tasks

    if len(landmarks) != 21:
        return []

    # Coordenadas do punho (landmark 0)
    wrist = landmarks[0]

    # Coordenadas da ponta do dedo médio (landmark 12)
    middle_finger_tip = landmarks[12]

    # Distância euclidiana entre o punho e a ponta do dedo médio
    distance = math.sqrt(
        (middle_finger_tip.x - wrist.x) ** 2 +
        (middle_finger_tip.y - wrist.y) ** 2 +
        (middle_finger_tip.z - wrist.z) ** 2
    )

    # Evita divisão por zero
    if distance == 0:
        return []

    normalized_data = []

    for landmark in landmarks:
        normalized_x = (landmark.x - wrist.x) / distance
        normalized_y = (landmark.y - wrist.y) / distance
        normalized_z = (landmark.z - wrist.z) / distance

        normalized_data.extend([
            normalized_x,
            normalized_y,
            normalized_z
        ])

    return normalized_data