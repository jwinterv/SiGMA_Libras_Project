from collections import deque
from datetime import datetime
import json
from pathlib import Path
import random
import time

import cv2
import joblib
import mediapipe as mp
import numpy as np
import tensorflow as tf
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from preprocess import normalize_landmarks


# Identidade visual SiGMA -----------------------------------------------------
NAVY = (31, 25, 12)
BLUE = (224, 115, 26)
BLUE_DARK = (151, 73, 15)
CYAN = (235, 190, 47)
WHITE = (247, 250, 255)
MUTED = (188, 199, 216)
GREEN = (95, 204, 33)
AMBER = (66, 181, 255)
RED = (78, 83, 239)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "gesture_recognizer_mlp.h5"
ENCODER_PATH = PROJECT_ROOT / "models" / "label_encoder.joblib"
HAND_MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"
QR_CODE_PATH = PROJECT_ROOT / "assets" / "qr-repositorio.png"
GESTURE_REFERENCE_DIR = PROJECT_ROOT / "assets" / "referencias"
RANKING_PATH = PROJECT_ROOT / "data" / "ranking.json"
SAVED_QUIZ_PATH = PROJECT_ROOT / "data" / "quiz_salvo.json"

QUIZ_DURATION_SECONDS = 20
DIFFICULTIES = {
    "Facil": {"letter_seconds": 4, "points": 1, "color": GREEN},
    "Medio": {"letter_seconds": 3, "points": 2, "color": CYAN},
    "Dificil": {"letter_seconds": 2, "points": 3, "color": AMBER},
}

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


def rounded_rect(image, top_left, bottom_right, color, radius=18, thickness=-1):
    """Desenha um retangulo arredondado com coordenadas inteiras."""
    x1, y1 = top_left
    x2, y2 = bottom_right
    radius = min(radius, abs(x2 - x1) // 2, abs(y2 - y1) // 2)
    cv2.rectangle(image, (x1 + radius, y1), (x2 - radius, y2), color, thickness)
    cv2.rectangle(image, (x1, y1 + radius), (x2, y2 - radius), color, thickness)
    cv2.ellipse(image, (x1 + radius, y1 + radius), (radius, radius), 180, 0, 90, color, thickness)
    cv2.ellipse(image, (x2 - radius, y1 + radius), (radius, radius), 270, 0, 90, color, thickness)
    cv2.ellipse(image, (x1 + radius, y2 - radius), (radius, radius), 90, 0, 90, color, thickness)
    cv2.ellipse(image, (x2 - radius, y2 - radius), (radius, radius), 0, 0, 90, color, thickness)


def draw_text(image, text, origin, scale=0.7, color=WHITE, thickness=1):
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_DUPLEX, scale, color, thickness, cv2.LINE_AA)


def draw_centered_text(image, text, center_x, y, scale=0.7, color=WHITE, thickness=1):
    width = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thickness)[0][0]
    draw_text(image, text, (center_x - width // 2, y), scale, color, thickness)


def draw_landmarks(image, landmarks, offset_x, offset_y, width, height):
    points = [
        (offset_x + int(point.x * width), offset_y + int(point.y * height))
        for point in landmarks
    ]
    for start, end in HAND_CONNECTIONS:
        cv2.line(image, points[start], points[end], CYAN, 2, cv2.LINE_AA)
    for point in points:
        cv2.circle(image, point, 4, NAVY, -1, cv2.LINE_AA)
        cv2.circle(image, point, 3, WHITE, -1, cv2.LINE_AA)


def create_background(width, height):
    """Gera um fundo azul escuro discreto, sem depender de arquivos externos."""
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        ratio = y / max(height - 1, 1)
        canvas[y, :, :] = (
            int(26 + 11 * ratio),
            int(20 + 12 * ratio),
            int(10 + 10 * ratio),
        )
    cv2.circle(canvas, (width - 30, 10), 280, (54, 49, 19), -1)
    cv2.circle(canvas, (width - 30, 10), 230, (45, 37, 15), -1)
    return canvas


def choose_new_target(labels, current_target=None):
    candidates = [label for label in labels if label != current_target]
    return random.choice(candidates or labels)


def show_error_screen(title, detail):
    """Exibe erros de inicializacao em uma tela legivel para demonstracoes."""
    window_name = "SiGMA | Aviso"
    canvas = create_background(960, 500)
    rounded_rect(canvas, (82, 75), (878, 425), (54, 39, 16), 24)
    cv2.circle(canvas, (150, 152), 34, RED, -1, cv2.LINE_AA)
    draw_text(canvas, "!", (140, 169), 1.45, WHITE, 3)
    draw_text(canvas, "SiGMA nao pode iniciar", (207, 150), 0.95, WHITE, 2)
    draw_text(canvas, title, (117, 222), 0.64, CYAN, 1)

    words, lines, current = detail.split(), [], ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) > 64:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    for index, line in enumerate(lines[:3]):
        draw_text(canvas, line, (117, 267 + index * 30), 0.48, MUTED, 1)

    draw_text(canvas, "Verifique o item indicado e execute novamente.", (117, 365), 0.48, WHITE, 1)
    draw_text(canvas, "Pressione Q, ESC ou feche esta janela.", (117, 395), 0.42, MUTED, 1)
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 960, 500)
    while True:
        cv2.imshow(window_name, canvas)
        key = cv2.waitKey(50) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()


def draw_showcase_screen(qr_code):
    """Tela de vitrine para explicar o projeto sem sair da aplicacao."""
    canvas = create_background(1280, 720)
    draw_text(canvas, "SiGMA", (42, 56), 1.30, WHITE, 2)
    draw_text(canvas, "VITRINE DO PROJETO", (43, 80), 0.40, MUTED, 1)
    rounded_rect(canvas, (1037, 28), (1238, 76), BLUE, 14)
    draw_text(canvas, "VOLTAR  [I]", (1061, 58), 0.45, WHITE, 1)

    draw_text(canvas, "Tecnologia que aproxima pessoas", (42, 139), 1.02, WHITE, 2)
    draw_text(canvas, "Reconhecimento de gestos estaticos de LIBRAS em tempo real para aprendizagem e acessibilidade.",
              (43, 171), 0.46, MUTED, 1)

    rounded_rect(canvas, (42, 205), (925, 475), (54, 39, 16), 20)
    draw_text(canvas, "COMO O RECONHECIMENTO FUNCIONA", (72, 242), 0.48, MUTED, 1)

    steps = [
        ("1", "CAPTURA", "A camera identifica a mao."),
        ("2", "LANDMARKS", "21 pontos mapeiam a pose."),
        ("3", "IA", "A rede neural classifica o sinal."),
        ("4", "FEEDBACK", "A letra aparece imediatamente."),
    ]
    for index, (number, title, description) in enumerate(steps):
        x = 72 + index * 207
        cv2.circle(canvas, (x + 27, 300), 27, BLUE, -1, cv2.LINE_AA)
        draw_text(canvas, number, (x + 18, 310), 0.68, WHITE, 2)
        if index < len(steps) - 1:
            cv2.line(canvas, (x + 62, 300), (x + 195, 300), (115, 80, 28), 2, cv2.LINE_AA)
        draw_text(canvas, title, (x, 353), 0.43, CYAN, 1)
        draw_text(canvas, description, (x, 382), 0.36, WHITE, 1)

    rounded_rect(canvas, (42, 497), (925, 676), (54, 39, 16), 20)
    draw_text(canvas, "PERSPECTIVA PARA O FUTURO", (72, 534), 0.48, MUTED, 1)
    future_items = [
        ("MAIS DADOS", "Mais pessoas e cenarios."),
        ("GESTOS DINAMICOS", "Sinais que envolvem movimento."),
        ("APRENDIZADO GUIADO", "Trilhas e feedback para pratica."),
    ]
    for index, (title, description) in enumerate(future_items):
        x = 72 + index * 276
        cv2.circle(canvas, (x + 7, 577), 5, CYAN, -1, cv2.LINE_AA)
        draw_text(canvas, title, (x + 23, 583), 0.42, WHITE, 1)
        draw_text(canvas, description, (x, 616), 0.33, MUTED, 1)
        draw_text(canvas, "", (x, 637), 0.33, MUTED, 1)

    rounded_rect(canvas, (954, 205), (1238, 676), (54, 39, 16), 20)
    draw_text(canvas, "CONHECA O PROJETO", (980, 244), 0.43, MUTED, 1)
    if qr_code is not None:
        qr_size = 210
        resized_qr = cv2.resize(qr_code, (qr_size, qr_size), interpolation=cv2.INTER_NEAREST)
        if len(resized_qr.shape) == 2:
            resized_qr = cv2.cvtColor(resized_qr, cv2.COLOR_GRAY2BGR)
        elif resized_qr.shape[2] == 4:
            resized_qr = cv2.cvtColor(resized_qr, cv2.COLOR_BGRA2BGR)
        canvas[270:480, 991:1201] = resized_qr
        draw_text(canvas, "Aponte a camera para acessar", (980, 521), 0.37, WHITE, 1)
        draw_text(canvas, "o repositorio do SiGMA.", (980, 547), 0.37, WHITE, 1)
    else:
        rounded_rect(canvas, (991, 270), (1201, 480), WHITE, 12)
        draw_text(canvas, "QR", (1050, 373), 1.15, BLUE, 2)
        draw_text(canvas, "Adicione o QR Code em:", (980, 521), 0.37, WHITE, 1)
        draw_text(canvas, "assets/qr-repositorio.png", (980, 547), 0.34, CYAN, 1)
    draw_text(canvas, "Ramo Estudantil IEEE", (980, 618), 0.40, WHITE, 1)
    draw_text(canvas, "IFF Campos Centro", (980, 645), 0.40, CYAN, 1)
    return canvas


def draw_quiz_choice_screen():
    """Pergunta inicial que deixa a pessoa decidir se quer participar do quiz."""
    canvas = create_background(1280, 720)
    draw_text(canvas, "SiGMA", (50, 62), 1.35, WHITE, 2)
    draw_text(canvas, "EXPERIENCIA INTERATIVA DE LIBRAS", (52, 87), 0.42, MUTED, 1)
    rounded_rect(canvas, (82, 164), (1198, 560), (54, 39, 16), 24)
    draw_centered_text(canvas, "Quer participar do quiz?", 640, 254, 1.08, WHITE, 2)
    draw_centered_text(canvas, "Mostre os sinais pedidos pela aplicacao e marque pontos.", 640, 292, 0.49, MUTED, 1)

    rounded_rect(canvas, (150, 352), (380, 454), BLUE, 18)
    draw_centered_text(canvas, "QUIZ", 265, 399, 0.70, WHITE, 2)
    draw_centered_text(canvas, "Desafio e pontos", 265, 426, 0.38, WHITE, 1)

    rounded_rect(canvas, (400, 352), (630, 454), (161, 91, 25), 18)
    draw_centered_text(canvas, "APRENDER", 515, 399, 0.54, WHITE, 2)
    draw_centered_text(canvas, "Pratique no seu ritmo", 515, 426, 0.34, WHITE, 1)

    rounded_rect(canvas, (650, 352), (880, 454), (77, 57, 23), 18)
    draw_centered_text(canvas, "EXPLORAR", 765, 399, 0.51, WHITE, 2)
    draw_centered_text(canvas, "Apenas reconhecer", 765, 426, 0.33, MUTED, 1)

    rounded_rect(canvas, (900, 352), (1130, 454), (91, 73, 35), 18)
    draw_centered_text(canvas, "RANKING", 1015, 399, 0.50, WHITE, 2)
    draw_centered_text(canvas, "Top 10 por nivel", 1015, 426, 0.34, MUTED, 1)
    draw_centered_text(canvas, "ENTER quiz | A aprender | N explorar | P ranking | C continuar | Q sair", 640, 512, 0.38, MUTED, 1)
    return canvas


def draw_ranking_browser(difficulty, ranking):
    canvas = create_background(1280, 720)
    draw_text(canvas, "SiGMA", (50, 62), 1.35, WHITE, 2)
    draw_text(canvas, "RANKING DO QUIZ", (52, 87), 0.42, MUTED, 1)
    draw_text(canvas, "TOP 10 POR DIFICULDADE", (405, 162), 0.76, WHITE, 2)
    tabs = [("Facil", (278, 207, 498, 259)), ("Medio", (530, 207, 750, 259)), ("Dificil", (782, 207, 1002, 259))]
    for name, (x1, y1, x2, y2) in tabs:
        active = name == difficulty
        rounded_rect(canvas, (x1, y1), (x2, y2), DIFFICULTIES[name]["color"] if active else (77, 57, 23), 12)
        draw_text(canvas, name.upper(), (x1 + 57, y1 + 33), 0.45, WHITE, 1)
    rounded_rect(canvas, (278, 286), (1002, 625), (54, 39, 16), 20)
    if not ranking:
        draw_text(canvas, "Ainda nao ha pontuacoes nesta dificuldade.", (430, 455), 0.53, MUTED, 1)
    for index, entry in enumerate(ranking[:10]):
        y = 338 + index * 29
        podium_colors = [(0, 215, 255), (210, 210, 210), (42, 127, 205)]
        color = podium_colors[index] if index < 3 else WHITE
        if index < 3:
            rounded_rect(canvas, (305, y - 23), (974, y + 6), (67, 51, 20), 8)
        draw_text(canvas, f"{index + 1:02d}", (330, y), 0.44, color, 2 if index < 3 else 1)
        draw_text(canvas, str(entry.get("name", "Visitante"))[:26].upper(), (402, y), 0.44, WHITE, 1)
        draw_text(canvas, f"{entry.get('score', 0):02d} PONTOS", (790, y), 0.42, color, 2)
        draw_text(canvas, str(entry.get("date", "")), (894, y), 0.33, MUTED, 1)
    draw_text(canvas, "Setas ou clique para trocar de dificuldade  |  H ou ESC voltar", (344, 675), 0.40, MUTED, 1)
    return canvas


def draw_difficulty_screen():
    canvas = create_background(1280, 720)
    draw_text(canvas, "SiGMA", (50, 62), 1.35, WHITE, 2)
    draw_text(canvas, "QUIZ CRONOMETRADO", (52, 87), 0.42, MUTED, 1)
    draw_text(canvas, "Escolha sua dificuldade", (376, 204), 1.02, WHITE, 2)
    draw_text(canvas, "Cada rodada dura 20 segundos. Quanto maior a dificuldade, menos tempo por sinal.",
              (243, 239), 0.45, MUTED, 1)
    cards = [
        ("Facil", "4 s por letra", "+1 ponto por acerto", (145, 308, 455, 512)),
        ("Medio", "3 s por letra", "+2 pontos por acerto", (485, 308, 795, 512)),
        ("Dificil", "2 s por letra", "+3 pontos por acerto", (825, 308, 1135, 512)),
    ]
    for name, speed, points, (x1, y1, x2, y2) in cards:
        color = DIFFICULTIES[name]["color"]
        rounded_rect(canvas, (x1, y1), (x2, y2), (54, 39, 16), 20)
        rounded_rect(canvas, (x1 + 1, y1 + 1), (x2 - 1, y1 + 9), color, 8)
        draw_text(canvas, name.upper(), (x1 + 30, y1 + 61), 0.72, WHITE, 2)
        draw_text(canvas, speed, (x1 + 30, y1 + 106), 0.50, color, 1)
        draw_text(canvas, points, (x1 + 30, y1 + 140), 0.42, WHITE, 1)
        draw_text(canvas, "Clique para jogar", (x1 + 30, y1 + 177), 0.36, MUTED, 1)
    draw_text(canvas, "ESC volta para a escolha de modo", (470, 590), 0.40, MUTED, 1)
    return canvas


def load_ranking(difficulty=None):
    try:
        if RANKING_PATH.exists():
            data = json.loads(RANKING_PATH.read_text(encoding="utf-8"))
            ranking = data if isinstance(data, list) else []
            if difficulty:
                ranking = [entry for entry in ranking if entry.get("difficulty") == difficulty]
            return sorted(ranking, key=lambda item: item.get("score", 0), reverse=True)
    except (OSError, json.JSONDecodeError):
        pass
    return []


def save_score(name, score, difficulty):
    ranking = load_ranking()
    ranking.append({
        "name": name.strip() or "Visitante",
        "score": int(score),
        "difficulty": difficulty,
        "date": datetime.now().strftime("%d/%m/%Y"),
    })
    trimmed_ranking = []
    for level in DIFFICULTIES:
        level_scores = [entry for entry in ranking if entry.get("difficulty") == level]
        level_scores.sort(key=lambda item: item.get("score", 0), reverse=True)
        trimmed_ranking.extend(level_scores[:10])
    RANKING_PATH.write_text(json.dumps(trimmed_ranking, ensure_ascii=False, indent=2), encoding="utf-8")
    return load_ranking(difficulty)


def reset_ranking(difficulty):
    ranking = [entry for entry in load_ranking() if entry.get("difficulty") != difficulty]
    RANKING_PATH.write_text(json.dumps(ranking, ensure_ascii=False, indent=2), encoding="utf-8")
    return []


def load_saved_quiz():
    try:
        if SAVED_QUIZ_PATH.exists():
            data = json.loads(SAVED_QUIZ_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except (OSError, json.JSONDecodeError):
        pass
    return None


def save_quiz_state(score, difficulty, target, round_elapsed, letter_elapsed):
    data = {
        "score": int(score),
        "difficulty": difficulty,
        "target": target,
        "round_elapsed": float(round_elapsed),
        "letter_elapsed": float(letter_elapsed),
    }
    SAVED_QUIZ_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def draw_result_screen(score, difficulty, player_name, saved, ranking, reset_confirmation):
    canvas = create_background(1280, 720)
    draw_text(canvas, "SiGMA", (50, 62), 1.35, WHITE, 2)
    draw_text(canvas, "RESULTADO DO QUIZ", (52, 87), 0.42, MUTED, 1)
    rounded_rect(canvas, (65, 130), (570, 652), (54, 39, 16), 22)
    draw_text(canvas, "RODADA ENCERRADA", (105, 188), 0.50, MUTED, 1)
    draw_text(canvas, f"{score:02d}", (108, 318), 2.9, DIFFICULTIES[difficulty]["color"], 5)
    draw_text(canvas, "PONTOS", (116, 350), 0.52, WHITE, 1)
    draw_text(canvas, difficulty.upper(), (108, 404), 0.54, MUTED, 1)
    if not saved:
        draw_text(canvas, "Digite seu nome para entrar no ranking", (105, 464), 0.44, WHITE, 1)
        rounded_rect(canvas, (105, 490), (524, 548), (91, 73, 35), 12)
        draw_text(canvas, player_name or "SEU NOME", (125, 528), 0.58, WHITE if player_name else MUTED, 1)
        draw_text(canvas, "ENTER salvar   |   ESC descartar", (105, 590), 0.38, MUTED, 1)
    else:
        draw_text(canvas, "Pontuacao salva no ranking!", (105, 478), 0.48, GREEN, 1)
        if reset_confirmation:
            draw_text(canvas, f"Resetar ranking {difficulty.upper()}?  Y confirmar | N cancelar", (105, 528), 0.34, AMBER, 1)
        else:
            draw_text(canvas, "R novo quiz | I vitrine | H inicio | X resetar | Q sair", (105, 528), 0.33, MUTED, 1)

    rounded_rect(canvas, (610, 130), (1215, 652), (54, 39, 16), 22)
    draw_text(canvas, f"RANKING {difficulty.upper()}", (650, 188), 0.56, WHITE, 2)
    draw_text(canvas, "TOP 10", (1045, 188), 0.40, MUTED, 1)
    if not ranking:
        draw_text(canvas, "Seja a primeira pessoa no ranking!", (650, 255), 0.46, MUTED, 1)
    for index, entry in enumerate(ranking[:10]):
        y = 238 + index * 37
        podium_colors = [(0, 215, 255), (210, 210, 210), (42, 127, 205)]
        color = podium_colors[index] if index < 3 else WHITE
        if index < 3:
            rounded_rect(canvas, (638, y - 26), (1188, y + 8), (67, 51, 20), 8)
        draw_text(canvas, f"{index + 1:02d}", (650, y), 0.43, color, 2 if index < 3 else 1)
        draw_text(canvas, str(entry.get("name", "Visitante"))[:22].upper(), (707, y), 0.43, WHITE, 1)
        draw_text(canvas, str(entry.get("score", 0)).zfill(2), (1122, y), 0.46, color, 2)
    return canvas


def draw_reference_card(canvas, reference_image):
    """Desenha uma referencia de sinal enviada para assets/referencias."""
    x1, y1, x2, y2 = 1074, 160, 1220, 278
    rounded_rect(canvas, (x1, y1), (x2, y2), (91, 73, 35), 10)
    if reference_image is None:
        draw_text(canvas, "IMAGEM", (1087, 207), 0.38, MUTED, 1)
        draw_text(canvas, "GUIA", (1099, 233), 0.44, WHITE, 1)
        draw_text(canvas, "opcional", (1092, 259), 0.30, MUTED, 1)
        return
    image = reference_image
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    height, width = image.shape[:2]
    scale = min((x2 - x1 - 8) / width, (y2 - y1 - 8) / height)
    resized = cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
    offset_y = y1 + ((y2 - y1) - resized.shape[0]) // 2
    offset_x = x1 + ((x2 - x1) - resized.shape[1]) // 2
    canvas[offset_y:offset_y + resized.shape[0], offset_x:offset_x + resized.shape[1]] = resized


def draw_learning_reference(canvas, reference_image):
    """Exibe a configuracao da mao em tamanho util, sobre a area da camera."""
    x1, y1, x2, y2 = 60, 168, 285, 410
    rounded_rect(canvas, (x1, y1), (x2, y2), (54, 39, 16), 14)
    draw_text(canvas, "REFERENCIA", (x1 + 16, y1 + 28), 0.37, MUTED, 1)
    if reference_image is None:
        draw_text(canvas, "Imagem nao", (x1 + 47, y1 + 125), 0.48, WHITE, 1)
        draw_text(canvas, "disponivel", (x1 + 47, y1 + 151), 0.48, WHITE, 1)
        return
    image = reference_image
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    height, width = image.shape[:2]
    scale = min((x2 - x1 - 16) / width, (y2 - y1 - 50) / height)
    resized = cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
    offset_y = y1 + 39 + ((y2 - y1 - 47) - resized.shape[0]) // 2
    offset_x = x1 + ((x2 - x1) - resized.shape[1]) // 2
    canvas[offset_y:offset_y + resized.shape[0], offset_x:offset_x + resized.shape[1]] = resized


def prepare_reference_image(image):
    """Recorta a mao do material recebido, removendo elementos decorativos da folha."""
    height, width = image.shape[:2]
    return image[int(height * 0.36):int(height * 0.91), int(width * 0.16):int(width * 0.84)]


def main():
    missing = [str(path.name) for path in (MODEL_PATH, ENCODER_PATH, HAND_MODEL_PATH) if not path.exists()]
    if missing:
        raise FileNotFoundError("Arquivos necessarios nao encontrados em models/: " + ", ".join(missing))

    print("Carregando SiGMA...")
    model = tf.keras.models.load_model(MODEL_PATH)
    label_encoder = joblib.load(ENCODER_PATH)
    labels = list(label_encoder.classes_)
    learning_labels = sorted(labels)
    reference_images = {
        label: prepare_reference_image(cv2.imread(str(GESTURE_REFERENCE_DIR / f"{label}.png"), cv2.IMREAD_UNCHANGED))
        for label in learning_labels
        if (GESTURE_REFERENCE_DIR / f"{label}.png").exists()
    }

    @tf.function(reduce_retracing=True)
    def predict_gesture(input_tensor):
        return model(input_tensor, training=False)

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(HAND_MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.80,
        min_hand_presence_confidence=0.80,
        min_tracking_confidence=0.80,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Nao foi possivel acessar a camera. Verifique se ela nao esta em uso.")

    window_name = "SiGMA | Experiencia LIBRAS"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)

    mouse_state = {"clicked": False, "position": (0, 0)}

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONUP:
            mouse_state["clicked"] = True
            mouse_state["position"] = (x, y)

    cv2.setMouseCallback(window_name, on_mouse)
    qr_code = cv2.imread(str(QR_CODE_PATH), cv2.IMREAD_UNCHANGED) if QR_CODE_PATH.exists() else None
    screen = "demo"

    score = 0
    target = choose_new_target(labels)
    prediction_history = deque(maxlen=10)
    last_correct_time = 0.0
    feedback_until = 0.0
    feedback_message = ""
    frame_number = 0
    started_at = time.time()
    quiz_active = False
    quiz_difficulty = "Facil"
    quiz_started_at = 0.0
    target_started_at = 0.0
    show_difficulty_choice = False
    show_result = False
    player_name = ""
    score_saved = False
    ranking = load_ranking()
    reset_ranking_confirmation = False
    show_ranking_browser = False
    ranking_difficulty = "Facil"
    saved_quiz = load_saved_quiz()
    learning_active = False
    learning_index = 0
    last_learning_navigation = 0.0
    show_quiz_choice = True

    def go_home():
        nonlocal quiz_active, learning_active, show_difficulty_choice, show_result, show_quiz_choice, show_ranking_browser, screen
        quiz_active = False
        learning_active = False
        show_difficulty_choice = False
        show_result = False
        show_ranking_browser = False
        show_quiz_choice = True
        screen = "demo"

    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                if show_ranking_browser:
                    ranking_for_view = load_ranking(ranking_difficulty)
                    cv2.imshow(window_name, draw_ranking_browser(ranking_difficulty, ranking_for_view))
                    key = cv2.waitKeyEx(20)
                    clicked = mouse_state["clicked"]
                    mouse_x, mouse_y = mouse_state["position"]
                    mouse_state["clicked"] = False
                    if key in (ord("q"),):
                        break
                    if key in (ord("h"), 27):
                        go_home()
                        continue
                    left_arrow_keys = (81, 2424832, 65361)
                    right_arrow_keys = (83, 2555904, 65363)
                    levels = list(DIFFICULTIES)
                    index = levels.index(ranking_difficulty)
                    if key in left_arrow_keys:
                        ranking_difficulty = levels[(index - 1) % len(levels)]
                    elif key in right_arrow_keys:
                        ranking_difficulty = levels[(index + 1) % len(levels)]
                    elif clicked and 278 <= mouse_x <= 498 and 207 <= mouse_y <= 259:
                        ranking_difficulty = "Facil"
                    elif clicked and 530 <= mouse_x <= 750 and 207 <= mouse_y <= 259:
                        ranking_difficulty = "Medio"
                    elif clicked and 782 <= mouse_x <= 1002 and 207 <= mouse_y <= 259:
                        ranking_difficulty = "Dificil"
                    continue

                if show_difficulty_choice:
                    cv2.imshow(window_name, draw_difficulty_screen())
                    key = cv2.waitKeyEx(20)
                    clicked = mouse_state["clicked"]
                    mouse_x, mouse_y = mouse_state["position"]
                    mouse_state["clicked"] = False
                    if key in (ord("q"), 27):
                        if key == ord("q"):
                            break
                        show_difficulty_choice = False
                        show_quiz_choice = True
                    if key == ord("h"):
                        go_home()
                    choice = None
                    if clicked and 145 <= mouse_x <= 455 and 308 <= mouse_y <= 512:
                        choice = "Facil"
                    elif clicked and 485 <= mouse_x <= 795 and 308 <= mouse_y <= 512:
                        choice = "Medio"
                    elif clicked and 825 <= mouse_x <= 1135 and 308 <= mouse_y <= 512:
                        choice = "Dificil"
                    if choice:
                        quiz_difficulty = choice
                        quiz_active = True
                        learning_active = False
                        show_difficulty_choice = False
                        score = 0
                        target = choose_new_target(labels, target)
                        quiz_started_at = time.time()
                        target_started_at = quiz_started_at
                        prediction_history.clear()
                    continue

                if show_result:
                    cv2.imshow(window_name, draw_result_screen(
                        score, quiz_difficulty, player_name, score_saved, ranking, reset_ranking_confirmation
                    ))
                    key = cv2.waitKeyEx(20)
                    # Enquanto o nome esta sendo digitado, todas as teclas
                    # imprimiveis pertencem ao campo de texto, inclusive H, I,
                    # Q, R e X. Atalhos so voltam a valer apos salvar.
                    if not score_saved:
                        if key == 13:
                            ranking = save_score(player_name, score, quiz_difficulty)
                            score_saved = True
                        elif key == 8:
                            player_name = player_name[:-1]
                        elif 32 <= key <= 126 and len(player_name) < 18:
                            player_name += chr(key)
                    elif key == ord("h"):
                        go_home()
                    elif reset_ranking_confirmation:
                        if key == ord("y"):
                            ranking = reset_ranking(quiz_difficulty)
                            reset_ranking_confirmation = False
                        elif key in (ord("n"), ord("x"), 27):
                            reset_ranking_confirmation = False
                    elif key == ord("r"):
                        show_result = False
                        show_difficulty_choice = True
                    elif key == ord("i"):
                        show_result = False
                        screen = "showcase"
                    elif key == ord("x"):
                        reset_ranking_confirmation = True
                    elif key in (ord("q"), 27):
                        break
                    continue

                if show_quiz_choice:
                    cv2.imshow(window_name, draw_quiz_choice_screen())
                    key = cv2.waitKey(20) & 0xFF
                    clicked = mouse_state["clicked"]
                    mouse_x, mouse_y = mouse_state["position"]
                    mouse_state["clicked"] = False
                    if key in (ord("q"), 27):
                        break
                    if key in (13, 32) or (clicked and 150 <= mouse_x <= 380 and 352 <= mouse_y <= 454):
                        quiz_active = False
                        learning_active = False
                        show_quiz_choice = False
                        show_difficulty_choice = True
                    if key == ord("a") or (clicked and 400 <= mouse_x <= 630 and 352 <= mouse_y <= 454):
                        quiz_active = False
                        learning_active = True
                        learning_index = 0
                        target = learning_labels[learning_index]
                        last_learning_navigation = time.time()
                        show_quiz_choice = False
                    if key == ord("n") or (clicked and 650 <= mouse_x <= 880 and 352 <= mouse_y <= 454):
                        quiz_active = False
                        learning_active = False
                        show_quiz_choice = False
                    if key == ord("p") or (clicked and 900 <= mouse_x <= 1130 and 352 <= mouse_y <= 454):
                        ranking_difficulty = "Facil"
                        show_quiz_choice = False
                        show_ranking_browser = True
                    if key == ord("c") and saved_quiz:
                        difficulty = str(saved_quiz.get("difficulty", "Facil"))
                        target_from_save = str(saved_quiz.get("target", learning_labels[0]))
                        if difficulty in DIFFICULTIES and target_from_save in labels:
                            quiz_difficulty = difficulty
                            score = int(saved_quiz.get("score", 0))
                            target = target_from_save
                            now = time.time()
                            quiz_started_at = now - min(float(saved_quiz.get("round_elapsed", 0)), QUIZ_DURATION_SECONDS - 0.1)
                            target_started_at = now - min(float(saved_quiz.get("letter_elapsed", 0)), DIFFICULTIES[difficulty]["letter_seconds"] - 0.1)
                            quiz_active = True
                            learning_active = False
                            show_quiz_choice = False
                            prediction_history.clear()
                    continue

                if screen == "showcase":
                    cv2.imshow(window_name, draw_showcase_screen(qr_code))
                    key = cv2.waitKey(20) & 0xFF
                    clicked = mouse_state["clicked"]
                    mouse_x, mouse_y = mouse_state["position"]
                    mouse_state["clicked"] = False
                    if key in (ord("q"), 27):
                        break
                    if key == ord("h"):
                        go_home()
                        continue
                    if key == ord("i") or (clicked and 1037 <= mouse_x <= 1238 and 28 <= mouse_y <= 76):
                        screen = "demo"
                    continue

                success, raw_frame = cap.read()
                if not success:
                    continue

                frame_number += 1
                raw_frame = cv2.flip(raw_frame, 1)
                raw_frame = cv2.resize(raw_frame, (850, 638), interpolation=cv2.INTER_AREA)
                camera_view = raw_frame.copy()
                frame_rgb = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                result = landmarker.detect_for_video(mp_image, frame_number * 33)

                hand_detected = bool(result.hand_landmarks)
                if hand_detected:
                    normalized = normalize_landmarks(result.hand_landmarks[0])
                    if normalized:
                        probabilities = predict_gesture(tf.constant([normalized], dtype=tf.float32)).numpy()[0]
                        prediction_history.append(probabilities)
                        averaged = np.mean(prediction_history, axis=0)
                        predicted_index = int(np.argmax(averaged))
                        predicted = str(labels[predicted_index])
                        confidence = float(averaged[predicted_index] * 100)
                    else:
                        predicted, confidence = "--", 0.0
                else:
                    prediction_history.clear()
                    predicted, confidence = "--", 0.0

                canvas = create_background(1280, 720)

                # Cabecalho e assinatura institucional
                draw_text(canvas, "SiGMA", (42, 55), 1.30, WHITE, 2)
                draw_text(canvas, "SISTEMA DE GESTOS COM MAPEAMENTO AUTONOMO", (43, 80), 0.40, MUTED, 1)
                rounded_rect(canvas, (955, 28), (1238, 78), (113, 75, 19), 14)
                draw_centered_text(canvas, "IEEE", 995, 58, 0.72, WHITE, 2)
                cv2.line(canvas, (1038, 38), (1038, 68), (188, 199, 216), 1, cv2.LINE_AA)
                draw_centered_text(canvas, "IFF CAMPOS CENTRO", 1138, 57, 0.43, WHITE, 1)
                draw_centered_text(canvas, "RAMO ESTUDANTIL", 1138, 71, 0.34, MUTED, 1)

                # Janela da camera
                rounded_rect(canvas, (32, 104), (882, 682), (62, 46, 18), 20)
                canvas[114:652, 42:872] = camera_view[50:588, 10:840]
                camera_x, camera_y, camera_w, camera_h = 42, 114, 830, 538
                if hand_detected:
                    # A imagem exibida e um recorte da camera; ajusta as coordenadas
                    # para que o esqueleto acompanhe a mao exatamente no painel.
                    draw_landmarks(
                        canvas,
                        result.hand_landmarks[0],
                        int(camera_x - 10 * camera_w / 850),
                        int(camera_y - 50 * camera_h / 638),
                        camera_w,
                        camera_h,
                    )
                status_color = GREEN if hand_detected else AMBER
                cv2.circle(canvas, (67, 132), 7, status_color, -1, cv2.LINE_AA)
                draw_text(canvas, "MAO DETECTADA" if hand_detected else "AGUARDANDO MAO", (82, 138), 0.42, WHITE, 1)
                draw_text(canvas, "IA em tempo real", (711, 138), 0.40, MUTED, 1)

                # Painel lateral: desafio e dados da predicao
                rounded_rect(canvas, (908, 104), (1248, 302), (54, 39, 16), 20)
                if quiz_active:
                    draw_text(canvas, "DESAFIO ATUAL", (936, 139), 0.42, MUTED, 1)
                    draw_text(canvas, "FACA O SINAL", (936, 171), 0.54, WHITE, 1)
                    draw_text(canvas, target, (940, 270), 3.1, CYAN, 5)
                    draw_text(canvas, "PONTOS", (1085, 220), 0.40, MUTED, 1)
                    draw_text(canvas, str(score).zfill(2), (1083, 270), 1.35, WHITE, 2)
                    round_remaining = max(0.0, QUIZ_DURATION_SECONDS - (time.time() - quiz_started_at))
                    letter_remaining = max(0.0, DIFFICULTIES[quiz_difficulty]["letter_seconds"] - (time.time() - target_started_at))
                    draw_text(canvas, f"{quiz_difficulty.upper()}  {round_remaining:04.1f}s", (936, 291), 0.34, MUTED, 1)
                elif learning_active:
                    draw_text(canvas, "MODO APRENDIZADO", (936, 139), 0.42, MUTED, 1)
                    draw_text(canvas, "SINAL DA LETRA", (936, 171), 0.46, WHITE, 1)
                    draw_text(canvas, target, (945, 270), 2.85, CYAN, 5)
                    draw_reference_card(canvas, reference_images.get(target))
                else:
                    draw_text(canvas, "MODO LIVRE", (936, 139), 0.42, MUTED, 1)
                    draw_text(canvas, "EXPLORE OS SINAIS", (936, 177), 0.51, WHITE, 1)
                    draw_text(canvas, "A previsao aparece", (936, 225), 0.40, MUTED, 1)
                    draw_text(canvas, "em tempo real.", (936, 249), 0.40, MUTED, 1)
                    draw_text(canvas, "Sem pontuacao ativa", (936, 280), 0.37, CYAN, 1)

                rounded_rect(canvas, (908, 324), (1248, 522), (54, 39, 16), 20)
                draw_text(canvas, "RECONHECIMENTO", (936, 359), 0.42, MUTED, 1)
                draw_text(canvas, predicted, (936, 432), 2.0, WHITE, 3)
                draw_text(canvas, "CONFIANCA", (1080, 394), 0.38, MUTED, 1)
                draw_text(canvas, f"{confidence:04.1f}%", (1077, 432), 0.64, CYAN if confidence >= 80 else AMBER, 2)
                rounded_rect(canvas, (936, 463), (1220, 480), (91, 73, 35), 8)
                bar_width = int(284 * max(0.0, min(confidence, 100.0)) / 100)
                if bar_width:
                    rounded_rect(canvas, (936, 463), (936 + bar_width, 480), CYAN if confidence >= 80 else AMBER, 8)

                rounded_rect(canvas, (908, 544), (1248, 600), BLUE, 16)
                draw_text(canvas, "VITRINE DO PROJETO  [I]", (934, 579), 0.45, WHITE, 1)
                rounded_rect(canvas, (908, 614), (1248, 682), (54, 39, 16), 16)
                if quiz_active:
                    draw_text(canvas, "S salvar   H inicio", (936, 644), 0.39, WHITE, 1)
                    draw_text(canvas, "Q sair   R reiniciar", (936, 670), 0.37, MUTED, 1)
                elif learning_active:
                    learned = predicted == target and confidence >= 80
                    draw_text(canvas, "Sinal reconhecido!  H inicio" if learned else "Pratique o sinal  H inicio", (936, 644),
                              0.38, GREEN if learned else WHITE, 1)
                    rounded_rect(canvas, (936, 651), (1070, 679), (91, 73, 35), 8)
                    rounded_rect(canvas, (1084, 651), (1220, 679), BLUE, 8)
                    draw_text(canvas, "< ANTERIOR", (944, 672), 0.29, WHITE, 1)
                    draw_text(canvas, "PROXIMO >", (1093, 672), 0.29, WHITE, 1)
                else:
                    draw_text(canvas, "Inicie um desafio quando quiser", (936, 644), 0.38, WHITE, 1)
                    draw_text(canvas, "T quiz   A aprender   H inicio", (936, 670), 0.35, MUTED, 1)

                # Validacao do desafio com tempo minimo e predicao estabilizada
                now = time.time()
                if quiz_active:
                    if now - quiz_started_at >= QUIZ_DURATION_SECONDS:
                        quiz_active = False
                        show_result = True
                        player_name = ""
                        score_saved = False
                        reset_ranking_confirmation = False
                        ranking = load_ranking(quiz_difficulty)
                    elif predicted == target and confidence >= 80 and now - last_correct_time > 1.2:
                        score += DIFFICULTIES[quiz_difficulty]["points"]
                        last_correct_time = now
                        feedback_until = now + 1.0
                        feedback_message = f"ACERTOU! +{DIFFICULTIES[quiz_difficulty]['points']} PONTO(S)"
                        target = choose_new_target(labels, target)
                        target_started_at = now
                    elif now - target_started_at >= DIFFICULTIES[quiz_difficulty]["letter_seconds"]:
                        target = choose_new_target(labels, target)
                        target_started_at = now

                if now < feedback_until:
                    overlay = canvas.copy()
                    rounded_rect(overlay, (204, 609), (710, 659), GREEN, 16)
                    cv2.addWeighted(overlay, 0.92, canvas, 0.08, 0, canvas)
                    draw_text(canvas, feedback_message, (231, 641), 0.56, WHITE, 2)
                else:
                    elapsed = int(now - started_at)
                    draw_text(canvas, f"DEMO AO VIVO  |  {elapsed // 60:02d}:{elapsed % 60:02d}", (58, 671), 0.36, MUTED, 1)

                cv2.imshow(window_name, canvas)
                # waitKeyEx preserva os codigos estendidos das setas no Windows.
                key = cv2.waitKeyEx(1)
                clicked = mouse_state["clicked"]
                mouse_x, mouse_y = mouse_state["position"]
                mouse_state["clicked"] = False
                if key in (ord("q"), 27):
                    break
                if key == ord("h"):
                    go_home()
                    continue
                if key == ord("i") or (clicked and 908 <= mouse_x <= 1248 and 544 <= mouse_y <= 600):
                    screen = "showcase"
                if key == ord("t") and not quiz_active:
                    learning_active = False
                    show_difficulty_choice = True
                if key == ord("a") and not learning_active:
                    quiz_active = False
                    learning_active = True
                    learning_index = 0
                    target = learning_labels[learning_index]
                    prediction_history.clear()
                    last_learning_navigation = time.time()
                if key == ord("s") and quiz_active:
                    saved_quiz = save_quiz_state(
                        score,
                        quiz_difficulty,
                        target,
                        now - quiz_started_at,
                        now - target_started_at,
                    )
                    feedback_until = now + 1.2
                    feedback_message = "QUIZ SALVO!  |  H PARA VOLTAR AO INICIO"
                # waitKey retorna 255 quando nenhuma tecla foi pressionada. Nunca
                # trate 255 como seta, pois isso avanca a letra a cada frame.
                can_navigate = learning_active and now - last_learning_navigation >= 0.25
                left_arrow_keys = (81, 2424832, 65361)
                right_arrow_keys = (83, 2555904, 65363)
                previous_clicked = clicked and 936 <= mouse_x <= 1070 and 651 <= mouse_y <= 679
                next_clicked = clicked and 1084 <= mouse_x <= 1220 and 651 <= mouse_y <= 679
                if can_navigate and (key in left_arrow_keys or previous_clicked):
                    learning_index = (learning_index - 1) % len(learning_labels)
                    target = learning_labels[learning_index]
                    prediction_history.clear()
                    last_learning_navigation = now
                if can_navigate and (key in right_arrow_keys or next_clicked):
                    learning_index = (learning_index + 1) % len(learning_labels)
                    target = learning_labels[learning_index]
                    prediction_history.clear()
                    last_learning_navigation = now
                if learning_active and key == ord("e"):
                    learning_active = False
                if key == ord("r"):
                    if quiz_active:
                        score = 0
                        target = choose_new_target(labels, target)
                        prediction_history.clear()
                        feedback_until = 0.0
                        quiz_started_at = time.time()
                        target_started_at = quiz_started_at
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as error:
        print(f"Erro de inicializacao: {error}")
        show_error_screen("Arquivos do modelo ausentes", str(error))
    except RuntimeError as error:
        print(f"Erro de inicializacao: {error}")
        show_error_screen("Camera indisponivel", str(error))
    except Exception as error:
        print(f"Erro inesperado: {error}")
        show_error_screen("Erro inesperado", "Ocorreu uma falha ao iniciar a demonstracao. " + str(error))
