# SiGMA

> Sistema de Gestos com Mapeamento Autônomo para prática do alfabeto em LIBRAS.

O **SiGMA** é uma experiência interativa de visão computacional que reconhece, em tempo real, gestos estáticos do alfabeto em LIBRAS pela webcam. O projeto foi desenvolvido no contexto do **Ramo Estudantil IEEE do IFF Campos Centro**, unindo tecnologia, educação e acessibilidade.

## O que a aplicação oferece

- Reconhecimento de gestos estáticos em tempo real via webcam.
- Modo **Aprender**, com referência visual por letra e validação ao vivo.
- Modo **Quiz** cronometrado, com três dificuldades.
- Ranking Top 10 separado por dificuldade, com destaque para o pódio.
- Salvamento e retomada de uma partida de quiz.
- Tela de vitrine explicando o funcionamento do sistema e suas perspectivas futuras.

## Como funciona

```mermaid
flowchart LR
    A[Webcam] --> B[MediaPipe]
    B --> C[21 landmarks da mão]
    C --> D[Normalização]
    D --> E[MLP]
    E --> F[Probabilidades por letra]
    F --> G[Previsão estabilizada]
```

1. A webcam registra cada frame.
2. O MediaPipe localiza a mão e extrai 21 landmarks.
3. As coordenadas são normalizadas em relação ao punho e à escala da mão.
4. As 63 features resultantes (`21 × x, y, z`) alimentam uma MLP.
5. A aplicação calcula a média das probabilidades dos 10 frames mais recentes para reduzir oscilações na previsão.

### Arquitetura do modelo

```text
63 features → Dense(128, ReLU) → Dropout(0.2)
            → Dense(64, ReLU)  → Dropout(0.2)
            → Dense(20, Softmax)
```

O modelo é treinado com Adam e `categorical_crossentropy`. A camada de saída acompanha automaticamente a quantidade de rótulos disponíveis no dataset durante o treinamento.

## Letras reconhecidas

A versão atual foi projetada para gestos estáticos:

```text
A B C D E F G I L M N O P Q R S T U V W
```

Letras que dependem de movimento não são suportadas nesta versão, pois exigem um modelo temporal capaz de analisar sequências de frames.

## Modo Quiz

Cada rodada dura 20 segundos. Ao acertar uma letra, a próxima aparece imediatamente; caso o tempo da letra termine, o desafio avança.

| Dificuldade | Tempo por letra | Pontos por acerto |
| --- | ---: | ---: |
| Fácil | 4 s | 1 |
| Médio | 3 s | 2 |
| Difícil | 2 s | 3 |

O ranking é salvo localmente em `data/ranking.json`, separado por dificuldade. Durante uma partida, pressione `S` para salvá-la e `C`, no menu inicial, para continuar depois.

## Instalação

Requer Python 3.10+ e uma webcam disponível.

```bash
python -m venv .venv
```

Ative o ambiente virtual:

```powershell
.\.venv\Scripts\Activate.ps1
```

Instale as dependências:

```bash
pip install -r requirements.txt
```

## Execução

Execute os comandos a partir da raiz do repositório:

```bash
python src/classify.py
```

Outros scripts disponíveis:

```bash
python src/capture.py  # adiciona amostras ao dataset
python src/train.py    # treina e salva um novo modelo
```

## Controles principais

| Tela | Controles |
| --- | --- |
| Menu | `Enter`: quiz · `A`: aprender · `N`: explorar · `P`: ranking · `C`: retomar quiz salvo |
| Quiz | `S`: salvar · `H`: início · `R`: reiniciar · `Q`: sair |
| Aprender | `←` / `→`: navegar pelas letras · `H`: início |
| Ranking | `←` / `→`: trocar dificuldade · `H` ou `Esc`: início |
| Resultado | digite o nome · `Enter`: salvar pontuação |

## Estrutura do projeto

```text
SiGMA_Libras_Project/
├── assets/
│   ├── qr-repositorio.png        # QR Code opcional para a tela de vitrine
│   └── referencias/              # imagens de apoio do modo Aprender
├── data/
│   └── hand_gestures.csv         # landmarks e rótulos do dataset
├── models/
│   ├── gesture_recognizer_mlp.h5
│   ├── label_encoder.joblib
│   └── hand_landmarker.task
└── src/
    ├── capture.py
    ├── classify.py
    ├── preprocess.py
    └── train.py
```

## Limitações e próximos passos

- O reconhecimento é limitado a poses estáticas.
- Desempenho pode variar com iluminação, oclusão e execução do gesto.
- A generalização melhora com amostras de diferentes pessoas, ambientes e mãos.
- O próximo salto técnico é reconhecer gestos dinâmicos com sequências temporais, por exemplo usando LSTM, GRU ou Transformer.

## Instituição

Desenvolvido pelo **Ramo Estudantil IEEE — IFF Campos Centro**.
