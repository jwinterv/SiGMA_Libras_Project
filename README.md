# **SiGMA - Sistema de Gestos com Mapeamento Autônomo**

O **SiGMA** é um protótipo de **visão computacional** com **aprendizado de máquina** para o reconhecimento de **gestos** da **Língua Brasileira de Sinais (LIBRAS)**. Utiliza uma **rede neural MLP** para classificar gestos capturados **em tempo real** via **webcam**, oferecendo potencial educacional e de acessibilidade.

---

## **Como Funciona**
1. **Coleta de dados:** Utiliza **MediaPipe** para extrair **21 landmarks** das mãos e salvar em um dataset.
2. **Treinamento:** Uma **MLP** aprende a relação entre os padrões geométricos das mãos e as letras.
3. **Classificação:** O modelo treinado reconhece gestos em **tempo real**.

---

## **Instalação**
Clone o repositório e instale as dependências:

```bash
pip install -r requirements.txt
```

---

## **Como Executar** 

O arquivo hand_gestures.csv contém 1895 dados de treinamento, contendo landmarks para todas as letras do alfabeto, excluindo H, J, K, X, Y e Z. O treinamento com esse conjunto gerou uma rede com 99.86% de precisão. Contudo, recomenda-se a adição de mais dados.

Para criar seu próprio conjunto de dados, execute o script **capture.py**. Ele irá ativar sua webcam e aguardar que você pressione uma tecla para cada gesto.
```bash
python capture.py
```
* Pressione uma tecla de 'A' a 'Z' para definir o rótulo do gesto.
* Pressione a barra de espaço para capturar e salvar as landmarks.
* Repita o processo para cada letra que você deseja adicionar ao seu banco de dados.

Uma vez que você tenha um conjunto de dados (hand_gestures.csv), execute o script de treinamento. Ele construirá e treinará a rede neural, salvando o modelo e o codificador de rótulos.
```bash
python train.py
```
Após o treinamento, você pode usar o modelo para reconhecer gestos em tempo real. Este script irá carregar o modelo treinado e exibir a sua previsão na tela.
```bash
python classify.py
```

---

## **Estrutura do Projeto**

````
HandGestureRecognizer/
├── .gitignore                
├── README.md                 
├── requirements.txt       
├── src
    └── capture.py                # Script para captura de dados
    └── preprocess.py             # Script com as funções de normalização
    └── train.py                  # Script para o treinamento da rede
    └── classify.py               # Script para classificação em tempo real
├── data/                     # Diretório para o conjunto de dados
    └── hand_gestures.csv
├── models/                   # Diretório para o modelo e o codificador de rótulos
    └── .gitkeep
````

---

## **Limitações Atuais**

O projeto em sua versão atual possui algumas limitações importantes, que servem como ponto de partida para futuras melhorias:

* **Generalização**: O modelo foi treinado com dados de um único usuário, o que pode limitar sua capacidade de generalização. Para garantir um reconhecimento mais preciso, é necessário expandir o conjunto de dados.
* **Fatores Ambientais**: A performance do sistema é sensível a condições de iluminação, fundos e oclusão parcial da mão.
* **Gesto Isolado**: O projeto se limita a gestos estáticos e não tem capacidade para analisar a sequência ou o contexto dos gestos. 
* **Variações de Pose**: Apesar da normalização, o modelo pode classificar incorretamente um gesto se houver pequenas variações na sua execução.

---

## **Melhorias Futuras**

* **Reconhecimento de Gestos Dinâmicos**: Expandir o modelo para analisar gestos com movimento, como as letras H, J, K, X, Y e Z. 
* **Expansão do Conjunto de Dados**: Coletar dados de múltiplos usuários para melhorar a generalização e a inclusão do modelo. 
* **Aumento da Robustez**: Otimizar o sistema para funcionar de forma mais confiável em diferentes condições de iluminação e fundos. 
* **Feedback Detalhado**: Aprimorar o feedback para ajudar os usuários a corrigir a execução dos gestos.