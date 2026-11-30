# Detecção de Incêndios Florestais em Imagens

Projeto da 3ª unidade de Sistemas Inteligentes para classificar imagens de floresta em `no_fire` (0) e `fire` (1), comparando uma CNN simples treinada do zero com Transfer Learning usando a ResNet18 em PyTorch.

Base de dados usada: Wildfire Detection Image Data (`brsdincer/wildfire-detection-image-data`, 1.900 imagens RGB).

## Arquivos principais

- `projeto_incendio.ipynb`: notebook executado com pré-processamento, treino dos dois modelos, gráficos e avaliação no teste.
- `graficos/`: gráficos gerados na execução do notebook.
- `requirements.txt`: bibliotecas necessárias para rodar localmente.

## Como rodar

O notebook já está executado com as saídas salvas. Para rodar de novo no Google Colab (GPU T4) ou localmente:

```bash
pip install -r requirements.txt
```

Se a pasta `dataset/` estiver vazia, a primeira célula de dados baixa a base pelo `kagglehub`.

## Resultados no teste (285 imagens)

- **CNN do Zero:** 98,25% de acurácia, 0,9930 de recall (`fire`), AUC 0,9921 (5 erros: 4 falsos positivos e 1 falso negativo).
- **ResNet18 (Transfer Learning):** 99,65% de acurácia, 1,0000 de recall (`fire`), AUC 0,9998 (1 erro: 1 falso positivo e 0 falsos negativos).
