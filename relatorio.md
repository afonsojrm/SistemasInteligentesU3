# Relatório: Detecção de Incêndios Florestais em Imagens

## 1. Problema e base de dados

O objetivo do trabalho é identificar automaticamente se uma foto de área florestal tem fogo ou não. É um problema de classificação binária em PyTorch com duas classes:

- `0` (`no_fire`): floresta normal, sem fogo.
- `1` (`fire`): imagem com fogo ou fumaça de incêndio.

A base usada foi a **Wildfire Detection Image Data** (`brsdincer/wildfire-detection-image-data`), baixada pelo `kagglehub`. Ela tem **1.900 imagens RGB**, divididas exatamente ao meio:

| Classe | Rótulo | Imagens | Percentual |
|---|---:|---:|---:|
| `no_fire` | 0 | 950 | 50,0% |
| `fire` | 1 | 950 | 50,0% |
| Total | | 1.900 | 100,0% |

![Quantidade de imagens por classe](graficos/distribuicao_classes.png)

![Exemplos da base](graficos/exemplos_imagens.png)

## 2. Pré-processamento e divisão dos dados

O dataset foi separado com `train_test_split` estratificado (`random_state=42`) em três partes:

- Treino (70%): 1.330 imagens
- Validação (15%): 285 imagens
- Teste (15%): 285 imagens (143 `no_fire` e 142 `fire`)

Todas as imagens foram redimensionadas para `224x224` e normalizadas com média `[0.485, 0.456, 0.406]` e desvio `[0.229, 0.224, 0.225]` da ImageNet, usando `batch_size=32`.

Só no conjunto de treino entraram transformações de data augmentation (`RandomHorizontalFlip(p=0.5)` e `RandomRotation(degrees=15)`) para dar mais variedade ao treino e evitar overfitting. Validação e teste ficaram apenas com o resize e a normalização.

## 3. Modelos testados e treino

Foram comparados dois modelos nas mesmas condições:

1. **CNN do zero (`CNNSimples`):** 3 blocos convolucionais (`3 -> 32 -> 64 -> 128`, kernel 3x3, ReLU e MaxPool 2x2), `AdaptiveAvgPool2d((1, 1))`, depois camadas lineares (`128 -> 64 -> 1`) com `Dropout(0.3)`.
2. **ResNet18 (Transfer Learning):** modelo pré-treinado na ImageNet com todas as camadas convolucionais congeladas (`requires_grad = False`), trocando e treinando só a camada linear final (`fc`).

Os dois rodaram por 15 épocas na GPU (`cuda`, Colab T4), com `BCEWithLogitsLoss` e otimizador `Adam` (`lr = 1e-3`). Durante o treino, o código guarda e restaura os pesos da época com menor `loss` na validação.

## 4. Acompanhamento das épocas

- **CNN do zero:** começou na época 1 com `Acc Val = 0,9123` (`Loss Val = 0,2299`) e atingiu o menor erro de validação na época 13 (`Loss Val = 0,1471`, `Acc Val = 0,9649`).
- **ResNet18:** já começou na época 1 com `Acc Val = 0,9684` (`Loss Val = 0,2766`) pelos filtros vindos da ImageNet e chegou na época 15 com `Loss Val = 0,0593` e `Acc Val = 0,9895`.

![Loss da CNN do zero](graficos/cnn_zero_loss.png)

![Acurácia da CNN do zero](graficos/cnn_zero_acuracia.png)

![Loss da ResNet18](graficos/resnet18_loss.png)

![Acurácia da ResNet18](graficos/resnet18_acuracia.png)

## 5. Resultados no teste (285 imagens)

| Modelo | Acurácia | Precisão (`fire`) | Recall (`fire`) | F1-Score (`fire`) | AUC-ROC | Erros no teste |
|---|---:|---:|---:|---:|---:|---:|
| CNN do zero | 0,9825 | 0,9724 | 0,9930 | 0,9826 | 0,9921 | 5 de 285 |
| ResNet18 (Transfer Learning) | 0,9965 | 0,9930 | 1,0000 | 0,9965 | 0,9998 | 1 de 285 |

Na CNN do zero foram 5 erros no teste (4 falsos positivos e 1 falso negativo). Na ResNet18 foi apenas 1 erro em 285 imagens: 1 falso positivo (uma foto de árvore com folhas bem vermelhas classificada como `fire`) e nenhum falso negativo (`Recall = 1,0000` na classe `fire`).

![Matriz de confusão CNN do zero](graficos/matriz_confusao_cnn.png)

![Matriz de confusão ResNet18](graficos/matriz_confusao_resnet18.png)

![Curva ROC](graficos/curva_roc_comparacao.png)

![Erro da ResNet18 no teste](graficos/exemplos_erros.png)

## 6. Conclusão

A ResNet18 com Transfer Learning foi melhor que a CNN do zero em todas as métricas, subindo a acurácia de 98,25% para 99,65% e zerando os falsos negativos no conjunto de teste.

Em um sistema real de monitoramento de incêndio, o falso negativo (haver fogo e o sistema não avisar) é o erro que mais preocupa. Já um falso positivo, como folhas avermelhadas confundidas com chama, só gera um aviso para alguém conferir na tela.
