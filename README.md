# Regressão — Steam Games Dataset

Pipeline de regressão com **scikit-learn** para prever uma métrica contínua (relacionada a
proprietários estimados) de jogos da plataforma Steam, a partir de atributos como avaliações, tempo
de jogo e preço.

## Dataset

**Steam** (Kaggle — Steam Store Games, clean dataset) — mais de 27 mil registros.

## Abordagem

Pipeline com `GridSearchCV` e validação cruzada, comparando 5 modelos de regressão:

- Linear Regression
- KNN Regressor
- SVR
- Decision Tree Regressor
- MLP Regressor

## Resultados

| Modelo | R² | RMSE | MAE | CV R² (média ± std) |
|---|---|---|---|---|
| **Decision Tree Regressor** | **0.8374** | **0.5381** | **0.2944** | 0.8264 ± 0.0066 |
| MLP Regressor | 0.8093 | 0.5827 | 0.3514 | 0.7507 ± 0.1047 |
| KNN Regressor | 0.7121 | 0.7160 | 0.3866 | 0.6877 ± 0.0284 |
| SVR | 0.6479 | 0.7918 | 0.4402 | 0.6315 ± 0.0353 |
| Linear Regression | 0.0030 | 1.3324 | 0.9638 | -0.6526 ± 1.5609 |

O Decision Tree Regressor teve o melhor desempenho geral e a validação cruzada mais estável (menor
desvio padrão), indicando que a relação entre as variáveis e o alvo é predominantemente não-linear —
o que explica o desempenho quase nulo da Regressão Linear.

## Como executar

Notebook pronto para rodar no Google Colab (`steam_regressao.ipynb`).

**Dependências:** `scikit-learn`, `pandas`, `numpy`, `matplotlib`
