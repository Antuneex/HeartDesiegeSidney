# Relatório Técnico — Heart Disease Ensemble Classifier

## 1. Visão Geral

O **Heart Disease Ensemble Classifier** é uma aplicação web interativa para análise e predição de doenças cardíacas. O usuário carrega um dataset clínico em formato CSV, a aplicação treina automaticamente sete modelos de machine learning (três individuais e quatro ensembles), exibe os resultados comparativos e permite prever o diagnóstico de novos pacientes.

A aplicação é construída inteiramente em Python com **Streamlit**, sem necessidade de HTML, JavaScript ou servidor separado.

---

## 2. Fluxo da Aplicação

```
Upload CSV  →  Pré-processamento  →  Treino (7 modelos)  →  Resultados  →  Predição
```

### Etapa 1 — Upload do Dataset
O usuário seleciona o arquivo `heart_disease_uci.csv` (ou qualquer CSV compatível). A aplicação lê o arquivo com pandas e exibe o número de linhas e colunas carregadas.

**Formato esperado:** CSV com coluna `num` ou `target` contendo valores 0–4 (grau da doença).

### Etapa 2 — Pré-processamento
Executado automaticamente antes do treino:

| Passo | Descrição |
|-------|-----------|
| Renomeação | Coluna `num` é renomeada para `target` |
| Conversão de bool | Colunas `True/False` (ex: `exang`) convertidas para `0/1` |
| Imputação numérica | Valores faltantes preenchidos com a **mediana** da coluna |
| Imputação categórica | Valores faltantes preenchidos com a **moda** da coluna |
| Encoding | Colunas de texto convertidas para variáveis binárias via **One-Hot Encoding** (`drop_first=True`) |
| Safety net | Quaisquer NaN residuais preenchidos com `0` |
| Divisão treino/teste | 80% treino / 20% teste, estratificada por classe quando possível |
| Normalização | **StandardScaler** aplicado em treino (fit) e teste (transform) |

### Etapa 3 — Treino dos Modelos
Sete modelos são treinados sequencialmente:

#### Modelos Individuais

| Modelo | Algoritmo | Observação |
|--------|-----------|------------|
| Logistic Regression | Regressão Logística Multinomial | Solver `lbfgs`, 1000 iterações |
| SVM | Support Vector Machine | Kernel RBF, probabilidade habilitada |
| MLP | Rede Neural Multicamadas | Configuração padrão, 1000 iterações |

#### Modelos Ensemble

| Modelo | Técnica | Descrição |
|--------|---------|-----------|
| **Stacking** | Meta-aprendizado | LR + SVM + MLP como base; Logistic Regression como meta-modelo; validação cruzada 5-fold |
| **Blending** | Meta-aprendizado | LR + SVM + MLP treinados em 70% do treino; meta-modelo treinado nas predições dos 30% restantes |
| **Boosting** | Gradient Boosting | 100 estimadores, aprendizado sequencial corrigindo erros anteriores |
| **Bagging** | Bootstrap Aggregating | 100 estimadores, treinados em subamostras aleatórias com reposição |

O **melhor ensemble** é selecionado automaticamente pelo maior **F1-Score ponderado** no conjunto de teste.

### Etapa 4 — Avaliação
Cinco métricas são calculadas para cada modelo no conjunto de teste:

| Métrica | Descrição |
|---------|-----------|
| **Accuracy** | Proporção de predições corretas |
| **Precision** | Precisão ponderada por classe |
| **Recall** | Sensibilidade ponderada por classe |
| **F1-Score** | Média harmônica entre Precision e Recall |
| **ROC AUC** | Área sob a curva ROC (estratégia One-vs-Rest, média ponderada) |

### Etapa 5 — Predição
O usuário preenche os dados clínicos de um paciente (idade, colesterol, frequência cardíaca etc.) e clica em **Prever**. A aplicação usa o melhor ensemble treinado para retornar:

- **Classe predita** (0–4) e seu significado clínico
- **Probabilidade** de pertencer a cada classe, exibida em gráfico de barras

---

## 3. Análise Exploratória (EDA)

Após o treino, a aba **EDA** exibe:

- **Distribuição do target** — gráfico de barras com a proporção de cada grau de doença no dataset
- **Top 10 correlações com o target** — features com maior correlação absoluta, em ordem decrescente
- **Estatísticas descritivas** — count, média, desvio padrão, mínimo, quartis e máximo de todas as colunas numéricas

---

## 4. Classificação de Diagnóstico

| Valor | Significado Clínico |
|-------|---------------------|
| 0 | Sem Doença |
| 1 | Doença Leve |
| 2 | Doença Moderada |
| 3 | Doença Moderada-Grave |
| 4 | Doença Grave |

---

## 5. Tecnologias Utilizadas

| Biblioteca | Versão mínima | Função |
|------------|---------------|--------|
| `streamlit` | 1.35 | Interface web e gerenciamento de estado |
| `pandas` | 2.0 | Leitura e manipulação do dataset |
| `numpy` | 1.24 | Operações numéricas |
| `scikit-learn` | 1.4 | Modelos de ML, métricas, pré-processamento |
| `plotly` | 5.20 | Gráficos interativos |

---

## 6. Arquitetura

```
app.py
├── BlendingModel          — classe wrapper para o ensemble de blending
├── compute_metrics()      — calcula as 5 métricas para um modelo
├── preprocess()           — pipeline completo de pré-processamento do DataFrame
├── train_all()            — treina os 7 modelos e retorna resultados
└── UI (Streamlit)
    ├── Seção 1: Upload + botão treinar
    ├── Seção 2: Resultados
    │   ├── Aba EDA
    │   ├── Aba Modelos Individuais
    │   └── Aba Ensembles
    └── Seção 3: Formulário de predição
```

O estado da sessão (`st.session_state`) persiste os modelos treinados, o scaler e os resultados entre interações do usuário sem necessidade de re-treino.

---

## 7. Dataset de Referência

O sistema foi projetado para o dataset **UCI Heart Disease** (Cleveland + combinado), disponível em:
[https://archive.ics.uci.edu/dataset/45/heart+disease](https://archive.ics.uci.edu/dataset/45/heart+disease)

- **920 registros** (dataset combinado) ou **303** (apenas Cleveland)
- **13 features clínicas** + 1 coluna target
- Inclui dados de 4 instituições: Cleveland, Hungary, Switzerland, VA Long Beach
