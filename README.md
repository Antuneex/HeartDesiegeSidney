# Heart Disease Ensemble Classifier

Aplicação web para análise e predição de doenças cardíacas usando ensemble learning.

---

## Pré-requisitos

- Python 3.10 ou superior
- pip

---

## Como rodar

### 1. Instalar dependências

```bash
pip install -r requirements.txt
```

### 2. Iniciar a aplicação

```bash
streamlit run app.py
```

### 3. Abrir no navegador

```
http://localhost:8501
```

---

## Como usar

### Passo 1 — Upload do dataset
- Clique em **Browse files** e selecione o arquivo `heart_disease_uci.csv`
- O CSV precisa ter uma coluna chamada `num` ou `target` (0–4)

### Passo 2 — Treinar os modelos
- Clique em **Treinar Modelos**
- O treino leva **1 a 2 minutos** (o Stacking usa cross-validation 5-fold)
- Aguarde o spinner desaparecer

### Passo 3 — Explorar os resultados
Após o treino, três abas ficam disponíveis:

| Aba | Conteúdo |
|-----|----------|
| **EDA** | Distribuição do target, correlações, estatísticas descritivas |
| **Modelos Individuais** | Métricas de Logistic Regression, SVM e MLP |
| **Ensembles** | Métricas de Stacking, Blending, Boosting e Bagging |

### Passo 4 — Prever um diagnóstico
- Preencha os campos com os dados do paciente
- Clique em **Prever**
- O modelo com melhor F1-Score é usado automaticamente

---

## Modelos treinados

| Tipo | Modelo |
|------|--------|
| Individual | Logistic Regression |
| Individual | SVM (Support Vector Machine) |
| Individual | MLP (Rede Neural) |
| Ensemble | Stacking |
| Ensemble | Blending |
| Ensemble | Gradient Boosting |
| Ensemble | Bagging |

---

## Dataset esperado

O arquivo CSV deve conter as colunas do UCI Heart Disease:

```
age, sex, cp, trestbps, chol, fbs, restecg, thalch, exang,
oldpeak, slope, ca, thal, num
```

Colunas com valores faltantes (`NaN`) são tratadas automaticamente.  
Colunas de texto (ex: `sex = "Male"/"Female"`) são convertidas via one-hot encoding.

Fonte do dataset: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/45/heart+disease)

---

## Estrutura do projeto

```
.
├── app.py            # Aplicação Streamlit (frontend + backend)
├── requirements.txt  # Dependências Python
└── README.md         # Este arquivo
```
