import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import (BaggingClassifier, GradientBoostingClassifier,
                               StackingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                              precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ── Configuração ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Detector de Doença Cardíaca", page_icon="🫀", layout="wide")

SEVERIDADE = {
    0: ("Sem Doença",         "🟢", "#d4edda", "#155724"),
    1: ("Doença Leve",        "🟡", "#fff3cd", "#856404"),
    2: ("Doença Moderada",    "🟠", "#ffe5cc", "#7d4500"),
    3: ("Doença Grave",       "🔴", "#f8d7da", "#721c24"),
    4: ("Doença Muito Grave", "🟣", "#e2d9f3", "#4a1f8c"),
}
GAUGE_BAR_COLORS = {0: "#27ae60", 1: "#f39c12", 2: "#e67e22", 3: "#e74c3c", 4: "#8e44ad"}

NOMES_FEATURES = {
    "age": "Idade (anos)", "sex": "Sexo",
    "cp": "Tipo de Dor no Peito", "trestbps": "Pressão Arterial (mmHg)",
    "chol": "Colesterol (mg/dL)", "fbs": "Açúcar em Jejum Elevado",
    "restecg": "Eletrocardiograma em Repouso",
    "thalach": "Freq. Cardíaca Máxima", "thalch": "Freq. Cardíaca Máxima",
    "exang": "Angina por Exercício", "oldpeak": "Depressão do Segmento ST",
    "slope": "Inclinação do ST", "ca": "Nº de Vasos Principais",
    "thal": "Tipo de Talassemia", "dataset": "Centro Hospitalar",
}

NOMES_MODELOS = {
    "Logistic Regression": "Regressão Logística",
    "SVM": "Máquina de Vetores (SVM)",
    "MLP": "Rede Neural (MLP)",
    "Stacking": "Stacking", "Blending": "Blending",
    "Boosting": "Gradient Boosting", "Bagging": "Bagging",
}

FORM_GROUPS = [
    ("👤 Dados Básicos",          ["age", "sex", "dataset"]),
    ("💔 Sintomas Cardíacos",     ["cp", "exang", "trestbps"]),
    ("🩸 Exames Laboratoriais",   ["chol", "fbs"]),
    ("📈 Eletrocardiograma",      ["restecg", "thalch", "thalach", "oldpeak", "slope"]),
    ("🔬 Exames Complementares",  ["ca", "thal"]),
]


# ── BlendingModel ──────────────────────────────────────────────────────────────
class BlendingModel:
    def __init__(self, base_models, meta_model):
        self.base_models = base_models
        self.meta_model = meta_model
        self.classes_ = meta_model.classes_

    def predict(self, X):
        meta = np.column_stack([m.predict_proba(X) for m in self.base_models])
        return self.meta_model.predict(meta)

    def predict_proba(self, X):
        meta = np.column_stack([m.predict_proba(X) for m in self.base_models])
        return self.meta_model.predict_proba(meta)


# ── Pré-processamento ──────────────────────────────────────────────────────────
def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    if "num" in df.columns:
        df = df.rename(columns={"num": "target"})
    if "target" not in df.columns:
        raise ValueError("CSV precisa ter coluna 'num' ou 'target'.")
    for col in df.select_dtypes(include="bool").columns:
        df[col] = df[col].astype(int)
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
    for c in ["target", "id"]:
        if c in num_cols:
            num_cols.remove(c)
    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())
    for col in cat_cols:
        mode = df[col].mode()
        df[col] = df[col].fillna(mode[0] if not mode.empty else "desconhecido")
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True, dtype=int)
    return df.fillna(0)


def capture_orig_info(df: pd.DataFrame) -> dict:
    df = df.copy()
    if "num" in df.columns:
        df = df.rename(columns={"num": "target"})
    feat = df.drop(columns=["target", "id"], errors="ignore")
    bool_cols = feat.select_dtypes(include="bool").columns.tolist()
    for c in bool_cols:
        feat[c] = feat[c].astype(int)
    num_cols = feat.select_dtypes(include=np.number).columns.tolist()
    cat_cols = feat.select_dtypes(include=["object", "string"]).columns.tolist()
    num_stats = {}
    for col in num_cols:
        clean = feat[col].dropna()
        is_int = bool(np.issubdtype(clean.dtype, np.integer) or
                      (clean == clean.round(0)).all())
        num_stats[col] = {
            "min": float(clean.min()), "max": float(clean.max()),
            "median": float(clean.median()), "is_int": is_int,
            "unique_count": int(clean.nunique()),
        }
    cat_values = {
        col: sorted([str(v) for v in feat[col].dropna().unique().tolist()])
        for col in cat_cols
    }
    binary_int = [c for c in num_cols
                  if num_stats[c]["min"] == 0 and num_stats[c]["max"] == 1
                  and num_stats[c]["is_int"]]
    return {
        "all_cols": feat.columns.tolist(), "num_cols": num_cols,
        "cat_cols": cat_cols, "bool_cols": bool_cols,
        "binary_int_cols": binary_int, "num_stats": num_stats,
        "cat_values": cat_values, "cat_dummies_mapping": {},
    }


def fill_dummies_map(orig_info: dict, feature_columns: list) -> dict:
    mapping = {}
    for col in orig_info["cat_cols"]:
        encoded = [f for f in feature_columns if f.startswith(f"{col}_")]
        if encoded:
            mapping[col] = encoded
    orig_info["cat_dummies_mapping"] = mapping
    return orig_info


def encode_row(inputs: dict, orig_info: dict, feature_columns: list) -> pd.DataFrame:
    row = {}
    for col in orig_info["num_cols"]:
        row[col] = float(inputs.get(col, orig_info["num_stats"][col]["median"]))
    for col in orig_info["bool_cols"]:
        row[col] = int(inputs.get(col, 0))
    for col, enc_cols in orig_info["cat_dummies_mapping"].items():
        val = str(inputs.get(col, ""))
        for ec in enc_cols:
            row[ec] = 1 if val == ec[len(col) + 1:] else 0
    return pd.DataFrame([{c: row.get(c, 0) for c in feature_columns}])[feature_columns]


def encode_batch(df_b: pd.DataFrame, orig_info: dict, feature_columns: list) -> pd.DataFrame:
    df = df_b.copy()
    for c in ["target", "num", "id"]:
        if c in df.columns:
            df = df.drop(columns=[c])
    for col in df.select_dtypes(include="bool").columns:
        df[col] = df[col].astype(int)
    for col in orig_info["num_cols"]:
        if col in df.columns:
            df[col] = df[col].fillna(orig_info["num_stats"][col]["median"])
    for col in orig_info["cat_cols"]:
        if col in df.columns:
            vals = orig_info["cat_values"][col]
            df[col] = df[col].fillna(vals[0] if vals else "desconhecido")
    for col, enc_cols in orig_info["cat_dummies_mapping"].items():
        if col in df.columns:
            for ec in enc_cols:
                df[ec] = (df[col].astype(str) == ec[len(col) + 1:]).astype(int)
            df = df.drop(columns=[col])
    result = pd.DataFrame(index=df.index)
    for col in feature_columns:
        result[col] = df[col] if col in df.columns else 0
    return result[feature_columns].fillna(0)


# ── Métricas ───────────────────────────────────────────────────────────────────
def compute_metrics(y_true, y_pred, model, X) -> dict:
    try:
        proba = model.predict_proba(X)
        roc = float(roc_auc_score(y_true, proba, multi_class="ovr", average="weighted"))
    except Exception:
        roc = 0.0
    return {
        "Acurácia": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precisão": round(float(precision_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "Recall":   round(float(recall_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "F1-Score": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "ROC AUC":  round(roc, 4),
    }


# ── Treino ─────────────────────────────────────────────────────────────────────
def train_all(df: pd.DataFrame):
    orig_info = capture_orig_info(df)
    df_proc = preprocess(df.copy())
    X = df_proc.drop("target", axis=1)
    y = df_proc["target"]
    feature_columns = X.columns.tolist()
    orig_info = fill_dummies_map(orig_info, feature_columns)

    min_cls = y.value_counts().min()
    strat = y if min_cls >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=strat
    )
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train)
    Xte = scaler.transform(X_test)

    results, models, conf_matrices = {}, {}, {}
    all_labels = sorted(y.unique().tolist())

    def _store(name, model, tipo):
        y_pred = model.predict(Xte)
        results[name] = {"tipo": tipo, **compute_metrics(y_test, y_pred, model, Xte)}
        models[name] = model
        cm = confusion_matrix(y_test, y_pred, labels=all_labels)
        conf_matrices[name] = {"matrix": cm.tolist(), "labels": [int(l) for l in all_labels]}

    for name, clf in [
        ("Logistic Regression", LogisticRegression(random_state=42, solver="lbfgs", max_iter=1000)),
        ("SVM",                 SVC(probability=True, random_state=42)),
        ("MLP",                 MLPClassifier(random_state=42, max_iter=1000)),
    ]:
        clf.fit(Xtr, y_train)
        _store(name, clf, "individual")

    stk = StackingClassifier(
        estimators=[
            ("lr",  LogisticRegression(random_state=42, solver="lbfgs", max_iter=1000)),
            ("svm", SVC(probability=True, random_state=42)),
            ("mlp", MLPClassifier(random_state=42, max_iter=1000)),
        ],
        final_estimator=LogisticRegression(random_state=42, solver="lbfgs", max_iter=1000),
        cv=5,
    )
    stk.fit(Xtr, y_train)
    _store("Stacking", stk, "ensemble")

    min_tr = pd.Series(y_train).value_counts().min()
    bl_strat = y_train if min_tr >= 2 else None
    Xbl, Xhold, ybl, yhold = train_test_split(
        Xtr, y_train, test_size=0.3, random_state=42, stratify=bl_strat
    )
    bl_bases = [
        LogisticRegression(random_state=42, solver="lbfgs", max_iter=1000),
        SVC(probability=True, random_state=42),
        MLPClassifier(random_state=42, max_iter=1000),
    ]
    meta_tr = np.column_stack([m.fit(Xbl, ybl).predict_proba(Xhold) for m in bl_bases])
    meta_lr = LogisticRegression(random_state=42, solver="lbfgs", max_iter=1000)
    meta_lr.fit(meta_tr, yhold)
    blending = BlendingModel(bl_bases, meta_lr)
    _store("Blending", blending, "ensemble")

    boost = GradientBoostingClassifier(n_estimators=100, random_state=42)
    boost.fit(Xtr, y_train)
    _store("Boosting", boost, "ensemble")

    bag = BaggingClassifier(n_estimators=100, random_state=42)
    bag.fit(Xtr, y_train)
    _store("Bagging", bag, "ensemble")

    best = max(
        (k for k, v in results.items() if v["tipo"] == "ensemble"),
        key=lambda k: results[k]["F1-Score"],
    )
    return models, results, scaler, feature_columns, best, orig_info, conf_matrices


# ── Session state ──────────────────────────────────────────────────────────────
for key in ["trained", "models", "results", "scaler", "features", "best",
            "raw_df", "orig_info", "conf_matrices"]:
    if key not in st.session_state:
        st.session_state[key] = None
if st.session_state.trained is None:
    st.session_state.trained = False


# ── Cabeçalho ──────────────────────────────────────────────────────────────────
st.title("🫀 Detector de Doença Cardíaca")
st.markdown(
    "Este programa analisa dados clínicos de pacientes e usa **inteligência artificial** "
    "para aprender a identificar o grau de doença cardíaca. "
    "Basta carregar um arquivo com os dados e clicar em **Treinar**."
)
st.divider()


# ── Passo 1: Upload ────────────────────────────────────────────────────────────
st.subheader("📂 Passo 1 — Carregar os Dados")
st.caption("Selecione o arquivo CSV com os dados dos pacientes.")

uploaded = st.file_uploader("Arquivo CSV", type="csv", label_visibility="collapsed")

if uploaded:
    raw = pd.read_csv(uploaded)
    st.session_state.raw_df = raw
    col_target = "num" if "num" in raw.columns else "target"
    n_classes = raw[col_target].nunique() if col_target in raw.columns else "?"
    st.success(
        f"✅ **{uploaded.name}** carregado — "
        f"**{raw.shape[0]} pacientes**, **{raw.shape[1]-1} características**, "
        f"**{n_classes} graus de doença**"
    )
    if st.button("🚀 Treinar os Modelos de IA", type="primary", use_container_width=True):
        try:
            with st.spinner("⏳ Treinando 7 modelos… isso pode levar 1 a 2 minutos."):
                models, results, scaler, features, best, orig_info, conf_matrices = train_all(raw.copy())
            st.session_state.update({
                "trained": True, "models": models, "results": results,
                "scaler": scaler, "features": features, "best": best,
                "orig_info": orig_info, "conf_matrices": conf_matrices,
            })
            st.success(f"✅ Treino concluído! Melhor modelo: **{NOMES_MODELOS.get(best, best)}**")
            st.rerun()
        except Exception as e:
            st.error(f"❌ Erro: {e}")


# ── Passo 2: Resultados ────────────────────────────────────────────────────────
if st.session_state.trained:
    st.divider()
    st.subheader("📊 Passo 2 — Resultados do Treinamento")

    raw_df       = st.session_state.raw_df
    results      = st.session_state.results
    best         = st.session_state.best
    models       = st.session_state.models
    conf_matrices = st.session_state.conf_matrices
    feature_columns = st.session_state.features
    orig_info    = st.session_state.orig_info

    ind = {k: v for k, v in results.items() if v["tipo"] == "individual"}
    ens = {k: v for k, v in results.items() if v["tipo"] == "ensemble"}
    metricas = ["Acurácia", "Precisão", "Recall", "F1-Score", "ROC AUC"]

    # Cards resumo
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("👥 Pacientes analisados", raw_df.shape[0])
    c2.metric("📋 Características",      raw_df.shape[1] - 1)
    c3.metric("🏆 Melhor modelo",        NOMES_MODELOS.get(best, best))
    c4.metric("🎯 Taxa de acerto",       f"{results[best]['Acurácia']*100:.1f}%")

    with st.expander("ℹ️ O que significam as métricas?"):
        st.markdown("""
| Métrica | O que significa |
|---------|-----------------|
| **Acurácia** | De cada 100 pacientes, quantos o modelo classificou corretamente |
| **Precisão** | Quando o modelo diz "tem doença", com que frequência está certo |
| **Recall** | De todos que realmente têm doença, quantos o modelo detectou |
| **F1-Score** | Equilíbrio entre Precisão e Recall — quanto maior, melhor |
| **ROC AUC** | Capacidade geral de distinguir doentes de saudáveis (1.0 = perfeito) |
        """)

    tab_eda, tab_ind, tab_ens, tab_adv = st.tabs([
        "📊 Análise dos Dados",
        "🤖 Modelos Individuais",
        "🏆 Ensembles",
        "📈 Análise Avançada",
    ])

    # ── Aba EDA ────────────────────────────────────────────────────────────────
    with tab_eda:
        df_eda = raw_df.copy()
        if "num" in df_eda.columns:
            df_eda = df_eda.rename(columns={"num": "target"})

        st.markdown("### Como os pacientes estão distribuídos?")
        st.caption("Quantos pacientes de cada grau de doença existem no arquivo carregado.")

        dist = df_eda["target"].value_counts(normalize=True).sort_index().reset_index()
        dist.columns = ["Classe", "Proporção"]
        dist["Grau"] = dist["Classe"].map(
            lambda c: f"{SEVERIDADE.get(c,('','','',''))[1]} {SEVERIDADE.get(c,(str(c),'','',''))[0]}"
        )
        dist["Porcentagem"] = (dist["Proporção"] * 100).round(1)

        fig = px.bar(dist, x="Grau", y="Porcentagem",
                     text=dist["Porcentagem"].apply(lambda v: f"{v:.1f}%"),
                     color="Grau",
                     color_discrete_sequence=["#2ecc71","#f1c40f","#e67e22","#e74c3c","#9b59b6"],
                     labels={"Porcentagem": "% dos pacientes", "Grau": ""})
        fig.update_traces(textposition="outside")
        fig.update_layout(showlegend=False, height=350, margin=dict(t=30, b=10),
                          yaxis=dict(range=[0, dist["Porcentagem"].max() * 1.25]))
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Quais características mais influenciam o diagnóstico?")
        st.caption("Quanto maior a barra, mais essa característica está relacionada à doença.")

        corr = df_eda.corr(numeric_only=True)
        if "target" in corr:
            top = corr["target"].drop("target").abs().sort_values(ascending=False).head(10)
            top_df = pd.DataFrame({"Característica": top.index.map(
                lambda c: NOMES_FEATURES.get(c, c)), "Influência %": (top.values * 100).round(1)})
            fig2 = px.bar(top_df.sort_values("Influência %"),
                          x="Influência %", y="Característica", orientation="h",
                          text=top_df.sort_values("Influência %")["Influência %"].apply(lambda v: f"{v:.1f}%"),
                          color="Influência %", color_continuous_scale="Blues",
                          labels={"Influência %": "Correlação com o diagnóstico (%)", "Característica": ""})
            fig2.update_traces(textposition="outside")
            fig2.update_layout(height=380, coloraxis_showscale=False, margin=dict(t=10, b=10),
                               xaxis=dict(range=[0, top_df["Influência %"].max() * 1.3]))
            st.plotly_chart(fig2, use_container_width=True)

    # ── Aba Modelos Individuais ────────────────────────────────────────────────
    with tab_ind:
        st.markdown("### Como cada modelo se saiu sozinho?")
        st.caption("3 modelos treinados individualmente. A acurácia mostra quantos % dos diagnósticos foram corretos.")

        cols_ind = st.columns(len(ind))
        for col, (nome, vals) in zip(cols_ind, ind.items()):
            col.metric(NOMES_MODELOS.get(nome, nome), f"{vals['Acurácia']*100:.1f}%",
                       help="Porcentagem de diagnósticos corretos no conjunto de teste")

        st.markdown("#### Comparação detalhada")
        df_ind = pd.DataFrame([
            {"Modelo": NOMES_MODELOS.get(k, k), **{m: f"{v[m]*100:.1f}%" for m in metricas}}
            for k, v in ind.items()
        ]).set_index("Modelo")
        st.dataframe(df_ind, use_container_width=True)

        df_ind_num = pd.DataFrame([
            {"Modelo": NOMES_MODELOS.get(k, k), **{m: round(v[m]*100, 1) for m in metricas}}
            for k, v in ind.items()
        ])
        fig3 = px.bar(df_ind_num.melt(id_vars="Modelo", var_name="Métrica", value_name="Valor (%)"),
                      x="Modelo", y="Valor (%)", color="Métrica", barmode="group",
                      text_auto=".1f",
                      labels={"Valor (%)": "Resultado (%)", "Modelo": ""})
        fig3.update_layout(height=380, yaxis=dict(range=[0, 115]),
                           margin=dict(t=20, b=10), legend_title="Métrica")
        st.plotly_chart(fig3, use_container_width=True)

    # ── Aba Ensembles ──────────────────────────────────────────────────────────
    with tab_ens:
        st.markdown("### Qual técnica de combinação funcionou melhor?")
        st.caption(
            "Os **ensembles** combinam vários modelos para obter um resultado mais preciso — "
            "como pedir a opinião de vários médicos antes de fechar um diagnóstico."
        )

        with st.expander("ℹ️ O que é cada técnica?"):
            st.markdown("""
- **Stacking** — Treina modelos base e depois um especialista que aprende a combinar as opiniões deles
- **Blending** — Similar ao Stacking, mas usa uma parte separada dos dados para treinar o combinador
- **Gradient Boosting** — Treina modelos em sequência, cada um corrigindo os erros do anterior
- **Bagging** — Treina vários modelos em amostras aleatórias e faz votação majoritária
            """)

        best_acc = results[best]["Acurácia"] * 100
        best_f1  = results[best]["F1-Score"] * 100
        st.success(
            f"🏆 **Melhor ensemble: {NOMES_MODELOS.get(best, best)}** — "
            f"Taxa de acerto: **{best_acc:.1f}%** | F1-Score: **{best_f1:.1f}%**"
        )

        cols_ens = st.columns(len(ens))
        for col, (nome, vals) in zip(cols_ens, ens.items()):
            col.metric(NOMES_MODELOS.get(nome, nome), f"{vals['Acurácia']*100:.1f}%",
                       delta="🏆 Melhor" if nome == best else None)

        st.markdown("#### Comparação detalhada")
        df_ens_disp = pd.DataFrame([
            {"Ensemble": NOMES_MODELOS.get(k, k), **{m: f"{v[m]*100:.1f}%" for m in metricas}}
            for k, v in ens.items()
        ]).set_index("Ensemble")
        st.dataframe(df_ens_disp, use_container_width=True)

        df_ens_num = pd.DataFrame([
            {"Ensemble": NOMES_MODELOS.get(k, k), **{m: round(v[m]*100, 1) for m in metricas}}
            for k, v in ens.items()
        ])
        fig4 = px.bar(df_ens_num.melt(id_vars="Ensemble", var_name="Métrica", value_name="Valor (%)"),
                      x="Ensemble", y="Valor (%)", color="Métrica", barmode="group",
                      text_auto=".1f",
                      labels={"Valor (%)": "Resultado (%)", "Ensemble": ""})
        fig4.update_layout(height=380, yaxis=dict(range=[0, 115]),
                           margin=dict(t=20, b=10), legend_title="Métrica")
        st.plotly_chart(fig4, use_container_width=True)

        st.markdown("#### Ensembles vs Modelos Individuais")
        st.caption("Os ensembles geralmente superam os modelos individuais — veja a diferença na acurácia.")
        todos = {**ind, **ens}
        df_comp = pd.DataFrame([
            {"Modelo": NOMES_MODELOS.get(k, k),
             "Tipo": "Ensemble" if v["tipo"] == "ensemble" else "Individual",
             "Acurácia (%)": round(v["Acurácia"] * 100, 1)}
            for k, v in todos.items()
        ]).sort_values("Acurácia (%)", ascending=True)
        fig5 = px.bar(df_comp, x="Acurácia (%)", y="Modelo", orientation="h",
                      color="Tipo",
                      color_discrete_map={"Individual": "#74b9ff", "Ensemble": "#00b894"},
                      text="Acurácia (%)",
                      labels={"Acurácia (%)": "Taxa de acerto (%)", "Modelo": ""})
        fig5.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig5.update_layout(height=420, margin=dict(t=20, b=10),
                           xaxis=dict(range=[0, 115]), legend_title="Tipo")
        st.plotly_chart(fig5, use_container_width=True)

    # ── Aba Análise Avançada ───────────────────────────────────────────────────
    with tab_adv:
        # --- Matriz de confusão ---
        st.markdown("### Matriz de Confusão — Melhor Modelo")
        st.caption(
            "Cada célula mostra quantos pacientes foram classificados de um jeito ou de outro. "
            "A **diagonal principal** (canto superior esquerdo ao inferior direito) são os **acertos**. "
            "Fora da diagonal = erros."
        )
        cm_data = conf_matrices[best]
        cm_arr  = np.array(cm_data["matrix"])
        cm_labels = [
            f"{SEVERIDADE.get(l,('','','',''))[1]} {SEVERIDADE.get(l,(str(l),'','',''))[0]}"
            for l in cm_data["labels"]
        ]
        fig_cm = px.imshow(cm_arr, x=cm_labels, y=cm_labels,
                           text_auto=True, aspect="auto",
                           color_continuous_scale="Blues",
                           labels=dict(x="Diagnóstico Previsto", y="Diagnóstico Real", color="Pacientes"))
        fig_cm.update_layout(height=420, margin=dict(t=30, b=10))
        st.plotly_chart(fig_cm, use_container_width=True)

        st.divider()

        # --- Importância de features (Gradient Boosting) ---
        st.markdown("### Quais características o modelo mais usa?")
        st.caption(
            "Baseado no **Gradient Boosting** — o modelo que aprende em sequência. "
            "Quanto maior a barra, mais aquela característica influencia o diagnóstico."
        )
        boost_model = models.get("Boosting")
        if boost_model and hasattr(boost_model, "feature_importances_"):
            fi_df = pd.DataFrame({
                "Característica": feature_columns,
                "Importância (%)": (boost_model.feature_importances_ * 100).round(1),
            }).sort_values("Importância (%)", ascending=False).head(12)
            fi_df["Característica"] = fi_df["Característica"].map(
                lambda c: NOMES_FEATURES.get(c.split("_")[0], c)
            )
            fig_fi = px.bar(fi_df.sort_values("Importância (%)"),
                            x="Importância (%)", y="Característica", orientation="h",
                            text="Importância (%)",
                            color="Importância (%)", color_continuous_scale="Greens")
            fig_fi.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_fi.update_layout(height=430, coloraxis_showscale=False, margin=dict(t=10, b=10),
                                 xaxis=dict(range=[0, fi_df["Importância (%)"].max() * 1.3]))
            st.plotly_chart(fig_fi, use_container_width=True)

        st.divider()

        # --- Radar dos ensembles ---
        st.markdown("### Radar de Desempenho — Ensembles")
        st.caption("Cada eixo é uma métrica (0 a 100%). O ensemble com a área maior tem melhor desempenho geral.")
        radar_colors = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12"]
        fig_radar = go.Figure()
        for i, (name, vals) in enumerate(ens.items()):
            r = [vals[m] * 100 for m in metricas] + [vals[metricas[0]] * 100]
            theta = metricas + [metricas[0]]
            fig_radar.add_trace(go.Scatterpolar(
                r=r, theta=theta, fill="toself",
                name=NOMES_MODELOS.get(name, name),
                line_color=radar_colors[i % len(radar_colors)],
                opacity=0.65,
            ))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            height=440, legend_title="Ensemble", margin=dict(t=40, b=30),
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    # ── Passo 3: Predição ──────────────────────────────────────────────────────
    st.divider()
    st.subheader("🔍 Passo 3 — Prever o Diagnóstico de um Paciente")

    pred_tab1, pred_tab2 = st.tabs(["👤 Paciente Individual", "📋 Lote de Pacientes (CSV)"])

    # ── Aba Paciente Individual ────────────────────────────────────────────────
    with pred_tab1:
        st.markdown(
            f"Preencha os dados clínicos abaixo. "
            f"Modelo utilizado: **{NOMES_MODELOS.get(best, best)}** (melhor resultado no treino)."
        )

        # Montar grupos de campos
        displayed = set()
        active_groups = []
        for gname, gkeys in FORM_GROUPS:
            cols_in = [c for c in gkeys if c in orig_info["all_cols"]]
            if cols_in:
                active_groups.append((gname, cols_in))
                displayed.update(cols_in)
        remaining = [c for c in orig_info["all_cols"] if c not in displayed]
        if remaining:
            active_groups.append(("🔧 Outros", remaining))

        with st.form("predict_form"):
            inputs = {}
            for gname, gcols in active_groups:
                st.markdown(f"**{gname}**")
                ui_cols = st.columns(min(4, len(gcols)))
                for i, col in enumerate(gcols):
                    label = NOMES_FEATURES.get(col, col)
                    with ui_cols[i % len(ui_cols)]:
                        if col in orig_info["cat_cols"]:
                            inputs[col] = st.selectbox(label, orig_info["cat_values"][col], key=f"p_{col}")
                        elif col in orig_info["binary_int_cols"] or col in orig_info["bool_cols"]:
                            sel = st.selectbox(label, ["Não (0)", "Sim (1)"], key=f"p_{col}")
                            inputs[col] = 1 if "Sim" in sel else 0
                        else:
                            stats = orig_info["num_stats"].get(col, {})
                            if not stats:
                                inputs[col] = st.number_input(label, value=0.0, step=1.0, key=f"p_{col}")
                            elif stats["unique_count"] <= 6 and stats["is_int"]:
                                opts = list(range(int(stats["min"]), int(stats["max"]) + 1))
                                sel2 = st.selectbox(label, opts,
                                                    index=min(int(stats["median"]) - int(stats["min"]), len(opts)-1),
                                                    key=f"p_{col}")
                                inputs[col] = int(sel2)
                            elif stats["is_int"]:
                                inputs[col] = st.slider(label, int(stats["min"]), int(stats["max"]),
                                                        int(stats["median"]), key=f"p_{col}")
                            else:
                                inputs[col] = st.number_input(
                                    label,
                                    min_value=float(stats["min"]), max_value=float(stats["max"]),
                                    value=float(stats["median"]), step=0.1, key=f"p_{col}")

            submitted = st.form_submit_button("🔍 Fazer Previsão", use_container_width=True, type="primary")

        if submitted:
            try:
                inp   = encode_row(inputs, orig_info, feature_columns)
                inp_s = st.session_state.scaler.transform(inp)
                model = st.session_state.models[best]
                pred  = int(model.predict(inp_s)[0])
                proba = model.predict_proba(inp_s)[0]
                classes = [int(c) for c in model.classes_]

                nome_sev, emoji, bg, fg = SEVERIDADE.get(pred, (f"Classe {pred}", "⚪", "#f0f0f0", "#333"))

                col_res, col_gauge = st.columns(2)

                with col_res:
                    st.markdown(
                        f"""<div style="background:{bg};color:{fg};padding:22px;border-radius:14px;
                        font-size:1.35rem;font-weight:bold;text-align:center;margin-bottom:10px;">
                        {emoji} Diagnóstico: {nome_sev}</div>""",
                        unsafe_allow_html=True,
                    )
                    st.caption(f"Modelo: {NOMES_MODELOS.get(best, best)}")

                    prob_df = pd.DataFrame({
                        "Diagnóstico": [
                            f"{SEVERIDADE.get(c,('','','',''))[1]} {SEVERIDADE.get(c,(str(c),'','',''))[0]}"
                            for c in classes
                        ],
                        "Prob (%)": [round(p * 100, 1) for p in proba],
                    })
                    fig_prob = px.bar(prob_df, x="Diagnóstico", y="Prob (%)",
                                     text="Prob (%)", color="Diagnóstico",
                                     color_discrete_sequence=["#2ecc71","#f1c40f","#e67e22","#e74c3c","#9b59b6"])
                    fig_prob.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                    fig_prob.update_layout(showlegend=False, height=300, yaxis=dict(range=[0, 115]),
                                           margin=dict(t=20, b=10))
                    st.plotly_chart(fig_prob, use_container_width=True)

                with col_gauge:
                    bar_color = GAUGE_BAR_COLORS.get(pred, "#333")
                    fig_gauge = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=pred,
                        title={"text": f"<b>{emoji} {nome_sev}</b><br><sub>Grau de risco (0 = saudável · 4 = crítico)</sub>",
                               "font": {"size": 15}},
                        number={"font": {"size": 42, "color": bar_color}},
                        gauge={
                            "axis": {
                                "range": [0, 4],
                                "ticktext": ["Saudável", "Leve", "Moderado", "Grave", "Crítico"],
                                "tickvals": [0, 1, 2, 3, 4],
                            },
                            "bar": {"color": bar_color},
                            "steps": [
                                {"range": [0, 1], "color": "#d5f5e3"},
                                {"range": [1, 2], "color": "#fef9e7"},
                                {"range": [2, 3], "color": "#fdebd0"},
                                {"range": [3, 4], "color": "#fadbd8"},
                            ],
                            "threshold": {"line": {"color": bar_color, "width": 4},
                                          "thickness": 0.8, "value": pred},
                        },
                    ))
                    fig_gauge.update_layout(height=320, margin=dict(t=60, b=10, l=30, r=30))
                    st.plotly_chart(fig_gauge, use_container_width=True)

            except Exception as e:
                st.error(f"Erro na previsão: {e}")

    # ── Aba Lote de Pacientes ──────────────────────────────────────────────────
    with pred_tab2:
        st.markdown("### Prever diagnóstico para vários pacientes de uma vez")
        st.caption(
            "Carregue um CSV com os dados dos pacientes (sem a coluna de diagnóstico). "
            "O modelo fará a previsão para cada linha e você poderá baixar o resultado."
        )

        batch_file = st.file_uploader("CSV com dados dos pacientes", type="csv",
                                      key="batch_uploader", label_visibility="collapsed")

        if batch_file:
            df_batch = pd.read_csv(batch_file)
            st.info(f"📋 **{df_batch.shape[0]} pacientes** encontrados no arquivo.")

            if st.button("🔍 Prever todos os pacientes", type="primary", use_container_width=True):
                try:
                    X_b   = encode_batch(df_batch, orig_info, feature_columns)
                    X_b_s = st.session_state.scaler.transform(X_b)
                    model = st.session_state.models[best]
                    preds  = model.predict(X_b_s)
                    probas = model.predict_proba(X_b_s)
                    classes_list = [int(c) for c in model.classes_]

                    res_df = df_batch.copy()
                    res_df["Diagnóstico"] = [
                        SEVERIDADE.get(int(p), (f"Classe {p}","","",""))[0] for p in preds
                    ]
                    res_df["Grau (0–4)"] = [int(p) for p in preds]
                    for ci, cv in enumerate(classes_list):
                        sev_name = SEVERIDADE.get(cv, (f"Classe {cv}","","",""))[0]
                        res_df[f"Prob. {sev_name} (%)"] = [round(float(pr[ci]) * 100, 1) for pr in probas]

                    st.success(f"✅ Previsão concluída para **{len(res_df)} pacientes**!")

                    ca, cb, cc = st.columns(3)
                    saud  = (res_df["Grau (0–4)"] == 0).sum()
                    doent = (res_df["Grau (0–4)"] > 0).sum()
                    grave = (res_df["Grau (0–4)"] >= 3).sum()
                    ca.metric("🟢 Sem doença",          saud)
                    cb.metric("🟡 Com algum grau",       doent)
                    cc.metric("🔴 Casos graves/críticos", grave)

                    dist_b = res_df["Diagnóstico"].value_counts().reset_index()
                    dist_b.columns = ["Diagnóstico", "Pacientes"]
                    fig_pie = px.pie(dist_b, names="Diagnóstico", values="Pacientes",
                                     color="Diagnóstico",
                                     color_discrete_sequence=["#2ecc71","#f1c40f","#e67e22","#e74c3c","#9b59b6"],
                                     title="Distribuição dos diagnósticos no lote")
                    fig_pie.update_layout(height=340, margin=dict(t=40, b=10))
                    st.plotly_chart(fig_pie, use_container_width=True)

                    st.markdown("#### Tabela completa de resultados")
                    st.dataframe(res_df, use_container_width=True)

                    csv_bytes = res_df.to_csv(index=False).encode("utf-8-sig")
                    st.download_button(
                        label="📥 Baixar resultados (.csv)",
                        data=csv_bytes,
                        file_name="diagnosticos_lote.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )

                except Exception as e:
                    st.error(f"Erro no processamento em lote: {e}")
