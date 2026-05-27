from __future__ import annotations

import pandas as pd
import streamlit as st

from src.cloud_core import BankMarketingCopilotSystem

st.set_page_config(
    page_title="Copiloto de Marketing Bancário",
    page_icon="🏦",
    layout="wide",
)


# ─── System loading ───────────────────────────────────────────────────────────


@st.cache_resource(show_spinner=False)
def get_system() -> BankMarketingCopilotSystem:
    system = BankMarketingCopilotSystem()
    system.load_and_prepare()
    return system


# ─── Rendering helpers ────────────────────────────────────────────────────────


def render_agent_result(resp) -> None:
    review_label = "Sim" if resp.requires_human_review else "Não"
    st.markdown(
        f"""
        <div style="border:1px solid #d1d5db;border-radius:14px;padding:16px;
                    background:#f8fafc;margin-bottom:16px;">
          <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px;">
            <span style="background:#1d4ed8;color:white;padding:4px 10px;
                         border-radius:999px;font-size:12px;">intent: {resp.intent}</span>
            <span style="background:#e2e8f0;color:#0f172a;padding:4px 10px;
                         border-radius:999px;font-size:12px;">provider: {resp.provider}</span>
            <span style="background:#dbeafe;color:#1e3a8a;padding:4px 10px;
                         border-radius:999px;font-size:12px;">confidence: {resp.confidence:.3f}</span>
            <span style="background:#fef3c7;color:#92400e;padding:4px 10px;
                         border-radius:999px;font-size:12px;">revisão humana: {review_label}</span>
          </div>
          <div style="white-space:pre-wrap;font-size:15px;line-height:1.6;
                      color:#0f172a;">{resp.answer}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if resp.llm_error:
        st.warning(f"Falha do LLM / fallback ativo: {resp.llm_error}")
    st.write("Ferramentas usadas:", resp.tools_used)
    st.json(resp.details)


def customer_label(idx: int) -> str:
    """Formata o índice de cliente como rótulo legível."""
    return f"Cliente #{idx + 1}"


def label_to_index(label: str) -> int:
    """Converte 'Cliente #N' de volta para índice do DataFrame."""
    return int(label.split("#")[1]) - 1


# ─── App ─────────────────────────────────────────────────────────────────────

st.title("Copiloto Inteligente para Marketing Bancário")
st.caption(
    "Agente multitarefa com três pipelines de ML: "
    "classificação de adesão, forecast mensal e recomendação de abordagem."
)

with st.spinner("Carregando sistema e treinando modelos… (pode levar até 1 min na 1ª execução)"):
    try:
        system = get_system()
    except RuntimeError as e:
        st.error(
            "**Erro ao carregar o dataset.**\n\n"
            f"{e}\n\n"
            "Verifique a conectividade de rede e recarregue a página."
        )
        st.stop()

# ── Métricas de topo ──────────────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
col1.metric("Registros", f"{len(system.df):,}")
col2.metric("Acurácia (classificação)", f"{system.cls_accuracy:.1%}")
col3.metric("F1-score (classificação)", f"{system.cls_f1:.3f}")
col4.metric("MAE (forecast mensal)", f"{system.forecast_mae:.1f} adesões")

with st.expander("Arquitetura do protótipo", expanded=False):
    st.markdown(
        """
        **Dataset**: UCI Bank Marketing (UCI id=222) — campanhas de telemarketing de um banco português.

        **Três pipelines derivados do mesmo dataset:**
        - **Classificação** — RandomForestClassifier estima a probabilidade de um cliente aderir
          à oferta de depósito a prazo. Features incluem dados demográficos, histórico de contatos
          e indicadores cíclicos de data.
        - **Forecast** — XGBRegressor prevê o total de adesões do próximo mês com base em lags,
          média móvel e sazonalidade.
        - **Recomendação** — regras de negócio + similaridade euclidiana entre clientes
          geram oferta, ação de contato e abordagem sugerida.

        **Agente orquestrador** — roteia a pergunta para a ferramenta correta via heurística
        (ou LLM real se configurado) e produz resposta consultiva em linguagem natural.
        """
    )

# ── Sidebar ───────────────────────────────────────────────────────────────────
sidebar = st.sidebar
sidebar.header("Configuração operacional")

provider = sidebar.selectbox(
    "Provedor LLM",
    options=["heuristic", "google_api", "openai", "ollama"],
    index=0,
    help="'heuristic' usa apenas regras locais, sem chamada a API externa.",
)

allow_llm = sidebar.checkbox(
    "Usar LLM real",
    value=False,
    help="Requer chave de API configurada como variável de ambiente.",
)

customer_labels = [customer_label(i) for i in system.sample_customer_ids]
selected_label  = sidebar.selectbox("Cliente", options=customer_labels, index=0)
customer_id     = label_to_index(selected_label)

sidebar.caption(
    f"Índice no DataFrame: `{customer_id}` | "
    f"Idade: {system.df.iloc[customer_id]['age']} | "
    f"Profissão: {system.df.iloc[customer_id]['job']}"
)

# ── Tabs ──────────────────────────────────────────────────────────────────────
chat_tab, tools_tab, data_tab = st.tabs(["🤖 Copiloto", "🔧 Ferramentas", "📊 Dados"])

# ── Tab: Copiloto ─────────────────────────────────────────────────────────────
with chat_tab:
    st.subheader("Consulta ao copiloto")
    default_query = "Qual ação comercial devo tomar agora para este cliente?"
    query = st.text_area("Pergunta", value=default_query, height=110)
    run   = st.button("Executar agente", type="primary")
    if run:
        with st.spinner("Processando…"):
            resp = system.multitask_agent(
                query,
                customer_id=customer_id,
                provider_override=provider,
                allow_llm=allow_llm,
            )
        render_agent_result(resp)

# ── Tab: Ferramentas ──────────────────────────────────────────────────────────
with tools_tab:
    st.subheader("Inspeção direta das ferramentas")
    t1, t2, t3 = st.columns(3)

    with t1:
        st.markdown("### Classificação")
        st.caption("Probabilidade de adesão do cliente selecionado.")
        if st.button("Rodar classificação"):
            with st.spinner("Classificando…"):
                result = system.classify_customer(customer_id)
            st.json(result.__dict__)

    with t2:
        st.markdown("### Forecast")
        st.caption("Previsão de adesões para o próximo mês.")
        if st.button("Rodar forecast"):
            with st.spinner("Calculando previsão…"):
                result = system.forecast_next_month()
            st.json(result.__dict__)

            # Gráfico histórico + próximo mês
            df_plot = system.df_monthly[["time_month", "target"]].copy()
            last_t  = float(df_plot["time_month"].iloc[-1])
            next_row = pd.DataFrame({
                "time_month": [last_t + 1],
                "target":     [result.predicted_next_month],
            })
            df_hist = df_plot.rename(columns={"target": "Histórico"}).set_index("time_month")
            df_pred = next_row.rename(columns={"target": "Previsão"}).set_index("time_month")
            df_chart = df_hist.join(df_pred, how="outer")

            st.markdown("#### Série histórica + próximo mês")
            st.line_chart(df_chart, use_container_width=True)
            st.caption(
                f"Previsão: **{result.predicted_next_month:.1f}** adesões "
                f"(média recente: {result.recent_average:.1f} | "
                f"variação: {result.delta_vs_recent:+.1f} | "
                f"confiança: {result.confidence:.2f})"
            )

    with t3:
        st.markdown("### Recomendação")
        st.caption("Oferta, ação e abordagem sugeridas para o cliente.")
        if st.button("Rodar recomendação"):
            with st.spinner("Gerando recomendação…"):
                result = system.generate_recommendation(customer_id)
            st.json(result.__dict__)

# ── Tab: Dados ────────────────────────────────────────────────────────────────
with data_tab:
    st.subheader("Amostras do dataset preparado")

    st.markdown("#### Histórico de campanhas (primeiras 20 linhas)")
    display_cols = [
        "age", "job", "marital", "education", "balance",
        "campaign", "previous", "poutcome", "y",
    ]
    st.dataframe(
        system.df[display_cols].head(20),
        use_container_width=True,
    )

    st.markdown("#### Série mensal de adesões (base do forecast)")
    st.dataframe(
        system.df_monthly[["time_month", "target", "rolling_mean_3"]].head(30),
        use_container_width=True,
    )

    # Distribuição de adesões
    st.markdown("#### Distribuição de adesões por mês")
    monthly_chart = system.df_monthly.set_index("time_month")["target"]
    st.bar_chart(monthly_chart, use_container_width=True)

    # Perfil do cliente selecionado
    st.markdown(f"#### Perfil do cliente selecionado ({selected_label})")
    profile = system.df.iloc[customer_id][display_cols]
    st.dataframe(profile.to_frame().T, use_container_width=True)

st.divider()
st.markdown(
    "Módulo central: `bank_marketing_core.py` · "
    "Dataset: UCI Bank Marketing (id=222) · "
    "Modelos: RandomForest (classificação) + XGBoost (forecast) + Regras+Similaridade (recomendação)"
)
