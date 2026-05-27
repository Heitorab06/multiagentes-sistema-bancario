from __future__ import annotations

import json
import os
import re
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

# ─── LLM provider imports (all optional) ────────────────────────────────────

try:
    from langchain_openai import ChatOpenAI
    HAVE_OPENAI = True
except Exception:
    HAVE_OPENAI = False

try:
    from langchain_google_vertexai import ChatVertexAI  # noqa: F401
    HAVE_VERTEX_GEMINI = True
except Exception:
    HAVE_VERTEX_GEMINI = False

try:
    from langchain_ollama import ChatOllama
    HAVE_OLLAMA = True
except Exception:
    HAVE_OLLAMA = False

try:
    from langchain_google_genai import ChatGoogleGenerativeAI
    HAVE_GEMINI = True
except Exception:
    HAVE_GEMINI = False

print(HAVE_GEMINI)
# ─── Global constants ────────────────────────────────────────────────────────

SEED = 42
np.random.seed(SEED)

OPENAI_MODEL     = os.getenv("OPENAI_MODEL",  "gpt-4.1-mini")
GCP_PROJECT      = os.getenv("GCP_PROJECT",   "llms-via-vertexai")
GCP_LOCATION     = os.getenv("GCP_LOCATION",  "us-central1")
GEMINI_MODEL     = os.getenv("GEMINI_MODEL",  "gemini-2.5-flash")
OLLAMA_MODEL     = os.getenv("OLLAMA_MODEL",  "llama3.1:8b")

MONTH_MAP: dict[str, int] = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4,
    "may": 5, "jun": 6, "jul": 7, "aug": 8,
    "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}

FEATURE_COLS = [
    "age", "job", "marital", "education", "default", "balance",
    "housing", "loan", "contact", "month", "campaign", "pdays",
    "previous", "poutcome", "day_sin", "day_cos", "has_previous_contact",
]

CAT_COLS = [
    "job", "marital", "education", "default",
    "housing", "loan", "contact", "month", "poutcome",
]

NUM_COLS = [c for c in FEATURE_COLS if c not in CAT_COLS]

# ─── Prompt templates ────────────────────────────────────────────────────────

AGENT_SYSTEM_PROMPT = """
Você é um agente multitarefa de marketing bancário.
Sua tarefa é decidir qual ferramenta usar para responder a pergunta do usuário.

As intenções são:
- classification: quando o usuário quer saber a probabilidade de um cliente aderir.
- forecast: quando o usuário quer prever o número de adesões futuras.
- recommendation: quando o usuário quer uma sugestão específica (ex: tipo de oferta, abordagem ou contato).
- action_plan: quando o usuário quer uma decisão estratégica completa (ex: "o que fazer agora",
  "qual a melhor ação", "qual estratégia seguir"), combinando múltiplas análises.
- ambiguous: quando a pergunta não é clara.

IMPORTANTE:
- Perguntas genéricas como "o que devo fazer agora?" ou "qual ação tomar?" → action_plan.
- Perguntas mais específicas como "qual abordagem usar?" ou "qual oferta recomendar?" → recommendation.

Retorne JSON válido com as chaves: intent, rationale.
""".strip()

CONSULTANT_SYSTEM_PROMPT = """
Você é um consultor sênior de marketing bancário, retenção e recomendação de clientes.

Responda sempre em português do Brasil.

Sua resposta deve ir além do número previsto pelo modelo e transformar o resultado em
orientação prática de negócio.

Explique o significado dos conceitos quando necessário, como:
- probabilidade de adesão
- previsão de demanda
- confiança do modelo
- recomendação de ação comercial

Estruture a resposta com linguagem clara para alunos que estão aprendendo a construir
soluções de IA aplicadas a negócio.

Sempre que possível, inclua:
1. interpretação do resultado;
2. o que isso significa para o negócio;
3. ações concretas sugeridas;
4. cuidados/limitações;
5. quando vale revisão humana.
""".strip()

# ─── Dataclasses ─────────────────────────────────────────────────────────────


@dataclass
class ForecastResult:
    predicted_next_month: float
    recent_average: float
    delta_vs_recent: float
    confidence: float
    explanation: str


@dataclass
class ClassificationResult:
    customer_id: int
    probability: float
    confidence: float
    label: str
    explanation: str


@dataclass
class Recommendation:
    offer: str
    action: str
    approach: str
    similarity_insight: str
    confidence: float


@dataclass
class AgentResponse:
    intent: str
    tools_used: list[str]
    confidence: float
    answer: str
    details: dict[str, Any]
    requires_human_review: bool
    provider: str
    llm_error: str | None = None


# ─── Main system class ────────────────────────────────────────────────────────


class BankMarketingCopilotSystem:
    """
    Sistema copiloto de marketing bancário.

    Encapsula:
    - carregamento e preparação do dataset UCI Bank Marketing;
    - treinamento dos três pipelines (classificação, forecast, recomendação);
    - agente multitarefa com roteamento heurístico e LLM.
    """

    def __init__(self) -> None:
        # LLM provider state
        self.provider_order: list[str] = ["google_api", "openai", "ollama"]
        self.provider_runtime_blocklist: set[str] = set()
        self.provider_clients: dict[str, Any] = {}
        self.provider_diagnostics: list[dict[str, Any]] = []

        # Data
        self.df: pd.DataFrame | None = None
        self.df_monthly: pd.DataFrame | None = None

        # Models
        self.churn_model: Pipeline | None = None
        self.forecast_model: XGBRegressor | None = None

        # Metadata / metrics
        self.sample_customer_ids: list[int] = []
        self.cls_accuracy: float = 0.0
        self.cls_f1: float = 0.0
        self.forecast_mae: float = 0.0
        self.forecast_rmse: float = 0.0

    # ─── Data loading & model training ───────────────────────────────────────

    def load_and_prepare(self) -> None:
        """
        Baixa o dataset via ucimlrepo, limpa, cria features e treina os modelos.
        Lança RuntimeError se o dataset não puder ser carregado.
        """
        try:
            from ucimlrepo import fetch_ucirepo
            bank_marketing = fetch_ucirepo(id=222)
            df: pd.DataFrame = bank_marketing.data.original
        except Exception as exc:
            raise RuntimeError(
                "Não foi possível carregar o dataset UCI Bank Marketing. "
                "Verifique a conectividade de rede e tente novamente.\n"
                f"Detalhe: {exc}"
            ) from exc

        if df is None or df.empty:
            raise RuntimeError(
                "O dataset retornou vazio. "
                "Corrija a conectividade e reexecute."
            )

        # ── Limpeza e engenharia de features ────────────────────────────────
        df = df.fillna("unknown")
        df = df.drop(columns=["duration"], errors="ignore")

        df["day_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 31)
        df["day_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 31)
        df["time_index"] = np.arange(len(df))
        df["has_previous_contact"] = (df["previous"] > 0).astype(int)

        self.df = df
        self.sample_customer_ids = list(range(min(20, len(df))))

        # ── Classificação (Random Forest) ────────────────────────────────────
        preprocess_cls = ColumnTransformer([
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
            ]), NUM_COLS),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]), CAT_COLS),
        ])

        self.churn_model = Pipeline([
            ("preprocess", preprocess_cls),
            ("clf", RandomForestClassifier(
                n_estimators=300,
                max_depth=10,
                min_samples_split=10,
                min_samples_leaf=5,
                max_features="sqrt",
                class_weight="balanced",
                random_state=SEED,
                n_jobs=-1,
            )),
        ])

        split_cls = int(0.75 * len(df))
        X_cls, y_cls = df[FEATURE_COLS], df["y"]
        self.churn_model.fit(X_cls.iloc[:split_cls], y_cls.iloc[:split_cls])

        pred_cls = self.churn_model.predict(X_cls.iloc[split_cls:])
        self.cls_accuracy = round(accuracy_score(y_cls.iloc[split_cls:], pred_cls), 4)
        self.cls_f1 = round(f1_score(y_cls.iloc[split_cls:], pred_cls, pos_label="yes"), 4)

        # ── Forecast (XGBoost Regressor) ─────────────────────────────────────
        df["month_num"] = df["month"].map(MONTH_MAP)
        df["month_change"] = df["month_num"].diff().fillna(0)
        df["new_cycle"] = (df["month_change"] < 0).astype(int)
        df["year_index"] = df["new_cycle"].cumsum()
        df["time_month"] = df["year_index"] * 12 + df["month_num"]

        df_monthly = (
            df.groupby("time_month")
            .agg({"y": lambda x: (x == "yes").sum()})
            .reset_index()
            .rename(columns={"y": "target"})
        )
        df_monthly["lag_1"]          = df_monthly["target"].shift(1)
        df_monthly["lag_2"]          = df_monthly["target"].shift(2)
        df_monthly["lag_3"]          = df_monthly["target"].shift(3)
        df_monthly["rolling_mean_3"] = df_monthly["target"].rolling(3).mean()
        df_monthly["month_sin"]      = np.sin(2 * np.pi * df_monthly["time_month"] / 12)
        df_monthly["month_cos"]      = np.cos(2 * np.pi * df_monthly["time_month"] / 12)
        df_monthly = df_monthly.dropna().reset_index(drop=True)
        self.df_monthly = df_monthly

        split_ts = int(0.8 * len(df_monthly))
        train_ts = df_monthly.iloc[:split_ts]
        test_ts  = df_monthly.iloc[split_ts:]

        self.forecast_model = XGBRegressor(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=SEED,
        )
        self.forecast_model.fit(
            train_ts.drop(columns=["target"]),
            train_ts["target"],
        )
        pred_fc = self.forecast_model.predict(test_ts.drop(columns=["target"]))
        self.forecast_mae  = round(mean_absolute_error(test_ts["target"], pred_fc), 2)
        self.forecast_rmse = round(float(np.sqrt(mean_squared_error(test_ts["target"], pred_fc))), 2)

    # ─── Tool: Classification ────────────────────────────────────────────────

    def classify_customer(self, customer_id: int) -> ClassificationResult:
        """Retorna a probabilidade de adesão de um cliente pelo índice."""
        if customer_id not in self.df.index:
            raise ValueError(f"Cliente {customer_id} não encontrado no dataset.")
        row = self.df.loc[[customer_id]]
        proba      = float(self.churn_model.predict_proba(row[FEATURE_COLS])[0, 1])
        confidence = float(abs(proba - 0.5) * 2)
        label      = "alta_probabilidade_adesao" if proba >= 0.5 else "baixa_probabilidade_adesao"
        explanation = (
            f"Probabilidade de adesão = {proba:.3f}. "
            f"Contatos prévios = {int(row.iloc[0]['previous'])}, "
            f"Campanhas = {int(row.iloc[0]['campaign'])}."
        )
        return ClassificationResult(customer_id, proba, confidence, label, explanation)

    # ─── Tool: Forecast ──────────────────────────────────────────────────────

    def forecast_next_month(self) -> ForecastResult:
        """Prevê o total de adesões do próximo mês com base na série mensal."""
        last    = self.df_monthly.iloc[-1]
        next_t  = last["time_month"] + 1

        next_features = pd.DataFrame({
            "time_month":     [next_t],
            "lag_1":          [last["target"]],
            "lag_2":          [last["lag_1"]],
            "lag_3":          [last["lag_2"]],
            "rolling_mean_3": [self.df_monthly["target"].tail(3).mean()],
            "month_sin":      [np.sin(2 * np.pi * next_t / 12)],
            "month_cos":      [np.cos(2 * np.pi * next_t / 12)],
        })

        pred        = float(self.forecast_model.predict(next_features)[0])
        recent_avg  = float(self.df_monthly["target"].tail(3).mean())
        delta       = pred - recent_avg
        recent_vol  = float(self.df_monthly["target"].tail(6).std())
        confidence  = float(np.clip(1 / (1 + recent_vol / (recent_avg + 1)), 0.1, 0.95))

        explanation = (
            f"Previsão de adesões no próximo mês = {pred:.1f}. "
            f"Média recente = {recent_avg:.1f}. "
            f"Variação estimada = {delta:+.1f}."
        )
        return ForecastResult(
            predicted_next_month=pred,
            recent_average=recent_avg,
            delta_vs_recent=delta,
            confidence=confidence,
            explanation=explanation,
        )

    # ─── Tool: Recommendation ────────────────────────────────────────────────

    def generate_recommendation(self, customer_id: int) -> Recommendation:
        """
        Gera recomendação de oferta, ação e abordagem por regras + similaridade.
        """
        row  = self.df.iloc[customer_id]
        prob = float(
            self.churn_model.predict_proba(
                self.df.iloc[[customer_id]][FEATURE_COLS]
            )[0, 1]
        )

        # Regras de oferta
        if prob > 0.7:
            offer = "Oferta padrão (sem incentivo)"
        elif prob > 0.4:
            offer = "Oferta com incentivo leve"
        else:
            offer = "Oferta agressiva (benefícios adicionais)"

        # Ação de contato
        if row["campaign"] > 3:
            action = "Reduzir frequência de contato"
        elif row["previous"] > 0:
            action = "Recontatar cliente"
        else:
            action = "Primeiro contato"

        # Abordagem
        if prob > 0.6:
            approach = "Contato direto com proposta"
        elif prob > 0.3:
            approach = "Abordagem educacional"
        else:
            approach = "Baixa prioridade / aguardar"

        # Similaridade por distância euclidiana
        sim_features = ["age", "balance", "campaign", "previous"]
        df_sim  = self.df.copy()
        scaler  = StandardScaler()
        scaled  = scaler.fit_transform(df_sim[sim_features])
        row_vec = scaler.transform([row[sim_features]])
        distances           = euclidean_distances(scaled, row_vec).flatten()
        df_sim["distance"]  = distances
        similar             = df_sim.nsmallest(10, "distance")
        success_rate        = float((similar["y"] == "yes").mean())

        if success_rate > 0.5:
            similarity_insight = (
                f"Clientes similares tiveram alta conversão ({success_rate:.2f}). "
                "Recomendado intensificar abordagem."
            )
        else:
            similarity_insight = (
                f"Clientes similares tiveram baixa conversão ({success_rate:.2f}). "
                "Recomendado abordagem mais cautelosa."
            )

        similarity_score = 1 / (1 + similar["distance"].mean())
        confidence = float(np.clip(0.5 * similarity_score + 0.5 * success_rate, 0.1, 0.95))

        return Recommendation(
            offer=offer,
            action=action,
            approach=approach,
            similarity_insight=similarity_insight,
            confidence=confidence,
        )

    # ─── Normalização de saídas ──────────────────────────────────────────────

    def normalize_tool_output(self, kind: str, payload: Any) -> dict[str, Any]:
        """Converte o dataclass de cada ferramenta em dicionário padronizado."""
        if kind == "classification":
            return {
                "tool":        "classification",
                "label":       payload.label,
                "probability": payload.probability,
                "confidence":  payload.confidence,
                "explanation": payload.explanation,
            }
        if kind == "forecast":
            return {
                "tool":                  "forecast",
                "label":                 "demanda_subindo" if payload.delta_vs_recent > 0 else "demanda_caindo_ou_estavel",
                "probability":           None,
                "confidence":            payload.confidence,
                "explanation":           payload.explanation,
                "predicted_next_month":  payload.predicted_next_month,
            }
        if kind == "recommendation":
            return {
                "tool":        "recommendation",
                "label":       "acao_recomendada",
                "probability": None,
                "confidence":  payload.confidence,
                "explanation": payload.similarity_insight,
                "offer":       payload.offer,
                "action":      payload.action,
                "approach":    payload.approach,
            }
        raise ValueError(f"Tipo de ferramenta desconhecido: {kind!r}")

    # ─── LLM infrastructure ──────────────────────────────────────────────────

    def _log_provider(self, name: str, check: str, ok: bool, detail: str) -> None:
        self.provider_diagnostics.append(
            {"provider": name, "check": check, "ok": bool(ok), "detail": detail}
        )

    def _provider_precheck(self, name: str) -> bool:
        if name in self.provider_runtime_blocklist:
            self._log_provider(name, "runtime", False, "provedor bloqueado após falha anterior")
            return False
        if name == "google_api":
            ok = HAVE_GEMINI and bool(os.getenv("GOOGLE_API_KEY"))
            self._log_provider(name, "imports", HAVE_GEMINI, "cliente Gemini API disponível" if HAVE_GEMINI else "langchain_google_genai indisponível")
            return ok
        if name == "openai":
            ok = HAVE_OPENAI and bool(os.getenv("OPENAI_API_KEY"))
            self._log_provider(name, "imports", HAVE_OPENAI, "cliente OpenAI disponível" if HAVE_OPENAI else "langchain_openai indisponível")
            return ok
        if name == "ollama":
            self._log_provider(name, "imports", HAVE_OLLAMA, "cliente Ollama disponível" if HAVE_OLLAMA else "langchain_ollama indisponível")
            return HAVE_OLLAMA
        return False

    def _instantiate_provider(self, name: str) -> Any:
        if name in self.provider_clients:
            return self.provider_clients[name]
        if name == "google_api":
            model = ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=0)
        elif name == "openai":
            model = ChatOpenAI(model=OPENAI_MODEL, temperature=0)
        elif name == "ollama":
            model = ChatOllama(model=OLLAMA_MODEL, temperature=0)
        else:
            raise ValueError(f"Provedor desconhecido: {name!r}")
        self.provider_clients[name] = model
        return model

    def _extract_message_content(self, response: Any) -> str:
        if isinstance(response, str):
            return response
        content = getattr(response, "content", response)
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and "text" in item:
                    parts.append(str(item["text"]))
                else:
                    parts.append(str(item))
            return "\n".join(parts)
        return str(content)

    def _safe_json_loads(self, text: str) -> dict:
        if isinstance(text, dict):
            return text
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            raise ValueError("JSON não encontrado na resposta do LLM.")
        return json.loads(match.group(0))

    def _invoke_provider(self, prompt: str, provider_name: str) -> tuple[str, str]:
        """Tenta invocar os provedores na ordem de prioridade. Retorna (conteúdo, provider_usado)."""
        candidates: list[str] = []
        if provider_name and provider_name != "heuristic":
            candidates.append(provider_name)
        for name in self.provider_order:
            if name not in candidates:
                candidates.append(name)

        errors: list[str] = []
        for name in candidates:
            if name == "heuristic":
                continue
            try:
                if not self._provider_precheck(name):
                    raise RuntimeError(f"Provider {name!r} não passou no precheck.")
                model    = self._instantiate_provider(name)
                response = model.invoke(prompt)
                return self._extract_message_content(response), name
            except Exception as exc:
                self.provider_runtime_blocklist.add(name)
                errors.append(f"{name}: {exc}")

        raise RuntimeError("Todos os provedores LLM falharam. " + " | ".join(errors))

    # ─── Routing helpers ─────────────────────────────────────────────────────

    def _heuristic_route(self, query: str) -> dict:
        q = query.lower()
        if any(t in q for t in ["recomendar", "recomendação", "oferta", "abordagem", "ação comercial", "o que oferecer", "como abordar"]):
            return {"intent": "recommendation", "rationale": "A pergunta pede sugestão de ação, oferta ou abordagem."}
        if any(t in q for t in ["previsão", "adesões futuras", "próximo mês", "vai aumentar", "tendência", "demanda"]):
            return {"intent": "forecast", "rationale": "A pergunta pede previsão temporal de adesões."}
        if any(t in q for t in ["vai aderir", "probabilidade", "chance", "esse cliente vai aceitar", "perfil do cliente"]):
            return {"intent": "classification", "rationale": "A pergunta pede avaliação da probabilidade de adesão."}
        if any(t in q for t in ["o que fazer", "qual estratégia", "próxima ação", "decisão", "melhor ação"]):
            return {"intent": "action_plan", "rationale": "A pergunta exige combinação de análise e decisão estratégica."}
        return {"intent": "ambiguous", "rationale": "A pergunta não é específica o suficiente."}

    def _llm_route(self, query: str, provider_name: str) -> dict:
        prompt = (
            AGENT_SYSTEM_PROMPT
            + f"\n\nPergunta do usuário: {query}\n"
            + "Responda em JSON estrito."
        )
        content, used_provider = self._invoke_provider(prompt, provider_name)
        parsed = self._safe_json_loads(content)
        parsed["provider"] = used_provider
        return parsed

    # ─── Answer generation helpers ───────────────────────────────────────────

    def _consultive_fallback_answer(
        self, intent: str, query: str, details: dict, requires_review: bool = False
    ) -> str:
        review_note = (
            "Como a confiança está baixa, vale revisão humana antes de uma ação mais agressiva."
            if requires_review else
            "A recomendação pode ser utilizada como base para a próxima ação comercial."
        )

        if intent == "classification":
            cls    = details["classification"]
            nivel  = "alta" if cls["label"] == "alta_probabilidade_adesao" else "baixa"
            acao   = (
                "realizar contato direto com oferta personalizada e foco em conversão"
                if nivel == "alta" else
                "adotar abordagem mais leve, com nutrição e construção de interesse"
            )
            return (
                f"O modelo indica {cls['label']} com probabilidade {cls['probability']:.3f} "
                f"e confiança {cls['confidence']:.3f}. "
                f"Em termos de negócio, isso representa uma chance {nivel} de o cliente aderir à oferta. "
                f"Ação recomendada: {acao}. "
                f"Leitura operacional: {cls['explanation']}. {review_note}"
            )

        if intent == "forecast":
            fc        = details["forecast"]
            tendencia = "crescimento nas adesões" if fc["label"] == "demanda_subindo" else "estabilidade ou queda nas adesões"
            acao      = (
                "intensificar campanhas e preparar maior volume de atendimento"
                if fc["label"] == "demanda_subindo" else
                "otimizar campanhas e evitar aumento desnecessário de investimento"
            )
            return (
                f"O modelo aponta {tendencia}, com confiança {fc['confidence']:.3f}. "
                f"A previsão para o próximo período é de aproximadamente {fc['predicted_next_month']:.1f} adesões. "
                f"Ação recomendada: {acao}. "
                f"Leitura operacional: {fc['explanation']}. "
                + (
                    "Como a confiança está baixa, recomenda-se validar com contexto adicional e análise humana."
                    if requires_review else
                    "Esse resultado pode orientar decisões táticas iniciais."
                )
            )

        if intent == "recommendation":
            rec = details["recommendation"]
            return (
                f"O sistema sugere a seguinte estratégia para o cliente: "
                f"Oferta: {rec['offer']}. "
                f"Ação: {rec['action']}. "
                f"Abordagem: {rec['approach']}. "
                f"A confiança da recomendação é {rec['confidence']:.3f}. "
                f"Leitura operacional: {rec['explanation']}. "
                + (
                    "Como a confiança está baixa, trate a recomendação como hipótese inicial e valide com testes."
                    if requires_review else
                    "A recomendação pode ser utilizada diretamente como guia de ação comercial."
                )
            )

        if intent == "action_plan":
            cls        = details["classification"]
            rec        = details["recommendation"]
            estrategia = (
                "focar em conversão imediata"
                if cls["label"] == "alta_probabilidade_adesao" else
                "priorizar engajamento e construção de interesse"
            )
            return (
                f"Leitura consolidada: probabilidade de adesão = {cls['probability']:.3f} "
                f"(confiança {cls['confidence']:.3f}). "
                f"Estratégia sugerida: {estrategia}. "
                f"Plano de ação: "
                f"1) abordagem: {rec['approach']}; "
                f"2) ação comercial: {rec['action']}; "
                f"3) oferta: {rec['offer']}; "
                f"4) monitorar resposta e ajustar. "
                + (
                    "Como há sinais de baixa confiança, recomenda-se validação humana antes da execução."
                    if requires_review else
                    "Os sinais são consistentes e podem orientar a ação inicial."
                )
            )

        return (
            "Pergunta ambígua. Reescreva especificando se deseja: "
            "probabilidade de adesão, previsão de adesões futuras, recomendação de ação ou plano estratégico."
        )

    def _llm_consult_answer(
        self,
        query: str,
        intent: str,
        details: dict,
        provider_name: str,
        requires_review: bool = False,
    ) -> tuple[str, str]:
        prompt = (
            CONSULTANT_SYSTEM_PROMPT
            + f"\n\nPergunta original do usuário: {query}\n"
            + f"Intent detectada: {intent}\n"
            + f"Resultados estruturados das ferramentas: {json.dumps(details, ensure_ascii=False)}\n"
            + f"Revisão humana necessária? {requires_review}\n"
            + "Produza uma resposta consultiva, explicando os conceitos relevantes e sugerindo ações concretas."
        )
        return self._invoke_provider(prompt, provider_name)

    # ─── Agent entry-point ───────────────────────────────────────────────────

    def multitask_agent(
        self,
        query: str,
        customer_id: int | None = None,
        provider_override: str = "heuristic",
        allow_llm: bool = False,
    ) -> AgentResponse:
        """
        Roteia a pergunta, executa as ferramentas e retorna uma resposta consultiva.

        Parameters
        ----------
        query            : Pergunta em linguagem natural.
        customer_id      : Índice do cliente no DataFrame (necessário para classification / recommendation / action_plan).
        provider_override: Nome do provedor LLM ('heuristic', 'google_api', 'openai', 'ollama').
        allow_llm        : Se True, tenta usar um LLM real para roteamento e resposta.
        """
        route        = None
        llm_error    = None
        provider_used = "heuristic"

        if allow_llm and provider_override != "heuristic":
            try:
                route         = self._llm_route(query, provider_override)
                provider_used = route.get("provider", provider_override)
            except Exception as exc:
                llm_error     = str(exc)
                route         = self._heuristic_route(query)
                provider_used = "heuristic_fallback"
        else:
            route = self._heuristic_route(query)

        intent           = route["intent"]
        details: dict    = {}
        tools_used: list = []
        requires_review  = False

        def _get_answer(intent_: str, details_: dict, req_review_: bool) -> tuple[str, str]:
            """Retorna (answer, provider_usado)."""
            nonlocal llm_error
            if allow_llm and provider_override != "heuristic":
                try:
                    ans, prov = self._llm_consult_answer(query, intent_, details_, provider_override, req_review_)
                    return ans, prov
                except Exception as exc:
                    llm_error = str(exc)
            return self._consultive_fallback_answer(intent_, query, details_, req_review_), "heuristic_fallback"

        # ── Classification ──────────────────────────────────────────────────
        if intent == "classification":
            if customer_id is None:
                return AgentResponse(intent, [], 0.0, "Informe um cliente para executar a classificação.", {}, True, provider_used, llm_error)
            result          = self.normalize_tool_output("classification", self.classify_customer(customer_id))
            tools_used      = ["classification"]
            details         = {"classification": result}
            requires_review = result["confidence"] < 0.5
            answer, prov    = _get_answer(intent, details, requires_review)
            provider_used   = prov
            return AgentResponse(intent, tools_used, result["confidence"], answer, details, requires_review, provider_used, llm_error)

        # ── Forecast ────────────────────────────────────────────────────────
        if intent == "forecast":
            result          = self.normalize_tool_output("forecast", self.forecast_next_month())
            tools_used      = ["forecast"]
            details         = {"forecast": result}
            requires_review = result["confidence"] < 0.5
            answer, prov    = _get_answer(intent, details, requires_review)
            provider_used   = prov
            return AgentResponse(intent, tools_used, result["confidence"], answer, details, requires_review, provider_used, llm_error)

        # ── Recommendation ──────────────────────────────────────────────────
        if intent == "recommendation":
            if customer_id is None:
                return AgentResponse(intent, [], 0.0, "Informe um cliente para executar a recomendação.", {}, True, provider_used, llm_error)
            result          = self.normalize_tool_output("recommendation", self.generate_recommendation(customer_id))
            tools_used      = ["recommendation"]
            details         = {"recommendation": result}
            requires_review = result["confidence"] < 0.5
            answer, prov    = _get_answer(intent, details, requires_review)
            provider_used   = prov
            return AgentResponse(intent, tools_used, result["confidence"], answer, details, requires_review, provider_used, llm_error)

        # ── Action plan ─────────────────────────────────────────────────────
        if intent == "action_plan":
            if customer_id is None:
                return AgentResponse(intent, [], 0.0, "Para um plano de ação, informe o cliente.", {}, True, provider_used, llm_error)
            cls_result   = self.normalize_tool_output("classification", self.classify_customer(customer_id))
            rec_result   = self.normalize_tool_output("recommendation", self.generate_recommendation(customer_id))
            details      = {"classification": cls_result, "recommendation": rec_result}
            tools_used   = ["classification", "recommendation"]
            confidence   = float(np.mean([cls_result["confidence"], rec_result["confidence"]]))
            requires_review = min(cls_result["confidence"], rec_result["confidence"]) < 0.50
            answer, prov = _get_answer(intent, details, requires_review)
            provider_used = prov
            return AgentResponse(intent, tools_used, confidence, answer, details, requires_review, provider_used, llm_error)

        # ── Ambiguous ───────────────────────────────────────────────────────
        return AgentResponse(
            intent="ambiguous",
            tools_used=[],
            confidence=0.0,
            answer=(
                "Pergunta ambígua. Especifique se você deseja: "
                "classificação de cliente, previsão de demanda, recomendação ou plano de ação."
            ),
            details={},
            requires_human_review=True,
            provider=provider_used,
            llm_error=llm_error,
        )
