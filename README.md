# Projeto Final IA - Copiloto de Marketing Bancário

Projeto acadêmico desenvolvido para demonstrar uma aplicação prática de Inteligência Artificial em um contexto de negócio. A proposta é usar dados de marketing bancário para apoiar decisões comerciais com três frentes principais: classificação de adesão, previsão de demanda e recomendação de abordagem.

## Visão geral

O sistema foi pensado como um copiloto inteligente para apoiar ações de marketing e retenção de clientes. A aplicação recebe um cliente selecionado, analisa o perfil e entrega respostas em linguagem natural com apoio de modelos de machine learning e regras de negócio.

O projeto foi estruturado para ser fácil de demonstrar em portfólio, especialmente para quem está buscando a primeira vaga na área de IA, ciência de dados ou machine learning.

## Funcionalidades

- Classificação da probabilidade de um cliente aderir à oferta.
- Previsão do número de adesões no mês seguinte.
- Recomendação de ação comercial, oferta e abordagem.
- Interface interativa em Streamlit para explorar os dados e testar as ferramentas.
- Suporte opcional a provedores de LLM, com modo heurístico local funcionando sem chave de API.

## Tecnologias utilizadas

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Joblib
- UCI Machine Learning Repository
- Integrações LangChain para suporte opcional a LLMs

## Estrutura do projeto

- `cloud_core.py`: núcleo da lógica do sistema, carregamento de dados, treinamento e orquestração do copiloto.
- `cloud_streamlit.py`: interface principal da aplicação.
- `streamlit/app.py`: arquivo auxiliar da pasta da interface.
- `streamlit/models/`: modelos treinados salvos em disco.
- `streamlit/data/`: dataset utilizado no projeto.
- `requirements.txt`: dependências do ambiente.
- `.gitignore`: exclusões de arquivos locais e sensíveis.

## Como executar localmente

1. Crie e ative um ambiente virtual.
2. Instale as dependências:

```bash
pip install -r requirements.txt
```

3. Execute a aplicação:

```bash
streamlit run cloud_streamlit.py
```

## Variáveis de ambiente

O projeto pode funcionar sem chaves externas usando o modo heurístico. Se quiser habilitar provedores de LLM, configure um arquivo `.env` local com as chaves necessárias.

Exemplos de variáveis aceitas:

- `GOOGLE_API_KEY`


## Objetivo acadêmico

Este projeto foi montado para evidenciar competências valorizadas em vagas júnior de IA e dados, como:

- organização de pipeline;
- tratamento e exploração de dados;
- modelagem com machine learning;
- integração entre modelos e interface web;
- comunicação de resultados de forma clara para negócio.

## Observação

O dataset utilizado é o UCI Bank Marketing. O carregamento é feito em tempo de execução, então a primeira inicialização pode demorar um pouco mais.