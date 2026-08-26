# AI Capstone Project - Bank Marketing Copilot

An academic project developed to demonstrate a practical application of Artificial Intelligence in a business context. The goal is to leverage bank marketing data to support commercial decision-making across three primary pillars: conversion/subscription classification, demand forecasting, and approach recommendation.

## Overview

The system was designed as an intelligent copilot to support marketing campaigns and customer retention strategies. The application takes a selected client, analyzes their profile, and delivers natural language insights backed by machine learning models and business logic rules.

This project was structured for easy portfolio presentation, especially for candidates pursuing their first role in AI, Data Science, or Machine Learning.

## Features

- **Conversion Probability Classification:** Predicts the likelihood of a client subscribing to the offer.
- **Demand Forecasting:** Forecasts the total number of subscriptions for the following month.
- **Smart Recommendations:** Suggests tailored commercial actions, offers, and communication approaches.
- **Interactive Web Interface:** Streamlit-powered UI to explore data and interactively test pipeline tools.
- **Flexible LLM Support:** Optional integration with LLM providers, alongside a built-in local heuristic mode that runs seamlessly without any API keys.

## Tech Stack

- **Core:** Python
- **Frontend / UI:** Streamlit
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, XGBoost, Joblib
- **Data Source:** UCI Machine Learning Repository
- **LLM Integrations:** LangChain (for optional LLM provider support)

## Project Structure

- `cloud_core.py`: Core system logic, data ingestion, model training, and copilot orchestration.
- `cloud_streamlit.py`: Main application entry point for the Streamlit interface.
- `streamlit/app.py`: Auxiliary application script for the interface module.
- `streamlit/models/`: Serialized pre-trained models stored on disk.
- `streamlit/data/`: Local dataset files used across the project.
- `requirements.txt`: Environment dependencies and packages.
- `.gitignore`: Rules for ignoring sensitive and local runtime files.

## Getting Started Locally

1. Create and activate a Python virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
