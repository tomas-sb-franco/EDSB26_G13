README.md — estrutura sugerida

01 — PROJECT OVERVIEW

Descrição do problema, objetivos e contexto de negócio.

02 — PROJECT STRUCTURE

Organização das pastas e descrição dos módulos.

03 — METHODOLOGY

Data preprocessing, feature engineering, feature selection e model development.

04 — INSTALLATION

Requisitos e instalação das dependências.

05 — EXECUTION

Como executar o pipeline e a aplicação Gradio.

06 — MODELS AND RESULTS

Modelos desenvolvidos, métricas e resultados.

07 — TECHNOLOGIES

Python, Pandas, Scikit-learn, Gradio, etc.


# Telco Customer Churn Prediction

## 1. Project Overview

This project aims to develop a machine learning solution
to predict customer churn in the telecommunications
industry.

The main objective is to identify customers who are
more likely to leave the company and provide actionable
insights to support customer retention strategies.

## 2. Project Structure

The project follows a modular architecture, separating
data processing, feature engineering, model development
and evaluation.

```text
project/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── notebooks/
│
├── src/
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── evaluation/
│   └── z_config/
│
├── pipeline/
│
├── app.py
├── main.py
├── requirements.txt
└── README.md
```

## 3. Methodology

The project is organized into the following stages:

1. Data loading and integration
2. Data cleaning and preprocessing
3. Feature engineering
4. Feature selection
5. Model training and validation
6. Model evaluation
7. Customer churn prediction

## 4. Installation

Clone the repository:

```bash
git clone <repository-url>
cd <project-folder>
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment:

Windows:
```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 5. Execution

Run the main pipeline:

```bash
python main.py
```

Launch the Gradio application:

```bash
python app.py
```

## 6. Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Gradio

## 7. Authors

Group 13 - Enterprise Data Science & Analytics
