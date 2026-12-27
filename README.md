# Система прогнозирования риска выгорания сотрудников

[Interactive study](https://danlikendy.github.io/burnoutscan-project/) · An aggregate sensitivity exercise for a workplace analytics prototype. No individual profiles are shown.

This example cannot establish an employee’s health or performance. Do not use the prototype for personnel decisions. Use synthetic inputs only.

Прогнозирование риска выгорания сотрудников на основе метрик электронной почты и корпоративной переписки

[Ссылка на текст статьи](https://esj.today/PDF/04FAVN325.pdf)

## Возможности

- Оценка риска выгорания по поведенческим паттернам
- Визуализация Топ 25 сотрудников с высоким риском
- API для интеграции с внутренними системами
- Использование ML-модели (RandomForest / XGBoost)

## Стек технологий

- **Python 3.9+**
- `FastAPI`, `Streamlit`, `pandas`, `xgboost`, `scikit-learn`, `matplotlib`

## Структура проекта

```
BurnoutScan/
│
├── apps/                   
│   ├── streamlit_app.py           ← одиночный прогноз
│   └── bulk_prediction_app.py     ← массовый прогноз
│
├── api/
│   └── main.py             ← FastAPI backend
│
├── models/
│   └── rf_balanced_model.pkl  ← обученная модель
│
├── data/
│   ├── feats.csv               ← признаки по сотрудникам
│   └── burnout_predictions.csv ← результат массового прогноза
│
├── requirements.txt
├── README.md
└── .bat
```

## Описание

- `main.py`: сервер с эндпоинтами `/predict` и `/bulk_predict`
- `streamlit_app.py`: UI для прогноза по одному сотруднику
- `bulk_prediction_app.py`: массовый прогноз с графиком и выгрузкой
- `feats.csv`: агрегированные поведенческие фичи

## Установка

```bash
git clone https://github.com/danlikendy/burnoutscan-project.git
cd burnoutscan-project
pip install -r requirements.txt
```

## Запуск

### 1. FastAPI (backend)
```bash
cd api
export BURNOUTSCAN_MODEL="/absolute/path/to/trusted-model.pkl"
uvicorn main:app --reload
```

### 2. Streamlit (одиночный прогноз)
```bash
cd apps
streamlit run streamlit_app.py
```

### 3. Streamlit (массовый прогноз)
```bash
cd apps
streamlit run bulk_prediction_app.py
```

## Ограничения и приватность

- Запускайте API и Streamlit в изолированной локальной среде
- Не загружайте рабочую переписку или идентификаторы сотрудников
- Возможность удалить все результаты и модели

## Автор

Цыганцов Артём Сергеевич — [danlikendy](https://github.com/danlikendy)

## Inference contract

Use Python 3.10+ and Pydantic 2. Set `BURNOUTSCAN_MODEL` to a trusted, locally trained
joblib artifact with binary labels 0 and 1. Loading pickle files can execute
code. The API starts without weights and returns HTTP 503 until configured.
Restart the server after changing weights. Invalid features return HTTP 422.
Scores use a 0–1 scale. Bulk requests accept 1–1000 rows.
These scores are for research only.

Install pytest and httpx alongside the application dependencies and run
`python -m pytest tests/test_api.py` from the repository root. Tests use a stub.
