# Банковский чат-ассистент

Учебный MVP автоматизирует типовые обращения поддержки. Он отвечает по базе знаний, формирует тестовые выписки, ищет операции и считает расходы. Граф уточняет параметры поддерживаемого запроса и журналирует передачу специалисту, когда агент не может решить обращение.

## Что проверять

- [Дизайн-док](docs/ml_system_design_doc.md) и [EDA MultiDoGO](notebooks/multidogo_finance_eda.ipynb) описывают задачу, классы и покрытие.
- [Бейзлайн и эксперименты с пайплайном](docs/finance_models.md) и [отчёт о выборе модели](docs/finance_model_experiments.md) объясняют выбранную архитектуру, качество, задержку и стоимость.
- [Ноутбук LangGraph](notebooks/finance_mvp_rag.ipynb), [схема графа](docs/finance_langgraph.md) и [итоговая валидация](docs/finance_mvp_validation.md#перепроверка-после-исправления-маршрутизации) показывают работу MVP и результаты по всем инструментам.

## Структура репозитория

```text
.
├── data/                       # MultiDoGO и синтетические данные
├── notebooks/                  # EDA, разметка MultiDoGO и MVP на LangGraph
├── scripts/                    # Бейзлайн, валидационные данные и общие функции оценки
├── artifacts/finance_models/   # Зафиксированные настройки, отчёты и ключевые журналы
├── docs/                       # Дизайн-док и методика
└── requirements-agent.txt      # Зависимости демонстрации
```

## Демонстрация

Бейзлайн использует TF‑IDF и логистическую регрессию. [Ноутбук MVP](notebooks/finance_mvp_rag.ipynb) содержит граф LangGraph, нативные вызовы тестовых инструментов GPT‑5.4 mini и RAG по версионной базе знаний. Для MVP задайте `OPENAI_API_KEY` в окружении или в локальном `data/synthetic_finance/.env`.

```powershell
uv run --no-project --python 3.11 --with-requirements requirements-agent.txt python scripts/train_finance_baseline.py
uv run --no-project --python 3.11 --with-requirements requirements-agent.txt --with notebook jupyter notebook notebooks/finance_mvp_rag.ipynb
```

В Jupyter запустите все ячейки. Режим `pilot` по умолчанию показывает 12 синтетических диалогов. Для бенчмарка на 160 целях задайте `FINANCE_EVAL_MODE=benchmark`, для банковских сценариев — `profile_bank`. Режимы используют [единый профиль](artifacts/finance_models/mvp_runtime_profile.json). Команды расширенной проверки приведены в [отчёте валидации](docs/finance_mvp_validation.md#воспроизведение).

Офлайн-проверка запускается без ключа API.

```powershell
uv run --no-project --python 3.11 --with-requirements requirements-agent.txt --with ipykernel python -m unittest discover -s scripts -p 'test_*.py'
uv run --no-project --python 3.11 --with-requirements requirements-agent.txt python scripts/evaluate_finance_models.py
```

Файл обученного бейзлайна `baseline.joblib` и новые журналы `.runs` создаются локально. [Происхождение синтетики](data/synthetic_finance/README.md) · [Источник MultiDoGO](data/multidogo_finance/README.md)
