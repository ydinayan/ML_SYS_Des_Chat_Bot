# Банковский чат-ассистент

Учебный MVP автоматизирует типовые обращения поддержки. Он отвечает по базе знаний, формирует тестовые выписки, ищет операции и считает расходы. Граф уточняет параметры поддерживаемого запроса и журналирует передачу специалисту, когда агент не может решить обращение.

## Что проверять

- [Дизайн-док](docs/ml_system_design_doc.md) и [EDA MultiDoGO](notebooks/multidogo_finance_eda.ipynb) описывают задачу, классы и покрытие.
- [Бейзлайн и эксперименты с пайплайном](docs/finance_models.md) и [отчёт о выборе модели](docs/finance_model_experiments.md) объясняют выбранную архитектуру, качество, задержку и стоимость.
- [Ноутбук LangGraph](notebooks/finance_mvp_rag.ipynb), [схема графа](docs/finance_langgraph.md) и [итоговая валидация](docs/finance_mvp_validation.md#перепроверка-после-исправления-маршрутизации) показывают работу MVP и результаты по всем инструментам.
- [HTTP-сервис](#локальный-инференс), [внедрение](docs/ml_system_design_doc.md#4-внедрение) и [отчёт нагрузочного теста](artifacts/finance_models/inference_load_917.json) позволяют воспроизвести проверку через API.

## Структура репозитория

```text
.
├── data/                       # MultiDoGO и синтетические данные
├── notebooks/                  # EDA, разметка MultiDoGO и MVP на LangGraph
├── scripts/                    # Бейзлайн, валидационные данные и общие функции оценки
├── artifacts/finance_models/   # Зафиксированные настройки, отчёты и ключевые журналы
├── docs/                       # Дизайн-док и методика
├── requirements-agent.txt      # Зависимости демонстрации
└── requirements-inference.txt  # Те же зависимости плюс HTTP-сервис и тесты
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
uv run --no-project --python 3.11 --with-requirements requirements-inference.txt python -m unittest discover -s scripts -p 'test_*.py'
uv run --no-project --python 3.11 --with-requirements requirements-agent.txt python scripts/evaluate_finance_models.py
```

Файл обученного бейзлайна `baseline.joblib` и новые журналы `.runs` создаются локально. [Происхождение синтетики](data/synthetic_finance/README.md) · [Источник MultiDoGO](data/multidogo_finance/README.md)

## Локальный инференс

Запускайте из корня проекта в PowerShell. Для локального режима ключ не нужен. При первом разрешении зависимостей uv может потребоваться интернет. Запуск ноутбука для локального режима не нужен.

**Терминал 1.** Обучите модель и запустите тесты. Готовая модель в `.runs` используется повторно. Чтобы обучить новую копию, выберите свободное имя в `FINANCE_BASELINE_PATH`.

```powershell
$env:FINANCE_BACKEND = "baseline"
$env:FINANCE_BASELINE_PATH = "artifacts/finance_models/.runs/http-baseline.joblib"
if (!(Test-Path -LiteralPath $env:FINANCE_BASELINE_PATH -PathType Leaf)) {
    uv run --no-project --python 3.11 --with-requirements requirements-inference.txt python scripts/train_finance_baseline.py --model-path $env:FINANCE_BASELINE_PATH
    if ($LASTEXITCODE -ne 0) { throw "Model training failed" }
}
uv run --no-project --python 3.11 --with-requirements requirements-inference.txt python -m unittest discover -s scripts -p 'test_*.py'
if ($LASTEXITCODE -ne 0) { throw "Tests failed" }
```

В том же терминале запустите сервер. Для нагрузочной проверки выключены логи доступа. Чтобы видеть технические записи с ID и временем этапов, уберите `--log-level warning`.

```powershell
uv run --no-project --python 3.11 --with-requirements requirements-inference.txt python -m uvicorn finance_api:app --app-dir scripts --host 127.0.0.1 --port 8000 --log-level warning --no-access-log
```

**Терминал 2.** Откройте [Swagger UI](http://127.0.0.1:8000/docs) или выполните блок ниже. Он проверяет готовность, уточнение категории, сумму расходов без возврата, версию статьи, отказ до чтения чужого счёта и ответ 422 на попытку задать права.

```powershell
$url = "http://127.0.0.1:8000"
$health = Invoke-RestMethod "$url/health"
if ($health.backend -ne "baseline" -or $health.status -ne "ready") { throw "Check backend" }
function Invoke-FinancePrediction($body) {
    Invoke-RestMethod "$url/predict" -Method Post -ContentType "application/json" -Body ($body | ConvertTo-Json)
}
$body = @{ message = "How much did I spend from household checking from October 1, 2026 to October 15, 2026?" }
$first = Invoke-FinancePrediction $body
$first | ConvertTo-Json -Depth 5
if ($first.action -ne "clarify" -or $first.missing[0] -ne "filter") { throw "Expected a category question" }
$body.clarification = "Books."
$second = Invoke-FinancePrediction $body
$second | ConvertTo-Json -Depth 5
if ($second.action -ne "report_result" -or $second.text -notlike "*USD 32.50*") { throw "Check category parsing" }
$kb = Invoke-FinancePrediction @{ message = "Where can I see the virtual card for my everyday debit card on 2026-03-31?" }
if ($kb.citations[0] -ne "kb-virtual-card-v1") { throw "Check historical article" }
$denied = Invoke-FinancePrediction @{ message = "Get me a statement for travel savings from 2026-10-01 to 2026-10-15." }
if ($denied.reason -ne "access_denied" -or $denied.tools.Count -ne 0) { throw "Check account access" }
try {
    Invoke-FinancePrediction @{ message = "test"; authorized = $true }
    throw "Accepted an unauthorized field"
} catch {
    if ($_.Exception.Response.StatusCode.value__ -ne 422) { throw }
}
```

В демо один счёт `household checking` и четыре операции за октябрь 2026 года. Сценарии англоязычные. Для поиска продавца можно отправить `Please find my payments from household checking from 2026-10-01 to 2026-10-15.` и затем тот же запрос с `"clarification":"Tansy Books."`. Ожидаются три операции. Доступен один раунд уточнения, сервер не хранит диалог между запросами.

**Режим агента.** Чтобы запустить граф из ноутбука, задайте `$env:FINANCE_BACKEND = "agent"` и повторите команду Uvicorn. Нужен `OPENAI_API_KEY` из окружения или `data/synthetic_finance/.env`. В этом режиме при старте строится индекс, а при обработке запросов текст и контекст передаются во внешний API. Вызовы платные. Используйте только синтетические данные. Для возврата к локальной модели перезапустите сервер с `baseline`.

### Нагрузочная проверка

Во втором терминале выполните две серии. На каждой ступени генератор проверяет 40 прогревочных и 5 000 измеряемых ответов. Сервер и клиент должны работать на одной машине в отдельных процессах. На время замеров остановите параллельные тесты и обучение.

```powershell
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
foreach ($seed in 917, 918) {
    $out = "artifacts/finance_models/.runs/hw4-load-$stamp-$seed.json"
    uv run --no-project --python 3.11 --with-requirements requirements-inference.txt python scripts/load_test_finance.py --requests 5000 --seed $seed --output $out
    if ($LASTEXITCODE -ne 0) { throw "Load test failed for seed $seed" }
    (Get-Content -LiteralPath $out -Raw | ConvertFrom-Json).results | Format-Table clients, requests, success_rps, p95_ms, technical_errors, mismatches
}
```

Дополнительные проверки без ключа запускаются отдельно. Первая команда сверяет модель из `FINANCE_BASELINE_PATH` с офлайн-оценкой, её запускайте из терминала с переменными первого блока. Вторая сама поднимает тестовый HTTP-сервер на порту 18746 и проверяет граф с имитацией провайдера около 20 минут. Для короткой проверки добавьте `--seconds 10`. Результаты сохраняются в `.runs/http_parity.json` и `.runs/graph_schedule.json` внутри `artifacts/finance_models`.

```powershell
uv run --no-project --python 3.11 --with-requirements requirements-inference.txt python scripts/check_finance_inference.py
uv run --no-project --python 3.11 --with-requirements requirements-inference.txt python scripts/load_test_graph.py
```

По умолчанию `load_test_graph.py` последовательно проверяет 0,5, 1, 2 и 5 запросов/с по пять минут. В опубликованном эксперименте два процесса работали одновременно в отдельных копиях проекта. Для такого запуска добавьте к команде в одной копии `--rates 0.5 1 --port 18747`, в другой — `--rates 2 5 --port 18746`. Каждый процесс пишет свой `.runs/graph_schedule.json`. Повторный запуск в той же копии перезапишет этот файл.

Для отдельной платной проверки запустите сервер в режиме `agent` с теми же флагами журналирования. Команда ниже отправляет ровно 10 синтетических запросов к сервису с двумя параллельными клиентами. Одному запросу могут соответствовать несколько обращений к провайдеру. Без `--agent` генератор откажется нагружать этот режим.

```powershell
uv run --no-project --python 3.11 --with-requirements requirements-inference.txt python scripts/load_test_finance.py --agent --output artifacts/finance_models/.runs/agent_report.json
```

В [разделе 4.4](docs/ml_system_design_doc.md#44-нагрузочное-тестирование) приведены методика, графики и отчёты для локального режима, графа с имитацией провайдера и агента с настоящей моделью.
