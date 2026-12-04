# Сервис: план устройства

План для задач эпика docs-rentgen-zap (zap.6–zap.17). Это договор: методы, состояния, переменные и раскладку файлов задачи берут отсюда. Решения приняты с пользователем 2026-12-04. Схема — в [ARCHITECTURE.md](ARCHITECTURE.md), раздел «Будущее».

## Что получится

Любой проект или ИИ-агент отправляет файлы по HTTP или через MCP, получает номер задания и потом забирает zip с тем же набором, что команда `docs-rentgen` кладёт в выходную папку. Ставится на одну машину с видеокартой: заполнил `.env`, запустил `docker compose up -d`. Разнесение по машинам не описываем и не поддерживаем.

## Решения

| Вопрос | Решение | Почему |
|---|---|---|
| Из чего состоит | Два контейнера: **сервис** (API, очередь на SQLite, обработчик с RapidOCR и MinerU, дашборд, MCP) и **Ollama** | Redis и S3 не нужны: одно задание за раз, файлы — на томе Docker |
| Где MinerU | В контейнере сервиса; обработчик запускает `mineru-kit parse` процессом на задание, как сегодня (`core.py:138`) | Отдельному контейнеру нужна своя обёртка по HTTP или доступ к Docker изнутри |
| Время запуска MinerU | Процесс на задание: около минуты на запуск и загрузку моделей (1 стр. — 61 с, 10 стр. — 68 с) | Просто, карта свободна сразу после разбора. Файлы одного задания платят эту минуту один раз |
| Свой HTTP-сервер MinerU 4.3 | Есть: `mineru-api` (он же `mineru-kit api-server`) — свои ключи, очередь, срок хранения, `--preload-models`; `mineru-kit parse --remote-url` шлёт в него. Проверено по `--help` на сервере, сам сервер не запускали. **Сейчас не берём** | Держит модели в памяти карты постоянно: выгрузки по простою в его настройках нет, а карты общие. Очередь и ключи у нас свои |
| Если минута на запуск станет мешать | Второй путь: обработчик поднимает `mineru-api` на 127.0.0.1 на свободной карте, шлёт файлы через `mineru-kit parse --remote-url` и останавливает процесс после N минут простоя | Быстро при потоке заданий, но нужен свой таймер простоя. Отдельная задача, когда замеры приёмки (zap.16) покажут нужду |
| Чем читать сомнительные блоки | PaddleOCR-VL через Ollama, сборка `hf.co/PaddlePaddle/PaddleOCR-VL-1.6-GGUF`; vLLM из сервиса уходит | Модель для Ollama есть; читает не хуже vLLM, поднимается за 16,5 с против 49 с, карту освобождает по `keep_alive` ([OLLAMA-CHECK.md](OLLAMA-CHECK.md)) |
| Чем поднимать HTTP | Starlette и uvicorn, необязательной группой `service` в `pyproject.toml` | Их всё равно приносит пакет MCP. Команда `docs-rentgen` остаётся на трёх пакетах |
| Судьба SSH-пути | Живёт до приёмки (zap.16) — на нём сверяем результаты. Потом удаляется целиком: `run`, `ssh`, `remote_*`, `pick_gpu`, `vlocr.py`, `RENTGEN_HOST` (zap.9). Команда `docs-rentgen` получает режим `--server` | Два пути к одному серверу — двойная поддержка |
| Перезапуск посреди задания | Задание «в работе» без живого обработчика один раз возвращается в очередь, второй раз — «ошибка» | Обновление сервиса не теряет задания, а файл, который роняет сервис, не крутится по кругу |
| Кто что видит | API и MCP: клиент видит только свои задания. Дашборд: все задания, любой действующий ключ; у него свои ссылки на zip и `review.md` (раздел «Дашборд») | Одна установка — один владелец, ключи — его проекты и агенты. Посторонним ключи не выдавать |

## HTTP API

Ключ — в заголовке `Authorization: Bearer <ключ>`. Ответы — JSON, ошибка всегда `{"error": "<код>", "message": "<по-русски>"}`. Время — UTC, ISO 8601.

**POST /jobs** — отправить файлы. `multipart/form-data`: одно или несколько полей `file`; `tier` — `basic`, `standard`, `advanced` (по умолчанию); `text_ocr` — `paddle-vl` (по умолчанию) или `rapidocr`.

```text
curl -H "Authorization: Bearer $RENTGEN_KEY" -F file=@скан.pdf -F file=@смета.xlsx http://gpu-host:8080/jobs
202 {"id": "5f0c9a2e7b1d4c3e8a6f2b9d0e1c7a54", "state": "queued", "position": 1}
```

Проверки до постановки в очередь: расширение из `SOURCES`; имя — только имя, без `/`, `\`, `..` и управляющих знаков; имена различаются без расширения (папки в zip названы по ним); размер и число файлов — по мере приёма, а не после. Номер задания — 32 случайных шестнадцатеричных знака.

**GET /jobs/{id}** — состояние: `curl -H "Authorization: Bearer $RENTGEN_KEY" http://gpu-host:8080/jobs/5f0c…7a54`.

```text
200 {"id": "5f0c…7a54", "state": "done", "position": null,
     "created": "2026-12-04T15:00:02Z", "started": "2026-12-04T15:00:05Z", "finished": "2026-12-04T15:02:03Z",
     "tier": "advanced", "text_ocr": "paddle-vl",
     "files": [{"name": "скан.pdf", "pages": 12, "blocks": 340, "doubts": 7}],
     "steps": {"wait_s": 3, "mineru_s": 68, "blocks_s": 41, "merge_s": 9},
     "error": null, "result_until": "2026-12-05T15:02:03Z"}
```

**GET /jobs/{id}/result** — zip потоком, `application/zip`: `curl -H "Authorization: Bearer $RENTGEN_KEY" -o result.zip http://gpu-host:8080/jobs/5f0c…7a54/result`. Внутри по папке на файл, по имени без расширения: `document.md`, `review.md`, `report.json`, `blocks.jsonl`, `mineru.zip`, `images/`. Не готово — 409, удалено — 410.

**DELETE /jobs/{id}** — удалить файлы задания: `curl -X DELETE -H "Authorization: Bearer $RENTGEN_KEY" http://gpu-host:8080/jobs/5f0c…7a54` → `200 {"id": "5f0c…7a54", "state": "deleted"}`. Из «в очереди», «готово» и «ошибка»; «в работе» — 409.

**GET /health** — без ключа, для проверки готовности в Compose: `200 {"status": "ok", "vl": "ok"}`; `vl` — `ok`, `loading` (модель загружается в Ollama) или `unreachable`. Без PaddleOCR-VL задания идут на RapidOCR.

| Код | Когда | `error` |
|---|---|---|
| 400 | чужое расширение, плохое имя, одинаковые имена, нет файлов, неверный `tier` | `bad_request` |
| 401 | нет ключа или ключ неверный | `unauthorized` |
| 404 | нет такого задания или оно чужое: API отдаёт клиенту только его задания | `not_found` |
| 409 | результат ещё не готов; удалить задание «в работе» | `not_ready`, `running` |
| 410 | результат удалён по сроку или клиентом | `gone` |
| 413 | файл больше `RENTGEN_MAX_FILE_MB` или файлов больше `RENTGEN_MAX_FILES` | `too_big` |
| 503 | в очереди уже `RENTGEN_MAX_QUEUE` заданий | `queue_full` |

## Состояния задания

```text
 POST ─► queued ──► running ──► done ───┐
           │          │  ▲              ├─► deleted ──► запись стёрта
           │          │  └ перезапуск,  │   (DELETE      через RENTGEN_HISTORY_DAYS
           │          │    1-я попытка  │    или срок)
           │          └───► failed ─────┘
           ├── нет карты RENTGEN_GPU_WAIT ─► failed
           └── DELETE ────────────────────► deleted
```

| Состояние | Что значит | Выход |
|---|---|---|
| `queued` — в очереди | Принято, ждёт обработчик или свободную карту | `running` — обработчик взял; `failed` — свободной карты нет дольше `RENTGEN_GPU_WAIT`, код `no_free_gpu`; `deleted` — DELETE |
| `running` — в работе | Идёт разбор | `done`; `failed` — ошибка разбора, `RENTGEN_JOB_TIMEOUT`, второй перезапуск; `queued` — первый перезапуск |
| `done` — готово | Zip лежит до `result_until` | `deleted` — DELETE или срок `RENTGEN_RESULT_HOURS` |
| `failed` — ошибка | Причина в `error`, без текста документа | `deleted` — DELETE или тот же срок |
| `deleted` — удалено | Файлов нет, запись видна на дашборде | Запись стирается через `RENTGEN_HISTORY_DAYS` |

## Обработчик

- Один обработчик, одно задание за раз. Перед каждым заданием — свободная карта по `nvidia-smi` (не меньше `RENTGEN_MIN_FREE_MIB` из `RENTGEN_GPUS`). Свободной нет — задание ждёт в очереди, проверка каждые 30 с. Ожидание считается с первой проверки карты для этого задания; дольше `RENTGEN_GPU_WAIT` — задание `failed` с кодом `no_free_gpu`.
- Шаги: MinerU процессом на выбранной карте (`CUDA_VISIBLE_DEVICES`, те же флаги, что `core.py:138`) → вырезки и RapidOCR → PaddleOCR-VL через Ollama → сборка → zip.
- Ollama сама выбирает карту и на сервере общая с другими работами. Запросы — `/api/chat`, подсказка `OCR:`, температура 0, `keep_alive` из переменной, `num_ctx` 4096, 8 потоков. Сбой или таймаут — остаётся текст RapidOCR и `WARNING`, задание не падает.
- Файлы на диске — `/data/jobs/<id>/in/f0.pdf`, `f1.xlsx`: ASCII-имена, как в `remote_parse`. Настоящее имя — только в базе и в результате, поэтому в логи `WARNING` из `core.py` попадают `f0.pdf`, а не имя заказчика.
- Исходные файлы удаляются сразу после разбора — и при успехе, и при ошибке. Zip пишется во временный файл и переименовывается.
- Модели `RENTGEN_VL_MODEL` нет в Ollama — её загружает `engines.py` (zap.13) через `/api/pull` в фоне при запуске сервиса; пока грузит, `/health` отвечает `vl: loading`. Compose (zap.7) модель не загружает, он только ждёт ответа `/health`.

## MCP

Сервер MCP по HTTP (способ связи Streamable HTTP из стандарта MCP) — `/mcp` в том же контейнере, ключи те же и в том же заголовке. Инструменты:

| Инструмент | Вход | Выход |
|---|---|---|
| `submit_document` | `url` или `content_base64` + `filename`; `tier` | `{"id": "…", "state": "queued"}` |
| `job_status` | `id` | то же, что GET /jobs/{id} |
| `read_document` | `id`, `file` (если файлов несколько), `from_page`, `to_page` (не больше 10 страниц) | текст `document.md` по меткам страниц |
| `read_review` | `id`, `file` (если файлов несколько), `from_page`, `to_page` (не больше 10 страниц) | текст `review.md` по меткам страниц |

Предел — `RENTGEN_MCP_MAX_MB` и для ссылки, и для файла в запросе; больше — через POST /jobs. Ссылка — только `http`/`https`. Каждый адрес, в который разрешилось имя, должен быть публичным (`ipaddress`: `is_global`, не `is_multicast`, не `is_reserved`; IPv4 и IPv6, включая IPv4, отображённые в IPv6). Соединение идёт именно с проверенным адресом, имя заново не разбирается. Каждое перенаправление проверяется так же, не больше 5. Таймаут 60 с; предел размера — по мере приёма.

## Дашборд

`GET /dashboard` — одна страница без загрузок из интернета: задания в очереди, в работе, завершённые; время по шагам, страницы, доля сомнений (`doubts / blocks`), ссылки на zip и `review.md`, пока результат не удалён: `GET /dashboard/jobs/{id}/result` (zip) и `GET /dashboard/jobs/{id}/review` (`review.md`), их отдаёт `dashboard.py`, а не API. Ссылки пускают по любому действующему ключу, как и сама страница. Браузер спрашивает пароль (HTTP Basic): пароль — ключ, имя любое. `RENTGEN_DASHBOARD_OPEN=1` открывает страницу без ключа, но эти две ссылки всё равно требуют ключ. Всё, что пришло от клиента (имя файла, причина ошибки), выводится экранированным. Текста документов на странице нет.

## Переменные

| Переменная | По умолчанию | Что |
|---|---|---|
| `RENTGEN_KEYS` | нет — без неё сервис не стартует | `имя=ключ,имя=ключ`: у каждого клиента свой ключ; в логах и базе — только имя |
| `RENTGEN_DASHBOARD_OPEN` | `0` | `1` — дашборд без ключа |
| `RENTGEN_PORT` | `8080` | порт API на машине (только в Compose) |
| `RENTGEN_OLLAMA_URL` | `http://ollama:11434` | Ollama из профиля; своя служба на машине — `http://host.docker.internal:11434` |
| `RENTGEN_VL_MODEL` | `hf.co/PaddlePaddle/PaddleOCR-VL-1.6-GGUF` | модель в Ollama |
| `RENTGEN_VL_KEEP_ALIVE` | `60s` | сколько модель держится в карте после последнего блока |
| `RENTGEN_GPUS` | `all` | какие карты можно брать: `all` или `0,2` |
| `RENTGEN_MIN_FREE_MIB` | `8000` | сколько свободной памяти нужно MinerU на карте |
| `RENTGEN_JOB_TIMEOUT` | `3600` | секунд на задание в работе, потом `failed` |
| `RENTGEN_GPU_WAIT` | `21600` (6 часов) | секунд ожидания свободной карты, потом `failed` с кодом `no_free_gpu` |
| `RENTGEN_MAX_FILE_MB` / `RENTGEN_MAX_FILES` | `200` / `20` | пределы POST /jobs |
| `RENTGEN_MAX_QUEUE` | `50` | заданий в очереди, дальше 503 |
| `RENTGEN_MCP_MAX_MB` | `20` | предел файла через MCP |
| `RENTGEN_RESULT_HOURS` | `24` | срок хранения результата |
| `RENTGEN_HISTORY_DAYS` | `30` | срок записи удалённого задания |
| `RENTGEN_DATA` | `/data` в контейнере | база `jobs.sqlite` и папки заданий (том) |
| `RENTGEN_MODELS` | `/models/rapidocr` в контейнере | модели RapidOCR (том), как в команде |

Это переменные сервиса. Клиентская команда `docs-rentgen` в режиме `--server <адрес сервиса>` берёт ключ из `RENTGEN_KEY` (zap.9); адрес — только аргумент `--server`.

Все переменные сервиса читает `service/__main__.py` и передаёт модулям; модули сами окружение не читают — так их проще проверять.

## Docker Compose

```text
docker-compose.yml
  rentgen   образ из Dockerfile; видеокарты через nvidia-container-toolkit; порт ${RENTGEN_PORT}:8080;
            тома rentgen-data:/data, rentgen-models:/models; env_file .env;
            host.docker.internal → host-gateway; restart: unless-stopped; проверка готовности GET /health (модель в Ollama Compose не загружает)
  ollama    профиль ollama; ollama/ollama закреплённой версии; видеокарты; том ollama-models;
            портов наружу нет; restart: unless-stopped
```

- Своей Ollama на машине нет: `docker compose --profile ollama up -d`, `RENTGEN_OLLAMA_URL` не задавать.
- Ollama уже стоит службой (наш сервер): `docker compose up -d`, `RENTGEN_OLLAMA_URL=http://host.docker.internal:11434`. Служба должна слушать не только 127.0.0.1.
- Образ (`Dockerfile`): база CUDA runtime без `nvcc`, MinerU 4.3.0 и пакет с группой `service` закреплёнными версиями, `MINERU_TELEMETRY_DISABLED=1`. Под драйвер 535 (CUDA 12.2): на сервере MinerU уже работает с torch 2.13 под CUDA 12.9 — сборки torch под CUDA 12.x подходят. Модели MinerU (около 4 ГБ) и RapidOCR — в томе, не в образе: первый запуск скачивает их сам, ход виден в `docker compose logs`.
- Требования к машине: драйвер NVIDIA от 535, nvidia-container-toolkit, Docker Compose v2, карта с 8 ГБ свободной памяти. На нашем сервере учётной записи нужна группа `docker` — ждёт владельца сервера.

## Логи

Одна строка JSON на событие в stdout (`docker compose logs`): `event`, `job`, `client` (имя, не ключ), `state`, `duration_ms`, `pages`, код ошибки. HTTP: метод, путь без параметров, код, `duration_ms`, номер запроса (заголовок `X-Request-Id` в ответе). Никогда: ключи, имена файлов, текст документов и блоков.

Строки JSON пишет только сервис. Печать из `core.py` (прогресс, `WARNING:`) остаётся обычным текстом в том же stdout, её не перехватывают и не переписывают; в ней только ASCII-имена вроде `f0.pdf`, поэтому ключей и настоящих имён в ней нет.

## Раскладка файлов

Одна задача — свои файлы. Тесты — по файлу на модуль; это отступление от «все тесты в `test_core.py`», чтобы задачи шли одновременно. Тесты сервиса пропускаются (`skipUnless`), если группа `service` не установлена.

| Файл | Что внутри | Задача |
|---|---|---|
| `src/docs_rentgen/core.py`, `tests/test_core.py` | функция разбора без argparse и SSH: вход — пары (путь, настоящее имя), вызовы «MinerU: файлы → zip» и «вырезки → текст»; выход — отчёты по файлам и время шагов. `main` зовёт её с SSH-вызовами. `clean_vl` снимает `$…$` | zap.12 |
| `service/__init__.py`, `service/engines.py`, `tests/test_engines.py` | свободная карта, MinerU процессом, чтение блоков через Ollama, загрузка модели в Ollama | zap.13 |
| `Dockerfile`, `.dockerignore` | образ | zap.14 |
| `service/jobs.py`, `tests/test_jobs.py` | база SQLite, состояния и переходы, обработчик; всё чтение и удаление заданий для остальных модулей (отправить, получить, список, удалить, стереть запись) | zap.15 |
| `service/api.py`, `service/__main__.py`, `pyproject.toml`, `tests/test_api.py` | методы HTTP, проверка ключа одной функцией (Bearer и Basic) для API, дашборда и MCP; `__main__.py` читает переменные, создаёт `jobs`, запускает обработчик (поток) и фоновую загрузку модели (`engines`), вызывает `start()` у `retention`, собирает приложение из `routes()` модулей `api`, `dashboard`, `mcp` | zap.6 |
| `service/retention.py`, `tests/test_retention.py` | уборка по сроку раз в час и хвостов при запуске; решает «когда», удаляет через `jobs.py` | zap.8 |
| `service/dashboard.py`, `tests/test_dashboard.py` | страница и свои ссылки `/dashboard/jobs/{id}/result` и `/review` (любой действующий ключ, и при `RENTGEN_DASHBOARD_OPEN=1` тоже) | zap.10 |
| `service/mcp.py`, `tests/test_mcp.py` | сервер MCP | zap.11 |
| `docker-compose.yml`, `.env.example` | установка | zap.7 |
| без файлов | приёмка: замеры и сверка с SSH-путём | zap.16 |
| `src/docs_rentgen/core.py`, `tests/test_core.py`, `src/docs_rentgen/vlocr.py` (удаление) | удаление SSH-пути и `RENTGEN_HOST`, режим `--server`; идёт после zap.16 | zap.9 |
| README, документы, правила | инструкция | zap.17 |

Чтобы zap.8, zap.10 и zap.11 не правили `__main__.py`, zap.6 кладёт в `retention.py`, `dashboard.py` и `mcp.py` заготовки по 2–3 строки (`routes(settings, jobs)` даёт пустой список, `start(settings, jobs)` ничего не делает). Следующие задачи заменяют свою заготовку целиком, `__main__.py` не трогают.
