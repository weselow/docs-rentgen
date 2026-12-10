# Соглашения проекта

## Стек
- Python >= 3.11 (`from __future__ import annotations` в каждом модуле)
- Сборка: hatchling >= 1.26; установка и venv — `uv`
- Зависимости команды (точные версии в `pyproject.toml`): pymupdf==1.28.2 (импорт `import pymupdf as fitz`), rapidocr==3.10.0, onnxruntime==1.31.0, xlrd==2.0.2 (сверка чисел XLS; у XLS сверяются числа, в том числе сохранённые результаты формул, сами формулы — нет)
- Зависимости сервиса — необязательная группа `service`: starlette, uvicorn, python-multipart, mcp, httpx (httpx нужен тестам), ezdxf==1.4.5 (чертежи DXF, `drawing.py`). Команде они не нужны
- Остальное — стандартная библиотека (argparse, zipfile, xml.etree, urllib, sqlite3, subprocess)
- Внешнее: сервис docs-rentgen (Docker Compose на машине с видеокартой: MinerU 4.3, RapidOCR, PaddleOCR-VL через Ollama). Адрес — только аргумент `--server`, ключ клиента — переменная `RENTGEN_KEY`; по умолчанию их нет
- Точки входа: `docs-rentgen = docs_rentgen.core:main`, также `python -m docs_rentgen`; сервис — `python -m docs_rentgen.service` (образ из `Dockerfile`, запуск — `docker-compose.yml`)

## Архитектура
- Небольшой CLI-конвейер и сервис вокруг него, без слоёв и DI: функции и несколько классов в одном модуле.
- Команда: `main` (argparse) → `serve` (`Client`: POST /jobs, `wait_job`, `unpack` zip в выходную папку) или `local` (`--mineru-zip`, только RapidOCR). Обе идут через `rentgen` → `convert` → `Merger` / `OfficeMerger` склеивают разметку MinerU с локальным OCR → Markdown постранично + список сомнений (`review_md`).
- Сервис (`service/`): `api.py` (методы HTTP, ключи), `jobs.py` (база SQLite, состояния, обработчик), `engines.py` (свободная карта, MinerU процессом, чтение блоков через Ollama), `dashboard.py`, `mcp.py`, `retention.py` (уборка по сроку), `__main__.py` (читает переменные `RENTGEN_*`, собирает приложение). Договор — `docs/SERVICE.md`. Один процесс на папку данных, одно задание за раз.
- Неуверенные блоки скана → `read_blocks` → PaddleOCR-VL через `engines.OllamaVL`; при сбое остаётся текст RapidOCR.
- Ошибки: `ServiceError` в клиенте (сервис отказал, ключ не принят, задание с ошибкой; `Unavailable` — сервис не ответил, опрос состояния повторяется); `OfficeFileError(ValueError)` / `OfficeTooBig` для битых и слишком больших офисных файлов. Сбой проверки не роняет конвертацию: `print("WARNING: ...", file=sys.stderr)` и строка в списке сомнений.
- Логирования через `logging` нет: в команде и `core.py` прогресс — `print(..., flush=True)`, предупреждения — в stderr с префиксом `WARNING:`. Сервис пишет одну строку JSON на событие (`log()` в `service/jobs.py`); ключей, имён файлов и текстов документов в логах нет.
- Константы и регулярки — на уровне модуля, ЗАГЛАВНЫМИ, с коротким комментарием в строке.
- Исходные файлы клиента только читаются. Сервис удаляет исходные файлы сразу после разбора, результат — по сроку (`RENTGEN_RESULT_HOURS`).
- Клиент не следует перенаправлениям: ключ не должен уйти на другой адрес.
- Защита от zip-бомб: `PART_MAX`, `BOOK_MAX` для DOCX/XLSX.

## Структура
```
src/docs_rentgen/
  core.py      # почти всё: CLI и клиент сервиса, слияние, офисные файлы, реквизиты, сомнения
  ocr.py       # хэш файла, вид страницы, рендер, RapidOCR (кириллица)
  drawing.py   # опись пространства модели DXF через ezdxf (группа service)
  service/     # сервис: api, jobs, engines, dashboard, mcp, retention, __main__
  skills/docs-rentgen/  # навык для агентов (данные пакета); docs-rentgen setup раскладывает его
  __main__.py
tests/         # по файлу на модуль: test_core.py (команда и сборка), test_api.py, test_jobs.py,
               # test_engines.py, test_dashboard.py, test_mcp.py, test_retention.py (сервис), test_drawing.py (чертежи DXF)
Dockerfile, docker-compose.yml, .env.example
docs/ARCHITECTURE.md, docs/SERVICE.md, docs/WORKFLOW.md, docs/OCR-COMPARISON.md, docs/OLLAMA-CHECK.md
```

## Именование
- Модули и функции — snake_case, короткие имена-существительные (`numbers`, `requisites`, `block_crops`, `review_md`).
- Классы — PascalCase без суффиксов Service/Manager (`Page`, `Merger`, `WordPages`).
- Без интерфейсов и абстрактных базовых классов.
- Текст для пользователя (Markdown, сомнения, сообщения офисных ошибок и ошибок сервиса) — по-русски; комментарии, docstring, WARNING в stderr — по-английски.

## Тесты
- Фреймворк: `unittest` (не pytest). Команда и сборка — класс `RentgenTests` в `tests/test_core.py`; сервис — свой файл на модуль.
- Запуск: `uv venv .venv && uv pip install -e ".[service]"` (без `[service]` тесты сервиса пропускаются через `skipUnless`), затем `.venv\Scripts\python.exe -m unittest discover -s tests` (Windows).
- Имена: `test_<что>_<условие>` описательно, например `test_zero_only_table_on_scan_is_a_doubt`.
- Подмены: свои фейки (`FakeOCR` со счётчиком `calls`) и `unittest.mock`; PDF строятся в тесте через pymupdf во временной папке; приложение сервиса — `starlette.testclient`.
- Проверки: `assertIn` / `assertNotIn` по готовому Markdown с комментарием в строке, зачем.
- Сервер, видеокарта, Docker и сеть в тестах не нужны (кроме первой загрузки моделей RapidOCR).

## Не использовать
- Новые зависимости без нужды — команда держится на четырёх пакетах и стандартной библиотеке; пакеты сервиса живут только в группе `service`.
- pytest-специфичные фикстуры и `assert` вместо `unittest`.
- Адрес сервиса и ключи по умолчанию в коде; ключи, имена файлов и тексты документов в логах и ответах об ошибках.
- Данные графиков, «угаданные» VLM, — выбрасываются, не возвращать.
- CRLF: `.gitattributes` = `* text=auto eol=lf`.
