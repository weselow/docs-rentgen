# Соглашения проекта

## Стек
- Python >= 3.10 (`from __future__ import annotations` в каждом модуле)
- Сборка: hatchling >= 1.26; установка и venv — `uv`
- Зависимости (точные версии в `pyproject.toml`): pymupdf==1.28.2 (импорт `import pymupdf as fitz`), rapidocr==3.10.0, onnxruntime==1.31.0
- Остальное — стандартная библиотека (argparse, zipfile, xml.etree, subprocess)
- Внешнее: MinerU 4.3 и PaddleOCR-VL (vLLM) на GPU-сервере по SSH; хост из `RENTGEN_HOST`, по умолчанию его нет
- Точка входа: `docs-rentgen = docs_rentgen.core:main`, также `python -m docs_rentgen`

## Архитектура
- Небольшой CLI-конвейер, без слоёв и DI: функции и несколько классов в одном модуле.
- Поток: `main` (argparse) → `remote_parse` (MinerU на сервере, zip) → `convert` → `Merger` / `OfficeMerger` склеивают разметку MinerU с локальным OCR → Markdown постранично + список сомнений (`review_md`).
- Неуверенные блоки скана → `read_blocks` → `remote_vl` (PaddleOCR-VL); при сбое остаётся текст RapidOCR.
- Ошибки: `RuntimeError` для внешних команд (`run`, `ssh`); `OfficeFileError(ValueError)` / `OfficeTooBig` для битых и слишком больших офисных файлов. Сбой проверки не роняет конвертацию: `print("WARNING: ...", file=sys.stderr)` и строка в списке сомнений.
- Логирования через `logging` нет: прогресс — `print(..., flush=True)`, предупреждения — в stderr с префиксом `WARNING:`.
- Константы и регулярки — на уровне модуля, ЗАГЛАВНЫМИ, с коротким комментарием в строке.
- Исходные файлы только читаются; задания на сервере удаляются после работы.
- Защита от zip-бомб: `PART_MAX`, `BOOK_MAX` для DOCX/XLSX.

## Структура
```
src/docs_rentgen/
  core.py      # почти всё: CLI, SSH/MinerU, слияние, офисные файлы, реквизиты, сомнения
  ocr.py       # локально: хэш файла, вид страницы, рендер, RapidOCR (кириллица)
  vlocr.py     # запускается НА СЕРВЕРЕ; только стандартная библиотека
  __main__.py
tests/test_core.py   # все тесты
docs/ARCHITECTURE.md, docs/WORKFLOW.md, docs/OCR-COMPARISON.md
```

## Именование
- Модули и функции — snake_case, короткие имена-существительные (`numbers`, `requisites`, `block_crops`, `review_md`).
- Классы — PascalCase без суффиксов Service/Manager (`Page`, `Merger`, `WordPages`).
- Без интерфейсов и абстрактных базовых классов.
- Текст для пользователя (Markdown, сомнения, сообщения офисных ошибок) — по-русски; комментарии, docstring, WARNING в stderr — по-английски.

## Тесты
- Фреймворк: `unittest` (не pytest); один класс `RentgenTests` в `tests/test_core.py`.
- Запуск: `uv venv .venv && uv pip install -e ".[service]"` (без `[service]` тесты сервиса пропускаются), затем `.venv\Scripts\python.exe -m unittest discover -s tests` (Windows).
- Имена: `test_<что>_<условие>` описательно, например `test_zero_only_table_on_scan_is_a_doubt`.
- Подмены: свои фейки (`FakeOCR` со счётчиком `calls`) и `unittest.mock`; PDF строятся в тесте через pymupdf во временной папке.
- Проверки: `assertIn` / `assertNotIn` по готовому Markdown с комментарием в строке, зачем.
- Сервер и сеть в тестах не нужны.

## Не использовать
- Новые зависимости без нужды — проект держится на трёх пакетах и стандартной библиотеке; в `vlocr.py` — только стандартная библиотека.
- pytest-специфичные фикстуры и `assert` вместо `unittest`.
- Адрес сервера по умолчанию в коде.
- Данные графиков, «угаданные» VLM, — выбрасываются, не возвращать.
- CRLF: `.gitattributes` = `* text=auto eol=lf`.
