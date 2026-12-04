# 2026-12-05 — Сервис: HTTP API и ключи (docs-rentgen-zap.6)

Сделано: `service/api.py` (методы, ключи, границы на входе, журнал запросов), `service/__main__.py` (чтение переменных, сборка, запуск), заготовки `retention.py`, `dashboard.py`, `mcp.py`, группа `service` в `pyproject.toml`, `tests/test_api.py`.

Почему так:
- Тело POST /jobs читается кусками через низкоуровневый разборщик python-multipart, а не `request.form()`: у того нет предела размера файла. Предел размера, число файлов и плохое имя срабатывают, пока тело идёт; лишнее не читается, временные файлы лежат в `<data>/incoming` и стираются при запуске.
- Ключи: одна функция `authenticate(keys, authorization)`, Bearer и Basic (пароль — ключ). Сравниваются sha256-отпечатки всех ключей без раннего выхода.
- `gpu` в /health берётся из обёртки над `engines.free_gpu` (`GpuWatch`): `unknown`, `ok`, `check_failed`. `jobs.py` не менялся.
- Результат задания с ошибкой — 409 `not_ready` с фразой из `message`; файла результата у такого задания никогда не будет.

Что проверять первым при поломке: python-multipart при имени вида `C:\dir\x.pdf` сам оставляет `x.pdf`; `/health` вызывает `vl.status()` (до 3 с в Ollama); `incoming` на том же томе, что `jobs`, иначе перенос в `jobs.submit` станет копированием.

Не тронуто: `jobs.py`, `Dockerfile` (CMD и установка с `[service]` — задачи zap.7 и zap.14), `docs/SERVICE.md` (поле `gpu` в /health стоит туда дописать).
