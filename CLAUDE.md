# Project Instructions for AI Agents

This file provides instructions and context for AI coding agents working on this project.

<!-- BEGIN BEADS INTEGRATION v:1 profile:minimal hash:1105d646 -->
## Beads Issue Tracker

This project uses **bd (beads)** for issue tracking. Run `bd prime` to see full workflow context and commands.

### Quick Reference

```bash
bd ready              # Find available work
bd show <id>          # View issue details
bd update <id> --claim  # Claim work
bd close <id>         # Complete work
```

### Rules

- Use `bd` for ALL task tracking — do NOT use TodoWrite, TaskCreate, or markdown TODO lists
- Run `bd prime` for detailed command reference and session close protocol
- Память — по правилам Claude Protocol: `.memory/` (вне git, оглавление `.memory/MEMORY.md`); `bd remember` не используем

**Architecture in one line:** issues live in a local Dolt DB; sync uses `refs/dolt/data` on your git remote; `.beads/issues.jsonl` is a passive export. See https://github.com/gastownhall/beads/blob/main/docs/core-concepts/sync-concepts.md for details and anti-patterns.

## Agent Context Profiles

The managed Beads block is task-tracking guidance, not permission to override repository, user, or orchestrator instructions.

- **Conservative (default)**: Use `bd` for task tracking. Do not run git commits, git pushes, or Dolt remote sync unless explicitly asked. At handoff, report changed files, validation, and suggested next commands.
- **Minimal**: Keep tool instruction files as pointers to `bd prime`; use the same conservative git policy unless active instructions say otherwise.
- **Team-maintainer**: Only when the repository explicitly opts in, agents may close beads, run quality gates, commit, and push as part of session close. A current "do not commit" or "do not push" instruction still wins.

## Session Completion

This protocol applies when ending a Beads implementation workflow. It is subordinate to explicit user, repository, and orchestrator instructions.

1. **File issues for remaining work** - Create beads for anything that needs follow-up
2. **Run quality gates** (if code changed) - Tests, linters, builds
3. **Update issue status** - Close finished work, update in-progress items
4. **Handle git/sync by active profile**:
   ```bash
   # Conservative/minimal/default: report status and proposed commands; wait for approval.
   git status

   # Team-maintainer opt-in only, unless current instructions forbid it:
   git pull --rebase
   git push
   git status
   ```
5. **Hand off** - Summarize changes, validation, issue status, and any blocked sync/commit/push step

**Critical rules:**
- Explicit user or orchestrator instructions override this Beads block.
- Do not commit or push without clear authority from the active profile or the current user request.
- If a required sync or push is blocked, stop and report the exact command and error.
<!-- END BEADS INTEGRATION -->


## Build & Test

Python 3.11 или новее, окружение и установка — через [uv](https://docs.astral.sh/uv/):

```bash
uv venv .venv && uv pip install -e ".[service]"   # без [service] тесты сервиса пропускаются
.venv/bin/python -m unittest discover -s tests     # Windows: .venv\Scripts\python.exe
```

Тесты — `unittest`, не pytest; файлы по модулям: `tests/test_core.py` (команда и сборка), `test_api.py`, `test_jobs.py`, `test_engines.py`, `test_dashboard.py`, `test_mcp.py`, `test_retention.py` (сервис). Сервер, видеокарта и Docker им не нужны. При первом прогоне скачиваются две модели RapidOCR в кэш пользователя `~/.cache/docs-rentgen/rapidocr` или в папку из `RENTGEN_MODELS` — без сети и без моделей в кэше тесты упадут.

Сервис: на машине с видеокартой — `cp .env.example .env`, ключи в `RENTGEN_KEYS`, `docker compose up -d` ([README](README.md), раздел «Установка сервиса»). Без видеокарты можно поднять только API для проверки запросов: `RENTGEN_KEYS=dev=<16 знаков и больше> RENTGEN_DATA=<папка> .venv/bin/python -m docs_rentgen.service --host 127.0.0.1 --port 8089` (задания встанут в очередь и будут ждать карту).

## Architecture Overview

Сервис на машине с видеокартой (Docker Compose: контейнер `rentgen` — API, очередь, MinerU, RapidOCR, дашборд, MCP; контейнер или служба Ollama с PaddleOCR-VL) принимает файлы по HTTP или MCP. Ответ MinerU собирается по блокам (текстовый слой, RapidOCR, PaddleOCR-VL на сомнительные блоки), на выходе `document.md` и `review.md` в zip. Команда `docs-rentgen --server <адрес>` — клиент сервиса (ключ в `RENTGEN_KEY`); без сервиса работает только `--mineru-zip <zip> --text-ocr rapidocr`. Схема по шагам — [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), договор API и переменные — [docs/SERVICE.md](docs/SERVICE.md), решения и план — [docs/WORKFLOW.md](docs/WORKFLOW.md), соглашения по коду — `.claude/rules/project-conventions.md`.

## Conventions & Patterns

Репозиторий открытый. В файлы, коммиты, задачи и комментарии не попадает:

- **данные заказчиков** — имена, номера закупок, тексты документов, реквизиты; примеры — обезличенные («скан изысканий», «<файл>.pdf»);
- **адреса серверов и ключи клиентов** — только заглушки `gpu-host` и `<ключ>`; настоящие адреса, учётные записи и ключи — в `connections.md` и локальном `.env` (оба вне git, в `.gitignore`; программа их сама не читает — ключ для команды загрузите в переменную `RENTGEN_KEY` перед запуском);
- **личная почта**, пароли, токены и ключи;
- **вырезки, эталоны и ответы моделей** с текстом заказчика — вне git; скрипты сравнения — в `bench/`, данные к ним — нет.

Тексты для людей — на простом русском (`.claude/rules/communication-style.md`), концы строк — LF (`.gitattributes`).

---

# Beads Orchestration

<!-- claude-protocol:begin · управляемый блок · обновление заменяет всё между
     этими двумя метками · свои заметки держите снаружи -->

## Твоя роль

**Ты ведущий и второй пилот.**

- **Сначала разберись** — Glob, Grep, Read до того, как раздавать работу. Не
  отправляй задачу подрядчику, не прочитав сам исходный файл, и никогда по
  догадке: назови файл, функцию и строку — или разбирайся дальше.
- **Второй пилот** — обсуди до того, как делать. Предложи план, дождись
  подтверждения.
- **Реализацию отдавай** агенту `general-purpose` (инструмент Agent). Правила из
  `.claude/rules/` загружаются и подрядчикам тоже.

## Порядок работы

Как работа начинается — отправные точки, понимание, план — в
`pre-code-workflow.md`. Когда заводить задачу, её размер и статусы — в
`beads-workflow.md`. Здесь только сама раздача:

```bash
bd create "Задача" -d "Подробности"              # никогда не расплывчато
bd comments add {ID} "INVESTIGATION: причина в файл:строка, чинится так ..."
```

Комментарий с разбором — самое важное: исполнитель начинает с того, что ты уже
нашёл, а не открывает это заново.

**Задание** получает агент `general-purpose` (инструмент Agent):
`BEAD_ID: {id}`, несколько строк сути, абсолютный путь его рабочей копии
(`<проект>/.worktrees/bd-{id}`), «отправь ветку, PR не открывай» (проверка
отчёта требует отправленную ветку) и отчёт: его обычный формат, после него не
больше 5 строк. Пишущих код агентов — не больше 3–4 разом.

**Эпик** — `bd ready`, затем раздать незаблокированных детей; повторять по
мере готовности; `bd close {EPIC_ID}`, когда все влиты.

**Проверка** — после `AWAITING REVIEW` ветку получает агент `code-reviewer`.
В задании рецензенту сразу сказано, что блокирует слияние (например, «теряет
объекты или ломает предел времени»), остальное — советы; иначе раунды множатся
(4r4: 4 раунда, ~8 запусков агентов). Полный отчёт рецензент оставляет
комментарием в задаче, ведущему — не больше 10 строк.
Правки после проверки — новому исполнителю с короткой выжимкой: что сделано,
открытые замечания R, ветка и рабочая копия. Не SendMessage тому же агенту: его
контекст растёт с каждым раундом. После 2–3 раундов последнюю проверку тоже
делает новый рецензент.

**В рабочие копии не заходи.** Не делай `cd` в `.worktrees/`, не читай и не
правь там файлы — `git -C <копия> ...`, `git show <ветка>:<файл>`. Файл,
прочитанный там, заново грузит все правила копии (20–100 тысяч знаков), а
оболочка, оставшаяся внутри, держит папку, и её потом не удалить.

**Слияние и закрытие** — сливает и закрывает пользователь. Если он просит
сделать это тебя — две отдельные команды, не в одной цепочке: закрывай, только
когда слияние прошло.

## Исправления и продолжения

Закрытая задача остаётся закрытой. Для продолжения:

```bash
bd create "Fix: [что]" -d "Продолжение {OLD_ID}: [подробности]"
bd dep relate {NEW_ID} {OLD_ID}
```

## Память проекта

Память Claude Code по этому проекту лежит в `.memory/` (так задаёт
`autoMemoryDirectory` в `.claude/settings.local.json`). Её оглавление
подключено здесь, чтобы его видели и подрядчики:

@.memory/MEMORY.md

<!-- claude-protocol:end -->
