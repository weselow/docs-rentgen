# Тесты без группы service пропускаются, а не падают (docs-rentgen-kc3)

Без ezdxf и matplotlib два теста падали вместо пропуска. `tests/test_drawing_images.py`: тело класса `ImageTests` брало методы из `test_drawing.DrawingTests` при определении класса, до `skipUnless`, а модуль `test_drawing` импортируется только при ezdxf — отсюда NameError и весь файл не загружался. Теперь эти присваивания под `if ezdxf:`. `tests/test_jobs.py`, `test_dwg2dxf_killed_at_its_limit_is_timeout_with_a_fractional_rest`: без ezdxf `core.convert_drawing` падает на импорте `drawing` раньше, чем вызывается dwg2dxf, и задание кончается `parse_failed`; тест получил `skipUnless(ezdxf)`, как соседний тест чертежа. Сервис без ezdxf не бывает (образ ставит группу целиком), поэтому код не менялся.

Проверка: весь набор во временном окружении без ezdxf и matplotlib — 475 тестов, OK, 98 пропущено. Сломается снова — первым смотреть тела классов тестов, которые обращаются к модулям из группы service при загрузке файла.
