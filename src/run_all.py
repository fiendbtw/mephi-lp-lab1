"""Точка входа: запуск всей лабораторной работы одной командой.

    python -m src.run_all
    python -m src.run_all --backend scipy --algorithm simplex
    python -m src.run_all --repeats 5

Последовательно выполняет:
  1. Генерация данных (seed 10016, вариант 19)
  2. Базовое решение + независимая проверка
  3. Сценарный анализ (6 сценариев)
  4. Теневые цены и диапазоны устойчивости
  5. Эластичный фильтр (звёздочка 3) + проверка точки безразличия
  6. Двойственная задача (звёздочка 10)
  7. Бенчмарк симплекс против внутренней точки (10 задач)
"""
import argparse
import subprocess
import sys

from . import config as C


def run_step(description: str, args: list) -> None:
    """Запуск шага как отдельного процесса; останов при ненулевом коде возврата."""
    print(f"\n{'=' * 78}")
    print(f"ЗАПУСК: {description}")
    print(f"{'=' * 78}")
    result = subprocess.run([sys.executable, "-m"] + args, cwd=str(C.ROOT))
    if result.returncode != 0:
        raise SystemExit(
            f"\nОШИБКА: шаг '{description}' завершился с кодом {result.returncode}")
    print(f"\n✓ {description} завершён успешно")


def main() -> None:
    ap = argparse.ArgumentParser(description="ЛР-1: полный запуск всех блоков")
    ap.add_argument("--backend", choices=["highspy", "scipy"], default="highspy")
    ap.add_argument("--algorithm", choices=["simplex", "ipm"], default="simplex")
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()

    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Вариант {C.VARIANT} | seed {C.SEED} | {C.STUDENT}, {C.GROUP}")
    print(f"Backend: {args.backend} | Algorithm: {args.algorithm} | Repeats: {args.repeats}")
    print(f"Каталог вывода: {C.OUT_DIR}")

    run_step("Генерация данных варианта", ["src.generate_data"])

    run_step("Базовое решение + кросс-проверка",
             ["src.run_lp", "--backend", args.backend, "--algorithm", args.algorithm])
    run_step("Независимая проверка решения", ["src.verify"])

    run_step("Сценарный анализ (6 сценариев)",
             ["src.scenarios", "--backend", args.backend, "--algorithm", args.algorithm])

    run_step("Теневые цены и диапазоны устойчивости",
             ["src.shadow_prices", "--backend", args.backend, "--algorithm", args.algorithm])

    # ВНИМАНИЕ: у модуля эластичного фильтра НЕТ флага --backend, только --algorithm.
    run_step("Эластичный фильтр (звёздочка 3)",
             ["src.elastic", "--algorithm", args.algorithm])
    run_step("Эластичный фильтр: проверка точки безразличия (k=0.9)",
             ["src.elastic", "--algorithm", args.algorithm, "--penalty-mult", "0.9"])

    run_step("Двойственная задача (звёздочка 10)",
             ["src.dual", "--backend", args.backend, "--algorithm", args.algorithm])

    run_step("Бенчмарк симплекс против внутренней точки (10 задач)",
             ["src.benchmark", "--backend", args.backend, "--repeats", str(args.repeats)])

    print(f"\n{'=' * 78}")
    print("ВСЕ БЛОКИ ВЫПОЛНЕНЫ УСПЕШНО")
    print(f"{'=' * 78}\n")
    print("Сгенерированные файлы:")
    for p in sorted(C.OUT_DIR.glob("*")):
        if p.is_file():
            print(f"  {p.name:45s} {p.stat().st_size:>10,} bytes")
    print(f"\nИтоговая папка: {C.OUT_DIR}")


if __name__ == "__main__":
    main()