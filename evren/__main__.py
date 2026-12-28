"""Komut satiri giris noktasi: python -m evren run examples/kor_su_molekulu.evren"""

from __future__ import annotations
import sys
from evren.dsl import compile_file, run_evren_file


def main() -> None:
    if len(sys.argv) < 3 or sys.argv[1] != "run":
        print("Kullanim: python -m evren run <dosya.evren>")
        sys.exit(1)
    path = sys.argv[2]
    exp = compile_file(path)
    print(exp.summary())
    report = run_evren_file(path)
    print()
    print(report.format_report())


if __name__ == "__main__":
    main()