"""Run the verified GGUF converter and distinguish interrupted storage writes."""
from pathlib import Path
import runpy
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.learning.qwen27_checkpoints import WRITE_INTERRUPTED_EXIT, WriteInterrupted, fit_output


def convert(converter, arguments):
    converter = Path(converter).resolve()
    argv, paths = sys.argv, sys.path[:]
    sys.argv = [str(converter), *arguments]
    sys.path.insert(0, str(converter.parent))
    try:
        with fit_output('GGUF 適配器'):
            runpy.run_path(str(converter), run_name='__main__')
    finally:
        sys.argv = argv
        sys.path[:] = paths


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit('請指定已核對的 GGUF 轉檔程式與原參數。')
    try:
        convert(sys.argv[1], sys.argv[2:])
    except WriteInterrupted as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(WRITE_INTERRUPTED_EXIT)
