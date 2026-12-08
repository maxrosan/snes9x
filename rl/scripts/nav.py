"""Navega o jogo por uma sequencia de comandos (ver snesrl/macro.py) e salva tela e estado.

Uso:
  python scripts/nav.py --rom R.sfc [--load S.state] --do "START w60 DOWN A" \
      [--save S2.state] [--shot out.png] [--shots-every N --shots-dir D]
"""

import argparse
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snesrl import SnesCore  # noqa: E402
from snesrl.macro import run_macro  # noqa: E402


def shot(core: SnesCore, path) -> None:
    Image.fromarray(core.frame_rgb()).resize((512, 448), Image.NEAREST).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rom", required=True)
    ap.add_argument("--load")
    ap.add_argument("--do", default="")
    ap.add_argument("--save")
    ap.add_argument("--shot")
    ap.add_argument("--shots-every", type=int, default=0)
    ap.add_argument("--shots-dir")
    a = ap.parse_args()

    core = SnesCore(a.rom)
    if a.load:
        core.load_state_file(a.load)
    on_frame = None
    if a.shots_every:
        d = Path(a.shots_dir)
        d.mkdir(parents=True, exist_ok=True)
        on_frame = lambda n: n % a.shots_every == 0 and shot(core, d / f"{n:05d}.png")  # noqa: E731
    n = run_macro(core, a.do or "w1", on_frame=on_frame, render=bool(a.shots_every))
    if a.shot:
        shot(core, a.shot)
    if a.save:
        core.save_state_file(a.save)
    print(f"{n} quadros executados")
    core.close()


if __name__ == "__main__":
    main()
