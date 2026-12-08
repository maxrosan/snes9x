"""Recria, a partir do boot, os estados iniciais do ISS Deluxe (Brasil x Argentina).

Uso: python scripts/make_iss_states.py [rom.sfc]
Gera em rl/games/iss_deluxe/states/: pregame.state, bra_kickoff.state, arg_kickoff.state
e uma imagem .png de cada um.
"""

import sys
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snesrl import SnesCore  # noqa: E402
from snesrl.games import iss_deluxe as iss  # noqa: E402
from snesrl.macro import run_macro  # noqa: E402


def save(core: SnesCore, name: str) -> None:
    iss.STATES_DIR.mkdir(parents=True, exist_ok=True)
    core.save_state_file(iss.STATES_DIR / f"{name}.state")
    Image.fromarray(core.frame_rgb()).save(iss.STATES_DIR / f"{name}.png")
    print(f"  {name}: quadro {core.frame_count}")


def main():
    rom = iss.find_rom(sys.argv[1] if len(sys.argv) > 1 else None)
    t0 = time.perf_counter()
    core = SnesCore(rom)
    run_macro(core, iss.MENU_TO_PREGAME)
    save(core, "pregame")
    run_macro(core, iss.PREGAME_TO_TOSS)
    toss = core.save_state()
    for name, macro in iss.KICKOFF_MACROS.items():
        core.load_state(toss)
        run_macro(core, macro)
        save(core, name)
    core.close()
    print(f"pronto em {time.perf_counter() - t0:.1f}s -> {iss.STATES_DIR}")


if __name__ == "__main__":
    main()
