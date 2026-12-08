"""Grava a RAM e a tela de uma partida, para descobrir onde o jogo guarda cada informacao.

Uso:
  python scripts/record_ram.py --state arg_kickoff --frames 3600 --every 4 --policy random --out run.npz

Politicas:
  idle    nenhum botao (o Brasil fica parado)
  random  direcao + botoes aleatorios, segurados por 8 a 40 quadros (sem START/SELECT)
Salva: ram[N, 131072], frame[N, 224, 256, 3] (opcional com --frames-rgb), buttons[N], t[N] (quadro).
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snesrl import SnesCore, buttons_mask  # noqa: E402
from snesrl.games import iss_deluxe as iss  # noqa: E402

DIRS = [(), ("UP",), ("DOWN",), ("LEFT",), ("RIGHT",), ("UP", "LEFT"), ("UP", "RIGHT"),
        ("DOWN", "LEFT"), ("DOWN", "RIGHT")]
BTNS = [(), (), ("A",), ("B",), ("X",), ("Y",), ("Y",), ("Y", "B")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="arg_kickoff")
    ap.add_argument("--frames", type=int, default=3600)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--policy", choices=["idle", "random"], default="random")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames-rgb", action="store_true", help="salva tambem a tela inteira")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    core = SnesCore(iss.find_rom())
    core.load_state_file(iss.STATES_DIR / f"{a.state}.state")
    rams, frames, buttons, ts = [], [], [], []
    mask, left = 0, 0
    for t in range(a.frames):
        if a.policy == "random" and left <= 0:
            mask = buttons_mask(*DIRS[rng.integers(len(DIRS))], *BTNS[rng.integers(len(BTNS))])
            left = int(rng.integers(8, 41))
        left -= 1
        keep = (t + 1) % a.every == 0
        core.step(mask, 1, render=keep)
        if keep:
            rams.append(core.ram.copy())
            frames.append(core.frame_rgb() if a.frames_rgb else core.frame_rgb()[::2, ::2])
            buttons.append(mask)
            ts.append(t + 1)
    np.savez_compressed(a.out, ram=np.array(rams), frame=np.array(frames), buttons=np.array(buttons, np.uint16),
                        t=np.array(ts), every=a.every, state=a.state)
    print(f"{len(rams)} amostras salvas em {a.out}")
    core.close()


if __name__ == "__main__":
    main()
