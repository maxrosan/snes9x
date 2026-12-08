"""Roda uma sequencia fixa de botoes a partir de um estado salvo e imprime o hash da RAM e da tela.

Serve para comparar plataformas (DLL do Windows x .so do Linux): mesmo estado + mesmas entradas
devem dar o mesmo hash se o core se comporta igual e os estados sao portaveis.

Uso: python scripts/crossplat_hash.py [estado] [quadros]
"""

import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snesrl import SnesCore  # noqa: E402
from snesrl.games import iss_deluxe as iss  # noqa: E402


def main():
    state = sys.argv[1] if len(sys.argv) > 1 else "bra_kickoff"
    frames = int(sys.argv[2]) if len(sys.argv) > 2 else 3600
    rng = np.random.default_rng(12345)
    seq = []
    while len(seq) < frames:
        m = int(rng.integers(0, 4096)) & ~0b1100  # sem START/SELECT
        seq += [m] * int(rng.integers(4, 30))
    core = SnesCore(iss.find_rom())
    core.load_state_file(iss.STATES_DIR / f"{state}.state")
    marks = {}
    for t, m in enumerate(seq[:frames], 1):
        core.step(m, 1, render=t % 600 == 0)
        if t % 600 == 0:
            h = hashlib.sha256(core.ram.tobytes())
            h.update(core.frame_rgb().tobytes())
            marks[t] = h.hexdigest()[:12]
    print(sys.platform, state, " ".join(f"{t}:{h}" for t, h in marks.items()))
    core.close()


if __name__ == "__main__":
    main()
