"""Joga pelo teclado, com janela, a partir de um estado salvo.

Uso: python scripts/play.py [--state bra_kickoff] [--scale 3] [--record partida.npz] [--rom R.sfc]

Teclado (controle 1):
  setas           direcional
  Z = B (passe)   X = A (lancamento)   A = Y (correr)   S = X (chute)
  Q = L   W = R   Enter = START   Shift direito = SELECT
  F5 = volta ao estado inicial   F2 = salva estado rapido   F4 = carrega estado rapido
  Tab (segurado) = acelera 4x     P = pausa     Esc = sai

--record grava os botoes de cada quadro (para imitacao no futuro) num .npz.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pygame

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snesrl import SnesCore, buttons_mask  # noqa: E402
from snesrl.games import iss_deluxe as iss  # noqa: E402

KEYMAP = {
    pygame.K_UP: "UP", pygame.K_DOWN: "DOWN", pygame.K_LEFT: "LEFT", pygame.K_RIGHT: "RIGHT",
    pygame.K_z: "B", pygame.K_x: "A", pygame.K_a: "Y", pygame.K_s: "X",
    pygame.K_q: "L", pygame.K_w: "R", pygame.K_RETURN: "START", pygame.K_RSHIFT: "SELECT",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="bra_kickoff", help="nome em games/iss_deluxe/states ou caminho")
    ap.add_argument("--scale", type=int, default=3)
    ap.add_argument("--record")
    ap.add_argument("--rom")
    a = ap.parse_args()

    state_path = Path(a.state)
    if not state_path.exists():
        state_path = iss.STATES_DIR / f"{a.state}.state"
    core = SnesCore(iss.find_rom(a.rom))
    start = state_path.read_bytes()
    core.load_state(start)
    quick = start

    pygame.init()
    W, H = 256 * a.scale, 224 * a.scale
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption(f"snesrl - {state_path.stem}")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 16)
    rec_buttons: list[int] = []
    paused = False
    frames = 0
    t_start = time.perf_counter()

    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    running = False
                elif ev.key == pygame.K_F5:
                    core.load_state(start)
                    frames = 0
                elif ev.key == pygame.K_F2:
                    quick = core.save_state()
                elif ev.key == pygame.K_F4:
                    core.load_state(quick)
                elif ev.key == pygame.K_p:
                    paused = not paused

        keys = pygame.key.get_pressed()
        mask = buttons_mask(*[name for k, name in KEYMAP.items() if keys[k]])
        if not paused:
            n = 4 if keys[pygame.K_TAB] else 1
            for i in range(n):
                core.step(mask, 1, render=i == n - 1)
                rec_buttons.append(mask)
                frames += 1

        img = core.frame_rgb()
        surf = pygame.surfarray.make_surface(img.swapaxes(0, 1))
        screen.blit(pygame.transform.scale(surf, (W, H)), (0, 0))
        label = f"{frames / 60:5.1f}s  {' '.join(n for k, n in KEYMAP.items() if keys[k])}"
        if paused:
            label += "  [PAUSA]"
        screen.blit(font.render(label, True, (255, 0, 255)), (6, H - 22))
        pygame.display.flip()
        clock.tick(60)

    if a.record:
        np.savez_compressed(a.record, buttons=np.array(rec_buttons, dtype=np.uint16),
                            state=np.frombuffer(start, dtype=np.uint8))
        print(f"{len(rec_buttons)} quadros gravados em {a.record}")
    print(f"tempo jogado: {time.perf_counter() - t_start:.0f}s")
    pygame.quit()
    core.close()


if __name__ == "__main__":
    main()
