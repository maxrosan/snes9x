"""Joga pelo teclado no MESMO ambiente do treino (ISSEnv, acao "single") e grava as partidas como
demonstracoes para imitacao: observacao, acao, recompensa e placar de cada decisao.

Uso: python scripts/play_demo.py [--out demos] [--obs-size 128x112] [--scale 3] [--partidas 0]
                                [--nivel 5] [--adversario all|argentina,mexico,...]
                                [--memory] [--reward ppo18]
Sem --nivel joga nos estados antigos (Argentina, nivel 1), como as demos ate 2026-11-20. Com --nivel sorteia o
adversario a cada partida entre os de --adversario (padrao: os 35) nos estados states/lvl<N>.
Com --memory grava tambem a memoria explicita (88 valores por quadro em vez de 58), igual ao treino com --memory.
Use outra pasta em --out: o DemoSet nao junta demos com e sem memoria.

Teclado:
  setas = direcao (diagonais valem)
  S = X (chute)   Z = B (passe)   X = A (lancamento)   A = Y (correr)
  P = pausa       Esc = sai (a partida em andamento e descartada)
Um botao por decisao, como o agente; com varios apertados vale nesta ordem: chute, passe, lancamento, correr.
Cada partida tem 1 minuto e e gravada ao terminar em <out>/demo_<data>_<placar>.npz.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pygame

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snesrl.envs.iss_env import ISSEnv, RewardConfig, DIRECTIONS, FACE_BUTTONS  # noqa: E402

# botao do SNES -> indice da acao (1..4 = A, B, X, Y), em ordem de prioridade
BUTTON_KEYS = [(pygame.K_s, "X"), (pygame.K_z, "B"), (pygame.K_x, "A"), (pygame.K_a, "Y")]
DIR_INDEX = {frozenset(d): i for i, d in enumerate(DIRECTIONS)}


def read_action(keys) -> tuple[int, int]:
    d = set()
    if keys[pygame.K_UP] and not keys[pygame.K_DOWN]:
        d.add("UP")
    if keys[pygame.K_DOWN] and not keys[pygame.K_UP]:
        d.add("DOWN")
    if keys[pygame.K_LEFT] and not keys[pygame.K_RIGHT]:
        d.add("LEFT")
    if keys[pygame.K_RIGHT] and not keys[pygame.K_LEFT]:
        d.add("RIGHT")
    btn = 0
    for k, name in BUTTON_KEYS:
        if keys[k]:
            btn = FACE_BUTTONS.index(name) + 1
            break
    return DIR_INDEX[frozenset(d)], btn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "demos"))
    ap.add_argument("--obs-size", default="128x112", help="largura x altura, igual ao treino")
    ap.add_argument("--scale", type=int, default=3)
    ap.add_argument("--partidas", type=int, default=0, help="0 = ate apertar Esc")
    ap.add_argument("--nivel", type=int, help="nivel da CPU (1-5); sem ele, estados antigos (Argentina, nivel 1)")
    ap.add_argument("--adversario", default="all", help="com --nivel: 'all' ou lista separada por virgula")
    ap.add_argument("--memory", action="store_true", help="grava a memoria explicita, como no treino com --memory")
    ap.add_argument("--reward", choices=["ppo18"], help="recompensa mostrada e gravada; sem ela, a padrao do ISSEnv")
    a = ap.parse_args()
    w, h = (int(v) for v in a.obs_size.lower().split("x"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    kw = {}
    if a.nivel:
        from snesrl.games import iss_deluxe as iss
        opps = iss.OPPONENTS if a.adversario == "all" else tuple(a.adversario.split(","))
        kw = {"opponents": tuple(opps), "level": (a.nivel,)}
    env = ISSEnv(obs_type="pixels+ram", obs_size=(h, w), action_mode="single", memory=a.memory,
                 reward=getattr(RewardConfig, a.reward)() if a.reward else None, **kw)
    pygame.init()
    W, H = 256 * a.scale, 224 * a.scale
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("ISS - Brasil" + (f" no nivel {a.nivel}" if a.nivel else " x Argentina")
                               + " (gravando demonstracao)")
    font = pygame.font.SysFont("consolas", 18)
    clock = pygame.time.Clock()
    frame = [None]

    def on_frame(rgb, mask):          # desenha cada quadro a 60 fps
        frame[0] = rgb
        surf = pygame.surfarray.make_surface(rgb.swapaxes(0, 1))
        screen.blit(pygame.transform.scale(surf, (W, H)), (0, 0))
        screen.blit(font.render(hud[0], True, (255, 0, 255)), (6, H - 24))
        pygame.display.flip()
        clock.tick(60)

    hud = [""]
    env.on_frame = on_frame
    n_done = 0
    seed = int(time.time())
    running = True
    while running and (a.partidas == 0 or n_done < a.partidas):
        obs, info = env.reset(seed=seed + n_done)
        start = info.get("start_state", "")
        pix, ram, acts, rews = [obs["pixels"]], [obs["ram"]], [], []
        total, done, paused = 0.0, False, False
        while not done:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                    running = False
                elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_p:
                    paused = not paused
            if not running:
                break
            if paused:
                hud[0] = "[PAUSA]  P continua"
                on_frame(frame[0], 0) if frame[0] is not None else None
                continue
            act = read_action(pygame.key.get_pressed())
            obs, r, term, trunc, info = env.step(act)
            done = term or trunc
            acts.append(act)
            rews.append(r)
            total += r
            if not done:
                pix.append(obs["pixels"])
                ram.append(obs["ram"])
            sb, sa = info["score"]
            adv = str(info.get("opponent") or "argentina")[:3].upper()
            nv = f"N{info['level']}  " if info.get("level") else ""
            hud[0] = f"partida {n_done + 1}  {nv}BRA {sb} x {sa} {adv}  {info['frame'] / 60:4.1f}s  recompensa {total:+.0f}"
        if not done:
            print("partida interrompida: nao gravada")
            break
        sb, sa = info["score"]
        tag = f"_n{info['level']}_{info['opponent']}" if a.nivel else ""
        name = out / f"demo_{time.strftime('%Y%m%d_%H%M%S')}_{sb}x{sa}{tag}.npz"
        np.savez_compressed(name, pixels=np.array(pix, np.uint8), ram=np.array(ram, np.float32),
                            actions=np.array(acts, np.int64), rewards=np.array(rews, np.float32),
                            score=np.array([sb, sa]), seed=seed + n_done,
                            start_state=start, level=a.nivel or 1,
                            opponent=str(info.get("opponent") or "argentina"))
        n_done += 1
        print(f"partida {n_done}: BRA {sb} x {sa} {info.get('opponent') or 'argentina'}, recompensa {total:+.1f}, {len(acts)} decisoes -> {name.name}",
              flush=True)
    pygame.quit()


if __name__ == "__main__":
    main()
