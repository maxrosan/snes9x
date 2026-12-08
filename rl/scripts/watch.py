"""Assiste o agente jogando, em velocidade normal, numa janela.

Uso: python scripts/watch.py --name ppo1 [--ckpt arquivo.zip] [--scale 3] [--matches 0] [--deterministic]

Carrega runs/<name>/ckpt/last.zip e recarrega a cada partida (acompanha um treino em andamento).
Teclas: Esc sai, Tab (segurado) acelera, P pausa, N pula para a proxima partida.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pygame

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stable_baselines3 import PPO  # noqa: E402,F401
from snesrl.policies import load_any  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack  # noqa: E402

from snesrl import mask_names  # noqa: E402
from snesrl.envs import ISSEnv  # noqa: E402

RUNS = Path(__file__).resolve().parents[1] / "runs"
# so para jogar: buffer de coleta minimo (o salvo pelo treino ocupa n_steps x ambientes telas, ~2 GB com 14 ambientes)
SMALL = {"n_steps": 2, "batch_size": 2}


class Quit(Exception):
    pass


class NextMatch(Exception):
    pass


def obs_type_of(model) -> str:
    sp = model.observation_space
    if hasattr(sp, "spaces"):
        return "pixels+ram"
    return "ram" if len(sp.shape) == 1 else "pixels"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="ppo1")
    ap.add_argument("--ckpt")
    ap.add_argument("--scale", type=int, default=3)
    ap.add_argument("--matches", type=int, default=0, help="0 = sem limite")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--niveis", help="ex.: '1,3,5': cada partida sorteia um deles e um adversario (states/lvl<N>); "
                    "sem a opcao, Argentina nos estados antigos (nivel 1)")
    ap.add_argument("--adversario", default="all", help="com --niveis: 'all' ou lista separada por virgula")
    ap.add_argument("--temp", type=float, help="temperatura do sorteio das jogadas (como --temps do train.py); "
                    "1 = sorteio normal, 2 = bem mais arriscado. Ignorada com --deterministic")
    a = ap.parse_args()

    def with_temp(m):
        if a.temp is not None and not a.deterministic:
            import torch
            from snesrl.temperature import enable_temperature
            enable_temperature(m.policy)
            m.policy.temps = torch.tensor([a.temp])
        return m

    ckpt = Path(a.ckpt) if a.ckpt else RUNS / a.name / "ckpt" / "last.zip"
    model = with_temp(load_any(ckpt, device="cpu", custom_objects=SMALL)[0])
    obs_type = obs_type_of(model)

    pygame.init()
    W, H = 256 * a.scale, 224 * a.scale
    screen = pygame.display.set_mode((W, H + 28))
    pygame.display.set_caption(f"snesrl - assistindo {a.name}")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 16)
    hud = {"text": ""}
    paused = [False]

    def on_frame(frame, mask):
        while True:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                    raise Quit
                if ev.type == pygame.KEYDOWN and ev.key == pygame.K_p:
                    paused[0] = not paused[0]
                if ev.type == pygame.KEYDOWN and ev.key == pygame.K_n:
                    raise NextMatch
            if not paused[0]:
                break
            clock.tick(30)
        surf = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
        screen.fill((0, 0, 0))
        screen.blit(pygame.transform.scale(surf, (W, H)), (0, 0))
        screen.blit(font.render(f"{hud['text']}  botoes: {' '.join(mask_names(mask))}", True, (255, 255, 0)), (6, H + 5))
        pygame.display.flip()
        clock.tick(240 if pygame.key.get_pressed()[pygame.K_TAB] else 60)

    # tamanho da tela reduzida com que o modelo foi treinado (canais, altura, largura)
    sp = model.observation_space
    pix = sp.spaces["pixels"] if hasattr(sp, "spaces") else sp
    obs_size = tuple(pix.shape[1:]) if len(pix.shape) == 3 else (84, 84)
    action_mode = "single" if len(model.action_space.nvec) == 2 else "combo"
    kw = {}
    if a.niveis:
        from snesrl.games import iss_deluxe as iss
        opps = iss.OPPONENTS if a.adversario == "all" else tuple(a.adversario.split(","))
        kw = {"opponents": tuple(opps), "level": tuple(int(x) for x in a.niveis.split(","))}
    if obs_type == "pixels+ram" and model.observation_space["ram"].shape[0] // 4 > ISSEnv.RAM_FEATURES:
        kw["memory"] = True                     # modelo treinado com a memoria explicita
    env = ISSEnv(obs_type=obs_type, obs_size=obs_size, action_mode=action_mode, **kw)
    if a.niveis:
        env.set_level_weights([1.0] * len(kw["level"]))
    venv = DummyVecEnv([lambda: env])
    if obs_type != "ram":
        venv = VecFrameStack(venv, n_stack=4)

    n = 0
    try:
        while not a.matches or n < a.matches:
            if not a.ckpt:
                try:
                    model = with_temp(load_any(ckpt, device="cpu", custom_objects=SMALL)[0])   # pega o modelo mais novo do treino
                except Exception:
                    pass
            n += 1
            env.on_frame = None
            venv.seed(int(np.random.default_rng().integers(1 << 30)))
            obs = venv.reset()
            env.on_frame = on_frame
            total, info = 0.0, {"score": (0, 0), "frame": 0}
            state, start = None, np.ones(1, bool)
            try:
                while True:
                    adv = str(info.get("opponent") or "argentina")[:3].upper()
                    nv = f"N{info.get('level', 1)} " if a.niveis else ""
                    hud["text"] = (f"partida {n}  {nv}BRA {info['score'][0]} x {info['score'][1]} {adv}  "
                                   f"{info['frame'] / 60:4.1f}s  recompensa {total:+.2f}")
                    if hasattr(model.policy, "lstm_actor"):
                        action, state = model.predict(obs, state=state, episode_start=start,
                                                      deterministic=a.deterministic)
                        start = np.zeros(1, bool)
                    else:
                        action, _ = model.predict(obs, deterministic=a.deterministic)
                    obs, r, done, infos = venv.step(action)
                    total += float(r[0])
                    info = infos[0]
                    if done[0]:
                        break
            except NextMatch:
                pass
            print(f"partida {n}: nivel {info.get('level', 1)} BRA {info['score'][0]} x {info['score'][1]} "
                  f"{info.get('opponent') or 'argentina'}, recompensa {total:+.2f}", flush=True)
    except Quit:
        pass
    finally:
        env.on_frame = None
        venv.close()
        pygame.quit()


if __name__ == "__main__":
    main()
