"""Testa o ambiente ISSEnv: check_env, agente aleatorio, gols/reinicio e velocidade.

Uso: python scripts/test_env.py [--episodes 6] [--workers 8] [--out pasta]
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gymnasium as gym  # noqa: E402
from gymnasium.utils.env_checker import check_env  # noqa: E402

from snesrl.envs import ISSEnv  # noqa: E402


def make(obs_type="pixels"):
    return lambda: ISSEnv(obs_type=obs_type)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="out_test_env")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1) Conformidade com a API do Gymnasium
    for obs_type in ("pixels", "ram", "pixels+ram"):
        env = ISSEnv(obs_type=obs_type)
        check_env(env, skip_render_check=True)
        env.close()
        print(f"[OK] check_env obs_type={obs_type}")

    # 2) Agente aleatorio: partidas completas
    env = ISSEnv(obs_type="pixels+ram")
    rng = np.random.default_rng(0)
    totals = []
    strip = []
    for ep in range(a.episodes):
        obs, info = env.reset(seed=ep)
        start = info["start_state"]
        ret, steps, goals_seen, t0 = 0.0, 0, [], time.perf_counter()
        done = False
        while not done:
            # aleatorio "humano": segura a mesma acao por 2 a 8 decisoes
            if steps % int(rng.integers(2, 9)) == 0:
                act = env.action_space.sample()
            obs, r, term, trunc, info = env.step(act)
            ret += r
            steps += 1
            done = term or trunc
            for e in info["events"]:
                if e.startswith("gol"):
                    goals_seen.append((steps, e))
                    # depois do gol a partida recomeca no centro
                    assert abs(info["ball"][0] - 928) < 5 and abs(info["ball"][1] - 320) < 5, info["ball"]
            if ep == 0 and steps % 75 == 0:
                strip.append(obs["pixels"])
        dt = time.perf_counter() - t0
        totals.append(ret)
        print(f"partida {ep}: inicio {start:11s} placar {info['score'][0]}-{info['score'][1]}  "
              f"recompensa {ret:+.2f}  posse BRA {info['possession_bra']:.0%} ARG {info['possession_arg']:.0%}  "
              f"{steps} decisoes ({info['frame']} quadros) em {dt:.1f}s = {info['frame'] / dt:.0f} q/s"
              f"  gols {goals_seen}  suspeitos {info['suspect_goals']} linha-sem-gol {info['unscored_goal_line']}")
        assert info["frame"] == 3600 and steps == 900
    env.close()
    Image.fromarray(np.concatenate(strip, 1)).resize((84 * 2 * len(strip), 168), Image.NEAREST).save(out / "obs_strip.png")
    print(f"[OK] {a.episodes} partidas de 1 minuto; recompensa media {np.mean(totals):+.2f}")

    # 3) Velocidade com varios processos (um emulador por processo)
    for n in (1, a.workers):
        venv = gym.vector.AsyncVectorEnv([make("pixels") for _ in range(n)])
        venv.reset(seed=0)
        acts = venv.action_space.sample()
        t0 = time.perf_counter()
        k = 300
        for i in range(k):
            if i % 4 == 0:
                acts = venv.action_space.sample()
            venv.step(acts)
        dt = time.perf_counter() - t0
        sps = n * k / dt
        print(f"velocidade com {n} processo(s): {sps:.0f} decisoes/s = {sps * 4:.0f} quadros/s "
              f"= {sps * 4 / 3600:.1f} partidas de 1 min por segundo")
        venv.close()


if __name__ == "__main__":
    main()
