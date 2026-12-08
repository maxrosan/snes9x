"""Partidas CPU x CPU (Brasil x adversario, GAME LEVEL 5) gravadas como demos para imitacao (formato do play_demo.py).

O jogo tem o modo CPU VS CPU; o controle 1 nao interfere (conferido: com ou sem botoes, a partida sai igual). Os
indices 0..10 continuam sendo o Brasil e $16DA (controlado) segue o jogador ativo do Brasil (o dono da bola em 93% das
decisoes com a bola no Brasil), entao a observacao e a mesma do treino. Como o computador nao aperta botoes, a acao de
cada decisao e deduzida pelo que aconteceu na decisao seguinte (`deduce_actions`):
  direcao  sentido do deslocamento do jogador controlado (parado: nenhuma). Medido nas partidas do agente: com a direcao
           segurada, o movimento sai no angulo certo (+-22,5 graus) em 71% das vezes;
  botao    bola saindo do pe do controlado: X (chute) se vai rapida rumo a boca do gol, A (lancamento) se sobe,
           B (passe) se nao; sem chutar, Y (correr) acima de RUN_SPEED px por decisao; senao nenhum.

uso: python scripts/cpu_demos.py --out demos_cpu --opponents argentina,germany --chunks 3
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snesrl import SnesCore  # noqa: E402
from snesrl.envs import ISSEnv  # noqa: E402
from snesrl.envs.iss_env import FIELD_LEN, RewardConfig  # noqa: E402
from snesrl.games import iss_deluxe as iss  # noqa: E402
from snesrl.macro import run_macro  # noqa: E402

RUN_SPEED = 6.5          # px por decisao: acima disto, conta como correndo (Y). Agente: ~8 com Y, ~5 sem
MOVE_MIN = 0.5           # abaixo disto o jogador esta parado
GOAL_Y = (250, 390)      # boca do gol (folgada) em y; o centro e 320
_ANG = np.array([-90, -45, 0, 45, 90, 135, 180, -135])     # direcoes 1..8 (y cresce para baixo)


def cpu_state(core: SnesCore, opponent: str, level: int = 5) -> bytes:
    """Do boot (core.reset) ate a bola rolando numa partida CPU x CPU: Brasil x `opponent`, GAME LEVEL `level`.
    O core so permite um SnesCore por processo: usa o do ambiente."""
    st = list(iss._STEPS)
    moves = ["LEFT"] * (3 - level) if level < 3 else ["RIGHT"] * (level - 3)
    moves += ["w20"] * (2 - len(moves))
    k = st.index("LEFT w10 LEFT w10 DOWN w10 RIGHT w20")
    st[k] = " ".join(m if m.startswith("w") else f"{m} w10" for m in moves) + " DOWN w10 RIGHT w20"
    i = st.index("A w180")                                   # OPEN GAME
    n_left, n_right = iss.TEAMS[opponent]
    pick = " ".join(["L w60 w1"] * n_left + ["RIGHT w30 w1"] * n_right) or "w1"
    core.reset()
    run_macro(core, " ".join(s + " w1" for s in st[:i + 2]))
    run_macro(core, "DOWN w30 w1 " * 4 + "A w180 w1 A w120 w1 " + pick + " w30 w1 A w180 w1 A w180 w1 A w240 w1 "
              "A w60 w1 A w1500 w1 A w1500 w1 A w390 w1")
    return core.save_state()


def deduce_actions(st: dict) -> np.ndarray:
    """Acoes [direcao, botao] por decisao a partir dos estados gravados (a ultima decisao fica parada)."""
    pl, ball, own, ctrl, right = st["pl"], st["ball"], st["owner"], st["ctrl"], st["right"]
    n = len(own)
    act = np.zeros((n, 2), np.int64)
    for t in range(n - 1):
        c = int(ctrl[t])
        v = pl[t + 1, c] - pl[t, c]
        sp = float(np.hypot(*v))
        if ctrl[t + 1] == c and MOVE_MIN <= sp < 40:          # >40: troca de posicao (reinicio, gol)
            a = np.degrees(np.arctan2(v[1], v[0]))
            act[t, 0] = int(np.argmin(np.abs((a - _ANG + 180) % 360 - 180))) + 1
        if own[t] == c and own[t + 1] == -1 and t + 4 < n:   # a bola saiu do pe do controlado
            b = ball[t + 1:t + 5].astype(float)
            vx, vy = b[1, 0] - b[0, 0], b[1, 1] - b[0, 1]
            gx = FIELD_LEN if right[t] else 0
            toward = (gx - b[0, 0]) * vx > 0
            y_at = b[0, 1] + vy * (gx - b[0, 0]) / vx if abs(vx) > 1e-6 else -1e9
            fast = np.hypot(vx, vy) >= 15
            high = np.abs(b[:, 2]).max() >= 10
            if toward and fast and GOAL_Y[0] <= y_at <= GOAL_Y[1] and abs(gx - b[0, 0]) <= 700:
                act[t, 1] = 3
            elif high:
                act[t, 1] = 1
            else:
                act[t, 1] = 2
        elif sp >= RUN_SPEED and act[t, 0]:
            act[t, 1] = 4
    return act


def record(opponent: str, chunks: int, out: Path, seed: int) -> list[str]:
    env = ISSEnv(obs_type="pixels+ram", obs_size=(112, 128), action_mode="single", opponents=(opponent,), level=(5,),
                 memory=True, reward=RewardConfig.ppo21())
    env.reset(seed=seed)
    env._core.load_state(cpu_state(env._core, opponent))
    real_load = env._core.load_state
    env._core.load_state = lambda *a, **k: None      # gol: o proprio jogo faz a nova saida (nao carregar o estado 1P)
    obs, _ = env._start_episode("cpu")
    names = []
    for ch in range(chunks):
        pix, ram, keys = [], [], {k: [] for k in ("pl", "ball", "owner", "ctrl", "right")}
        done = False
        while not done:
            s = env._prev
            pix.append(obs["pixels"]); ram.append(obs["ram"])
            keys["pl"].append(s.players.astype(np.float32)); keys["ball"].append(s.ball)
            keys["owner"].append(-1 if s.owner is None else s.owner); keys["ctrl"].append(s.controlled)
            keys["right"].append(s.bra_attacks_right)
            obs, _, term, trunc, _ = env.step(np.array([0, 0]))
            done = term or trunc
        st = {k: np.array(v) for k, v in keys.items()}
        act = deduce_actions(st)
        score = np.array(env._score)
        name = f"cpu_{opponent}_{seed}_{ch}_{score[0]}x{score[1]}_n5_.npz"
        np.savez_compressed(out / name, pixels=np.array(pix), ram=np.array(ram, np.float32), actions=act,
                            rewards=np.zeros(len(act), np.float32), score=score, seed=seed, start_state="cpu",
                            level=5, opponent=opponent[:5])
        names.append(f"{name}: {len(act)} decisoes, botoes {np.bincount(act[:, 1], minlength=5).tolist()}")
        obs, _ = env._start_episode("cpu")           # continua a mesma partida do emulador
    env._core.load_state = real_load
    env.close()
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="demos_cpu")
    ap.add_argument("--opponents", default="argentina,germany,italy,france,holland,england,spain,nigeria")
    ap.add_argument("--chunks", type=int, default=3, help="trechos de 60 s (900 decisoes) por adversario")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i, opp in enumerate(a.opponents.split(",")):
        for line in record(opp, a.chunks, out, seed=100 + i):
            print(line, f"({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
