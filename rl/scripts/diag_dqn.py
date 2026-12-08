"""Diagnostico do DQN (run_dqn.py, v7): a rede liga a situacao a acao?

Mede, numa rede salva:
  1. jogando sem acaso (so a melhor acao): quantas acoes diferentes usa por partida e o resultado;
  2. em situacoes de partidas jogadas com epsilon 0,3: quanto da preferencia entre acoes e fixa (igual em toda
     situacao) e quanto muda com a situacao; em quantas situacoes a melhor acao muda se trocarmos as telas ou a RAM;
  3. nas partidas do Max (demos_dqn): em que posicao a rede poe a acao que ele apertou e quantas vezes ela escolheria
     a mesma direcao / o mesmo botao.

Uso:  python scripts/diag_dqn.py [--modelo runs/dqn/rede.pt] [--partidas 4]
"""

import argparse
import collections
import sys
from pathlib import Path

import numpy as np
import torch

RL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RL))
from snesrl import run_dqn as R  # noqa: E402
from snesrl.envs import ISSEnv  # noqa: E402

NOMES_DIR = ["parado", "cima", "cima-dir", "direita", "baixo-dir", "baixo", "baixo-esq", "esquerda", "cima-esq"]
NOMES_BOT = ["nenhum", "A", "B", "X", "Y"]


def nome(k: int) -> str:
    d, b = R.ACOES[k]
    return f"{NOMES_DIR[d]}+{NOMES_BOT[b]}"


def jogar(env, rede, seed: int, eps: float):
    o, info = env.reset(seed=seed)
    pilha = collections.deque([o["pixels"]] * R.TELAS, maxlen=R.TELAS)
    P, M, gulosas = [], [], []
    done, t, k = False, 0, 0
    while not done:
        if t % R.REPETIR == 0:
            P.append(np.array(pilha))
            M.append(o["ram"].copy())
            with torch.no_grad():
                g = int(rede(R.preparar_pilha(pilha), R.preparar_ram(o["ram"]))[0].argmax())
            gulosas.append(g)
            k = np.random.randint(len(R.ACOES)) if np.random.rand() < eps else g
        o, r, te, tr, info = env.step(R.ACOES[k])
        pilha.append(o["pixels"])
        t += 1
        done = te or tr
    return np.array(P), np.array(M), gulosas, info


@torch.no_grad()
def notas(rede, P, M, lote: int = 256) -> np.ndarray:
    return np.concatenate([rede(R.preparar_pilha(P[i:i + lote]), R.preparar_ram(M[i:i + lote])).cpu().numpy()
                           for i in range(0, len(P), lote)])


def decompor(Q: np.ndarray, rotulo: str):
    pref = Q - Q.mean(1, keepdims=True)
    fixa = pref.mean(0, keepdims=True)
    vf, ve = (fixa ** 2).mean(), ((pref - fixa) ** 2).mean()
    cnt = collections.Counter(Q.argmax(1).tolist())
    top = cnt.most_common(3)
    ordem = np.sort(Q, 1)
    print(f"[{rotulo}] {len(Q)} situacoes | Q medio {Q.mean():.2f}, desvio entre situacoes {Q.mean(1).std():.2f}")
    print(f"   preferencia entre acoes: parte fixa {vf ** .5:.3f}, parte que muda com a situacao {ve ** .5:.3f}"
          f" -> {100 * vf / (vf + ve):.0f}% fixa")
    print(f"   melhor acao: {len(cnt)} diferentes; as mais comuns: "
          + ", ".join(f"{nome(k)} {100 * n / len(Q):.0f}%" for k, n in top)
          + f" | folga da 1a para a 2a {np.mean(ordem[:, -1] - ordem[:, -2]):.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--modelo", default=str(R.MODELO_PADRAO))
    ap.add_argument("--partidas", type=int, default=4)
    a = ap.parse_args()
    np.random.seed(0)
    torch.manual_seed(0)
    rede = R.build_NN()
    ck = torch.load(a.modelo, map_location=R.DISPOSITIVO)
    rede.load_state_dict(ck["rede"])
    rede.eval()
    print(f"rede de {a.modelo}, partida {ck['partida']}")
    env = ISSEnv(obs_type="pixels+ram", reward=R.RECOMPENSA, action_mode="single")

    print("1) jogando sem acaso:")
    for s in range(3000, 3000 + a.partidas):
        _, _, g, info = jogar(env, rede, s, 0.0)
        c = collections.Counter(g)
        ev = info["event_counts"]
        print(f"   placar {info['score'][0]}-{info['score'][1]}, posse BRA {info['possession_bra']:.0%}, chutes "
              f"{ev.get('chute_bra', 0)} | {len(c)} acoes diferentes; mais usadas: "
              + ", ".join(f"{nome(k)} {100 * n / len(g):.0f}%" for k, n in c.most_common(3)))

    print("2) situacoes de partidas com epsilon 0,3:")
    Ps, Ms = [], []
    for s in range(2000, 2000 + a.partidas):
        P, M, _, _ = jogar(env, rede, s, 0.3)
        Ps.append(P)
        Ms.append(M)
    env.close()
    P, M = np.concatenate(Ps), np.concatenate(Ms)
    Q = notas(rede, P, M)
    decompor(Q, "agente")
    perm = np.random.permutation(len(P))
    Qt, Qr = notas(rede, P[perm], M), notas(rede, P, M[perm])
    print(f"   trocando as telas entre situacoes a melhor acao muda em {100 * (Qt.argmax(1) != Q.argmax(1)).mean():.0f}%;"
          f" trocando a RAM, em {100 * (Qr.argmax(1) != Q.argmax(1)).mean():.0f}%")
    com = M[:, 51] > 0.5
    for rot, m in (("Brasil com a bola", com), ("sem a bola", ~com)):
        if m.sum() >= 5:
            c = collections.Counter(Q[m].argmax(1).tolist())
            print(f"   {rot} ({m.sum()}): " + ", ".join(f"{nome(k)} {100 * n / m.sum():.0f}%" for k, n in c.most_common(4)))

    demos = R.carregar_demos()
    if demos is not None:
        print("3) partidas do Max:")
        cand = np.flatnonzero(demos.validas[:demos.tamanho])
        i = np.random.choice(cand, min(2000, len(cand)), replace=False)
        Qd = notas(rede, demos._pilhas(i), demos.rams[i])
        ad = demos.acoes[i]
        decompor(Qd, "demos")
        pos = (Qd > Qd[np.arange(len(ad)), ad][:, None]).sum(1)
        melhor = Qd.argmax(1)
        print(f"   acao do Max: posicao media {pos.mean():.1f} de {len(R.ACOES)} (acaso = {(len(R.ACOES) - 1) / 2:.0f});"
              f" e a melhor da rede em {100 * (pos == 0).mean():.0f}% (acaso = {100 / len(R.ACOES):.0f}%)")
        print(f"   mesma direcao em {100 * (melhor // R.BOTOES == ad // R.BOTOES).mean():.0f}% (acaso 11%);"
              f" mesmo botao em {100 * (melhor % R.BOTOES == ad % R.BOTOES).mean():.0f}% (acaso 20%)")
        com = demos.rams[i][:, 51] > 0.5
        print(f"   V medio: Max com a bola {Qd[com].mean():.2f}, sem a bola {Qd[~com].mean():.2f}; agente {Q.mean():.2f}")


if __name__ == "__main__":
    main()
