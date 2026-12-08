"""Converte as partidas jogadas por humano (rl/demos/*.npz, gravadas por play_demo.py) para o formato do DQN.

Cada demo guarda a semente, o adversario, o nivel e a acao de cada passo. Aqui a partida e jogada de novo no
emulador com essas mesmas acoes, no ambiente do run_dqn.py: a tela sai em 84x84, o vetor da RAM vem junto e a
recompensa e a do RECOMPENSA atual. A cada passo a RAM reproduzida e comparada com a gravada; se divergir (emulador
ou regras diferentes de quando a demo foi gravada), a demo e cortada naquele passo.

Saida: rl/demos_dqn/<mesmo nome>.npz com telas (N+1, 84, 84, 3), rams (N+1, 58), acoes (N, indice em run_dqn.ACOES),
recompensas (N,), fim (a ultima acao encerrou a partida?) e um resumo (placar, posse, chutes, recompensa total).

Uso (pula as ja convertidas):
  .venv/Scripts/python.exe scripts/demos_para_dqn.py             as antigas, contra a Argentina no nivel 1
  .venv/Scripts/python.exe scripts/demos_para_dqn.py --nivel5    as de nivel 5
"""

import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np

RL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RL))
from snesrl import run_dqn as R  # noqa: E402
from snesrl.envs import ISSEnv  # noqa: E402
from snesrl.games import iss_deluxe as iss  # noqa: E402

def acao_dqn(direcao: int, botao: int) -> int:
    """[direcao, botao] da demo (botao 0 = nenhum, 1..4 = A, B, X, Y) -> indice na lista de 144 combinacoes
    [direcao, A, B, X, Y] da v6 (direcao * 16 + A*8 + B*4 + X*2 + Y). O run_dqn.py (v7) converte de volta para
    [direcao, botao] ao carregar; o formato do arquivo ficou o mesmo para nao reconverter as demos."""
    return int(direcao) * 16 + (0, 8, 4, 2, 1)[int(botao)]


def recompensa(segurar: int):
    """Recompensa do DQN com `segurar` passos de anti-cera (o chute forcado muda o jogo, entao tem de ser o de quando
    a demo foi gravada)."""
    return dataclasses.replace(R.RECOMPENSA, keeper_hold_steps=segurar, still_hold_steps=segurar, throw_hold_steps=segurar)


def ambiente(nivel5: bool) -> ISSEnv:
    """Mesmo ambiente do play_demo.py (para a semente sortear o mesmo estado), com a recompensa do DQN."""
    kw = {"opponents": tuple(iss.OPPONENTS), "level": (5,)} if nivel5 else {}
    return ISSEnv(obs_type="pixels+ram", action_mode="single", reward=recompensa(45), **kw)


def reproduzir(env: ISSEnv, d) -> dict:
    obs, info = env.reset(seed=int(d["seed"]))
    ram_demo, acts = d["ram"], d["actions"]
    telas, rams, acoes, recs = [obs["pixels"]], [obs["ram"]], [], []
    bate = bool(np.allclose(obs["ram"], ram_demo[0], atol=1e-4))
    fim, passos_ok = False, 0
    if bate:
        for t, (direcao, botao) in enumerate(acts):
            obs, r, term, trunc, info = env.step([int(direcao), int(botao)])
            acoes.append(acao_dqn(direcao, botao))
            recs.append(r)
            telas.append(obs["pixels"])
            rams.append(obs["ram"])
            passos_ok = t + 1
            if term or trunc:
                fim = bool(term)
                break
            if t + 1 < len(ram_demo) and not np.allclose(obs["ram"], ram_demo[t + 1], atol=1e-4):
                break       # divergiu: fica so ate aqui (a ultima acao ainda vale, a tela seguinte e a reproduzida)
    ev = info.get("event_counts", {})
    return {"telas": np.array(telas, np.uint8), "rams": np.array(rams, np.float32), "acoes": np.array(acoes, np.int64),
            "recompensas": np.array(recs, np.float32), "fim": fim, "passos": passos_ok, "passos_demo": len(acts),
            "placar": np.array(info["score"]), "posse_bra": float(info.get("possession_bra", 0.0)),
            "chutes": int(ev.get("chute_bra", 0)), "total": float(np.sum(recs)) if recs else 0.0,
            "adversario": str(info.get("opponent") or "argentina"), "nivel": int(info.get("level") or 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--demos", default=str(RL / "demos"))
    ap.add_argument("--out", default=str(RL / "demos_dqn"))
    ap.add_argument("--max", type=int, default=0, help="converte so as primeiras N (0 = todas)")
    ap.add_argument("--so", default="", help="so os arquivos cujo nome contem este texto")
    ap.add_argument("--nivel5", action="store_true",
                    help="converte as demos de nivel 5 (nome com _n5_); sem isto, as antigas contra a Argentina no nivel 1. "
                         "Sao dois ambientes diferentes e o emulador so permite um por processo: rodar uma vez de cada jeito")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    arquivos = sorted(f for f in Path(a.demos).glob("*.npz") if a.so in f.name and ("_n5_" in f.name) == a.nivel5)
    if a.max:
        arquivos = arquivos[:a.max]
    env = ambiente(a.nivel5)
    for f in arquivos:
        destino = out / f.name
        if destino.exists():
            continue
        d = np.load(f)
        melhor = None
        for segurar in (45, 0):                 # anti-cera atual; se nao bater, sem anti-cera
            env.rcfg = recompensa(segurar)
            r = reproduzir(env, d)
            if melhor is None or r["passos"] > melhor["passos"]:
                melhor, melhor["segurar"] = r, segurar
            if r["passos"] == r["passos_demo"]:
                break
        r = melhor
        if r["passos"] >= 60:                   # menos de 4 s reproduzidos nao vale guardar
            np.savez_compressed(destino, **r)
        print(f"{f.name}: {r['passos']}/{r['passos_demo']} passos (anti-cera {r['segurar']}), placar "
              f"{r['placar'][0]}-{r['placar'][1]} x {r['adversario']} n{r['nivel']}, posse {r['posse_bra']:.0%}, "
              f"chutes {r['chutes']}, recompensa {r['total']:+.1f}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
