"""Avaliacao fixa do DQN em todos os 60 comecos de partida (ver run_dqn.avaliar_fixo), epsilon 0.
Uso: python scripts/avaliar_dqn.py rede1.pt [rede2.pt ...]"""
import sys, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snesrl.run_dqn import build_NN, avaliar_fixo, RECOMPENSA
from snesrl.run_dqn import ISSEnv
env = ISSEnv(obs_type="pixels+ram", reward=RECOMPENSA, action_mode="single")
for nome in sys.argv[1:]:
    ck = torch.load(nome, map_location="cpu", weights_only=False)
    rede = build_NN(); rede.load_state_dict(ck["rede"]); rede.eval()
    av = avaliar_fixo(rede, env)
    print(f"{nome.replace(chr(92), '/').split('/')[-1]}: gols {av['gf']}-{av['gc']} | V/E/D {av['v']}/{av['e']}/{av['d']}"
          f" | posse {100 * av['posse']:.1f}% | chutes {av['chutes']} | {av['n']} partidas", flush=True)
