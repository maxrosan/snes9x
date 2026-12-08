"""Cenarios que ja comecam no ataque do Brasil, tirados de partidas gravadas pelo play_demo.py.

Uso: python scripts/make_attack_states.py [--demos demos demos_ataque_n5] [--nivel 5] [--por-zona 40] [--procs 4]
Gera em rl/games/iss_deluxe/states/ataque/lvl<N>/: um .state por cenario e index.json.

Cada partida e refeita no emulador (mesma semente, mesmas acoes) e so vale enquanto a RAM bate com a gravada. Quando
um jogador de linha do Brasil esta com a bola no ataque, o estado e guardado: no maximo um por zona em cada posse.
Zonas: lado (esq, meio, dir, do ponto de vista de quem ataca) x distancia (longe, perto do gol).
So ficam os cenarios em que, sem apertar nada por 8 quadros, o Brasil continua com a bola em jogo. A escolha final
equilibra as zonas e varia o adversario e a partida.
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from snesrl.demos import demo_level  # noqa: E402
from snesrl.envs import ISSEnv  # noqa: E402
from snesrl.games import iss_deluxe as iss  # noqa: E402
from snesrl.games.iss_ram import FIELD_LEN, FIELD_WID, KEEPER_BRA, read_state  # noqa: E402

DEPTH = (0.58, 0.75, 0.93)          # longe: 0,58-0,75 do campo; perto: 0,75-0,93


def zone(s) -> str | None:
    if s.owner_team != "BRA" or s.owner == KEEPER_BRA or not s.in_play or s.ball[2] > 8:
        return None
    ax = s.attack_x(s.ball[0]) / FIELD_LEN
    y = s.ball[1] / FIELD_WID if s.bra_attacks_right else 1 - s.ball[1] / FIELD_WID
    if not (DEPTH[0] <= ax < DEPTH[2] and 0.02 < y < 0.98):
        return None
    return ("esq" if y < 1 / 3 else "meio" if y <= 2 / 3 else "dir") + ("_longe" if ax < DEPTH[1] else "_perto")


def harvest(args):
    files, level = args
    out, bad = [], []
    # obs "ram": sem tela, mais rapido; o emulador e o resto do ambiente sao os mesmos
    env = ISSEnv(obs_type="ram", action_mode="single", opponents=tuple(iss.OPPONENTS), level=(level,))
    for f in files:
        d = np.load(f)
        obs, info = env.reset(seed=int(d["seed"]))
        ram, acts = d["ram"][:, :env.n_ram], d["actions"]
        seen = set()
        for k in range(len(acts)):
            if not np.array_equal(obs, ram[k]):
                bad.append((Path(f).name, k))
                break
            s = env._prev
            if s.owner_team == "ARG" or not s.in_play:
                seen = set()
            z = zone(s)
            if z and z not in seen:
                st = env._core.save_state()
                env._core.step(0, 8, render=False)
                t = read_state(env._core.ram)
                env._core.load_state(st)
                if t.owner_team == "BRA" and t.in_play:
                    seen.add(z)
                    near = float(min(np.hypot(*(p - np.array(s.ball[:2]))) for p in s.players[11:]))
                    out.append(dict(zona=z, adversario=info["opponent"], nivel=level, demo=Path(f).name, passo=k,
                                    x=round(s.attack_x(s.ball[0]) / FIELD_LEN, 3), y=round(s.ball[1] / FIELD_WID, 3),
                                    marcador=round(near), estado=st))
            obs, _, te, tr, _ = env.step(acts[k])
            if te or tr:
                break
    env.close()
    return out, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", nargs="+", default=["demos", "demos_ataque_n5"])
    ap.add_argument("--nivel", type=int, default=5)
    ap.add_argument("--por-zona", type=int, default=40)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    files = [str(f) for d in a.demos for f in sorted((ROOT / d).glob("*.npz")) if demo_level(f) == a.nivel]
    parts = [(files[i::a.procs], a.nivel) for i in range(a.procs)]
    cands, bad = [], []
    with ProcessPoolExecutor(a.procs) as ex:
        for c, b in ex.map(harvest, parts):
            cands += c
            bad += b
    print(f"{len(files)} partidas refeitas, {len(bad)} divergiram da gravacao, {len(cands)} candidatos")
    for name, k in bad[:5]:
        print(f"   divergiu: {name} na decisao {k}")
    out = iss.STATES_DIR / "ataque" / f"lvl{a.nivel}"
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.state"):
        f.unlink()
    rng = np.random.default_rng(0)
    index = []
    for z in sorted({c["zona"] for c in cands}):
        pool = [cands[i] for i in rng.permutation(len(cands)) if cands[i]["zona"] == z]
        chosen, n_opp, n_demo = [], {}, {}
        while pool and len(chosen) < a.por_zona:        # o proximo e do time e da partida menos usados ate aqui
            c = min(pool, key=lambda c: (n_opp.get(c["adversario"], 0), n_demo.get(c["demo"], 0)))
            pool.remove(c)
            chosen.append(c)
            n_opp[c["adversario"]] = n_opp.get(c["adversario"], 0) + 1
            n_demo[c["demo"]] = n_demo.get(c["demo"], 0) + 1
        for i, c in enumerate(chosen):
            name = f"{z}_{i:02d}_{c['adversario']}.state"
            (out / name).write_bytes(c["estado"])
            index.append({"arquivo": name, **{k: v for k, v in c.items() if k != "estado"}})
        print(f"  {z}: {sum(c['zona'] == z for c in cands)} candidatos, {len(chosen)} escolhidos, {len(n_opp)} adversarios")
    (out / "index.json").write_text(json.dumps(index, indent=1))
    print(f"{len(index)} cenarios -> {out}")


if __name__ == "__main__":
    main()
