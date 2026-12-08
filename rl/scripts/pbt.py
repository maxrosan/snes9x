"""Population Based Training (PBT) do agente do ISS: varios modelos PPO treinam em revezamento e, de tempos
em tempos, os piores copiam os pesos de um dos melhores e variam um pouco os hiperparametros.

Cada geracao:
  1. cada membro treina --interval rodadas (cada rodada = --envs partidas de 1 min), um de cada vez,
     usando as mesmas partidas em paralelo (um so conjunto de emuladores e uma so memoria de partidas);
  2. a nota de cada membro e a media das partidas das ultimas 2 vezes que ele treinou (2 x interval x envs
     partidas: bem menos ruido que uma rodada so) de:
       --fitness saldo   (padrao) saldo de gols + 5 x posse do Brasil (fracao 0..1): mede o que importa no
                         jogo e nao depende de como a recompensa esta montada (premios intermediarios
                         podem subir sem o time jogar melhor);
       --fitness reward  a recompensa por partida (como ate 2026-11-20);
  3. explorar: o pior quarto da populacao copia o modelo inteiro (pesos e otimizador) de um membro do
     melhor quarto e multiplica a taxa de aprendizado e o coeficiente de entropia por 0.8 ou 1.25;
  4. o membro com melhor nota vira ckpt/last.zip e ckpt/best.zip (watch.py --name <nome> assiste a ele).

Uso:
  python scripts/pbt.py --name pbt1 --envs 14 --obs pixels+ram --obs-size 128x112 --action single \
      [--members 4] [--interval 5] [--init runs/ppo5_runpod/ckpt/last.zip] [--resume]

Saidas em rl/runs/<name>/:
  members/m<i>.zip   modelo de cada membro
  pbt_state.json     geracao, hiperparametros e notas (permite retomar com --resume)
  pbt.csv            uma linha por membro por geracao (hiperparametros, nota, copia)
  progress.csv       uma linha por rodada, como no train.py, com a coluna extra 'membro'
  tb/                TensorBoard por membro: partida/* e eventos/* (contagens por partida), como no train.py
  ckpt/              last.zip e best.zip = melhor membro da ultima geracao; videos/ do melhor membro
"""

import argparse
import csv
import gc
import json
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import EP_STEPS, RUNS, build_vec, parse_size, record_video  # noqa: E402

LR_RANGE = (1e-5, 1e-3)
ENT_RANGE = (1e-4, 0.1)
PROGRESS_COLS = ["rodada", "partidas", "decisoes", "horas", "recompensa", "gols_bra", "gols_arg",
                 "posse_bra", "posse_arg", "linha_sem_gol", "suspeitos",
                 "chutes_bra", "chutes_arg", "passes_bra", "passes_arg", "roubadas_bra", "roubadas_arg", "membro"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="pbt1")
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--members", type=int, default=4)
    ap.add_argument("--interval", type=int, default=5, help="rodadas de cada membro por geracao")
    ap.add_argument("--rounds", type=int, default=100000, help="numero maximo de geracoes")
    ap.add_argument("--init", help="modelo .zip de partida para todos os membros (senao, comecam do zero)")
    ap.add_argument("--obs", default="pixels+ram", choices=["pixels", "ram", "pixels+ram"])
    ap.add_argument("--action", default="single", choices=["single", "combo"])
    ap.add_argument("--obs-size", default="128x112")
    ap.add_argument("--batch", type=int, default=450)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video-every", type=int, default=5, help="video do melhor membro a cada N geracoes (0 = nunca)")
    ap.add_argument("--save-every", type=int, default=0, help="ignorado (cada membro e salvo ao fim da sua vez)")
    ap.add_argument("--fitness", default="saldo", choices=["saldo", "reward"],
                    help="nota dos membros: saldo de gols + 5 x posse do Brasil (padrao) ou a recompensa")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback

    run = RUNS / a.name
    (run / "members").mkdir(parents=True, exist_ok=True)
    (run / "ckpt").mkdir(parents=True, exist_ok=True)
    state_path = run / "pbt_state.json"
    rng = random.Random(a.seed)

    if a.resume and state_path.exists():
        st = json.loads(state_path.read_text())
        print(f"retomando PBT na geracao {st['gen']}, membro {st['next']}", flush=True)
        if st.get("fitness", "reward") != a.fitness:
            # notas antigas noutra escala: zera o historico (cada membro precisa de 2 vezes de novo para copiar)
            print(f"  nota trocada de {st.get('fitness', 'reward')} para {a.fitness}: historico de notas zerado", flush=True)
            for m in st["members"]:
                m["hist"] = []
    else:
        # hiperparametros iniciais espalhados em escala logaritmica em torno dos do train.py (2.5e-4, 0.01)
        st = {"gen": 1, "next": 0, "round": 0, "members": [
            {"id": i, "lr": float(2.5e-4 * 2 ** rng.uniform(-1.5, 1.5)), "ent": float(0.01 * 2 ** rng.uniform(-1.5, 1.5)),
             "hist": [], "rounds": 0, "origem": "init"} for i in range(a.members)]}
        st["members"][0].update(lr=2.5e-4, ent=0.01)        # um membro com os valores de sempre, como referencia
    st["fitness"] = a.fitness
    a.members = len(st["members"])

    obs_size = parse_size(a.obs_size)
    venv = build_vec(a.obs, obs_size, a.envs, a.seed, a.action)
    policy = {"pixels": "CnnPolicy", "ram": "MlpPolicy", "pixels+ram": "MultiInputPolicy"}[a.obs]

    csv_path = run / "progress.csv"
    new_csv = not csv_path.exists()
    fcsv = open(csv_path, "a", newline="")
    wcsv = csv.writer(fcsv)
    if new_csv:
        wcsv.writerow(PROGRESS_COLS)
    pbt_path = run / "pbt.csv"
    new_pbt = not pbt_path.exists()
    fpbt = open(pbt_path, "a", newline="")
    wpbt = csv.writer(fpbt)
    if new_pbt:
        wpbt.writerow(["geracao", "membro", "lr", "ent", "recompensa_vez", "nota", "posse_bra", "saldo_gols",
                       "rodadas_membro", "evento", "nota_vez"])
    t0 = time.time()

    def save_state():
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(st, indent=1))
        tmp.replace(state_path)

    def fitness(e):
        """Nota de um conjunto de partidas (linhas de Rounds.eps)."""
        if a.fitness == "reward":
            return float(e[:, 0].mean())
        return float((e[:, 1] - e[:, 2]).mean() + 5.0 * e[:, 3].mean())

    def score(m):
        return float(np.mean(m["hist"][-2:])) if m["hist"] else -1e9

    class Rounds(BaseCallback):
        """Estatisticas por rodada do membro que esta treinando."""

        def __init__(self, member):
            super().__init__()
            self.member = member
            self.eps, self.evs, self.all = [], [], []

        def _on_step(self) -> bool:
            for info, done in zip(self.locals["infos"], self.locals["dones"]):
                if done:
                    self.eps.append((info["episode"]["r"], info["score"][0], info["score"][1],
                                     info["possession_bra"], info["possession_arg"],
                                     info["unscored_goal_line"], info["suspect_goals"]))
                    self.evs.append(info.get("event_counts", {}))
            return True

        def _on_rollout_end(self) -> None:
            if not self.eps:
                return
            st["round"] += 1
            self.member["rounds"] += 1
            e = np.array(self.eps, float)
            self.all += self.eps
            self.eps = []
            keys = sorted({k for d in self.evs for k in d})
            ev = {k: float(np.mean([d.get(k, 0) for d in self.evs])) for k in keys}
            self.evs = []
            m = e.mean(0)
            for k, v in zip(("recompensa", "gols_bra", "gols_arg", "posse_bra", "posse_arg"), m):
                self.logger.record(f"partida/{k}", v)
            self.logger.record("partida/saldo_gols", m[1] - m[2])
            self.logger.record("partida/nota", fitness(e))
            for k, v in ev.items():
                self.logger.record(f"eventos/{k}", v)
            hours = (time.time() - t0) / 3600
            wcsv.writerow([st["round"], len(e), self.model.num_timesteps, f"{hours:.3f}", f"{m[0]:.3f}", f"{m[1]:.3f}",
                           f"{m[2]:.3f}", f"{m[3]:.3f}", f"{m[4]:.3f}", int(e[:, 5].sum()), int(e[:, 6].sum())]
                          + [f"{ev.get(k, 0):.2f}" for k in ("chute_bra", "chute_arg", "passe_bra", "passe_arg",
                                                              "roubada_bra", "roubada_arg")] + [self.member["id"]])
            fcsv.flush()
            print(f"  m{self.member['id']} rodada {self.member['rounds']:4d} | recompensa {m[0]:+.2f} | "
                  f"gols {m[1]:.2f} x {m[2]:.2f} | posse BRA {m[3]:.0%} ARG {m[4]:.0%} | "
                  f"chutes {ev.get('chute_bra', 0):.1f} x {ev.get('chute_arg', 0):.1f} | {hours * 60:.1f} min", flush=True)

    def member_path(i):
        return run / "members" / f"m{i}.zip"

    def load_member(mem):
        p = member_path(mem["id"])
        kw = dict(env=venv, tensorboard_log=str(run / "tb"), learning_rate=mem["lr"], ent_coef=mem["ent"])
        if p.exists():
            return PPO.load(p, **kw)
        if a.init:
            return PPO.load(a.init, **kw)
        return PPO(policy, venv, verbose=0, seed=a.seed + mem["id"], tensorboard_log=str(run / "tb"),
                   n_steps=EP_STEPS, batch_size=a.batch, n_epochs=4, learning_rate=mem["lr"], gamma=0.995,
                   gae_lambda=0.95, clip_range=0.1, ent_coef=mem["ent"], vf_coef=0.5, max_grad_norm=0.5)

    print(f"PBT '{a.name}': {a.members} membros, nota {a.fitness}, {a.interval} rodadas por vez, {a.envs} partidas por rodada, "
          f"obs={a.obs} {a.obs_size}, acao={a.action}" + (f", inicio em {a.init}" if a.init else ""), flush=True)
    try:
        while st["gen"] <= a.rounds:
            gen = st["gen"]
            if st["next"] == 0:
                print(f"geracao {gen}: " + ", ".join(f"m{m['id']} lr {m['lr']:.1e} ent {m['ent']:.1e}"
                                                    for m in st["members"]), flush=True)
            # ---- cada membro treina a sua vez
            while st["next"] < a.members:
                mem = st["members"][st["next"]]
                model = load_member(mem)
                # o load ressemeia tudo (inclusive as partidas) com a semente salva: sem isto, todo membro
                # em toda geracao jogaria as mesmas partidas
                model.set_random_seed(a.seed + 1000 * gen + 10 * mem["id"] + st["round"])
                cb = Rounds(mem)
                try:
                    model.learn(total_timesteps=a.interval * EP_STEPS * a.envs, callback=cb,
                                reset_num_timesteps=False, tb_log_name=f"m{mem['id']}")
                finally:
                    model.save(member_path(mem["id"]))   # mesmo se interrompido: nao perde o que treinou
                e = np.array(cb.all, float)
                mem["hist"].append(fitness(e))
                mem["last"] = {"posse_bra": float(e[:, 3].mean()), "saldo": float((e[:, 1] - e[:, 2]).mean()),
                               "recompensa": float(e[:, 0].mean())}
                st["next"] += 1
                save_state()
                del model, cb
                gc.collect()

            # ---- notas, melhor membro e explorar
            ranked = sorted(st["members"], key=score, reverse=True)
            notes = {m["id"]: score(m) for m in ranked}       # notas antes das copias
            snap = {m["id"]: (m["lr"], m["ent"], m.get("last", {}).get("recompensa", float("nan")), m["hist"][-1])
                    for m in ranked}
            best = ranked[0]
            shutil.copyfile(member_path(best["id"]), run / "ckpt" / "best.zip")
            shutil.copyfile(member_path(best["id"]), run / "ckpt" / "last.zip")
            events = {m["id"]: "" for m in st["members"]}
            k = max(1, a.members // 4)
            ready = all(len(m["hist"]) >= 2 for m in st["members"])
            if ready and a.members > 1:
                for loser in ranked[-k:]:
                    src = rng.choice(ranked[:k])
                    shutil.copyfile(member_path(src["id"]), member_path(loser["id"]))
                    lr = min(max(src["lr"] * rng.choice((0.8, 1.25)), LR_RANGE[0]), LR_RANGE[1])
                    ent = min(max(src["ent"] * rng.choice((0.8, 1.25)), ENT_RANGE[0]), ENT_RANGE[1])
                    events[loser["id"]] = (f"copiou m{src['id']} (nota {score(src):+.2f} contra {score(loser):+.2f}); "
                                           f"lr {loser['lr']:.1e}->{lr:.1e}, ent {loser['ent']:.1e}->{ent:.1e}")
                    loser.update(lr=lr, ent=ent, hist=list(src["hist"][-1:]), origem=f"m{src['id']} g{gen}")
            for m in st["members"]:
                lr, ent, rew, fit = snap[m["id"]]             # valores com que o membro jogou esta geracao
                wpbt.writerow([gen, m["id"], f"{lr:.3e}", f"{ent:.3e}", f"{rew:.3f}", f"{notes[m['id']]:.3f}",
                               f"{m.get('last', {}).get('posse_bra', float('nan')):.3f}",
                               f"{m.get('last', {}).get('saldo', float('nan')):.3f}", m["rounds"], events[m["id"]],
                               f"{fit:.3f}"])
            fpbt.flush()
            print(f"geracao {gen} fim | notas: " + ", ".join(f"m{m['id']} {notes[m['id']]:+.2f}" for m in ranked)
                  + f" | melhor m{best['id']}", flush=True)
            for i, ev in events.items():
                if ev:
                    print(f"  m{i} {ev}", flush=True)
            st["gen"] += 1
            st["next"] = 0
            save_state()

            if a.video_every and a.envs > 1 and gen % a.video_every == 0:
                model = PPO.load(run / "ckpt" / "best.zip", device="cpu")
                info = record_video(model, a.obs, obs_size, run / "videos" / f"gen_{gen:04d}_m{best['id']}.mp4",
                                    seed=gen, action_mode=a.action)
                print(f"  video da geracao {gen} (m{best['id']}): placar {info.get('score')}", flush=True)
                del model
    finally:
        save_state()
        fcsv.close()
        fpbt.close()
        venv.close()
    print("fim do PBT; melhor modelo em", run / "ckpt" / "best.zip")


if __name__ == "__main__":
    main()
