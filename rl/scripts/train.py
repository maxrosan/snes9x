"""Treina o agente do ISS (Brasil x Argentina) com PPO.

Cada rodada: N partidas de 1 minuto em paralelo (uma por processo) -> treina -> repete.

Uso:
  python scripts/train.py --name ppo1 [--envs 8] [--rounds 500] [--obs pixels] [--obs-size 84x84] [--resume]
  python scripts/train.py --name ppo4 --obs pixels+ram --obs-size 128x112     # tela maior + vetor da memoria
  python scripts/train.py --name ppo8 --obs pixels+ram --obs-size 128x112 --action single --demos demos
      # com imitacao das partidas de humano: pre-treino antes da 1a rodada e passos de imitacao a cada
      # rodada, com peso caindo ate 0 em --bc-rounds rodadas

Saidas em rl/runs/<name>/:
  tb/            graficos do TensorBoard (tensorboard --logdir runs)
  ckpt/          modelos salvos a cada --save-every rodadas (last.zip e sempre o mais recente)
  videos/        uma partida gravada a cada --video-every rodadas
  progress.csv   uma linha por rodada (placar medio, recompensa, posse...)
"""

import argparse
import os
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snesrl.policies import big_policy_kwargs, load_any, lstm_policy_kwargs, max_output_diff, widen_from  # noqa: E402

RUNS = Path(__file__).resolve().parents[1] / "runs"
EP_STEPS = 900  # decisoes por partida (3600 quadros / frame_skip 4)


def parse_size(txt: str) -> tuple[int, int]:
    """'128x112' (largura x altura) -> (altura, largura), como o ISSEnv espera."""
    w, h = (int(v) for v in txt.lower().split("x"))
    return h, w


def make_env(obs_type: str, obs_size: tuple[int, int], rank: int, seed: int, action_mode: str = "combo",
             env_kw: dict | None = None):
    def _init():
        from snesrl.envs import ISSEnv
        env = ISSEnv(obs_type=obs_type, obs_size=obs_size, action_mode=action_mode, **(env_kw or {}))
        env.reset(seed=seed + rank)
        return env
    return _init


def build_vec(obs_type: str, obs_size: tuple[int, int], n: int, seed: int, action_mode: str = "combo",
              env_kw: dict | None = None):
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecFrameStack, VecMonitor
    fns = [make_env(obs_type, obs_size, i, seed, action_mode, env_kw) for i in range(n)]
    venv = SubprocVecEnv(fns) if n > 1 else DummyVecEnv(fns)
    venv = VecMonitor(venv)
    if obs_type != "ram":
        venv = VecFrameStack(venv, n_stack=4)   # 4 telas empilhadas: o agente percebe movimento
    return venv


def record_video(model, obs_type: str, obs_size: tuple[int, int], path: Path, seed: int,
                 action_mode: str = "combo", env_kw: dict | None = None) -> dict:
    """Joga uma partida com o modelo atual e grava em mp4 (tela cheia do SNES, 60 fps)."""
    import imageio
    from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

    from snesrl.envs import ISSEnv
    env = ISSEnv(obs_type=obs_type, obs_size=obs_size, render_mode="rgb_array", action_mode=action_mode, **(env_kw or {}))
    venv = DummyVecEnv([lambda: env])
    if obs_type != "ram":
        venv = VecFrameStack(venv, n_stack=4)
    venv.seed(seed)
    obs = venv.reset()
    path.parent.mkdir(parents=True, exist_ok=True)
    info = {}
    state, start = None, np.ones(1, bool)          # memoria (so RecurrentPPO usa)
    recurrent = hasattr(model.policy, "lstm_actor")
    with imageio.get_writer(path, fps=15, macro_block_size=None, quality=5) as w:
        for _ in range(EP_STEPS):
            if recurrent:
                action, state = model.predict(obs, state=state, episode_start=start, deterministic=False)
                start = np.zeros(1, bool)
            else:
                action, _ = model.predict(obs, deterministic=False)
            obs, _, done, infos = venv.step(action)
            info = infos[0]
            if done[0]:
                break
            frame = env.render()
            w.append_data(np.repeat(np.repeat(frame, 2, 0), 2, 1))
    venv.close()
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="ppo1")
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=500, help="rodadas (cada uma = --envs partidas de 1 min)")
    ap.add_argument("--obs", default="pixels", choices=["pixels", "ram", "pixels+ram"])
    ap.add_argument("--action", default="combo", choices=["single", "combo"],
                    help="single = direcao + no maximo um botao; combo = direcao + A/B/X/Y independentes (ate o ppo4)")
    ap.add_argument("--obs-size", default="84x84", help="tela reduzida, largura x altura (ex.: 128x112)")
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--keep-every", type=int, default=0,
                    help="guarda ckpt/round_N.zip so a cada N rodadas (0 = a cada --save-every); last.zip segue a cada --save-every")
    ap.add_argument("--video-every", type=int, default=25)
    ap.add_argument("--lr", type=float, default=None,
                    help="taxa de aprendizado (padrao 2.5e-4 no modelo novo; com --resume so muda se for passada)")
    ap.add_argument("--target-kl", type=float, default=None,
                    help="interrompe as epocas da rodada quando a politica muda mais que isto (ex.: 0.03); "
                         "com --resume so muda se for passado")
    ap.add_argument("--init", help="checkpoint para comecar um treino novo (copiado para ckpt/last.zip se ainda nao existe)")
    ap.add_argument("--arch", default="default", choices=["default", "big"],
                    help="rede do modelo novo: padrao do SB3 ou a maior de snesrl/policies.py (so com --obs pixels+ram)")
    ap.add_argument("--widen-from", help="modelo novo com --arch big: copia este checkpoint de rede padrao para a "
                    "rede big sem mudar o que ele calcula (Net2Net)")
    ap.add_argument("--ent", type=float, default=None,
                    help="bonus de entropia (padrao 0,01 no modelo novo; ao retomar, so muda se for passado)")
    ap.add_argument("--temps", help="temperatura do sorteio das jogadas por partida (exploracao), ex.: 1,1.25,1.5,2. "
                    "A cada rodada a partida 1 joga com o primeiro valor e as outras sorteiam entre os demais. "
                    "So muda a coleta; o PPO treina com as probabilidades da rede sem temperatura")
    ap.add_argument("--batch", type=int, default=450, help="tamanho do minilote do PPO (menor gasta menos memoria)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--opponents", help="adversarios sorteados a cada partida: 'all' (os 35) ou lista separada por virgula; "
                    "sem a opcao, so a Argentina no nivel 1 (como ate o ppo9)")
    ap.add_argument("--level", default="5", help="nivel da CPU dos estados de --opponents (states/lvl<N>); varios "
                    "('1-5' ou '1,3,5') = curriculo: comeca no primeiro e sobe quando vence no nivel mais alto atual")
    ap.add_argument("--level-weights", help="pesos fixos dos niveis de --level, sem curriculo (ex.: '1,1,1' = 1/3 "
                    "para cada); cada rodada sorteia um nivel e as partidas dela jogam todas nele")
    ap.add_argument("--promote-matches", type=int, default=160,
                    help="curriculo: partidas no nivel mais alto atual para decidir se sobe (as mais recentes)")
    ap.add_argument("--promote-wins", type=float, default=0.6, help="curriculo: vitorias minimas para subir de nivel")
    ap.add_argument("--promote-goals", type=float, default=1.0, help="curriculo: gols por partida minimos para subir")
    ap.add_argument("--top-share", type=float, default=0.6,
                    help="curriculo: fracao das partidas no nivel mais alto atual; o resto e dividido entre os mais faceis")
    ap.add_argument("--attack-scenarios", help="pasta em states/ com cenarios que ja comecam no ataque (ex.: ataque/lvl5, "
                    "feita por make_attack_states.py); cada ambiente alterna uma partida normal e um bloco de ataques. "
                    "Exige --envs 2 ou mais. Os ataques vao para attacks.csv, fora das estatisticas das partidas")
    ap.add_argument("--attack-temp", type=float, help="temperatura do sorteio das jogadas so nos blocos de ataque de "
                    "--attack-scenarios (ex.: 1.5); as partidas normais seguem com 1. Como em --temps, so muda a coleta")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--demos", help="pasta com partidas de humano (play_demo.py) para imitar; so com --action single")
    ap.add_argument("--bc-pretrain", type=int, default=2000, help="lotes de imitacao antes da 1a rodada (modelo novo)")
    ap.add_argument("--bc-batches", type=int, default=50, help="lotes de imitacao depois de cada rodada do PPO")
    ap.add_argument("--bc-coef", type=float, default=1.0, help="peso inicial da imitacao nas rodadas")
    ap.add_argument("--bc-rounds", type=int, default=400, help="rodadas ate o peso da imitacao chegar a --bc-min")
    ap.add_argument("--bc-min", type=float, default=0.0,
                    help="peso minimo da imitacao, para sempre (no ppo8 o peso ia a 0 e o agente desaprendeu o gol)")
    ap.add_argument("--bc-by-level", action="store_true",
                    help="a imitacao de cada rodada usa so as demos do nivel mais alto que nao passa do nivel da rodada "
                         "(play_demo.py --nivel N grava '_n<N>_' no nome; sem a marca = nivel 1)")
    ap.add_argument("--algo", default="ppo", choices=["ppo", "recurrent"],
                    help="ppo = sem memoria; recurrent = RecurrentPPO (sb3-contrib) com LSTM depois da visao big")
    ap.add_argument("--lstm", type=int, default=512, help="neuronios da LSTM (--algo recurrent)")
    ap.add_argument("--memory", action="store_true",
                    help="memoria explicita no vetor da RAM: placar, ultimas 3 finalizacoes e bolas perdidas por faixa")
    ap.add_argument("--distill-from", help="modelo novo --algo recurrent: copia a visao deste checkpoint big e ensina "
                    "a LSTM a jogar como ele antes da 1a rodada")
    ap.add_argument("--distill-iters", type=int, default=30, help="iteracoes da destilacao (256 decisoes por ambiente cada)")
    ap.add_argument("--reward", default="default", choices=["default", "ppo16", "ppo18", "ppo19", "ppo20", "ppo21", "ppo22", "ppo23", "ppo24", "ppo25"],
                    help="tabela de recompensa (RewardConfig): padrao (ppo9 a ppo15), a do ppo16 (gol 50) "
                         "a ppo18 (ppo16 com gol 100 e finalizacao 12) a ppo19 (ppo18 com finalizacao 4) a ppo20 (ppo18 com vitoria 100, empate -50, derrota -100, gol 25 e gol sofrido 25) ou a ppo21 (ppo20 com o chute pago pelo desfecho: segurado 1, espalmado 2, escanteio 4, trave 1) ou a ppo22 (ppo21 sem premio por ganhar escanteio ou lateral) ou a ppo23 (ppo22 com perda de bola no drible 0,75) ou a ppo24 (ppo22 punindo por a bola para fora sem chutar) ou a ppo25 (ppo24 com essa punicao so no campo de ataque)")
    a = ap.parse_args()
    if a.arch == "big" and a.obs != "pixels+ram":
        sys.exit("--arch big exige --obs pixels+ram")
    if a.algo == "recurrent" and a.obs != "pixels+ram":
        sys.exit("--algo recurrent exige --obs pixels+ram")
    if a.widen_from and (a.arch != "big" or a.init):
        sys.exit("--widen-from exige --arch big e nao combina com --init")

    if a.attack_scenarios and (a.envs < 2 or not a.opponents or a.temps):
        sys.exit("--attack-scenarios exige --envs 2+ e --opponents, e nao combina com --temps")
    if a.attack_temp and not a.attack_scenarios:
        sys.exit("--attack-temp exige --attack-scenarios")

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback

    run = RUNS / a.name
    (run / "ckpt").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    obs_size = parse_size(a.obs_size)
    env_kw = {}
    if a.memory:
        env_kw["memory"] = True
    if a.reward != "default":
        from snesrl.envs import RewardConfig
        env_kw["reward"] = getattr(RewardConfig, a.reward)()
        print(f"recompensa: {a.reward} {env_kw['reward']}", flush=True)
    if a.opponents:
        from snesrl.games import iss_deluxe as iss
        opps = iss.OPPONENTS if a.opponents == "all" else a.opponents.split(",")
        if "-" in a.level:
            lo, hi = map(int, a.level.split("-"))
            levels = tuple(range(lo, hi + 1))
        else:
            levels = tuple(int(x) for x in a.level.split(","))
        env_kw.update(opponents=tuple(opps), level=levels)
        print(f"adversarios (niveis {', '.join(map(str, levels))}): {len(opps)} - {', '.join(opps)}", flush=True)
    venv = build_vec(a.obs, obs_size, a.envs, a.seed, a.action, env_kw)
    policy = {"pixels": "CnnPolicy", "ram": "MlpPolicy", "pixels+ram": "MultiInputPolicy"}[a.obs]
    last = run / "ckpt" / "last.zip"

    if a.algo == "recurrent":
        from sb3_contrib import RecurrentPPO as PPO  # noqa: N811
        policy = "MultiInputLstmPolicy"
        if a.attack_scenarios:
            from snesrl.short_episodes import keep_short_episodes_together
            keep_short_episodes_together()
    from snesrl.envs import ISSEnv as _E
    n_ram = _E.RAM_FEATURES + (_E.MEMORY_FEATURES if a.memory else 0)   # largura da RAM por quadro

    class PPOImit(PPO):
        """PPO que, depois de cada atualizacao, faz alguns passos imitando as partidas de humano."""
        bc_hook = None

        def train(self) -> None:
            super().train()
            if self.bc_hook is not None:
                self.bc_hook(self)

    if a.demos:
        PPO = PPOImit  # noqa: N806

    if a.init and not last.exists():
        import shutil
        shutil.copy(a.init, last)
        print(f"treino novo a partir de {a.init}", flush=True)
    if a.resume and last.exists():
        model = PPO.load(last, env=venv, tensorboard_log=str(run / "tb"))
        print(f"retomando de {last} ({model.num_timesteps} decisoes ja treinadas)")
        if a.lr is not None:
            model.learning_rate = a.lr
            model._setup_lr_schedule()
        if a.target_kl is not None:
            model.target_kl = a.target_kl
        if a.ent is not None:
            model.ent_coef = a.ent
        print(f"   lr {model.lr_schedule(1.0):.2e}, target_kl {model.target_kl}, entropia {model.ent_coef}", flush=True)
    else:
        model = PPO(
            policy, venv, verbose=0, seed=a.seed, tensorboard_log=str(run / "tb"),
            n_steps=EP_STEPS,              # coleta exatamente 1 partida por ambiente antes de treinar
            batch_size=a.batch, n_epochs=4, learning_rate=a.lr or 2.5e-4, gamma=0.995, gae_lambda=0.95,
            clip_range=0.1, ent_coef=0.01 if a.ent is None else a.ent, vf_coef=0.5, max_grad_norm=0.5, target_kl=a.target_kl,
            policy_kwargs=(lstm_policy_kwargs(a.lstm) if a.algo == "recurrent"
                           else big_policy_kwargs() if a.arch == "big" else None),
        )
        if a.distill_from:
            from snesrl.distill import distill
            from snesrl.policies import copy_vision, ram_column_map
            teacher, _ = load_any(a.distill_from, device=model.device, custom_objects={"n_steps": 2, "batch_size": 2})
            old_w = teacher.observation_space["ram"].shape[0] // 4
            copy_vision(model, teacher, old_w, n_ram)
            cols = np.array([new for new, _ in ram_column_map(old_w, n_ram)])
            print(f"destilacao a partir de {a.distill_from}: visao copiada; {a.distill_iters} iteracoes", flush=True)
            distill(model, teacher, venv, cols, iters=a.distill_iters,
                    log=lambda m: print(m, flush=True))
            model.save(run / "ckpt" / "destilado.zip")
            del teacher
        if a.widen_from:
            from stable_baselines3 import PPO as PlainPPO
            old = PlainPPO.load(a.widen_from, device=model.device)
            widen_from(model, old)
            obs = venv.reset()
            dp, dv = max_output_diff(model, old, obs)
            print(f"rede big a partir de {a.widen_from}: diferenca maxima prob {dp:.2e}, valor {dv:.2e}", flush=True)
            if dp > 1e-4 or dv > 1e-3:
                sys.exit("a copia mudou o que a rede calcula; abortando")
            del old

    temps = [float(x) for x in a.temps.split(",")] if a.temps else None
    if temps:
        from snesrl.temperature import enable_temperature
        enable_temperature(model.policy)
        print(f"temperatura por partida: partida 1 = {temps[0]}, outras sorteadas entre "
              f"{', '.join(map(str, temps[1:] or temps))}", flush=True)
    if a.attack_temp:
        from snesrl.temperature import enable_temperature
        enable_temperature(model.policy)
        print(f"temperatura nos blocos de ataque: {a.attack_temp:g} (partidas normais com 1)", flush=True)
    temp_rng = np.random.default_rng(a.seed + 7919)

    demos = None
    if a.demos:
        from snesrl.demos import DemoSet, bc_steps, bc_steps_recurrent, demos_by_level
        if a.algo == "recurrent":
            bc_steps = bc_steps_recurrent  # noqa: F811
        if a.action != "single" or a.obs != "pixels+ram":
            sys.exit("--demos exige --action single e --obs pixels+ram (formato gravado pelo play_demo.py)")
        dpath = Path(a.demos)
        if not dpath.is_absolute():
            dpath = Path(__file__).resolve().parents[1] / dpath
        demos_lv = {}
        if a.bc_by_level:       # cada nivel carregado uma vez so (as telas ocupam ~40 MB por partida)
            demos_lv = {lv: DemoSet(dpath, files=fs, ram_width=n_ram) for lv, fs in demos_by_level(dpath).items()}
            demos = demos_lv[min(demos_lv)]                 # pre-treino (modelo novo): as do nivel mais baixo
            print("imitacao por nivel: " + ", ".join(f"nivel {lv}: {d.files} partidas, {len(d)} decisoes, {d.goals} gols"
                                                      for lv, d in sorted(demos_lv.items())), flush=True)
        else:
            demos = DemoSet(dpath, ram_width=n_ram)
            print(f"imitacao: {demos.files} partidas, {len(demos)} decisoes, {demos.goals} gols do Brasil", flush=True)
        bc_rng = np.random.default_rng(a.seed)
        if not (a.resume and last.exists()) and a.bc_pretrain:
            t = time.time()
            for i in range(0, a.bc_pretrain, 250):
                st = bc_steps(model, demos, min(250, a.bc_pretrain - i), 1.0, rng=bc_rng)
                print(f"   pre-treino {i + 250:5d}/{a.bc_pretrain}: -log p {st['bc_nll']:.3f}, "
                      f"acerto {st['bc_acerto']:.0%} ({time.time() - t:.0f} s)", flush=True)
            model.save(run / "ckpt" / "pretreino.zip")

    csv_path = run / "progress.csv"
    new_csv = not csv_path.exists()
    # ao retomar, continua a numeracao das rodadas (o numero de partidas por rodada pode ter mudado,
    # ex.: 15 no RunPod e 8 aqui, entao nao da para deduzir a rodada pelo total de decisoes)
    start_round = 0
    if a.resume and not new_csv:
        rows = list(csv.DictReader(open(csv_path)))
        start_round = int(rows[-1]["rodada"]) if rows else 0
    fcsv = open(csv_path, "a", newline="")
    wcsv = csv.writer(fcsv)
    if new_csv:
        wcsv.writerow(["rodada", "partidas", "decisoes", "horas", "recompensa", "gols_bra", "gols_arg",
                       "posse_bra", "posse_arg", "linha_sem_gol", "suspeitos",
                       "chutes_bra", "chutes_arg", "passes_bra", "passes_arg", "roubadas_bra", "roubadas_arg",
                       "vitorias", "empates", "derrotas", "posse_goleiro", "posse_defesa",
                       "forcado_goleiro", "forcado_parado", "bc_peso", "bc_acerto", "nivel"])

    # uma linha por partida, com o adversario (para ver o desempenho contra cada time)
    mcsv_path = run / "matches.csv"
    new_m = not mcsv_path.exists()
    fm = open(mcsv_path, "a", newline="")
    wm = csv.writer(fm)
    mheader = ["rodada", "adversario", "gols_bra", "gols_adv", "recompensa", "nivel", "temperatura"]
    if new_m:
        wm.writerow(mheader)
    else:   # arquivo de antes da coluna temperatura: so troca o cabecalho (as linhas antigas ficam sem o valor)
        fm.close()
        lines = mcsv_path.read_text().splitlines(keepends=True)
        if lines and "temperatura" not in lines[0]:
            lines[0] = ",".join(mheader) + "\n"
            mcsv_path.write_text("".join(lines))
        fm = open(mcsv_path, "a", newline="")
        wm = csv.writer(fm)

    # curriculo de niveis: top = indice do nivel mais alto liberado; sobe quando, nas ultimas --promote-matches
    # partidas nesse nivel (desde que foi liberado), o Brasil vence >= --promote-wins e faz >= --promote-goals gols.
    # Guardado em curriculum.json; na retomada as partidas vem do matches.csv.
    levels = env_kw.get("level", ())
    cur_path = run / "curriculum.json"
    cur = {"top": 0, "since": 0}
    if len(levels) > 1 and cur_path.exists():
        cur = json.loads(cur_path.read_text())
    cur_window = []        # (gols_bra, gols_adv) das partidas no nivel top desde que foi liberado
    if len(levels) > 1 and not new_m:
        for r in csv.DictReader(open(mcsv_path)):
            if r.get("nivel") == str(levels[cur["top"]]) and int(r["rodada"]) > cur["since"]:
                cur_window.append((int(r["gols_bra"]), int(r["gols_adv"])))

    fixed_w = [float(x) for x in a.level_weights.split(",")] if a.level_weights else None
    if fixed_w:
        assert len(fixed_w) == len(levels), "--level-weights precisa de um peso por nivel de --level"

    def level_weights():
        if fixed_w:
            return [w / sum(fixed_w) for w in fixed_w]
        k = cur["top"]
        if k == 0:
            return [1.0] + [0.0] * (len(levels) - 1)
        w = [(1 - a.top_share) / k] * k + [a.top_share] + [0.0] * (len(levels) - k - 1)
        return w

    if len(levels) > 1:
        venv.env_method("set_level_weights", level_weights())
        if fixed_w:
            # o reset do inicio do learn() e a 1a partida da proxima rodada (start_round + 1)
            venv.env_method("set_level_schedule", a.seed, start_round)
        print(("niveis sorteados com pesos fixos, sem curriculo: " if fixed_w else
               f"curriculo: nivel {levels[cur['top']]} liberado desde a rodada {cur['since']}, pesos ") +
              f"{', '.join(f'{lv}:{w:.2f}' for lv, w in zip(levels, level_weights()))}", flush=True)

    fatk = watk = None
    if a.attack_scenarios:
        n_scn = [venv.env_method("set_attack_scenarios", a.attack_scenarios, i, start_round, indices=[i])[0]
                 for i in range(a.envs)][0]
        atk_path = run / "attacks.csv"
        new_a = not atk_path.exists()
        fatk = open(atk_path, "a", newline="")
        watk = csv.writer(fatk)
        if new_a:
            watk.writerow(["rodada", "zona", "arquivo", "adversario", "nivel", "resultado", "passos", "recompensa",
                           "chute_no_gol"])
            fatk.flush()
        print(f"cenarios de ataque: {n_scn} de {a.attack_scenarios}, alternados com as partidas normais", flush=True)

    class Rounds(BaseCallback):
        """Metricas por rodada, checkpoints e videos."""

        def __init__(self):
            super().__init__()
            self.eps = []
            self.evs = []
            self.mrows = []
            self.arows = []             # ataques da rodada (--attack-scenarios)
            self.round = start_round
            self.bc = (0.0, 0.0)        # (peso, acerto) da imitacao feita depois da rodada anterior
            self.last_level = 1         # nivel da rodada que acabou de ser coletada (para --bc-by-level)
            self.matches = 0
            self.t0 = time.time()

        def _on_rollout_start(self) -> None:
            # uma partida por ambiente por rodada (n_steps = EP_STEPS): a temperatura vale a partida inteira
            if temps:
                n = self.training_env.num_envs
                rest = temps[1:] or temps
                self.cur_temps = [temps[0]] + [float(temp_rng.choice(rest)) for _ in range(n - 1)]
                self.model.policy.temps = torch.tensor(self.cur_temps, dtype=torch.float32)
            else:
                self.cur_temps = None
            if a.attack_temp:
                # cada ambiente passa a rodada inteira num bloco so (partida normal ou ataques), ja escolhido no reset
                atk = self.training_env.env_method("in_attack_block")
                self.atk_temps = [a.attack_temp if x else 1.0 for x in atk]
                self.model.policy.temps = torch.tensor(self.atk_temps, dtype=torch.float32)

        def _on_step(self) -> bool:
            for i, (info, done) in enumerate(zip(self.locals["infos"], self.locals["dones"])):
                if done and "attack" in info:
                    k = info["attack"]
                    self.arows.append([k["zona"], k["arquivo"], info["opponent"], info["level"], k["resultado"],
                                       k["passos"], f"{info['episode']['r']:.3f}",
                                       info["event_counts"].get("chute_bra", 0)])
                elif done:
                    self.eps.append((info["episode"]["r"], info["score"][0], info["score"][1],
                                     info["possession_bra"], info["possession_arg"],
                                     info["unscored_goal_line"], info["suspect_goals"],
                                     info.get("possession_keeper", 0), info.get("possession_def", 0)))
                    self.evs.append(info.get("event_counts", {}))
                    self.mrows.append((info.get("opponent", "argentina"), info["score"][0], info["score"][1],
                                       info["episode"]["r"], info.get("level", 1),
                                       self.cur_temps[i] if self.cur_temps else 1.0))
            return True

        def _on_rollout_end(self) -> None:
            if temps or a.attack_temp:
                self.model.policy.temps = None      # o treino e o resto da rodada usam a rede sem temperatura
            if not self.eps:
                return
            self.round += 1
            rnd = self.round
            round_temps = "/".join(f"{m[5]:g}" for m in self.mrows)
            for opp, gb, ga, r, lv, tp in self.mrows:
                wm.writerow([rnd, opp, gb, ga, f"{r:.3f}", lv, f"{tp:g}"])
                if len(levels) > 1 and not fixed_w and lv == levels[cur["top"]]:
                    cur_window.append((gb, ga))
            fm.flush()
            atk_txt = ""
            if watk is not None:
                watk.writerows([rnd] + row for row in self.arows)
                fatk.flush()
                n_gol = sum(row[4] == "gol" for row in self.arows)
                n_chute = sum(row[7] > 0 for row in self.arows)
                atk_txt = f"ataques {len(self.arows)}: {n_gol} gols, {n_chute} com chute no gol | "
                if self.arows:
                    self.logger.record("ataques/gols", n_gol / len(self.arows))
                    self.logger.record("ataques/chutes_no_gol", n_chute / len(self.arows))
                self.arows = []
            round_lv = sorted({m[4] for m in self.mrows})
            self.last_level = round_lv[0] if round_lv else 1
            round_lv = "/".join(map(str, round_lv)) if round_lv else ""
            for lv in sorted({m[4] for m in self.mrows}) if len(levels) > 1 else ():
                x = [(gb, ga) for _, gb, ga, _, l, _ in self.mrows if l == lv]
                self.logger.record(f"nivel_{lv}/gols_bra", float(np.mean([g for g, _ in x])))
                self.logger.record(f"nivel_{lv}/gols_adv", float(np.mean([g for _, g in x])))
                self.logger.record(f"nivel_{lv}/vitorias", float(np.mean([g > s for g, s in x])))
            self.mrows = []
            if len(levels) > 1 and not fixed_w:
                win = cur_window[-a.promote_matches:]
                wins = sum(g > s for g, s in win) / max(len(win), 1)
                goals = sum(g for g, _ in win) / max(len(win), 1)
                self.logger.record("curriculo/nivel_max", levels[cur["top"]])
                self.logger.record("curriculo/vitorias_no_nivel", wins)
                self.logger.record("curriculo/gols_no_nivel", goals)
                if (cur["top"] < len(levels) - 1 and len(win) >= a.promote_matches
                        and wins >= a.promote_wins and goals >= a.promote_goals):
                    cur["top"] += 1
                    cur["since"] = rnd
                    cur_window.clear()
                    cur_path.write_text(json.dumps(cur))
                    self.training_env.env_method("set_level_weights", level_weights())
                    print(f"   curriculo: sobe para o nivel {levels[cur['top']]} ({wins:.0%} de vitorias, {goals:.2f} gols "
                          f"nas ultimas {len(win)} partidas); pesos "
                          f"{', '.join(f'{lv}:{w:.2f}' for lv, w in zip(levels, level_weights()))}", flush=True)
            e = np.array(self.eps, float)
            self.matches += len(e)
            self.eps = []
            keys = sorted({k for d in self.evs for k in d})
            ev = {k: float(np.mean([d.get(k, 0) for d in self.evs])) for k in keys}
            self.evs = []
            for k, v in ev.items():
                self.logger.record(f"eventos/{k}", v)
            m = e.mean(0)
            hours = (time.time() - self.t0) / 3600
            for k, v in zip(("recompensa", "gols_bra", "gols_arg", "posse_bra", "posse_arg"), m):
                self.logger.record(f"partida/{k}", v)
            self.logger.record("partida/saldo_gols", m[1] - m[2])
            wcsv.writerow([rnd, len(e), self.model.num_timesteps, f"{hours:.3f}", f"{m[0]:.3f}", f"{m[1]:.3f}",
                           f"{m[2]:.3f}", f"{m[3]:.3f}", f"{m[4]:.3f}", int(e[:, 5].sum()), int(e[:, 6].sum())]
                          + [f"{ev.get(k, 0):.2f}" for k in ("chute_bra", "chute_arg", "passe_bra", "passe_arg",
                                                              "roubada_bra", "roubada_arg")]
                          + [f"{ev.get(k, 0):.3f}" for k in ("vitoria", "empate", "derrota")]
                          + [f"{m[7]:.3f}", f"{m[8]:.3f}", f"{ev.get('forcado_goleiro', 0):.2f}",
                             f"{ev.get('forcado_parado', 0):.2f}", f"{self.bc[0]:.3f}", f"{self.bc[1]:.3f}", round_lv])
            fcsv.flush()
            print(f"rodada {rnd:4d} | " + (f"nivel {round_lv} | " if len(levels) > 1 else "") + f"{len(e)} partidas | recompensa {m[0]:+.2f} | gols {m[1]:.2f} x {m[2]:.2f} | "
                  f"posse BRA {m[3]:.0%} ARG {m[4]:.0%} | chutes {ev.get('chute_bra', 0):.1f} x {ev.get('chute_arg', 0):.1f} | "
                  f"passes {ev.get('passe_bra', 0):.1f} x {ev.get('passe_arg', 0):.1f} | "
                  f"V/E/D {ev.get('vitoria', 0):.0%}/{ev.get('empate', 0):.0%}/{ev.get('derrota', 0):.0%} | "
                  f"goleiro {m[7]:.0%} forcado {ev.get('forcado_goleiro', 0):.1f} | "
                  f"desarmes {ev.get('roubada_ativa_bra', 0):.1f} perdas {ev.get('perda_bola', 0):.1f} "
                  f"tira-adv {ev.get('adv_tirados_bra', 0):.1f} livre {ev.get('passe_livre_bra', 0):.1f} | "
                  + (f"imitacao {self.bc[0]:.2f} acerto {self.bc[1]:.0%} | " if demos is not None else "")
                  + (f"temp {round_temps} | " if temps else "")
                  + (f"temp por ambiente {'/'.join(f'{t:g}' for t in self.atk_temps)} | " if a.attack_temp else "")
                  + atk_txt + f"{hours * 60:.1f} min", flush=True)
            if e[:, 5].sum() or e[:, 6].sum():
                print(f"   ATENCAO: bolas na linha do gol sem placar: {int(e[:, 5].sum())}, "
                      f"gols suspeitos: {int(e[:, 6].sum())}", flush=True)
            if rnd % a.save_every == 0:
                tmp = last.with_suffix(".tmp.zip")      # grava ao lado e troca: quem copia last.zip nunca pega meio arquivo
                self.model.save(tmp)
                os.replace(tmp, last)
                if rnd % (a.keep_every or a.save_every) == 0:
                    self.model.save(run / "ckpt" / f"round_{rnd:05d}.zip")
            if a.video_every and rnd % a.video_every == 0:
                info = record_video(self.model, a.obs, obs_size, run / "videos" / f"round_{rnd:05d}.mp4", seed=rnd,
                                    action_mode=a.action, env_kw=env_kw)
                print(f"   video round_{rnd:05d}.mp4: placar {info.get('score')}", flush=True)

    cb = Rounds()
    if demos is not None and a.bc_batches:
        def hook(m):
            # o callback ja contou a rodada que acabou de ser coletada
            w = max(a.bc_min, a.bc_coef * max(0.0, 1.0 - cb.round / max(a.bc_rounds, 1)))
            if w > 0:
                ds = demos
                if demos_lv:
                    ok = [lv for lv in demos_lv if lv <= cb.last_level]
                    ds = demos_lv[max(ok) if ok else min(demos_lv)]
                st = bc_steps(m, ds, a.bc_batches, w, rng=bc_rng)
                cb.bc = (w, st["bc_acerto"])
                m.logger.record("imitacao/peso", w)
                m.logger.record("imitacao/nll", st["bc_nll"])
                m.logger.record("imitacao/acerto", st["bc_acerto"])
            else:
                cb.bc = (0.0, 0.0)
        PPOImit.bc_hook = staticmethod(hook)   # na classe: model.save nao tenta guardar a funcao

    total = a.rounds * EP_STEPS * a.envs
    print(f"treino '{a.name}': {a.envs} partidas por rodada, {a.rounds} rodadas, obs={a.obs} {a.obs_size}, acao={a.action}, "
          f"{sum(p.numel() for p in model.policy.parameters()) / 1e6:.1f} M de parametros", flush=True)
    try:
        model.learn(total_timesteps=total, callback=cb, reset_num_timesteps=not a.resume,
                    tb_log_name="ppo")
    finally:
        model.save(last)
        fcsv.close()
        if fatk is not None:
            fatk.close()
        venv.close()
    print("fim; modelo em", last)


if __name__ == "__main__":
    main()
