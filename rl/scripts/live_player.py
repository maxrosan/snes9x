"""Partidas ao vivo para a pagina de status: o modelo mais novo do treino jogando em tempo real.

Usado pelo status_server.py (/live.mjpg e /live.json). Roda numa thread so enquanto alguem assiste: comeca no
primeiro pedido e para sozinho LIVE_IDLE_S segundos depois do ultimo. A cada partida recarrega
runs/<nome>/ckpt/last.zip (gravado de forma atomica pelo train.py) e sorteia o adversario e o nivel entre os
estados que existirem (states/lvl<N>/<time>; sem eles, Brasil x Argentina no nivel 1, como ate o ppo9).
"""

from __future__ import annotations

import csv
import io
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

LIVE_IDLE_S = 90          # para de jogar depois de tanto tempo sem ninguem assistindo
LIVE_LEVELS = (1, 3, 5)   # niveis sorteados (os que tiverem estados)
SEND_EVERY = 2            # manda 1 de cada 2 quadros (30 fps)
SMALL = {"n_steps": 2, "batch_size": 2}   # so para jogar: sem o buffer de coleta do treino (~2 GB com 14 ambientes)


class LivePlayer:
    def __init__(self, run: Path):
        self.run = run
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.jpeg: bytes | None = None
        self.seq = 0
        self.info: dict = {"estado": "parado"}
        self.last_view = 0.0
        self.thread: threading.Thread | None = None

    # ------------------------------------------------------------------ chamado pelo servidor
    def touch(self) -> None:
        """Alguem esta assistindo: garante que o jogador esta rodando."""
        with self.lock:
            self.last_view = time.time()
            if self.thread is None or not self.thread.is_alive():
                self.info = {"estado": "carregando o modelo..."}
                self.thread = threading.Thread(target=self._loop, daemon=True)
                self.thread.start()

    def wait_frame(self, last_seq: int, timeout: float = 5.0) -> tuple[int, bytes | None]:
        with self.cond:
            self.cond.wait_for(lambda: self.seq != last_seq, timeout=timeout)
            return self.seq, self.jpeg

    # ------------------------------------------------------------------ jogador
    def _round_of_model(self) -> str:
        p = self.run / "progress.csv"
        try:
            rows = list(csv.DictReader(open(p)))
            return rows[-1]["rodada"] if rows else "?"
        except Exception:
            return "?"

    def _loop(self) -> None:
        try:
            self._play()
        except Exception as e:      # noqa: BLE001 - a pagina mostra o erro em vez de derrubar o servidor
            with self.lock:
                self.info = {"estado": f"erro: {e!r}"}

    def _play(self) -> None:
        import torch
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

        from snesrl.envs import ISSEnv
        from snesrl.policies import load_any
        from snesrl.games import iss_deluxe as iss

        torch.set_num_threads(1)    # nao disputar CPU com o treino
        ckpt = self.run / "ckpt" / "last.zip"
        levels = tuple(lv for lv in LIVE_LEVELS if (iss.STATES_DIR / f"lvl{lv}" / "argentina").exists())
        opponents = tuple(o for o in iss.OPPONENTS if levels and (iss.STATES_DIR / f"lvl{levels[0]}" / o).exists())
        rng = np.random.default_rng()
        # o emulador so pode ser criado uma vez por processo: reaproveita o da sessao anterior de quem assistiu
        env, venv = getattr(self, "_env", None), getattr(self, "_venv", None)
        n = 0
        while time.time() - self.last_view < LIVE_IDLE_S:
            while not ckpt.exists():
                with self.lock:
                    self.info = {"estado": "aguardando o primeiro modelo do treino"}
                time.sleep(10)
                if time.time() - self.last_view > LIVE_IDLE_S:
                    return
            model, _ = load_any(ckpt, device="cpu", custom_objects=SMALL)
            model_round = self._round_of_model()
            if env is None:
                sp = model.observation_space
                pix = sp.spaces["pixels"] if hasattr(sp, "spaces") else sp
                obs_type = "pixels+ram" if hasattr(sp, "spaces") else ("ram" if len(sp.shape) == 1 else "pixels")
                obs_size = tuple(pix.shape[1:]) if len(pix.shape) == 3 else (84, 84)
                action_mode = "single" if len(model.action_space.nvec) == 2 else "combo"
                kw = {"opponents": opponents, "level": levels} if opponents else {}
                if obs_type == "pixels+ram" and sp.spaces["ram"].shape[0] // 4 > ISSEnv.RAM_FEATURES:
                    kw["memory"] = True
                env = ISSEnv(obs_type=obs_type, obs_size=obs_size, action_mode=action_mode, **kw)
                venv = DummyVecEnv([lambda: env])
                if obs_type != "ram":
                    venv = VecFrameStack(venv, n_stack=4)
                self._env, self._venv = env, venv
            n += 1
            opp = str(rng.choice(opponents)) if opponents else "argentina"
            lv = int(rng.choice(levels)) if opponents else 1
            env.on_frame = None
            venv.seed(int(rng.integers(1 << 30)))
            if opponents:
                venv.set_options({"opponent": opp, "level": lv})   # vale para o proximo reset
            obs = venv.reset()
            state = {"k": 0, "t": time.perf_counter()}

            def on_frame(frame, mask, state=state):
                state["k"] += 1
                if state["k"] % SEND_EVERY == 0:
                    buf = io.BytesIO()
                    Image.fromarray(frame).save(buf, "JPEG", quality=80)
                    with self.cond:
                        self.jpeg = buf.getvalue()
                        self.seq += 1
                        self.cond.notify_all()
                # tempo real: 60 quadros por segundo
                state["t"] += 1 / 60
                d = state["t"] - time.perf_counter()
                if d > 0:
                    time.sleep(d)
                else:
                    state["t"] = time.perf_counter()

            env.on_frame = on_frame
            info = {"score": (0, 0), "frame": 0}
            state, start = None, np.ones(1, bool)
            while True:
                with self.lock:
                    self.info = {"estado": "jogando", "partida": n, "adversario": opp, "nivel": lv,
                                 "placar": list(info["score"]), "segundos": round(info["frame"] / 60),
                                 "modelo_rodada": model_round}
                if hasattr(model.policy, "lstm_actor"):
                    action, state = model.predict(obs, state=state, episode_start=start, deterministic=False)
                    start = np.zeros(1, bool)
                else:
                    action, _ = model.predict(obs, deterministic=False)
                obs, _, done, infos = venv.step(action)
                info = infos[0]
                if done[0] or time.time() - self.last_view > LIVE_IDLE_S:
                    break
            env.on_frame = None
            with self.lock:
                self.info = dict(self.info, estado="fim da partida", placar=list(info["score"]))
            time.sleep(2)
        with self.lock:
            self.info = {"estado": "parado (ninguem assistindo)"}
