"""Imitacao das partidas jogadas por humano (scripts/play_demo.py -> rl/demos/*.npz).

Cada demo tem, por decisao, a tela reduzida (`pixels`), o vetor da memoria (`ram`) e a acao [direcao, botao].
O PPO ve 4 observacoes empilhadas (VecFrameStack, com zeros antes da primeira); aqui o empilhamento e
refeito do mesmo jeito, no momento de montar cada lote, para nao guardar 4 copias das telas na memoria.

Uso no train.py:
  bc = DemoSet("demos")                       # carrega
  bc_steps(model, bc, n_batches, coef)        # passos de imitacao (-log p(acao humana))
"""

import re
from pathlib import Path

import numpy as np

N_STACK = 4


def demo_level(path: Path) -> int:
    """Nivel da CPU de uma demo pelo nome (play_demo.py --nivel N grava '..._n<N>_<time>.npz'); sem a marca, 1
    (as demos ate 2026-11-20 foram gravadas contra a Argentina nos estados antigos, de nivel 1)."""
    m = re.search(r"_n(\d)_", Path(path).name)
    return int(m.group(1)) if m else 1


def demos_by_level(folder: str | Path) -> dict[int, list[Path]]:
    groups: dict[int, list[Path]] = {}
    for f in sorted(Path(folder).glob("*.npz")):
        groups.setdefault(demo_level(f), []).append(f)
    return groups


class DemoSet:
    def __init__(self, folder: str | Path, n_stack: int = N_STACK, files: list[Path] | None = None,
                 ram_width: int | None = None):
        """ram_width: largura do vetor da RAM por quadro no ambiente do treino; se for maior que a gravada (memoria
        explicita, ISSEnv(memory=True)), completa com zeros (= memoria vazia: as demos nao a tem)."""
        files = sorted(files) if files is not None else sorted(Path(folder).glob("*.npz"))
        if not files:
            raise FileNotFoundError(f"nenhuma demo em {folder}")
        pix, ram, act, ep_start = [], [], [], []
        n = 0
        self.goals = 0
        for f in files:
            d = np.load(f)
            k = min(len(d["actions"]), len(d["pixels"]))
            pix.append(d["pixels"][:k])
            ram.append(d["ram"][:k])
            act.append(d["actions"][:k])
            ep_start.append(np.full(k, n))
            self.goals += int(d["score"][0])
            n += k
        self.pixels = np.concatenate(pix)            # (N, H, W, 3) uint8
        self.ram = np.concatenate(ram)               # (N, 58) float32
        if ram_width and ram_width > self.ram.shape[1]:
            self.ram = np.pad(self.ram, ((0, 0), (0, ram_width - self.ram.shape[1])))
        self.actions = np.concatenate(act)           # (N, 2)
        self.ep_start = np.concatenate(ep_start)     # indice da primeira decisao da partida de cada amostra
        self.n_stack = n_stack
        self.files = len(files)

    def __len__(self):
        return len(self.actions)

    def _stack(self, arr: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """Empilha as ultimas n_stack observacoes no ultimo eixo, com zeros antes do inicio da partida."""
        parts = []
        for back in range(self.n_stack - 1, -1, -1):
            j = idx - back
            ok = j >= self.ep_start[idx]
            x = arr[np.where(ok, j, idx)]
            x = x * ok.reshape((-1,) + (1,) * (x.ndim - 1)).astype(x.dtype)
            parts.append(x)
        return np.concatenate(parts, axis=-1)

    def batch(self, idx: np.ndarray) -> tuple[dict, np.ndarray]:
        obs = {"pixels": self._stack(self.pixels, idx), "ram": self._stack(self.ram, idx)}
        return obs, self.actions[idx]


def bc_steps(model, demos: DemoSet, n_batches: int, coef: float, batch_size: int = 256,
             rng: np.random.Generator | None = None) -> dict:
    """`n_batches` passos de gradiente minimizando coef * -log p(acao humana | observacao), com o
    otimizador do proprio PPO. Devolve a perda e o acerto medio (acao mais provavel == humana)."""
    import torch as th

    rng = rng or np.random.default_rng()
    pol = model.policy
    pol.set_training_mode(True)
    losses, accs = [], []
    for _ in range(n_batches):
        idx = rng.integers(0, len(demos), batch_size)
        obs, act = demos.batch(idx)
        obs_t, _ = pol.obs_to_tensor(obs)
        act_t = th.as_tensor(act, device=pol.device)
        dist = pol.get_distribution(obs_t)
        logp = dist.log_prob(act_t)
        loss = -coef * logp.mean()
        pol.optimizer.zero_grad()
        loss.backward()
        th.nn.utils.clip_grad_norm_(pol.parameters(), model.max_grad_norm)
        pol.optimizer.step()
        with th.no_grad():
            mode = dist.mode()
            accs.append(float((mode == act_t).all(dim=1).float().mean()))
        losses.append(float(-logp.mean().detach()))
    pol.set_training_mode(False)
    return {"bc_nll": float(np.mean(losses)), "bc_acerto": float(np.mean(accs))}


def bc_steps_recurrent(model, demos: DemoSet, n_batches: int, coef: float, seq_len: int = 32, n_seq: int = 8,
                       rng: np.random.Generator | None = None) -> dict:
    """Imitacao para politica com memoria (RecurrentPPO): cada lote sao n_seq trechos contiguos de seq_len decisoes
    de uma mesma partida, com a memoria zerada no inicio de cada trecho."""
    import torch as th

    rng = rng or np.random.default_rng()
    pol = model.policy
    pol.set_training_mode(True)
    n = len(demos)
    # inicios validos: o trecho inteiro dentro da mesma partida
    ends = np.r_[np.flatnonzero(np.diff(demos.ep_start)) + 1, n]          # fim (exclusivo) de cada partida
    ep_end = np.repeat(ends, np.diff(np.r_[0, ends]))
    valid = np.flatnonzero(np.arange(n) + seq_len <= ep_end)
    losses, accs = [], []
    lstm = pol.lstm_actor
    for _ in range(n_batches):
        starts = rng.choice(valid, n_seq)
        idx = (starts[:, None] + np.arange(seq_len)[None, :]).reshape(-1)      # trecho a trecho (n_seq, seq_len)
        obs, act = demos.batch(idx)
        obs_t, _ = pol.obs_to_tensor(obs)
        act_t = th.as_tensor(act, device=pol.device)
        ep = np.zeros((n_seq, seq_len), np.float32)
        ep[:, 0] = 1.0
        h = th.zeros(lstm.num_layers, n_seq, lstm.hidden_size, device=pol.device)
        dist, _ = pol.get_distribution(obs_t, (h, h.clone()), th.as_tensor(ep.reshape(-1), device=pol.device))
        logp = dist.log_prob(act_t)
        loss = -coef * logp.mean()
        pol.optimizer.zero_grad()
        loss.backward()
        th.nn.utils.clip_grad_norm_(pol.parameters(), model.max_grad_norm)
        pol.optimizer.step()
        with th.no_grad():
            accs.append(float((dist.mode() == act_t).all(dim=1).float().mean()))
        losses.append(float(-logp.mean().detach()))
    pol.set_training_mode(False)
    return {"bc_nll": float(np.mean(losses)), "bc_acerto": float(np.mean(accs))}
