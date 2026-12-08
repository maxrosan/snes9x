"""Destilacao: ensina uma politica com memoria (RecurrentPPO) a jogar como um modelo ja treinado (PPO big).

Usado pelo train.py (--distill-from) antes da primeira rodada de um modelo recorrente novo: a visao ja vem copiada
do professor (policies.copy_vision), mas a LSTM e as cabecas comecam do zero; sem isto o agente voltaria a jogar como
iniciante por centenas de rodadas.

Cada iteracao: o professor joga `steps` decisoes nos ambientes do treino (as partidas seguem de uma iteracao para a
outra) e o aluno aprende, em trechos contiguos de `seq_len` decisoes com a memoria zerada no inicio de cada trecho,
a copiar a distribuicao de acoes do professor (KL) e a estimativa de valor dele (erro quadratico). So o que cabe em
uma iteracao fica na memoria (~2,4 MB por decisao de 14 ambientes).
"""

from __future__ import annotations

import time

import numpy as np
import torch as th


def _teacher_obs(obs: dict, cols: np.ndarray) -> dict:
    """Observacao no formato do professor: o vetor da RAM sem as colunas novas (memoria explicita)."""
    return {"pixels": obs["pixels"], "ram": obs["ram"][:, cols]}


@th.no_grad()
def _teacher_step(teacher, obs: dict):
    pol = teacher.policy
    o, _ = pol.obs_to_tensor(obs)
    dist = pol.get_distribution(o)
    probs = [d.probs for d in dist.distribution]
    act = th.stack([d.sample() for d in dist.distribution], dim=1)
    value = pol.predict_values(o).squeeze(-1)
    return probs, act.cpu().numpy(), value.cpu().numpy()


def distill(student, teacher, venv, teacher_cols, iters: int = 30, steps: int = 256, seq_len: int = 64,
            n_seq: int = 8, epochs: int = 4, lr: float = 3e-4, value_coef: float = 0.5, log=print) -> None:
    pol = student.policy
    lstm_pi, lstm_vf = pol.lstm_actor, pol.lstm_critic
    n_env = venv.num_envs
    old_lr = [g["lr"] for g in pol.optimizer.param_groups]
    for g in pol.optimizer.param_groups:
        g["lr"] = lr
    obs = venv.reset()
    starts = np.ones(n_env, np.float32)
    t0 = time.time()
    try:
        for it in range(iters):
            # --- o professor joga ---
            buf_pix, buf_ram, buf_p0, buf_p1, buf_v, buf_ep = [], [], [], [], [], []
            for _ in range(steps):
                probs, act, value = _teacher_step(teacher, _teacher_obs(obs, teacher_cols))
                buf_pix.append(obs["pixels"].copy())
                buf_ram.append(obs["ram"].copy())
                buf_p0.append(probs[0].cpu().numpy())
                buf_p1.append(probs[1].cpu().numpy())
                buf_v.append(value)
                buf_ep.append(starts.copy())
                obs, _, dones, _ = venv.step(act)
                starts = dones.astype(np.float32)
            # (tempo, ambiente, ...) -> trechos (ambiente, trecho, tempo dentro do trecho)
            T = steps // seq_len * seq_len

            def chunks(x):
                x = np.stack(x[:T], 1)                                  # (ambiente, tempo, ...)
                return x.reshape((n_env * (T // seq_len), seq_len) + x.shape[2:])
            pix, ram, p0, p1, v, ep = (chunks(b) for b in (buf_pix, buf_ram, buf_p0, buf_p1, buf_v, buf_ep))
            ep[:, 0] = 1.0                                              # memoria zerada no inicio de cada trecho
            del buf_pix, buf_ram
            # --- o aluno aprende ---
            n_chunks = len(pix)
            kls, agree, vls = [], [], []
            pol.set_training_mode(True)
            for _ in range(epochs):
                order = np.random.permutation(n_chunks)
                for b in range(0, n_chunks - n_seq + 1, n_seq):
                    ix = order[b:b + n_seq]
                    o, _ = pol.obs_to_tensor({"pixels": pix[ix].reshape((-1,) + pix.shape[2:]),
                                              "ram": ram[ix].reshape((-1,) + ram.shape[2:])})
                    e = th.as_tensor(ep[ix].reshape(-1), device=pol.device)
                    h = th.zeros(lstm_pi.num_layers, len(ix), lstm_pi.hidden_size, device=pol.device)
                    dist, _ = pol.get_distribution(o, (h, h.clone()), e)
                    kl = 0.0
                    for d, pt in zip(dist.distribution, (p0, p1)):
                        t = th.as_tensor(pt[ix].reshape(-1, pt.shape[-1]), device=pol.device)
                        kl = kl + (t * (th.log(t + 1e-8) - th.log(d.probs + 1e-8))).sum(-1).mean()
                    hv = th.zeros(lstm_vf.num_layers, len(ix), lstm_vf.hidden_size, device=pol.device)
                    val = pol.predict_values(o, (hv, hv.clone()), e).squeeze(-1)
                    vt = th.as_tensor(v[ix].reshape(-1), device=pol.device, dtype=val.dtype)
                    vloss = ((val - vt) ** 2).mean()
                    loss = kl + value_coef * vloss
                    pol.optimizer.zero_grad()
                    loss.backward()
                    th.nn.utils.clip_grad_norm_(pol.parameters(), 0.5)
                    pol.optimizer.step()
                    with th.no_grad():
                        mode = th.stack([d.probs.argmax(-1) for d in dist.distribution], 1)
                        tm = th.stack([th.as_tensor(pt[ix].reshape(-1, pt.shape[-1])).argmax(-1)
                                       for pt in (p0, p1)], 1).to(pol.device)
                        agree.append(float((mode == tm).all(1).float().mean()))
                    kls.append(float(kl.detach()))
                    vls.append(float(vloss.detach()))
            pol.set_training_mode(False)
            log(f"   destilacao {it + 1:3d}/{iters}: KL {np.mean(kls):.3f}, acao igual ao professor "
                f"{np.mean(agree[-len(agree) // epochs:]):.0%}, erro do valor {np.mean(vls):.2f} "
                f"({time.time() - t0:.0f} s)")
    finally:
        for g, l in zip(pol.optimizer.param_groups, old_lr):
            g["lr"] = l
