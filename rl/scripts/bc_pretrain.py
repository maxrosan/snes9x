"""Imitacao (behavior cloning) de demos sobre um checkpoint RecurrentPPO existente, sem PPO: o agente "assiste" as
partidas (ex.: CPU x CPU de scripts/cpu_demos.py) antes de continuar o treino.

Carrega so a rede (sem o buffer de coleta), faz `--batches` lotes de imitacao (trechos de 32 decisoes, como no
train.py --demos) e grava a rede e o otimizador de volta numa copia do zip original: o resto do checkpoint (n_steps,
contadores, hiperparametros) fica igual, entao o train.py --resume continua dele normalmente.

uso: python scripts/bc_pretrain.py <entrada.zip> <pasta_demos> <saida.zip> --batches 600
"""
import argparse
import io
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch as th

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snesrl.demos import DemoSet, bc_steps_recurrent  # noqa: E402
from snesrl.policies import load_any  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("demos")
    ap.add_argument("dst")
    ap.add_argument("--batches", type=int, default=600)
    ap.add_argument("--coef", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    th.set_num_threads(8)
    model, _ = load_any(a.src, device="cpu", custom_objects={"n_steps": 2, "batch_size": 2})
    n_ram = model.observation_space["ram"].shape[0] // 4
    demos = DemoSet(a.demos, ram_width=n_ram)
    print(f"imitacao: {demos.files} partidas, {len(demos)} decisoes, {demos.goals} gols do Brasil", flush=True)
    for g in model.policy.optimizer.param_groups:
        g["lr"] = a.lr
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    for i in range(0, a.batches, 100):
        st = bc_steps_recurrent(model, demos, min(100, a.batches - i), a.coef, rng=rng)
        print(f"   {i + 100:5d}/{a.batches}: -log p {st['bc_nll']:.3f}, acerto (direcao e botao) {st['bc_acerto']:.0%} "
              f"({time.time() - t0:.0f} s)", flush=True)
    with zipfile.ZipFile(a.src) as z:
        items = {n: z.read(n) for n in z.namelist()}
    for name, obj in (("policy.pth", model.policy.state_dict()), ("policy.optimizer.pth", model.policy.optimizer.state_dict())):
        buf = io.BytesIO()
        th.save(obj, buf)
        items[name] = buf.getvalue()
    tmp = a.dst + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for n, data in items.items():
            z.writestr(n, data)
    os.replace(tmp, a.dst)
    print(f"salvo em {a.dst}")


if __name__ == "__main__":
    main()
