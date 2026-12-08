"""Muda a escala da cabeca de valor de um checkpoint do SB3 (PPO ou RecurrentPPO), para trocar a escala da
recompensa num treino em andamento sem que o valor aprendido fique errado (ex.: ppo20 -> ppo21, recompensa / 100).

A ultima camada do valor (value_net, linear) e multiplicada pelo fator: V'(s) = fator * V(s) exatamente. A politica
nao muda. Mexe so em policy.pth dentro do zip, sem carregar o modelo (nao aloca o buffer de coleta). Rode uma unica
vez por troca de escala: rodar de novo multiplica outra vez.

uso: rescale_value.py <entrada.zip> <fator> <saida.zip>      ex.: rescale_value.py last.zip 0.01 last.zip
"""
import io
import sys
import zipfile

import torch as th


def main():
    src, factor, dst = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    with zipfile.ZipFile(src) as z:
        items = {n: z.read(n) for n in z.namelist()}
    sd = th.load(io.BytesIO(items["policy.pth"]), map_location="cpu")
    if "value_net.weight" not in sd or sd["value_net.weight"].shape[0] != 1:
        sys.exit("value_net.weight nao encontrado (ou nao e uma saida unica)")
    w0, b0 = float(sd["value_net.weight"].abs().mean()), float(sd["value_net.bias"][0])
    sd["value_net.weight"] = sd["value_net.weight"] * factor
    sd["value_net.bias"] = sd["value_net.bias"] * factor
    buf = io.BytesIO()
    th.save(sd, buf)
    items["policy.pth"] = buf.getvalue()
    tmp = dst + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for n, data in items.items():
            z.writestr(n, data)
    import os
    os.replace(tmp, dst)
    print(f"value_net x{factor:g}: |peso| medio {w0:.4g} -> {float(sd['value_net.weight'].abs().mean()):.4g}, "
          f"vies {b0:.4g} -> {float(sd['value_net.bias'][0]):.4g}; salvo em {dst}")


if __name__ == "__main__":
    main()
