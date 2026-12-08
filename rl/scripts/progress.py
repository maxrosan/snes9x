"""Resume o andamento de um treino (runs/<name>/progress.csv) em blocos de rodadas.

Uso: python scripts/progress.py <name> [--block 25] [--png saida.png]
"""

import argparse
import csv
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parents[1] / "runs"
COLS = ["recompensa", "gols_bra", "gols_arg", "posse_bra", "posse_arg"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--block", type=int, default=25)
    ap.add_argument("--png")
    a = ap.parse_args()

    rows = list(csv.DictReader(open(RUNS / a.name / "progress.csv")))
    if not rows:
        print("sem dados ainda")
        return
    data = np.array([[float(r[c]) for c in COLS] for r in rows])
    rounds = np.array([int(r["rodada"]) for r in rows])
    matches = sum(int(r["partidas"]) for r in rows)
    print(f"{a.name}: {len(rows)} rodadas, {matches} partidas, {float(rows[-1]['horas']):.2f} h nesta execucao")
    print(f"{'rodadas':>11} | recompensa | gols BRA x ARG | saldo  | posse BRA / ARG")
    for i in range(0, len(rows), a.block):
        m = data[i:i + a.block].mean(0)
        print(f"{rounds[i]:5d}-{rounds[min(i + a.block, len(rows)) - 1]:<5d} | {m[0]:+10.2f} | "
              f"{m[1]:6.2f} x {m[2]:<5.2f} | {m[1] - m[2]:+6.2f} | {m[3]:8.0%} / {m[4]:.0%}")
    bad = sum(int(r["linha_sem_gol"]) for r in rows), sum(int(r["suspeitos"]) for r in rows)
    if any(bad):
        print(f"ATENCAO: bolas na linha do gol sem placar: {bad[0]}; gols suspeitos: {bad[1]}")

    if a.png:
        from PIL import Image, ImageDraw
        W, H, pad = 900, 420, 50
        im = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(im)
        k = max(1, len(rows) // 60)
        sm = np.array([data[max(0, i - k * 3):i + 1].mean(0) for i in range(len(rows))])
        series = [("recompensa", sm[:, 0], (30, 90, 200)), ("saldo de gols", sm[:, 1] - sm[:, 2], (200, 60, 40)),
                  ("posse BRA", sm[:, 3], (30, 150, 60))]
        lo = min(s.min() for _, s, _ in series)
        hi = max(s.max() for _, s, _ in series)
        hi = hi if hi > lo else lo + 1

        def xy(i, v):
            return pad + (W - 2 * pad) * i / max(len(rows) - 1, 1), H - pad - (H - 2 * pad) * (v - lo) / (hi - lo)

        d.line([xy(0, 0), xy(len(rows) - 1, 0)], fill=(180, 180, 180))
        for n, (label, s, col) in enumerate(series):
            d.line([xy(i, v) for i, v in enumerate(s)], fill=col, width=2)
            d.text((pad + 10 + 170 * n, 12), label, fill=col)
        d.text((pad, H - 30), f"rodadas 1..{rounds[-1]}  (media movel)", fill=(0, 0, 0))
        d.text((5, pad - 8), f"{hi:.2f}", fill=(0, 0, 0))
        d.text((5, H - pad - 8), f"{lo:.2f}", fill=(0, 0, 0))
        im.save(a.png)
        print("grafico salvo em", a.png)


if __name__ == "__main__":
    main()
