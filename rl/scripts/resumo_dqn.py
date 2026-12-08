"""Resumo do treino.log do run_dqn.py em blocos. Uso: python resumo_dqn.py <treino.log> [tamanho do bloco] [so_ultimo]"""
import re, sys
L = [l for l in open(sys.argv[1], encoding="utf-8", errors="ignore") if l.startswith("partida")]
B = int(sys.argv[2]) if len(sys.argv) > 2 else 50
R = []
for l in L:
    m = re.search(r"partida (\d+): placar (\d+)-(\d+), recompensa ([-+\d.]+) \| posse BRA (\d+)% ARG (\d+)% chutes (\d+) forcados (\d+) \| \d+ decisoes Q ([-\d.]+) acoes (\d+)(?: \(mais usada \S+ (\d+)%\))?(?:.*perda ([\d.]+))?(?:.*fixo (\d+)% melhores (\d+))?", l)
    if m: R.append([float(x) if x is not None else None for x in m.groups()])
blocos = [R[i:i + B] for i in range(0, len(R), B)]
if len(sys.argv) > 3: blocos = blocos[-1:]
for b in blocos:
    n = len(b); s = lambda k: sum(r[k] or 0 for r in b); f = [r for r in b if r[12] is not None]
    v = sum(r[1] > r[2] for r in b); e = sum(r[1] == r[2] for r in b)
    print(f"{int(b[0][0])}-{int(b[-1][0])}: gols {int(s(1))}-{int(s(2))} V{v} E{e} D{n-v-e} posse {s(4)/n:.1f}% chutes {int(s(6))} forc {int(s(7))} rec {s(3)/n:.1f} Q {s(8)/n:.2f} acoes {s(9)/n:.0f} top {s(10)/n:.0f}%"
          + (f" fixo {sum(r[12] for r in f)/len(f):.0f}% melhores {sum(r[13] for r in f)/len(f):.0f}" if f else ""))
