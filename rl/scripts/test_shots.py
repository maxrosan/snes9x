"""Confere o detector de finalizacao do ISSEnv (RewardConfig / ISSEnv._shot_check) em partidas com acao aleatoria.

Mostra, para os dois times: finalizacoes por tipo (gol, linha/trave, defesa do goleiro), gols, conversao,
se toda bola que virou gol foi contada como finalizacao, a recompensa media por partida com a decomposicao
por termo, e casos concretos de chutoes do meio de campo que o criterio antigo (direcao da bola, ate o ppo5)
contava e o novo nao conta.

Uso: python scripts/test_shots.py [--matches 24] [--cases 3]
"""

import argparse
import collections
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snesrl.envs import ISSEnv  # noqa: E402
from snesrl.games.iss_ram import CENTER, FIELD_LEN, N_BRA  # noqa: E402


class Probe(ISSEnv):
    """ISSEnv que tambem roda o criterio antigo de chute, so para comparar (nao muda a recompensa)."""

    def reset(self, **kw):
        self.old_hits = []                # (quadro, time, saida, bola, poss_id)
        self.new_ids = set()              # poss_id das bolas soltas que o detector novo contou
        self.goal_check = []              # (time, contado?)
        self._old_done = None
        self.outcome = {}                 # poss_id -> o que aconteceu com a bola depois
        return super().reset(**kw)

    def _event(self, team, value, name, events, against=None):
        if name == "chute" and team is not None:
            self.new_ids.add(self._poss_id)
        return super()._event(team, value, name, events, against)

    def _shot_check(self, s, events):
        p = self._prev
        lo = self._last_owner
        if (s.owner is None and s.in_play and lo is not None and self._old_done != self._poss_id
                and not self._stopped):
            tm = "BRA" if lo < N_BRA else "ARG"
            gx = self._goal_x(tm, s)
            vx, vy = s.ball[0] - p.ball[0], s.ball[1] - p.ball[1]
            dx = gx - s.ball[0]
            if vx * dx > 0 and abs(vx) >= 12 and abs(dx) < FIELD_LEN / 2:     # criterio do ppo5
                if abs(s.ball[1] + vy * dx / vx - CENTER[1]) <= 60:
                    self._old_done = self._poss_id
                    self.old_hits.append((self._frame, tm, tuple(self._release), tuple(s.ball), self._poss_id,
                                          abs(gx - self._release[0])))
        return super()._shot_check(s, events)

    def step(self, action):
        pre_counted, pre_owner, pre_id = self._shot_counted, self._last_owner, self._poss_id
        obs, r, term, trunc, info = super().step(action)
        s = self._prev
        if self._old_done is not None and self._old_done not in self.outcome:
            bx, by, bz = s.ball
            if any(e.startswith("gol ") for e in info["events"]):
                self.outcome[self._old_done] = "virou gol"
            elif self._poss_id != self._old_done and s.owner is not None:
                who = "BRA" if s.owner < N_BRA else "ARG"
                papel = "goleiro" if s.owner in (0, 11) else "jogador de linha"
                self.outcome[self._old_done] = (f"dominada no quadro {self._frame} por {who} ({papel} {s.owner}) "
                                                f"em x={bx} y={by}")
            elif not s.in_play:
                self.outcome[self._old_done] = f"saiu de jogo no quadro {self._frame} em x={bx} y={by} z={bz}"
        for e in info["events"]:
            if e.startswith("gol "):
                tm = e.split()[1]
                pre_tm = None if pre_owner is None else ("BRA" if pre_owner < N_BRA else "ARG")
                ok = f"chute {tm}" in info["events"] or (pre_counted and pre_tm == tm)
                self.goal_check.append((tm, ok))
                if ok:
                    self.new_ids.add(pre_id)
        return obs, r, term, trunc, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=24)
    ap.add_argument("--cases", type=int, default=3)
    a = ap.parse_args()

    env = Probe(obs_type="ram", action_mode="single")
    rng = np.random.default_rng(0)
    tot = collections.Counter()
    terms = collections.defaultdict(float)
    rets, goal_checks, mid_cases = [], [], []
    for ep in range(a.matches):
        env.reset(seed=ep)
        ret, steps, done = 0.0, 0, False
        while not done:
            if steps % int(rng.integers(2, 9)) == 0:      # aleatorio "humano": segura a acao por 2 a 8 decisoes
                act = env.action_space.sample()
            _, r, term, trunc, info = env.step(act)
            ret += r
            steps += 1
            done = term or trunc
        rets.append(ret)
        tot.update(info["event_counts"])
        for k, v in info["reward_terms"].items():
            terms[k] += v
        goal_checks += env.goal_check
        for h in env.old_hits:
            if h[5] > FIELD_LEN / 2 - 150 and h[4] not in env.new_ids:     # saiu de ~meio de campo e nao contou
                mid_cases.append((ep,) + h + (env.outcome.get(h[4], "?"),))
        print(f"partida {ep:2d}: placar {info['score'][0]}-{info['score'][1]}  recompensa {ret:+6.2f}  "
              f"finalizacoes {info['event_counts'].get('chute_bra', 0)} x {info['event_counts'].get('chute_arg', 0)}"
              f"  criterio antigo {sum(h[1] == 'BRA' for h in env.old_hits)} x {sum(h[1] == 'ARG' for h in env.old_hits)}",
              flush=True)
    env.close()

    n = a.matches
    print(f"\n=== {n} partidas com acao aleatoria (formato single) ===")
    for tm in ("bra", "arg"):
        g = sum(1 for t, _ in goal_checks if t.lower() == tm)
        ch = tot[f"chute_{tm}"]
        print(f"{tm.upper()}: finalizacoes {ch} ({ch / n:.2f}/partida) = gol {tot[f'fin_gol_{tm}']} + linha/trave "
              f"{tot[f'fin_linha_{tm}']} + defesa {tot[f'fin_defesa_{tm}']}; bloqueadas (nao contam) "
              f"{tot[f'fin_bloqueada_{tm}']}; gols {g}; conversao gols/finalizacoes "
              f"{(g / ch if ch else float('nan')):.0%}")
    bad = [t for t, ok in goal_checks if not ok]
    print(f"gols contados como finalizacao: {len(goal_checks) - len(bad)} de {len(goal_checks)}"
          + ("" if not bad else f"  FALHOU: {bad}"))
    print(f"\nrecompensa media por partida: {np.mean(rets):+.3f} (desvio {np.std(rets):.3f})")
    for k, v in sorted(terms.items(), key=lambda kv: -abs(kv[1])):
        print(f"  {k:22s} {v / n:+.3f}")
    print(f"\nchutoes de ~meio de campo (saida a > {FIELD_LEN / 2 - 150:.0f} px da linha) que o criterio antigo contava e o "
          f"novo nao: {len(mid_cases)}")
    for c in mid_cases[:a.cases]:
        ep, fr, tm, rel, ball, _, dist, out = c
        print(f"  partida {ep}, quadro {fr}: {tm} soltou a bola em x={rel[0]} y={rel[1]} ({dist:.0f} px da linha de "
              f"fundo); no quadro {fr} a bola ia rapida para o gol em x={ball[0]} y={ball[1]} z={ball[2]} -> {out}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
