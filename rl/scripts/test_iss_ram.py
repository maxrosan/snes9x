"""Confere o mapa da RAM do ISS Deluxe (snesrl/games/iss_ram.py) contra a tela e o jogo.

Uso: python scripts/test_iss_ram.py
"""

import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snesrl import SnesCore, buttons_mask  # noqa: E402
from snesrl.games import iss_deluxe as iss  # noqa: E402
from snesrl.games.iss_ram import FIELD_LEN, read_state  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"[{'OK' if ok else 'FALHOU'}] {name} {detail}")
    if not ok:
        FAILS.append(name)


def radar_dots(frame, color):
    crop = frame[150:224, 80:176].astype(int)
    mask = (crop == np.array(color)).all(-1)
    lab, n = ndimage.label(mask)
    if n == 0:
        return np.zeros((0, 2))
    return np.array(ndimage.center_of_mass(mask, lab, range(1, n + 1)))[:, ::-1]


def to_radar(xy):
    return np.stack([xy[:, 0] * 0.04307 + 7.95, xy[:, 1] * 0.0856 + 12.09], 1)


DIRS = [(), ("UP",), ("DOWN",), ("LEFT",), ("RIGHT",), ("UP", "RIGHT"), ("DOWN", "LEFT")]
BTNS = [(), (), ("A",), ("B",), ("X",), ("Y",)]


def main():
    core = SnesCore(iss.find_rom())
    ram = core.ram

    # 1) Estados iniciais
    for name in ("bra_kickoff", "arg_kickoff"):
        core.load_state_file(iss.STATES_DIR / f"{name}.state")
        s = read_state(ram)
        check(f"{name}: bola no centro", s.ball == (928, 320, 0), str(s.ball))
        check(f"{name}: placar 0-0 e relogio 7:00", (s.score_bra, s.score_arg, s.clock_s) == (0, 0, 420),
              f"{s.score_bra}-{s.score_arg} {s.clock_s}s")
        check(f"{name}: Brasil ataca para a direita", s.bra_attacks_right)
        check(f"{name}: times em metades opostas",
              s.players[1:11, 0].max() <= 928 and s.players[12:22, 0].min() >= 928)

    # 2) Partidas com acoes aleatorias: radar, relogio, controle, posse, gol
    errs, aligned, moved, own_d = [], [], [], []
    clock_err = []
    for seed in range(8):
        e, a_, m_, o_, ce = run_random(core, seed)
        errs += e
        aligned += a_
        moved += m_
        own_d += o_
        clock_err.append(ce)
    errs = np.array(errs)
    # pontos do radar que se sobrepoem (jogadores juntos) geram alguns erros grandes: usa mediana e p90
    check("posicoes batem com o radar (mediana < 1 px, p90 < 2 px)",
          np.median(errs) < 1 and np.percentile(errs, 90) < 2,
          f"mediana {np.median(errs):.2f} px, p90 {np.percentile(errs, 90):.2f} px, {len(errs)} pontos")
    check("relogio anda 1 s por segundo de bola em jogo (erro <= 3 s)", max(clock_err) <= 3,
          f"erros por partida {clock_err}")
    c_ctrl, c_other = np.mean(aligned), np.mean(moved)
    check("jogador controlado segue o direcional muito mais que os outros",
          c_ctrl > 0.4 and c_ctrl - c_other > 0.3,
          f"cosseno medio: controlado {c_ctrl:.2f}, outros brasileiros {c_other:.2f}")
    check("dono da bola esta perto dela (mediana < 20)", np.median(own_d) < 20, f"mediana {np.median(own_d):.1f}")
    core.close()
    print("\nRESULTADO:", "tudo OK" if not FAILS else f"{len(FAILS)} falha(s): {FAILS}")
    return 1 if FAILS else 0


def run_random(core, seed):
    ram = core.ram
    rng = np.random.default_rng(seed)
    core.load_state_file(iss.STATES_DIR / ("arg_kickoff.state" if seed % 2 else "bra_kickoff.state"))
    errs, aligned, moved, own_d = [], [], [], []
    mask, left = 0, 0
    prev = read_state(ram)
    clock0 = prev.clock_s
    play_frames = 0
    for t in range(1800):
        if left <= 0:
            mask = buttons_mask(*DIRS[rng.integers(len(DIRS))], *BTNS[rng.integers(len(BTNS))])
            left = int(rng.integers(8, 30))
        left -= 1
        core.step(mask, 1, render=t % 15 == 0)
        s = read_state(ram)
        if s.goals_total > 0:
            # depois de um gol vem a comemoracao e o replay (a tela repete o lance antigo): para aqui
            side_ok = (s.ball[0] < FIELD_LEN / 2) == s.bra_attacks_right
            who = "Argentina" if s.score_arg else "Brasil"
            check(f"gol no quadro {t}: placar e lado da bola coerentes ({who})",
                  side_ok if s.score_arg else not side_ok, f"{s.score_bra}-{s.score_arg}, bola {s.ball}")
            break
        play_frames += s.in_play
        if not (s.in_play and prev.in_play):   # so mede com a bola em jogo
            prev = s
            continue
        if t % 15 == 0:
            f = core.frame_rgb()
            for color, sl in (((0, 0, 255), slice(0, 11)), ((255, 0, 0), slice(11, 22))):
                dots = radar_dots(f, color)
                if len(dots) == 11:
                    g = to_radar(s.players[sl].astype(float))
                    a, b = linear_sum_assignment(((g[:, None] - dots[None]) ** 2).sum(-1))
                    errs += list(np.hypot(*(g[a] - dots[b]).T))
        # controle: cosseno entre o movimento e o direcional (controlado x outros brasileiros)
        right = (mask >> 7 & 1) - (mask >> 6 & 1)
        down = (mask >> 5 & 1) - (mask >> 4 & 1)
        k = prev.controlled
        if (right or down) and s.controlled == k:
            u = np.array([right, down], float) / np.hypot(right, down)
            v = (s.players[:11] - prev.players[:11]).astype(float)
            n = np.linalg.norm(v, axis=1)
            cos = (v @ u) / np.maximum(n, 1e-9)
            if n[k] > 0:
                aligned.append(cos[k])
            moved += [cos[i] for i in range(1, 11) if i != k and n[i] > 0]
        if s.owner is not None:
            own_d.append(np.hypot(*(s.players[s.owner] - np.array(s.ball[:2]))))
        prev = s
    clock_err = round(abs((clock0 - s.clock_s) - play_frames / 60), 1)
    return errs, aligned, moved, own_d, clock_err


if __name__ == "__main__":
    sys.exit(main())
