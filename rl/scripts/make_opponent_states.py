"""Gera os estados iniciais Brasil x <adversario> num nivel da CPU, para treinar contra varios times.

Uso: python scripts/make_opponent_states.py [--level 5] [--opponents all|argentina,mexico,...]
Gera em rl/games/iss_deluxe/states/lvl<N>/<time>/: bra_kickoff.state, arg_kickoff.state (+ .png).
("arg_kickoff" = o adversario da a saida, qualquer que seja ele; o nome ficou do tempo em que so havia a Argentina.)

Cada estado e conferido pela RAM: relogio em 7:00, Brasil atacando para a direita (como nos estados da Argentina
usados ate o ppo9) e bola no centro com o time que da a saida. O sorteio (cara ou coroa) depende do quadro exato em
que cada botao e apertado; se der errado, tenta de novo com alguns quadros a mais de espera antes de confirmar o time.
"""

import argparse
import sys
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snesrl import SnesCore  # noqa: E402
from snesrl.games import iss_deluxe as iss  # noqa: E402
from snesrl.games.iss_ram import N_BRA, read_state  # noqa: E402
from snesrl.macro import run_macro  # noqa: E402


def check(core: SnesCore, kicker: str) -> bool:
    core.step(0, 1, render=False)
    s = read_state(core.ram)
    return (s.clock_s == 420 and s.bra_attacks_right and s.ball[:2] == (928, 320) and s.owner is not None
            and (s.owner < N_BRA) == (kicker == "BRA"))


def make(core: SnesCore, opponent: str, level: int, out: Path, tries: int = 40) -> int:
    base = iss.menu_macro(opponent, level)
    for extra in range(tries):
        # quadros a mais logo antes de confirmar o time (o "A w180" depois da escolha)
        macro = base.replace(" A w180 w1 A w180 w1 A w240", f" w{extra} A w180 w1 A w180 w1 A w240", 1) if extra else base
        core.reset()
        run_macro(core, macro)
        run_macro(core, iss.PREGAME_TO_TOSS)
        toss = core.save_state()
        states = {}
        for name, kicker in (("bra_kickoff", "BRA"), ("arg_kickoff", "ADV")):
            core.load_state(toss)
            run_macro(core, iss.KICKOFF_MACROS[name])
            states[name] = (core.save_state(), core.frame_rgb().copy())
            if not check(core, kicker):
                break
        else:
            out.mkdir(parents=True, exist_ok=True)
            for name, (st, img) in states.items():
                (out / f"{name}.state").write_bytes(st)
                Image.fromarray(img).save(out / f"{name}.png")
            return extra
    raise RuntimeError(f"{opponent}: sorteio errado em {tries} tentativas")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, default=5)
    ap.add_argument("--opponents", default="all")
    ap.add_argument("--rom")
    a = ap.parse_args()
    opps = iss.OPPONENTS if a.opponents == "all" else a.opponents.split(",")
    core = SnesCore(iss.find_rom(a.rom))
    t0 = time.perf_counter()
    for o in opps:
        extra = make(core, o, a.level, iss.STATES_DIR / f"lvl{a.level}" / o)
        print(f"  {o}: ok (+{extra} quadros)", flush=True)
    core.close()
    print(f"pronto em {time.perf_counter() - t0:.1f}s -> {iss.STATES_DIR / f'lvl{a.level}'}")


if __name__ == "__main__":
    main()
