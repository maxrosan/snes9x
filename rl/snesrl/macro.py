"""Sequencias de botoes escritas como texto, para navegar menus de forma reproduzivel.

Comandos (separados por espaco):
  BOTAO*n      aperta o(s) botao(oes) por n quadros e solta por 8 quadros (padrao n=2)
               varios botoes juntos: RIGHT+B*30
  hBOTAO*n     segura por n quadros sem soltar depois (h = hold)
  wN           espera N quadros sem botoes
"""

from __future__ import annotations

from typing import Callable, Iterator

from .core import SnesCore, buttons_mask

RELEASE_FRAMES = 8


def parse_macro(cmds: str) -> Iterator[tuple[int, int]]:
    """Gera pares (mascara_de_botoes, quadros)."""
    for tok in cmds.split():
        if tok[0] == "w" and tok[1:].isdigit():
            yield 0, int(tok[1:])
            continue
        hold = tok.startswith("h")
        if hold:
            tok = tok[1:]
        name, _, n = tok.partition("*")
        yield buttons_mask(*name.split("+")), int(n or 2)
        if not hold:
            yield 0, RELEASE_FRAMES


def run_macro(core: SnesCore, cmds: str, on_frame: Callable[[int], None] | None = None,
              render: bool = False) -> int:
    """Executa a sequencia no core. Devolve quantos quadros rodaram.

    on_frame(n) e chamado depois de cada quadro (com render=True o quadro e desenhado).
    O ultimo quadro e sempre desenhado.
    """
    steps = list(parse_macro(cmds))
    total = sum(k for _, k in steps)
    n = 0
    for mask, k in steps:
        for _ in range(k):
            n += 1
            core.step(mask, 1, render=render or n == total)
            if on_frame:
                on_frame(n)
    return n
