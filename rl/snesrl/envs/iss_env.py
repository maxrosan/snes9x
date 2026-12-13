"""Ambiente Gymnasium: ISS Deluxe, Brasil (agente, controle 1) x Argentina (CPU).

Cada episodio e uma partida de `episode_seconds` de emulacao (padrao 60 s = 3600 quadros).
O agente decide a cada `frame_skip` quadros (padrao 4, ~15 decisoes por segundo), apertando o
controle do SNES como uma pessoa:

  acao = [direcao, A, B, X, Y]
    direcao: 0 nada, 1 cima, 2 cima-direita, 3 direita, 4 baixo-direita, 5 baixo, 6 baixo-esquerda,
             7 esquerda, 8 cima-esquerda
    A (lancamento alto), B (passe; sem direcao levanta a bola), X (chute), Y (correr): 0 solto, 1 apertado
  Segurar um botao por varias decisoes seguidas da forca ao chute e ao lancamento.

Observacao (obs_type):
  "pixels"      tela reduzida (H, W, 3) uint8, como uma pessoa ve  [padrao]
  "ram"         vetor float32 com bola, jogadores do Brasil e da Argentina, lado de cada time, posse,
                jogador controlado e relogio (lido da RAM; ver _ram_features)
  "pixels+ram"  Dict com os dois

Gol: o ambiente pula comemoracao e replay e recarrega a saida de bola (quem sofreu o gol da a saida).
O placar do episodio fica em info["score"].
"""

from __future__ import annotations

import collections
import json
from dataclasses import dataclass, replace

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image

from ..core import SnesCore, buttons_mask
from ..games import iss_deluxe as iss
from ..games.iss_ram import (CENTER, CROSSBAR_Z, FIELD_LEN, FIELD_WID, KEEPER_ARG, KEEPER_BRA, N_BRA,
                              MatchState, in_goal_mouth, read_state)

DIRECTIONS = [(), ("UP",), ("UP", "RIGHT"), ("RIGHT",), ("DOWN", "RIGHT"), ("DOWN",),
              ("DOWN", "LEFT"), ("LEFT",), ("UP", "LEFT")]
FACE_BUTTONS = ("A", "B", "X", "Y")
_DIR_MASKS = [buttons_mask(*d) for d in DIRECTIONS]
_BTN_MASKS = [buttons_mask(b) for b in FACE_BUTTONS]

# Pos-gol: quem sofreu o gol da a saida.
STATE_AFTER_BRA_GOAL = "arg_kickoff"
STATE_AFTER_ARG_GOAL = "bra_kickoff"

# Ataques que ja comecam no campo adversario (set_attack_scenarios). Em decisoes de ~0,07 s.
ATTACK_MAX_STEPS = 180      # 12 s
ATTACK_LOST_STEPS = 8       # bola com um jogador de linha adversario: ainda da para retomar logo
ATTACK_KEEPER_STEPS = 3     # bola com o goleiro adversario
ATTACK_DEAD_STEPS = 4       # bola parada: espera para saber se foi gol (o placar e a finalizacao saem depois)
ATTACK_NOOP_MAX = 3         # quadros a mais sem apertar nada no comeco (muitos perdem a bola)


@dataclass
class RewardConfig:
    """Premios (+) e punicoes (-) para o Brasil. Cada evento tem um valor para quando e a favor do Brasil e,
    onde existe, um campo separado para o lado contra (`*_against`, `possession_arg`, `loss`, `red_card`).
    Valores 'por decisao' somam ~900 vezes numa partida de 1 minuto.

    Padrao desde 2026-11-21 (ppo9): igual ao do ppo8, com a posse reduzida de 0,01 para 0,002 (ver `ppo8()`).
    ppo8: gol +10, gol levado -5, sem premio de resultado no fim; no caminho, roubar
    a bola +0,2 (perder nao desconta), posse com jogador de linha +0,01 por decisao, avanco alem do ponto mais
    longe da posse +1 por campo inteiro e finalizacao no gol +1. Passe nao paga (evita toque de um lado para o
    outro). Motivo: no ppo7 so o placar contava e o agente nunca achava o gol (2 gols em ~1.250 partidas, posse
    6%); uma partida boa de humano (posse 30%, bola no ataque) valia o mesmo +25 de um empate parado.
    Conferido nas partidas gravadas (demos/): humano +3,5 a +17, agente parado ~+1, aleatorio ~+1 menos os gols
    levados. A roubada e baixa porque a CPU perde bola sozinha: ate parado o Brasil "rouba" 1 a 3 vezes.
    `ppo7()` devolve o padrao anterior, descrito a seguir.

    ppo7: so o placar. Gol feito +5, gol levado -5 e, no apito final, vitoria +50,
    empate +25, derrota -50. Todo o resto (finalizacao, escanteio, falta, cartao, posse, avanco) vale 0 e fica
    so como estatistica. Motivo: no ppo6 a posse pagava 0,01 por decisao sem teto e o agente aprendeu a
    ficar com a bola no goleiro (posse 50%, zero chutes). O ambiente tambem obriga o goleiro a soltar a
    bola depois de 3 s (ver `keeper_hold_steps`).
    `ppo7()`, `ppo6()`, `ppo5()` e `legacy()` devolvem os valores dos treinos anteriores."""
    goal: float = 10.0              # gol do Brasil
    goal_against: float = 5.0       # gol da Argentina (punicao)
    own_goal: float = 0.0           # v17: gol contra do Brasil (ultimo toque de jogador de linha do Brasil, sem
                                    # finalizacao da Argentina pendente): punicao que SUBSTITUI goal_against. 0 = desliga
    win: float = 0.0                # vitoria: premio na ultima decisao da partida
    draw: float = 0.0               # empate: premio na ultima decisao da partida
    loss: float = 0.0               # derrota: punicao na ultima decisao da partida.
                                    # Com win, draw ou loss > 0 o fim da partida e `terminated` (fim de verdade)
    shot_on_target: float = 1.0     # finalizacao no gol (trave/linha ou defesa do goleiro); gol nao soma isto
    shot_against: float = 0.0       # finalizacao da Argentina (punicao)
    # desde o ppo21: o premio da finalizacao do Brasil pelo desfecho (None = shot_on_target, como antes)
    shot_hold: float | None = None      # goleiro segura a bola
    shot_parry: float | None = None     # goleiro espalma e a bola fica em jogo (ou sai pela lateral)
    shot_corner: float | None = None    # goleiro espalma para escanteio (o escanteio ainda paga `corner`)
    shot_post: float | None = None      # bola na linha/trave dentro da boca do gol, sem entrar
    reward_scale: float = 1.0       # a recompensa de cada decisao sai multiplicada por isto (ppo21: 0,01, vitoria = 1).
                                    # As estatisticas por termo (info["reward_terms"]) ficam na escala da tabela
    corner: float = 0.0             # ganhar escanteio
    corner_against: float = 0.0     # ceder escanteio (punicao)
    card: float = 0.0               # cartao para a Argentina
    card_against: float = 0.0       # cartao (qualquer cor) para o Brasil (punicao)
    red_card: float = 0.0           # cartao vermelho para o Brasil (punicao). AINDA SEM DETECTOR: ver docs/iss_ram.md
    foul: float = 0.0               # sofrer falta (impedimento conta como falta)
    foul_against: float = 0.0       # cometer falta (punicao)
    possession_bra: float = 0.002   # por decisao com a bola com o Brasil (so com a bola andando; goleiro nao conta).
                                    # Era 0,01 no ppo8: ~4 por partida so de segurar a bola, sem chutar
    possession_arg: float = 0.0     # punicao por decisao com a bola com a Argentina (idem)
    half_step: float = 0.0          # por decisao com a bola com o Brasil no campo adversario
    ball_progress: float = 1.0      # avanco da bola com o Brasil, por campo inteiro
    progress_record: bool = True    # True: so paga o que passa do ponto mais avancado da posse (recuo nao desconta
                                    # e refazer o mesmo trecho nao paga de novo). False: regra do ppo6 (recuo desconta)
    progress_against: float = 0.0   # avanco da bola com a Argentina (punicao, por campo inteiro; so com progress_record=False)
    progress_power: float = 1.0     # v21: formato do premio de avanco (so com progress_record=True). 1 = linear (cada metro vale
                                    # igual); p > 1 = cada metro vale mais perto do gol adversario: paga ball_progress *
                                    # (f1**p - f0**p), com f = posicao no campo de 0 (nosso gol) a 1 (gol deles)
    shot_box_bonus: float = 0.0     # v23: bonus extra na finalizacao do Brasil que sai de dentro da area adversaria
                                    # (chute no gol, defesa, trave ou gol). 0 = desliga
    box_depth: float = 0.16         # v23: profundidade da area, fracao do comprimento do campo (16,5 m de 105 m)
    box_half_width: float = 0.30    # v23: meia largura da area, fracao da largura do campo (40,3 m de 68 m)
    throw_in: float = 0.0           # ganhar lateral
    throw_in_against: float = 0.0   # ceder lateral (punicao)
    # --- anti-cera (nao e recompensa: o ambiente aperta o botao no lugar do agente) ---
    keeper_hold_steps: int = 45     # goleiro do Brasil com a bola por mais que isto (45 = 3 s): chutao forcado para
                                    # a frente (frente + A). 0 desliga
    still_hold_steps: int = 45      # bola parada com um jogador de linha do Brasil por mais que isto (saida de bola,
                                    # falta...): passe forcado (frente + B). 0 desliga
    throw_hold_steps: int = 45      # lateral do Brasil com a bola nas maos do cobrador por mais que isto (45 = 3 s):
                                    # cobranca forcada (frente + B). A regra acima nao pega o lateral: mirando, o
                                    # cobrador gira e a bola anda alguns pixels nas maos dele. 0 desliga
    # --- outros (0 = so estatistica) ---
    pass_ok: float = 0.0            # passe certo (bola sai de um jogador e chega num companheiro)
    steal: float = 0.2              # tomar a bola do adversario (inclui o goleiro pegar a bola da Argentina)
    steal_against: float = 0.0      # perder a bola para o adversario (punicao)
    chase_ball: float = 0.0         # jogador controlado correndo rumo a bola quando o Brasil nao a tem
    chase_step_max: float = 0.0     # limite (pixels) do deslocamento contado por passo em chase_ball; 0 = sem limite.
    ball_potential: float = 0.0     # recompensa por potencial (Ng 1999): k * (gamma * phi(depois) - phi(antes)), com
                                    # phi = posicao da bola rumo ao gol adversario (0 a 1) quando a posse e do Brasil
                                    # (bola solta conta para quem a teve por ultimo) e a bola esta em jogo; 0 caso contrario.
                                    # Nao muda qual politica e a melhor, so antecipa o sinal de levar a bola ao gol. 0 = desliga
    checkpoint: float = 0.0         # faixas do campo adversario (recompensa CHECKPOINT do Google Research Football):
                                    # o campo de ataque (do meio ao gol) vira `checkpoint_regions` faixas; a 1a vez
                                    # na partida que o Brasil tem a bola (dono de verdade, bola em jogo) em cada
                                    # faixa paga isto. Gol do Brasil paga as faixas ainda nao pagas. 0 = desliga
    checkpoint_regions: int = 10
    potential_gamma: float = 0.997  # o gamma do agente (por passo do ambiente), para a garantia do potencial valer
                                    # Corrida normal: ate ~14 px por passo; saltos de posicao pagavam ate +693 por partida
    # --- desde o ppo16 (0 = desligado, como antes) ---
    steal_active: float = 0.0       # roubada pelo jogador controlado (substitui `steal`, que fica para as sem merito)
    loss_dribble: float = 0.0       # perder a bola driblando ou em passe interceptado (punicao; depois de chute,
                                    # lancamento A ou chutao forcado nao conta, nem a bola do goleiro)
    loss_out: float = 0.0           # Brasil por a bola para fora sem chutar (lateral ou tiro de meta do adversario): punicao
    loss_out_attack_only: bool = False  # loss_out so com a bola saindo no campo de ataque (na defesa, por para fora e seguro)
    pass_cap: int = 0               # passe certo do Brasil paga `pass_ok` so nos primeiros N de cada posse (0 = sempre)
    pass_against: float | None = None   # passe certo do adversario (punicao); None = igual a `pass_ok`
    line_break: float = 0.0         # por adversario tirado da jogada num passe certo do Brasil (adversarios de linha
                                    # entre a bola e o gol); so o que bate o recorde da posse paga
    pass_free: float = 0.0          # passe de um jogador pressionado para um companheiro livre
    press_radius: float = 48.0      # adversario a menos disto da bola = dono pressionado
    free_radius: float = 96.0       # nenhum adversario a menos disto = companheiro livre
    # criterios
    pass_min_dist: float = 48.0     # passe mais curto que isso nao conta (evita toquinho para farmar)
    save_min_speed: float = 10.0    # defesa: velocidade media minima da bola rumo ao gol (em x, por decisao)
    save_margin: float = 16.0       # defesa: a reta da bola pode passar ate isto fora da trave
    save_max_dist: float = 600.0    # defesa: a bola tem de ter saido a ate isto da linha de fundo (em x)

    @classmethod
    def ppo16(cls) -> "RewardConfig":
        """Tabela do ppo16 (2026-11-24), escala do gol 50: placar mais pesado e simetrico (sofrer pesa 3/5 de
        marcar), sinal frequente para desarmar, nao perder a bola e passar tirando adversarios da jogada.
        Cartao sem cor (o detector conta qualquer cartao) usa o valor do amarelo; vermelho ainda sem detector."""
        return cls(goal=50.0, goal_against=30.0, shot_on_target=5.0, shot_against=2.0,
                   possession_bra=0.0, possession_arg=0.01, ball_progress=5.0,
                   steal=0.5, steal_active=2.5, loss_dribble=1.5,
                   pass_ok=0.1, pass_cap=3, pass_against=0.1, line_break=1.5, pass_free=0.5,
                   corner=0.5, corner_against=0.5, throw_in=0.1, throw_in_against=0.1,
                   foul=0.25, foul_against=0.5, card=0.5, card_against=1.0)

    @classmethod
    def ppo18(cls) -> "RewardConfig":
        """ppo16 com ataque mais valorizado (2026-11-29, ppo17asus da rodada 5280 em diante). Em 3.000 partidas so
        no nivel 5 o agente travou no empate defensivo (0,05 gol e ~1,1 finalizacao por partida, 72% de empates):
        a recompensa de desarmes e progresso pesava mais que o ataque. Gol 50 -> 100 e finalizacao no gol 5 -> 12;
        gol sofrido continua 30, entao arriscar para marcar passa a compensar."""
        return replace(cls.ppo16(), goal=100.0, shot_on_target=12.0)

    @classmethod
    def ppo19(cls) -> "RewardConfig":
        """ppo18 com finalizacao no gol 12 -> 4 (2026-12-02, ppo17asus da rodada 6850 em diante). Com os cenarios de
        ataque, em 2.114 ataques (rodadas 6779-6846) os chutes no gol subiram para 45% e os gols ficaram em 0,6%: a 12,
        o chute defendido pagava ~8x mais por ataque que o gol, e chutar de longe compensava mais que chegar perto."""
        return replace(cls.ppo18(), shot_on_target=4.0)

    @classmethod
    def ppo20(cls) -> "RewardConfig":
        """ppo18 com o resultado da partida na recompensa (2026-12-02, ppo17asus da rodada 6960 em diante, tabela do
        Max): vitoria +100, empate -50, derrota -100, gol +25, gol sofrido -25; o resto da ppo18 fica igual
        (finalizacao no gol 12, avanco 5, desarmes...). Com resultado, o apito final vira fim de verdade (terminated).
        Motivo: no nivel 5 ~75% de empates; o empate a -50 obriga a arriscar para ganhar."""
        return replace(cls.ppo18(), goal=25.0, goal_against=25.0, win=100.0, draw=-50.0, loss=100.0)

    @classmethod
    def ppo21(cls) -> "RewardConfig":
        """ppo20 com a finalizacao paga pelo desfecho (2026-12-03, tabela do Max): goleiro segura 1, espalma e a
        bola fica em jogo 2, espalma para escanteio 4 (+0,5 do escanteio), linha/trave 1, para fora 0. Motivo: com
        12 por qualquer chute no gol, o r7220 levava a bola pela lateral e chutava cruzado, que o goleiro do nivel 5
        segura facil. A finalizacao da Argentina segue -2.
        Recompensa dividida por 100 (reward_scale): vitoria 1, gol 0,25. Com retornos de +-100 o erro da cabeca de
        valor dominava o gradiente, que e cortado em max_grad_norm 0,5 junto com o da politica. Ao trocar de tabela
        num treino em andamento, a cabeca de valor do checkpoint vai para a mesma escala (scripts/rescale_value.py)."""
        return replace(cls.ppo20(), shot_hold=1.0, shot_parry=2.0, shot_corner=4.0, shot_post=1.0, reward_scale=0.01)

    @classmethod
    def ppo22(cls) -> "RewardConfig":
        """ppo21 sem premio por ganhar escanteio/lateral (2026-12-03, ppo17lenovo da rodada 101 em diante; escanteio
        0,5 -> 0, lateral 0,1 -> 0; ceder continua punindo). Motivo: nas rodadas 61-100 os ataques terminados com a
        bola fora de jogo e sem chute subiram de 13 para 41 a cada 10 rodadas e o chute no gol caiu de 47% para 28%:
        tocar a bola para fora num defensor pagava tanto quanto o chute que o goleiro segura (1), sem risco.
        O escanteio que vem do goleiro espalmando continua pagando shot_corner (4)."""
        return replace(cls.ppo21(), corner=0.0, throw_in=0.0)

    @classmethod
    def ppo23(cls) -> "RewardConfig":
        """ppo22 com a perda de bola no drible 1,5 -> 0,75 (2026-12-04, ppo17lenovo da rodada 281 em diante). Motivo: nas
        rodadas 201-280 (120 partidas do nivel 5) o Brasil chutou 0,4 vez por partida contra 1,3 do adversario, com 20%
        de posse e 72% de empates, embora nos cenarios de ataque chute no gol em ~33%. Toma a bola tanto quanto perde
        (~4,4 roubadas por partida de cada lado), mas devolve sem avancar: perder no drible (-1,5) custava quase o mesmo
        que levar a bola um terco do campo (+1,7 de avanco), entao carregar nao compensava. A perda continua cara pelo
        gol sofrido (-25) e pela derrota (-100)."""
        return replace(cls.ppo22(), loss_dribble=0.75)

    @classmethod
    def ppo24(cls) -> "RewardConfig":
        """ppo22 com punicao por entregar a bola pondo-a para fora sem chutar (2026-12-04, ppo17lenovo da rodada 481 em
        diante): lateral ou tiro de meta do adversario depois de toque do Brasil custa o mesmo que perder a bola no
        drible (1,5); depois de chute/lancamento (X/A) nao pune, como na perda de bola. Motivo: nas rodadas 441-480 os
        ataques terminados com a bola parada subiram de 11% para 17% e o chute no gol caiu de 35% para 24%. Em 60
        ataques do r480, terminar com a bola fora rendia 1,83 (x100), o mesmo que chutar e o goleiro segurar (1,85):
        a bola fora entregava a posse sem a punicao de -1,5 da perda no drible."""
        return replace(cls.ppo22(), loss_out=1.5)

    @classmethod
    def ppo25(cls) -> "RewardConfig":
        """ppo24 com a punicao da bola fora so no campo de ataque (2026-12-04, ppo17lenovo da rodada 721 em diante). Motivo:
        a ppo24 queria tirar o atalho de terminar o ataque pondo a bola para fora, mas valia no campo todo e tambem punia
        por a bola para lateral na defesa, a jogada segura. Com a ppo24 os gols sofridos subiram de ~0,22 para 0,33-0,43
        por partida nas rodadas 641-720 (o adversario chutando ~1,2 vez por partida contra ~0,6 do Brasil)."""
        return replace(cls.ppo24(), loss_out_attack_only=True)

    @classmethod
    def ppo8(cls) -> "RewardConfig":
        """Valores do treino ppo8 (2026-11-20): como o padrao, mas posse +0,01 por decisao. Sem a imitacao
        (rodada 400 em diante) o agente parou de chutar e ficou com a bola (posse 46%, 0,01 gol por partida)."""
        return cls(possession_bra=0.01)

    @classmethod
    def ppo7(cls) -> "RewardConfig":
        """Valores do treino ppo7 (2026-11-20): so o placar. Gol +-5, vitoria +50, empate +25, derrota -50."""
        return cls(goal=5.0, win=50.0, draw=25.0, loss=50.0, shot_on_target=0.0, possession_bra=0.0,
                   ball_progress=0.0, steal=0.0)

    @classmethod
    def ppo6(cls) -> "RewardConfig":
        """Valores do treino ppo6 (2026-11-20): gol +-5, posse assimetrica, progresso com desconto, sem anti-cera."""
        return cls(goal=5.0, goal_against=5.0, win=0.0, draw=0.0, loss=0.0, shot_on_target=0.3, shot_against=0.3, corner=0.2,
                   corner_against=0.05, card=0.5, card_against=0.5, red_card=0.0, foul=0.1, foul_against=0.1,
                   possession_bra=0.01, possession_arg=0.005, half_step=0.01, ball_progress=1.0,
                   progress_record=False, progress_against=1.0, throw_in=0.0, throw_in_against=0.05,
                   keeper_hold_steps=0, still_hold_steps=0, throw_hold_steps=0, steal=0.0)

    @classmethod
    def ppo5(cls) -> "RewardConfig":
        """Valores do treino ppo5 (2026-11-20): posse simetrica 0,005, escanteio simetrico 0,2, sem lateral,
        campo de ataque nem progresso. O ppo5 usava outro criterio de chute (direcao da bola), que nao
        existe mais: aqui a finalizacao segue a regra nova."""
        return replace(cls.ppo6(), possession_bra=0.005, possession_arg=0.005, half_step=0.0, ball_progress=0.0,
                       progress_against=0.0, throw_in=0.0, throw_in_against=0.0, corner=0.2, corner_against=0.2)

    @classmethod
    def legacy(cls) -> "RewardConfig":
        """Recompensa do treino ppo3 (ate 2026-11-19), com passe, roubada, lateral, progresso e perseguicao.
        Diferenca: no ppo3 o `half_step` tambem punia a Argentina no ataque; hoje ele so vale para o Brasil."""
        return replace(cls.ppo6(), possession_bra=0.002, possession_arg=0.002, pass_ok=0.05, steal=0.2, steal_against=0.2, throw_in=0.05,
                       throw_in_against=0.05, corner=0.2, corner_against=0.2, half_step=0.002,
                       ball_progress=0.5, progress_against=0.5, chase_ball=1.0)


# Formatos de acao (action_mode):
#   "single"  [direcao (9), botao (5)]: direcao 0 = nenhuma; botao 0 = nenhum, 1..4 = A, B, X, Y.
#             No maximo um botao por decisao; nao fazer nada e (0, 0).
#   "combo"   [direcao (9), A, B, X, Y (2 cada)]: cada botao ligado ou nao (formato ate o ppo4).
ACTION_MODES = ("single", "combo")


def action_to_mask(action) -> int:
    d, *btns = (int(v) for v in action)
    mask = _DIR_MASKS[d]
    if len(btns) == 1:                    # "single": um botao ou nenhum
        return mask | (_BTN_MASKS[btns[0] - 1] if btns[0] else 0)
    for on, m in zip(btns, _BTN_MASKS):
        if on:
            mask |= m
    return mask


class ISSEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 60}

    def __init__(self, obs_type: str = "pixels", obs_size: tuple[int, int] = (84, 84),
                 frame_skip: int = 4, episode_seconds: float = 60.0,
                 start_states: tuple[str, ...] = ("bra_kickoff", "arg_kickoff"),
                 noop_max: int = 30, reward: RewardConfig | None = None,
                 render_mode: str | None = None, rom: str | None = None, action_mode: str = "combo",
                 opponents: tuple[str, ...] | None = None, level: int | tuple[int, ...] = 5,
                 memory: bool = False):
        """opponents: None = Brasil x Argentina no nivel 1 (estados de rl/games/iss_deluxe/states, como ate o ppo9);
        uma lista de times (iss_deluxe.OPPONENTS) = a cada partida sorteia um deles, com os estados de
        states/lvl<level>/<time> (gerados por scripts/make_opponent_states.py). Os dados de "Argentina" (RAM,
        recompensa, estatisticas) passam a ser do adversario sorteado, que fica em info["opponent"].
        level: nivel da CPU (1..5) ou varios niveis; com varios, cada partida sorteia um nivel com os pesos de
        set_level_weights (o treino muda os pesos aos poucos, do facil para o dificil). Fica em info["level"].
        memory: acrescenta a memoria explicita da partida ao vetor da RAM (ver MEMORY_FEATURES)."""
        assert obs_type in ("pixels", "ram", "pixels+ram")
        assert action_mode in ACTION_MODES
        self.action_mode = action_mode
        self.obs_type = obs_type
        self.obs_h, self.obs_w = obs_size
        self.frame_skip = frame_skip
        self.episode_frames = int(round(episode_seconds * 60))
        self.start_states = start_states
        self.noop_max = noop_max
        self.rcfg = reward or RewardConfig()
        self.render_mode = render_mode
        self._rom = rom
        self._core: SnesCore | None = None
        self._states: dict[tuple[str | None, str], bytes] = {}
        self.opponents = tuple(opponents) if opponents else None
        self.levels = (level,) if isinstance(level, int) else tuple(level)
        self.level_weights = [1.0] + [0.0] * (len(self.levels) - 1)   # comeca so no primeiro (o mais facil)
        self._opp: str | None = None
        self._level: int | None = None
        self._sched_seed: int | None = None    # com set_level_schedule: o nivel sai do numero da partida, nao do acaso
        self._sched_k = 0
        self._atk: dict | None = None          # cenarios de ataque por zona (set_attack_scenarios)
        self._atk_on = False                   # o bloco atual e de ataques?
        self._block_left = 0                   # decisoes que faltam no bloco atual (1 bloco = 1 partida)
        self._scn: dict | None = None          # cenario do episodio atual; None = partida normal

        self.action_space = (spaces.MultiDiscrete([len(DIRECTIONS), 1 + len(FACE_BUTTONS)])
                             if action_mode == "single" else spaces.MultiDiscrete([len(DIRECTIONS), 2, 2, 2, 2]))
        pix = spaces.Box(0, 255, (self.obs_h, self.obs_w, 3), np.uint8)
        self.memory = memory
        self.n_ram = self.RAM_FEATURES + (self.MEMORY_FEATURES if memory else 0)
        ram = spaces.Box(-10.0, 10.0, (self.n_ram,), np.float32)
        self.observation_space = {"pixels": pix, "ram": ram,
                                  "pixels+ram": spaces.Dict({"pixels": pix, "ram": ram})}[obs_type]

    # ------------------------------------------------------------------ emulador
    def _ensure_core(self):
        if self._core is None:
            self._core = SnesCore(iss.find_rom(self._rom))
            names = set(self.start_states) | {STATE_AFTER_BRA_GOAL, STATE_AFTER_ARG_GOAL}
            for lvl in self.levels if self.opponents else (None,):
                for opp in self.opponents or (None,):
                    d = iss.STATES_DIR / f"lvl{lvl}" / opp if opp else iss.STATES_DIR
                    for name in names:
                        self._states[(lvl, opp, name)] = (d / f"{name}.state").read_bytes()

    def set_level_schedule(self, seed: int, last_episode: int) -> None:
        """Nivel por rodada: a partida numero k (contando os resets a partir de last_episode + 1) sorteia o nivel
        com a semente (seed, k). Ambientes com a mesma semente e o mesmo k jogam no mesmo nivel; como no treino cada
        ambiente joga exatamente 1 partida por rodada, a rodada inteira fica num nivel so."""
        self._sched_seed = seed
        self._sched_k = last_episode

    def level_for(self, k: int) -> int:
        rng = np.random.default_rng([self._sched_seed, k])
        return self.levels[rng.choice(len(self.levels), p=self.level_weights)]

    def set_attack_scenarios(self, folder: str, rank: int, last_block: int) -> int:
        """Alterna partidas normais com blocos de ataques. O bloco tem a duracao de uma partida (900 decisoes), para o
        treino continuar com 1 bloco por ambiente por rodada. O bloco numero k (a partir de last_block + 1) e de ataques
        quando k + rank e par: com 2+ ambientes, toda rodada tem partidas normais e ataques.
        No bloco de ataques cada episodio comeca num cenario de `folder` (scripts/make_attack_states.py): sorteia a
        zona e depois o cenario. Acaba em gol, bola com o goleiro ou com outro adversario, bola parada, 12 s ou no fim
        do bloco, sempre como truncamento: o jogo continuaria, e o PPO soma o valor do que viria depois. Assim
        encerrar logo o ataque nao rende nada. O resultado sai em info["attack"]. Devolve o numero de cenarios."""
        d = iss.STATES_DIR / folder
        index = json.loads((d / "index.json").read_text())
        assert self.opponents and index, "os cenarios exigem opponents e um index.json com cenarios"
        self._atk = {}
        for c in index:
            assert c["adversario"] in self.opponents and c["nivel"] in self.levels, c["arquivo"]
            self._atk.setdefault(c["zona"], []).append({**c, "estado": (d / c["arquivo"]).read_bytes()})
        self._atk_rank, self._block_k, self._block_left = rank, last_block, 0
        return len(index)

    def in_attack_block(self) -> bool:
        """O bloco atual e de ataques? Depois do reset, vale para a rodada que vai ser coletada (--attack-temp)."""
        return self._atk is not None and self._atk_on

    def set_level_weights(self, weights) -> None:
        """Chance de cada nivel de self.levels nas proximas partidas (normalizada)."""
        w = np.asarray(weights, float)
        assert len(w) == len(self.levels) and w.sum() > 0
        self.level_weights = list(w / w.sum())

    # Se definido, e chamado com a tela (RGB) de CADA quadro: serve para assistir ou gravar a 60 fps.
    on_frame = None

    def _run(self, mask: int, frames: int):
        for i in range(frames):
            if self.on_frame is not None:
                self._core.step(mask, 1, render=True)
                self.on_frame(self._core.frame_rgb(), mask)
            else:
                self._core.step(mask, 1, render=(i == frames - 1) and self.obs_type != "ram")

    # ------------------------------------------------------------------ observacao
    # bola (5) + Brasil (22) + Argentina (22) + lado do Brasil, lado da Argentina (2) + posse (3)
    # + jogador controlado (2) + bola em jogo, tempo (2)
    RAM_FEATURES = 5 + 22 + 22 + 2 + 3 + 2 + 2
    # memoria explicita da partida (memory=True), depois das 58 acima; zera so no reset (nao no gol):
    #   placar: gols do Brasil, do adversario e saldo, /5                                     (3)
    #   ultimas 3 finalizacoes do Brasil (a mais recente primeiro): x, y de onde saiu o chute
    #     (x no sentido do ataque do Brasil, -1 = nosso gol, +1 = gol adversario), resultado
    #     (gol, defesa do goleiro, linha/trave, bloqueada), ha quanto tempo (fracao da partida), existe (8 cada) (24)
    #   bolas perdidas pelo Brasil (desarme/interceptacao) na defesa, no meio e no ataque, /5           (3)
    MEMORY_FEATURES = 3 + 3 * 8 + 3
    SHOT_OUTCOMES = ("gol", "defesa", "linha", "bloqueada")

    def _ram_features(self, s: MatchState) -> np.ndarray:
        """Vetor lido da memoria, em coordenadas do campo como aparecem na tela (x cresce para a direita,
        y para baixo), normalizado ~[-1, 1] com o centro do campo em 0:

          bola: x, y, altura, velocidade x e y                      (5)
          jogadores do Brasil: x, y de cada um dos 11               (22)
          jogadores da Argentina: x, y de cada um dos 11            (22)
          lado do Brasil, lado da Argentina: -1 = defende o gol da esquerda, +1 = o da direita   (2)
          posse: Brasil, Argentina, ninguem                         (3)
          jogador controlado pelo agente: x, y                      (2)
          bola em jogo, fracao do tempo decorrido                   (2)
        """
        def nx(x):
            return (x - CENTER[0]) / (FIELD_LEN / 2)

        def ny(y):
            return (y - CENTER[1]) / (FIELD_WID / 2)

        bx, by, bz = s.ball
        prev = self._prev_ball if self._prev_ball is not None else (bx, by, bz)
        feats = [nx(bx), ny(by), bz / 100.0,
                 (nx(bx) - nx(prev[0])) * 10, (ny(by) - ny(prev[1])) * 10]
        for x, y in s.players:            # 0..10 Brasil, 11..21 Argentina
            feats += [nx(x), ny(y)]
        bra_side = -1.0 if s.bra_attacks_right else 1.0
        feats += [bra_side, -bra_side]
        team = s.owner_team
        feats += [team == "BRA", team == "ARG", team is None]
        cx, cy = s.players[s.controlled]
        feats += [nx(cx), ny(cy)]
        feats += [float(s.in_play), self._frame / self.episode_frames]
        if self.memory:
            feats += self._memory_features()
        return np.clip(np.asarray(feats, np.float32), -10.0, 10.0)

    def _memory_features(self) -> list[float]:
        b, a = self._score
        f = [b / 5.0, a / 5.0, (b - a) / 5.0]
        shots = list(self._mem_shots)[::-1]
        for i in range(3):
            if i < len(shots):
                ax, ay, kind, fr = shots[i]
                oh = [float(kind == k) for k in self.SHOT_OUTCOMES]
                f += [ax / FIELD_LEN * 2 - 1, ay / FIELD_WID * 2 - 1, *oh, (self._frame - fr) / self.episode_frames, 1.0]
            else:
                f += [0.0] * 8
        f += [n / 5.0 for n in self._mem_loss]
        return f

    def _pixels(self) -> np.ndarray:
        img = Image.fromarray(self._core.frame_rgb())
        return np.asarray(img.resize((self.obs_w, self.obs_h), Image.BILINEAR))

    def _obs(self, s: MatchState):
        if self.obs_type == "pixels":
            return self._pixels()
        if self.obs_type == "ram":
            return self._ram_features(s)
        return {"pixels": self._pixels(), "ram": self._ram_features(s)}

    # ------------------------------------------------------------------ API gym
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._ensure_core()
        self._scn = None
        if self._atk is not None:
            if not self._atk_on or self._block_left <= 0:       # bloco novo (a partida normal sempre ocupa um inteiro)
                self._block_k += 1
                self._block_left = self.episode_frames // self.frame_skip
                self._atk_on = (self._block_k + self._atk_rank) % 2 == 0
                if self._atk_on:
                    self._sched_k += 1          # o bloco de ataques tambem conta no sorteio de niveis por rodada
            if self._atk_on:
                return self._reset_attack()
        name = (options or {}).get("state") or self.start_states[self.np_random.integers(len(self.start_states))]
        if self.opponents:
            self._opp = (options or {}).get("opponent") or self.opponents[self.np_random.integers(len(self.opponents))]
            if self._sched_seed is not None:
                self._sched_k += 1
                self._level = (options or {}).get("level") or self.level_for(self._sched_k)
            else:
                self._level = (options or {}).get("level") or self.levels[self.np_random.choice(len(self.levels), p=self.level_weights)]
        self._core.load_state(self._states[(self._level, self._opp, name)])
        noops = (options or {}).get("noops")       # escolher os quadros parados do inicio (avaliacao com todos os comecos)
        if noops is None:
            noops = int(self.np_random.integers(0, self.noop_max + 1)) if self.noop_max else 0
        self._run(0, max(noops, 1))
        return self._start_episode(name)

    def _reset_attack(self):
        zones = sorted(self._atk)
        pool = self._atk[zones[self.np_random.integers(len(zones))]]
        self._scn = c = pool[self.np_random.integers(len(pool))]
        self._opp, self._level = c["adversario"], c["nivel"]
        self._core.load_state(c["estado"])
        self._run(0, 1 + int(self.np_random.integers(0, ATTACK_NOOP_MAX + 1)))
        self._atk_steps = self._atk_lost = self._atk_keeper = self._atk_dead = 0
        # tempo de jogo do cenario, sem passar do fim da partida (a fracao do tempo entra na observacao)
        frame = min(c["passo"], self.episode_frames // self.frame_skip - ATTACK_MAX_STEPS) * self.frame_skip
        obs, info = self._start_episode("ataque", frame)
        self._bra_seq_min = self._goal_side(self._prev)     # a posse ja comecou: o 1o passe tambem pode quebrar linha
        return obs, info

    def _attack_result(self, s: MatchState, scored: str | None) -> str | None:
        """Como o ataque acabou, ou None se continua."""
        self._atk_steps += 1
        if s.owner_team == "BRA":                   # com a bola solta nao zera: o adversario pode estar so passando
            self._atk_keeper = self._atk_lost = 0
        elif s.owner == KEEPER_ARG:
            self._atk_keeper += 1
        elif s.owner is not None:
            self._atk_lost += 1
        self._atk_dead = self._atk_dead + 1 if not s.in_play else 0
        if scored:
            return "gol" if scored == "BRA" else "gol_contra"
        if self._atk_keeper >= ATTACK_KEEPER_STEPS:
            return "goleiro"
        if self._atk_lost >= ATTACK_LOST_STEPS:
            return "perda"
        if self._atk_dead >= ATTACK_DEAD_STEPS:
            return "parada"
        if self._atk_steps >= ATTACK_MAX_STEPS:
            return "tempo"
        return "fim_do_bloco" if self._block_left <= 0 else None

    def _start_episode(self, name: str, frame: int = 0):
        """Zera placar, memoria e estatisticas; o estado do jogo ja foi carregado."""
        self._frame = frame
        self._score = [0, 0]
        self._mem_shots = collections.deque(maxlen=3)   # (x de ataque, y, resultado, quadro) das finalizacoes do Brasil
        self._mem_loss = [0, 0, 0]                       # bolas perdidas na defesa, meio e ataque
        self._prev_ball = None
        self._ep_stats = {"poss_bra": 0, "poss_arg": 0, "steps": 0, "progress_sum": 0.0, "chase_sum": 0.0,
                          "poss_keeper": 0, "poss_def": 0, "eventos": collections.Counter(), "termos": collections.defaultdict(float), "suspect_goals": 0,
                          "unscored_goal_line": 0}
        s = read_state(self._core.ram)
        self._prev = s
        self._reset_tracking(s)
        obs = self._obs(s)
        self._prev_ball = s.ball
        return obs, self._info(s, name)

    def _reset_tracking(self, s: MatchState):
        self._last_owner = s.owner          # ultimo jogador (0..21) que teve a bola
        self._release = s.ball              # onde a bola estava quando ele a teve pela ultima vez
        self._shot_done = False             # finalizacao desta bola solta ja contada (ou jogada encerrada)
        self._shot_counted = False          # ... e contada como `chute` (o gol que vier depois nao conta de novo)
        self._pending_shot = None           # (time, tipo, decisoes): finalizacao na linha esperando ver se e gol
        self._shot_origin = None            # v23: ponto de onde saiu a finalizacao em andamento (bonus de chute da area)
        self._pending_save = None           # (time, goleiro, decisoes): espalmada esperando o desfecho (ppo21)
        self._poss_id = 0                   # muda a cada novo dono da bola
        self._loose_steps = 0               # decisoes desde que a bola saiu do ultimo dono
        self._stopped = False               # houve bola parada desde a ultima posse (reinicio nao e passe)
        self._pending_foul = False
        self._pending_cards = 0
        self._foul_steps = 0
        self._bra_record = None             # ponto mais avancado (attack_x) da posse atual do Brasil
        self._phi = 0.0                     # potencial do passo anterior (ball_potential)
        self._cp_pagas = 0                  # faixas do campo adversario ja pagas nesta partida (checkpoint)
        self._keeper_steps = 0              # decisoes seguidas com a bola no goleiro do Brasil
        self._still_steps = 0               # decisoes seguidas de bola parada com um jogador de linha do Brasil
        self._throw_steps = 0               # decisoes seguidas com a bola nas maos de um cobrador de lateral do Brasil
        self._kick_flag = False             # o dono brasileiro chutou/lancou (perda de bola depois disso nao pune)
        self._kick_pos = None               # onde estava a bola quando ele chutou/lancou (memoria explicita)
        self._bra_seq_passes = 0            # passes certos nesta posse do Brasil (para pass_cap)
        self._bra_seq_min = None            # menor numero de adversarios entre a bola e o gol nesta posse
        self._press_last = 1e9              # distancia do adversario mais proximo ao dono brasileiro (ultima vez)

    @staticmethod
    def _goal_side(s: MatchState) -> int:
        """Adversarios de linha (sem o goleiro) entre a bola e o gol que o Brasil ataca."""
        bx = s.attack_x(s.ball[0])
        return sum(s.attack_x(x) > bx for x, _ in s.players[KEEPER_ARG + 1:])

    @staticmethod
    def _nearest_arg(s: MatchState, x: float, y: float) -> float:
        return float(min(np.hypot(px - x, py - y) for px, py in s.players[N_BRA:]))

    def _potential(self, s: MatchState) -> float:
        return s.attack_x(s.ball[0]) / FIELD_LEN   # 0 = nosso gol, 1 = gol adversario

    @staticmethod
    def _chase_step(prev: MatchState, s: MatchState) -> float:
        """Quanto o jogador controlado andou rumo a posicao anterior da bola (pixels de campo)."""
        px, py = prev.players[prev.controlled]
        cx, cy = s.players[s.controlled]
        vx, vy = prev.ball[0] - px, prev.ball[1] - py
        n = float(np.hypot(vx, vy))
        if n < 1.0:
            return 0.0
        return ((cx - px) * vx + (cy - py) * vy) / n

    def _event(self, team: str | None, value: float, name: str, events: list,
               against: float | None = None) -> float:
        """Evento a favor de `team`: +value se for o Brasil; se for a Argentina, -against (padrao: -value)."""
        if team is None:
            return 0.0
        events.append(f"{name} {team}")
        self._ep_stats["eventos"][f"{name}_{team.lower()}"] += 1   # conta mesmo quando o valor e 0
        v = value if team == "BRA" else -(value if against is None else against)
        self._term(name, v)
        return v

    def _term(self, name: str, v: float):
        """Soma da recompensa por termo na partida (info["reward_terms"])."""
        if v:
            self._ep_stats["termos"][name] += v

    def _count(self, key: str):
        """So estatistica (vai para info["event_counts"] e para eventos/ no TensorBoard)."""
        self._ep_stats["eventos"][key] += 1
        if key.startswith("fin_") and key.endswith("_bra") and key[4:-4] in self.SHOT_OUTCOMES:
            x, y, _ = self._kick_pos if self._kick_pos is not None else self._release
            self._mem_shots.append((self._prev.attack_x(x), y, key[4:-4], self._frame))

    @staticmethod
    def _goal_x(team: str, s: MatchState) -> int:
        """x da linha de fundo onde fica o gol que `team` ataca."""
        return FIELD_LEN if (team == "BRA") == s.bra_attacks_right else 0

    def _in_box(self, pos) -> bool:
        """v23: posicao dentro da area que o Brasil ataca."""
        if pos is None or self._prev is None:
            return False
        f = self._prev.attack_x(pos[0]) / FIELD_LEN
        return f >= 1.0 - self.rcfg.box_depth and abs(pos[1] - FIELD_WID / 2) <= self.rcfg.box_half_width * FIELD_WID

    def _bonus_area(self, tm: str) -> float:
        """v23: bonus da finalizacao do Brasil que saiu de dentro da area (ponto guardado em _shot_origin)."""
        if self.rcfg.shot_box_bonus and tm == "BRA" and self._in_box(self._shot_origin):
            self._count("chute_area_bra")
            return self.rcfg.shot_box_bonus
        return 0.0

    def _shot_value(self, v: float | None) -> float:
        """Premio da finalizacao do Brasil por desfecho; None = shot_on_target (tabelas antes do ppo21)."""
        return self.rcfg.shot_on_target if v is None else v

    def _shot_check(self, s: MatchState, events: list) -> float:
        """Finalizacao no gol, medida pelo resultado (uma vez por bola solta). A bola que saiu do pe de um
        jogador do time T (ultimo dono), sem ninguem domina-la no caminho, conta como finalizacao de T se:
          (i)  chega a linha de fundo do gol que T ataca dentro da boca e abaixo do travessao (cruzou entre
               duas decisoes, ou vai cruzar antes da proxima, rapida), ou
          (ii) o goleiro adversario a segura (vira dono) ou da o primeiro toque nela (espalmada), vindo
               rapida, de ate save_max_dist da linha, numa reta que passa pela boca do gol (+ save_margin).
        No caso (i) o premio fica pendente por 2 decisoes: se a bola entrar, conta so o gol (ver step).
        Um jogador de linha adversario que toque na bola (desvio, bloqueio) encerra a jogada. Bola recuada
        para o proprio goleiro nao conta: so o goleiro do outro time defende."""
        p, rc = self._prev, self.rcfg
        r = 0.0
        if self._pending_shot is not None:            # (i) sem gol nas 2 decisoes seguintes: vale o premio
            tm, kind, ttl, pid = self._pending_shot
            if ttl <= 1:
                self._pending_shot = None
                if pid == self._poss_id:
                    self._shot_counted = True           # rebote que entre depois nao conta de novo
                r += self._event(tm, self._shot_value(rc.shot_post) + self._bonus_area(tm), "chute", events, against=rc.shot_against)
                self._count(f"fin_{kind}_{tm.lower()}")
            else:
                self._pending_shot = (tm, kind, ttl - 1, pid)
        if self._pending_save is not None:            # espalmada (ppo21): o desfecho decide o valor
            tm, keeper, n = self._pending_save
            v = None
            if s.owner == keeper and n <= 3:            # o goleiro tocou e logo segurou: conta como segurada
                v, kind = rc.shot_hold, "segurado"
            elif p.in_play and not s.in_play:
                corner = 0 <= s.ball[1] <= FIELD_WID and not (0 < s.ball[0] < FIELD_LEN)
                v, kind = (rc.shot_corner, "escanteio") if corner else (rc.shot_parry, "espalmado")
            elif s.owner is not None or n >= 30:
                v, kind = rc.shot_parry, "espalmado"
            if v is None:
                self._pending_save = (tm, keeper, n + 1)
            else:
                self._pending_save = None
                self._count(f"chute_{kind}_{tm.lower()}")
                r += self._event(tm, self._shot_value(v) + self._bonus_area(tm), "chute", events, against=rc.shot_against)
        lo = self._last_owner
        if lo is None or self._shot_done or self._stopped or not (s.in_play and p.in_play):
            return r
        tm = "BRA" if lo < N_BRA else "ARG"
        keeper = KEEPER_ARG if tm == "BRA" else KEEPER_BRA
        gx = self._goal_x(tm, s)
        sgn = 1 if gx > CENTER[0] else -1               # sentido do ataque de tm em x
        self._loose_steps += 1
        # (ii) defesa do goleiro adversario
        kt = s.owner == keeper or (s.owner is None and s.last_touch == keeper and p.last_touch != keeper)
        if kt:
            rx, ry, _ = self._release
            dx = (s.ball[0] - rx) * sgn                 # quanto a bola andou rumo ao gol desde que saiu
            if dx > 0 and abs(gx - rx) <= rc.save_max_dist and dx / self._loose_steps >= rc.save_min_speed:
                y_at = ry + (s.ball[1] - ry) * (gx - rx) / (s.ball[0] - rx)
                if in_goal_mouth(y_at, rc.save_margin):
                    self._shot_done = self._shot_counted = True
                    self._shot_origin = self._release   # v23
                    self._count(f"fin_defesa_{tm.lower()}")
                    if rc.shot_parry is not None and s.owner != keeper:   # espalmou: espera o desfecho
                        self._pending_save = (tm, keeper, 1)
                        return r
                    if rc.shot_hold is not None:
                        self._count(f"chute_segurado_{tm.lower()}")
                    return r + self._event(tm, self._shot_value(rc.shot_hold) + self._bonus_area(tm), "chute", events,
                                           against=rc.shot_against)
            self._shot_done = True                      # o goleiro pegou uma bola que nao era finalizacao
            return r
        if s.owner is not None:
            return r
        lt = s.last_touch
        if lt is not None and lt != keeper and (lt < N_BRA) != (tm == "BRA"):
            self._shot_done = True                      # desviada/bloqueada por um jogador de linha adversario
            self._count(f"fin_bloqueada_{tm.lower()}")
            return r
        # (i) linha de fundo dentro da boca e abaixo do travessao
        x0, y0, z0 = p.ball
        x1, y1, z1 = s.ball
        vx = x1 - x0
        if vx * sgn <= 0:
            return r
        if (gx - x0) * sgn > 0 >= (gx - x1) * sgn:      # cruzou a linha nesta decisao
            f = (gx - x0) / vx
            y_at, z_at = y0 + f * (y1 - y0), z0 + f * (z1 - z0)
        elif abs(vx) >= rc.save_min_speed and (gx - x1) * sgn > 0 >= (gx - x1 - vx) * sgn:   # cruza na proxima
            f = (gx - x1) / vx
            y_at, z_at = y1 + f * (y1 - y0), z1 + f * (z1 - z0)
        else:
            return r
        if in_goal_mouth(y_at) and z_at <= CROSSBAR_Z:
            self._shot_done = True
            self._shot_origin = self._release   # v23
            self._pending_shot = (tm, "linha", 2, self._poss_id)
        return r

    def _incentives(self, s: MatchState, events: list) -> float:
        rc, p = self.rcfg, self._prev
        r = 0.0
        team = lambda i: None if i is None else ("BRA" if i < N_BRA else "ARG")
        other = lambda tm: None if tm is None else ("ARG" if tm == "BRA" else "BRA")

        if s.cards > p.cards:
            self._pending_cards += s.cards - p.cards
        # --- bola parou: lateral, escanteio/tiro de meta ou falta (inclui impedimento) -------------
        if p.in_play and not s.in_play:
            self._stopped = True
            bx, by, _ = s.ball
            last = team(s.last_touch if s.last_touch is not None else p.last_touch)
            gave_away = False                   # o Brasil entregou a bola pondo-a para fora (lateral/tiro de meta)
            if not (0 <= by <= FIELD_WID):
                r += self._event(other(last), rc.throw_in, "lateral", events, against=rc.throw_in_against)
                gave_away = last == "BRA"
            elif not (0 < bx < FIELD_LEN):
                left_owner = "BRA" if s.bra_attacks_right else "ARG"      # dono do gol da esquerda
                defender = left_owner if bx <= 0 else other(left_owner)
                if last == defender:
                    r += self._event(other(defender), rc.corner, "escanteio", events, against=rc.corner_against)
                else:
                    gave_away = last == "BRA"   # tiro de meta do adversario
            if rc.loss_out_attack_only and s.attack_x(bx) < FIELD_LEN / 2:
                gave_away = False
            if gave_away and rc.loss_out and not self._kick_flag:
                self._count("perda_fora")
                r -= rc.loss_out
                self._term("perda_fora", -rc.loss_out)
            else:
                self._pending_foul = True
                self._foul_steps = 0
        # --- falta: quem sofreu e o time do cobrador, o primeiro a ter a bola depois da parada (o
        # jogador mais perto da bola na hora do reinicio erra muito: o cobrador nem sempre ja chegou) ---
        if self._pending_foul:
            self._foul_steps += 1
            if s.owner is not None and self._foul_steps > 5:
                self._pending_foul = False
                fouled = team(s.owner)
                r += self._event(fouled, rc.foul, "falta_sofrida", events, against=rc.foul_against)
                # cartao: o contador sobe durante a parada (as vezes um pouco antes); vai para quem fez a falta
                for _ in range(self._pending_cards):
                    r += self._event(fouled, rc.card, "cartao_do_adversario", events, against=rc.card_against)
                self._pending_cards = 0

        # --- finalizacao no gol (antes de atualizar o dono da bola) ---------------------------------
        r += self._shot_check(s, events)

        # --- posse: passe certo e roubada ---------------------------------------------------------
        o = s.owner
        if o is not None:
            lo = self._last_owner
            # progresso da bola. Regra do ppo7 (progress_record): so o Brasil, e so o que passa do ponto mais
            # avancado desta posse; recuar nao desconta e refazer o mesmo trecho nao paga de novo (ir e voltar
            # nao rende). O recorde zera quando a Argentina pega a bola, na bola parada e no chutao forcado.
            # Regra do ppo6: trecho em que a bola ficou com o mesmo time, com o recuo descontando e o avanco
            # da Argentina punindo. Bola chutada para longe que ninguem do time domina nao rende nada.
            if rc.progress_record:
                if team(o) == "BRA":
                    ax = s.attack_x(s.ball[0])
                    if self._bra_record is None or self._stopped or not s.in_play:
                        self._bra_record = ax
                    elif ax > self._bra_record:
                        dphi = (ax - self._bra_record) / FIELD_LEN
                        if rc.progress_power != 1.0:     # v21: cada metro vale mais perto do gol adversario
                            f0 = min(max(self._bra_record / FIELD_LEN, 0.0), 1.0)
                            f1 = min(max(ax / FIELD_LEN, 0.0), 1.0)
                            dpag = f1 ** rc.progress_power - f0 ** rc.progress_power
                        else:
                            dpag = dphi
                        self._bra_record = ax
                        r += rc.ball_progress * dpag
                        self._term("progresso", rc.ball_progress * dpag)
                        self._ep_stats["progress_sum"] += dphi
                else:
                    self._bra_record = None
            elif lo is not None and team(o) == team(lo) and not self._stopped and s.in_play:
                dphi = (s.attack_x(s.ball[0]) - s.attack_x(self._release[0])) / FIELD_LEN
                k = rc.ball_progress if team(o) == "BRA" else rc.progress_against
                r += k * dphi
                self._term("progresso", k * dphi)
                self._ep_stats["progress_sum"] += dphi
            new_bra_seq = team(o) == "BRA" and (lo is None or team(lo) != "BRA" or self._stopped)
            if lo is not None and o != lo and not self._stopped:
                if team(o) == team(lo):
                    dist = np.hypot(s.ball[0] - self._release[0], s.ball[1] - self._release[1])
                    if dist >= rc.pass_min_dist:
                        if team(o) == "BRA":
                            r += self._bra_pass(s, events)
                        else:
                            r += self._event("ARG", rc.pass_ok, "passe", events,
                                             against=rc.pass_ok if rc.pass_against is None else rc.pass_against)
                else:
                    # roubada ativa: desarme direto (o adversario estava com a bola na decisao anterior) pelo jogador
                    # controlado. O jogo troca o controle para o mais perto da bola, entao "controlado" sozinho nao
                    # separa merito: bola solta (passe errado, rebote, erro da CPU) fica com o valor de `steal`.
                    active = (team(o) == "BRA" and rc.steal_active and o != KEEPER_BRA
                              and p.owner_team == "ARG" and o in (s.controlled, p.controlled))
                    r += self._event(team(o), rc.steal_active if active else rc.steal, "roubada", events,
                                     against=rc.steal_against)
                    if active:
                        self._count("roubada_ativa_bra")
                    if team(lo) == "BRA":                       # o Brasil perdeu a bola
                        # o goleiro adversario pegar a bola e fim de finalizacao/cruzamento, nao drible perdido: sem a
                        # excecao, o chute que o goleiro segura pagava +1 e levava -1,5 em ~70% dos casos (o X nem
                        # sempre marca _kick_flag), e chutar rendia menos que perder a bola pela linha de fundo
                        if self._kick_flag or lo == KEEPER_BRA or o == KEEPER_ARG:
                            self._count("perda_apos_chute")
                        else:
                            self._count("perda_bola")
                            ax = s.attack_x(s.ball[0])
                            self._mem_loss[0 if ax < FIELD_LEN / 3 else 1 if ax < 2 * FIELD_LEN / 3 else 2] += 1
                            if rc.loss_dribble:
                                r -= rc.loss_dribble
                                self._term("perda_bola", -rc.loss_dribble)
            if new_bra_seq:
                self._bra_seq_passes = 0
                self._bra_seq_min = self._goal_side(s)
            if o != lo:
                # so com dono novo: o chute com X sai quando o botao e solto, e o jogador ainda esta com a bola nas
                # decisoes em que segura X carregando a forca. Zerar a cada decisao com dono (como ate 2026-12-03)
                # perdia o aviso, e o goleiro pegando o chute contava como perda de bola driblando (-loss_dribble)
                self._kick_flag = False
            self._last_owner, self._release, self._shot_done, self._stopped = o, s.ball, False, False
            self._shot_counted = False
            self._poss_id += 1
            self._loose_steps = 0

        if s.owner_team == "BRA":                               # pressao no dono brasileiro (para pass_free)
            self._press_last = self._nearest_arg(s, s.ball[0], s.ball[1])

        # --- por decisao: posse e bola no campo adversario (so com a bola andando: na saida de bola e
        # com o goleiro o jogo espera o passe, e segurar a bola parado nao pode render nada) ---------
        moved = np.hypot(s.ball[0] - p.ball[0], s.ball[1] - p.ball[1]) > 1.0
        ot = s.owner_team
        if ot is not None and s.in_play and moved:
            if ot == "BRA":
                if s.owner != KEEPER_BRA:                # o goleiro com a bola nao rende nada
                    r += rc.possession_bra
                    self._term("posse", rc.possession_bra)
                    if s.attack_x(s.ball[0]) > FIELD_LEN / 2:
                        r += rc.half_step
                        self._term("campo_adversario", rc.half_step)
            else:
                r -= rc.possession_arg
                self._term("posse", -rc.possession_arg)

        # --- perseguir a bola: mesmo jogador controlado nos dois instantes, Brasil sem a bola; so o
        # deslocamento do jogador rumo a bola conta (o movimento da propria bola nao entra) ------------
        if (rc.chase_ball and s.in_play and p.in_play and ot != "BRA" and s.controlled == p.controlled):
            c = self._chase_step(p, s)
            if rc.chase_step_max:
                c = float(np.clip(c, -rc.chase_step_max, rc.chase_step_max))
            c /= FIELD_LEN
            r += rc.chase_ball * c
            self._term("perseguir", rc.chase_ball * c)
            self._ep_stats["chase_sum"] += float(c)

        # --- potencial da posicao da bola (ball_potential) ---------------------------------------------------
        if rc.ball_potential:
            dono = s.owner if s.owner is not None else self._last_owner
            phi = self._potential(s) if (dono is not None and team(dono) == "BRA" and s.in_play) else 0.0
            v = rc.ball_potential * (rc.potential_gamma * phi - self._phi)
            self._phi = phi
            r += v
            self._term("potencial", v)

        # --- faixas do campo adversario (checkpoint, como no Google Research Football) ----------------------
        if rc.checkpoint and s.in_play and s.owner is not None and team(s.owner) == "BRA":
            f = s.attack_x(s.ball[0]) / FIELD_LEN
            n = rc.checkpoint_regions
            while self._cp_pagas < n and f >= 0.5 + 0.5 * self._cp_pagas / n:
                self._cp_pagas += 1
                r += rc.checkpoint
                self._term("faixas", rc.checkpoint)
        return r

    def _bra_pass(self, s: MatchState, events: list) -> float:
        """Passe certo do Brasil: passe generico (com limite por posse), adversarios tirados da jogada (recorde
        da posse) e saida da pressao para um companheiro livre."""
        rc = self.rcfg
        self._bra_seq_passes += 1
        v = rc.pass_ok if (not rc.pass_cap or self._bra_seq_passes <= rc.pass_cap) else 0.0
        r = self._event("BRA", v, "passe", events)
        n = self._goal_side(s)
        if self._bra_seq_min is None:
            self._bra_seq_min = n
        elif n < self._bra_seq_min:
            k = self._bra_seq_min - n
            self._bra_seq_min = n
            self._ep_stats["eventos"]["passe_quebra_bra"] += 1
            self._ep_stats["eventos"]["adv_tirados_bra"] += k
            if rc.line_break:
                r += rc.line_break * k
                self._term("passe_quebra", rc.line_break * k)
        if self._press_last <= rc.press_radius and self._nearest_arg(s, s.ball[0], s.ball[1]) >= rc.free_radius:
            self._count("passe_livre_bra")
            if rc.pass_free:
                r += rc.pass_free
                self._term("passe_livre", rc.pass_free)
        return r

    def _forced_mask(self) -> int | None:
        """Anti-cera. Devolve os botoes que o ambiente aperta no lugar do agente, ou None.
          - goleiro do Brasil com a bola ha mais de keeper_hold_steps decisoes: frente + A, segurado ate a
            bola sair (com a bola na mao, A e o chutao ate o meio-campo; medido em 2026-11-20: B e o arremesso
            curto, X e Y nao fazem nada, e sem apertar nada o goleiro fica com a bola para sempre);
          - bola parada ha mais de still_hold_steps decisoes com um jogador de linha do Brasil (na saida de
            bola o jogo espera ~20 s antes de sair sozinho): frente + B, um toque sim, um nao.
        O chutao forcado zera o recorde de avanco: a bola que um companheiro dominar la na frente nao paga."""
        rc, s = self.rcfg, self._prev
        fwd = "RIGHT" if s.bra_attacks_right else "LEFT"
        if rc.keeper_hold_steps and self._keeper_steps > rc.keeper_hold_steps:
            if self._keeper_steps == rc.keeper_hold_steps + 1:
                self._count("forcado_goleiro")
            self._bra_record = None
            return buttons_mask(fwd, "A")
        if rc.throw_hold_steps and self._throw_steps > rc.throw_hold_steps:
            if self._throw_steps == rc.throw_hold_steps + 1:
                self._count("forcado_lateral")
            return buttons_mask(fwd, "B") if (self._throw_steps - rc.throw_hold_steps) % 2 else 0
        if rc.still_hold_steps and self._still_steps > rc.still_hold_steps:
            if self._still_steps == rc.still_hold_steps + 1:
                self._count("forcado_parado")
            return buttons_mask(fwd, "B") if (self._still_steps - rc.still_hold_steps) % 2 else 0
        return None

    def step(self, action):
        mask = action_to_mask(action)
        forced = self._forced_mask()
        if forced is not None:
            mask = forced
        # conduzindo, a bola se afasta do pe entre os toques e o jogo da dono nenhum: vale o ultimo dono (ate
        # 2026-12-03 so o dono atual, e o chute nesses momentos virava "perda de bola driblando" no goleiro)
        bra_ball = self._prev.owner_team == "BRA" or (
            self._prev.owner is None and self._last_owner is not None and self._last_owner < N_BRA)
        if bra_ball and mask & (_BTN_MASKS[0] | _BTN_MASKS[2]):
            self._kick_flag = True          # A (lancamento/chutao) ou X (chute) com a bola: perda depois nao pune
            self._kick_pos = self._prev.ball
        self._run(mask, self.frame_skip)
        self._frame += self.frame_skip
        s = read_state(self._core.ram)
        r = 0.0
        events = []

        # --- gol ---------------------------------------------------------------
        scored = None
        if s.goals_total > self._prev.goals_total:
            in_left_goal = s.ball[0] < CENTER[0]
            bra_goal_is_left = s.bra_attacks_right
            scored = "ARG" if in_left_goal == bra_goal_is_left else "BRA"
            if (scored == "BRA") != (s.score_bra > self._prev.score_bra):
                self._ep_stats["suspect_goals"] += 1   # placar do Brasil ($0DA2) nao bateu com o lado da bola
        if scored:
            # a bola que entrou e uma finalizacao do time que marcou (estatistica `chute`). O premio
            # shot_on_target nao se soma ao do gol: o gol ja paga 5 e somar 0,3 so duplicaria o mesmo lance.
            pend = self._pending_shot is not None and self._pending_shot[0] == scored
            if pend or not self._shot_counted:
                self._event(scored, 0.0, "chute", events)
                self._count(f"fin_gol_{scored.lower()}")
            self._pending_shot = None
            if scored == "BRA":
                self._score[0] += 1
                r += self.rcfg.goal
                self._term("gol", self.rcfg.goal)
                if (self.rcfg.shot_box_bonus and self._last_owner is not None and self._last_owner < N_BRA
                        and self._in_box(self._release)):         # v23: gol de dentro da area
                    r += self.rcfg.shot_box_bonus
                    self._term("chute_area", self.rcfg.shot_box_bonus)
                    self._count("gol_area_bra")
                if self.rcfg.checkpoint and self._cp_pagas < self.rcfg.checkpoint_regions:   # gol paga as faixas que faltam
                    v = self.rcfg.checkpoint * (self.rcfg.checkpoint_regions - self._cp_pagas)
                    self._cp_pagas = self.rcfg.checkpoint_regions
                    r += v
                    self._term("faixas", v)
            else:
                self._score[1] += 1
                # v17: gol contra = ultimo toque de um jogador de linha do Brasil sem chute da Argentina pendente
                lt = s.last_touch if s.last_touch is not None else self._prev.last_touch
                contra = bool(self.rcfg.own_goal) and not pend and lt is not None and lt != KEEPER_BRA and lt < N_BRA
                pen = self.rcfg.own_goal if contra else self.rcfg.goal_against
                if contra:
                    self._count("gol_contra_bra")
                r -= pen
                self._term("gol_contra" if contra else "gol", -pen)
            events.append(f"gol {scored}")
            self._core.load_state(self._states[(self._level, self._opp, STATE_AFTER_BRA_GOAL if scored == "BRA" else STATE_AFTER_ARG_GOAL)])
            self._run(0, 1)
            s = read_state(self._core.ram)
            self._prev_ball = None
            self._reset_tracking(s)
        else:
            # monitoramento: bola dentro do gol argentino sem o placar mudar (indicaria que $0DA2 nao e o
            # placar do Brasil). Nao entra na recompensa; aparece em info["unscored_goal_line"].
            if (s.attack_x(s.ball[0]) > FIELD_LEN + 8 and in_goal_mouth(s.ball[1])
                    and s.ball[2] <= CROSSBAR_Z and self._prev.attack_x(self._prev.ball[0]) <= FIELD_LEN + 8):
                self._ep_stats["unscored_goal_line"] += 1
            r += self._incentives(s, events)

        self._ep_stats["steps"] += 1
        self._ep_stats["poss_bra"] += s.owner_team == "BRA"
        self._ep_stats["poss_arg"] += s.owner_team == "ARG"
        self._ep_stats["poss_keeper"] += s.owner == KEEPER_BRA
        self._ep_stats["poss_def"] += s.owner_team == "BRA" and s.attack_x(s.ball[0]) <= FIELD_LEN / 2
        # anti-cera: contadores para a proxima decisao (ver _forced_mask)
        self._keeper_steps = self._keeper_steps + 1 if s.owner == KEEPER_BRA else 0
        still = (s.owner_team == "BRA" and s.owner != KEEPER_BRA
                 and np.hypot(s.ball[0] - self._prev.ball[0], s.ball[1] - self._prev.ball[1]) <= 1.0)
        self._still_steps = self._still_steps + 1 if still else 0
        # no lateral o cobrador segura a bola fora do campo (y < 0 ou > FIELD_WID), coisa que no jogo corrido nao
        # acontece; conta enquanto for o mesmo cobrador
        throw = (s.owner_team == "BRA" and s.owner != KEEPER_BRA and not (0 <= s.ball[1] <= FIELD_WID)
                 and (self._throw_steps == 0 or s.owner == self._prev.owner))
        self._throw_steps = self._throw_steps + 1 if throw else 0
        obs = self._obs(s)
        self._prev_ball = s.ball
        self._prev = s
        self._block_left -= 1
        if self._scn is not None:
            result = self._attack_result(s, scored)
            info = self._info(s, None, events)
            if result:
                info["attack"] = {"zona": self._scn["zona"], "arquivo": self._scn["arquivo"], "resultado": result,
                                  "passos": self._atk_steps}
            return obs, float(r) * self.rcfg.reward_scale, False, result is not None, info
        end = self._frame >= self.episode_frames
        if end:
            bra, arg = self._score
            self._count("vitoria" if bra > arg else "derrota" if arg > bra else "empate")
            name, v = (("vitoria", self.rcfg.win) if bra > arg else ("derrota", -self.rcfg.loss) if arg > bra
                       else ("empate", self.rcfg.draw))
            r += v
            self._term(name, v)
            events.append(name)
            if self.rcfg.ball_potential and self._phi:      # fim da partida: phi do estado final = 0
                c = -self.rcfg.ball_potential * self.rcfg.potential_gamma * self._phi
                r += c
                self._term("potencial", c)
                self._phi = 0.0
        rc = self.rcfg
        terminated = end and bool(rc.win or rc.draw or rc.loss)   # com resultado na recompensa, o apito final e fim de verdade
        info = self._info(s, None, events)
        return obs, float(r) * rc.reward_scale, terminated, end and not terminated, info

    def _info(self, s: MatchState, start_state=None, events=None) -> dict:
        st = self._ep_stats
        n = max(st["steps"], 1)
        info = {
            "score": tuple(self._score),
            "opponent": self._opp or "argentina",
            "level": self._level or 1,
            "frame": self._frame,
            "possession_bra": st["poss_bra"] / n,
            "possession_arg": st["poss_arg"] / n,
            "possession_keeper": st["poss_keeper"] / n,
            "possession_def": st["poss_def"] / n,
            "ball": s.ball,
            "owner": s.owner_team,
            "events": events or [],
            "chase": st["chase_sum"],
            "event_counts": dict(st["eventos"]),
            "reward_terms": dict(st["termos"]),
            "suspect_goals": st["suspect_goals"],
            "unscored_goal_line": st["unscored_goal_line"],
        }
        if start_state:
            info["start_state"] = start_state
        return info

    def render(self):
        if self.render_mode == "rgb_array" and self._core is not None:
            return self._core.frame_rgb()
        return None

    def close(self):
        if self._core is not None:
            self._core.close()
            self._core = None
