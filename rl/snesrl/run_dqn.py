"""ISS Deluxe (Brasil x Argentina, partidas de 1 minuto) com uma rede treinada por DQN.

Desde a v6 o treino mistura em cada lote decisoes das partidas jogadas pelo Max (rl/demos_dqn, ver carregar_demos).
Desde a v5 a rede recebe a tela (6 ultimas, 84x84) e tambem os dados da RAM do jogo (posicoes da bola e dos jogadores).

A rede da uma pontuacao (valor Q) para cada uma das 45 acoes do controle (9 direcoes x nenhum botao, A, B, X ou Y;
desde a v7, com uma cabeca para a direcao e outra para o botao) e o agente aperta a de maior pontuacao. No treino, com chance epsilon, aperta uma acao ao acaso (explorar); epsilon
comeca em 1 (so acaso) e cai ate 0,05.

As recompensas ficam em RECOMPENSA, logo abaixo (separadas das do run.py, para ajustar so o DQN).

Uso (python = D:\\snesAgent\\rl\\.venv\\Scripts\\python.exe):
  python run_dqn.py                      joga uma partida com a rede salva (ou nova), sem tela
  python run_dqn.py --tela               idem, com janela em tempo real
  python run_dqn.py --tela --minutos 6   partida de 6 minutos (de 1 a 6; so para jogar, o treino usa 1)
  python run_dqn.py --treinar 100        treina por 100 partidas (salva em rl/runs/dqn/rede.pt ao fim de cada uma)
  python run_dqn.py --treinar 100 --tela treina mostrando a tela (o mais rapido possivel)
"""

import argparse
import collections
import itertools
import time
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snesrl.envs import ISSEnv, RewardConfig  # noqa: E402
from snesrl.run import DECISIONS_PER_S, SCALE, preparar_obs  # noqa: E402

# Acoes (v7): [direcao, botao] -> 9 * 5 = 45. direcao 0 = nenhuma, 1..8 = cima, cima-direita, ... no sentido horario;
# botao 0 = nenhum, 1..4 = A, B, X, Y (um botao por vez, como no PPO e nas partidas do Max). Indice = direcao * 5 + botao.
# Ate a v6 eram as 144 combinacoes [direcao, A, B, X, Y], com uma saida da rede para cada uma.
DIRECOES, BOTOES = 9, 5
ACOES = np.array(list(itertools.product(range(DIRECOES), range(BOTOES))), dtype=np.int64)
DISPOSITIVO = torch.device("cuda" if torch.cuda.is_available() else "cpu")   # GPU se houver (RunPod)

# Todas as recompensas do ambiente, com os valores padrao de RewardConfig (snesrl/envs/iss_env.py).
# Positivo = premio, e os campos *_against / loss_* sao punicoes (o ambiente ja subtrai: coloque o valor positivo).
# "Por decisao" soma ~900 vezes numa partida de 1 minuto.
RECOMPENSA = RewardConfig(
    # --- placar ---
    goal=10.0,                  # gol do Brasil
    goal_against=20.0,           # gol da Argentina (punicao); v16: 5 -> 12; v18: 12 -> 20, contra a troca de gols que sobrou na v17 (empates 1-1, 2-2 com gol devolvido)
    own_goal=30.0,               # v17: gol contra do Brasil vale -30 (substitui goal_against nesse caso), contra a troca de gols ciclica da v16
    win=10.0,                   # vitoria: +10 na ultima decisao da partida
    draw=-5.0,                  # empate: SOMADO como esta (negativo = punicao): -5 na ultima decisao
    loss=10.0,                  # derrota: SUBTRAIDO (positivo = punicao): -10 na ultima decisao. Com win, draw ou loss != 0 o fim vira `terminated`
    # --- finalizacoes ---
    shot_on_target=1.0,         # finalizacao no gol (trave/linha ou defesa do goleiro); gol nao soma isto
    shot_against=0.0,           # finalizacao da Argentina (punicao)
    shot_hold=None,             # chute do Brasil que o goleiro segura (None = usa shot_on_target)
    shot_parry=None,            # goleiro espalma e a bola fica em jogo (None = shot_on_target)
    shot_corner=None,           # goleiro espalma para escanteio (None = shot_on_target; o escanteio ainda paga `corner`)
    shot_post=None,             # bola na linha/trave dentro da boca do gol, sem entrar (None = shot_on_target)
    shot_box_bonus=3.0,         # v23: +3 na finalizacao (chute no gol, defesa, trave ou gol) que sai de dentro da area adversaria
    # --- escala geral ---
    reward_scale=1.0,           # a recompensa de cada decisao sai multiplicada por isto
    # --- bola parada, faltas, cartoes ---
    corner=0.1,                 # ganhar escanteio
    corner_against=0.1,          # ceder escanteio (punicao)
    card=0.1,                   # cartao para a Argentina
    card_against=0.1,            # cartao (qualquer cor) para o Brasil (punicao)
    red_card=0.2,                # cartao vermelho para o Brasil (punicao). Ainda sem detector
    foul=0.1,                   # sofrer falta (impedimento conta como falta)
    foul_against=0.1,            # cometer falta (punicao)
    throw_in=0.1,               # ganhar lateral
    throw_in_against=0.1,        # ceder lateral (punicao)
    # --- posse e avanco ---
    possession_bra=0.0,        # por decisao com a bola com o Brasil (bola andando; goleiro nao conta); v22: 0,01 -> 0, posse deixa de pagar (a rede enrolava com a bola atras e no campo do adversario)
    possession_arg=0.01,          # por decisao com a bola com a Argentina (punicao)
    half_step=0.0,              # por decisao com a bola com o Brasil no campo adversario
    ball_progress=3.0,          # avanco da bola com o Brasil, por campo inteiro; v20: 0,1 -> 2,0; v21: 2,0 -> 3,0 com progress_power 2
    progress_record=True,       # True: so paga o que passa do ponto mais avancado da posse; False: recuo desconta
    progress_power=2.0,         # v21: avanco quadratico: nossa area ao meio +0,75, meio a entrada da area +1,4, area ao gol +0,8 (total 3)
    progress_against=0.1,        # avanco da bola com a Argentina (punicao; so com progress_record=False)
    # --- roubadas e perdas de bola ---
    steal=0.2,                  # tomar a bola do adversario (inclui o goleiro pegar a bola)
    steal_against=0.2,           # perder a bola para o adversario (punicao)
    steal_active=1.0,           # roubada pelo jogador controlado (substitui `steal`, que fica para as sem merito); v19: 0 -> 1, para pressionar e tomar a bola
    chase_ball=0.0,            # jogador controlado correndo rumo a bola quando o Brasil nao a tem. Era 10 ate a partida
                               # 4024 da v7: pagava +7 por partida e virou o objetivo da rede; desde a v8, desligado
                               # (ir na bola vale pela roubada, posse e gol; a imitacao das demos ensina a perseguir)
    chase_step_max=16.0,
    checkpoint=1.0,             # v10 (partida ~5400): faixas do campo adversario como no Google Research Football: 10
                                # faixas do meio ao gol, +1 na 1a posse do Brasil em cada uma por partida (total 10 =
                                # um gol); gol paga as que faltam
    ball_potential=0.0,         # desligado desde a partida ~5080 (a v9 piorou a avaliacao); era 3. v9: potencial da posicao da bola com o Brasil (0 = nosso gol, 1 = gol deles): levar a bola
                                # de um gol ao outro vale +3 na hora (o gol vale +10); recuar ou perder a bola devolve.
    potential_gamma=0.997,      # tem de ser igual a GAMMA (conferido abaixo)       # no maximo 16 px por passo (corrida normal ~14); desde a partida ~2790 da v7
    loss_dribble=1.0,           # perder a bola driblando ou em passe interceptado (punicao); v19: 0 -> 1, trava o laco perder e roubar de volta (-0,2 -1 +1 = -0,2)
    loss_out=1.0,               # Brasil por a bola para fora sem chutar (punicao); v24: 0 -> 1, igual a perder no drible
    loss_out_attack_only=False, # loss_out so vale com a bola saindo no campo de ataque
    # --- passes ---
    pass_ok=0.1,                # passe certo (bola sai de um jogador e chega num companheiro)
    pass_cap=0,                 # pass_ok so nos primeiros N passes de cada posse (0 = sempre)
    pass_against=None,          # passe certo do adversario (punicao; None = igual a pass_ok)
    line_break=0.0,             # por adversario tirado da jogada num passe certo do Brasil
    pass_free=0.0,              # passe de um jogador pressionado para um companheiro livre
    # --- criterios (distancias em unidades do campo; nao sao premios) ---
    press_radius=48.0,          # adversario a menos disto da bola = dono pressionado
    free_radius=96.0,           # nenhum adversario a menos disto = companheiro livre
    pass_min_dist=48.0,         # passe mais curto que isso nao conta
    save_min_speed=10.0,        # defesa: velocidade minima da bola rumo ao gol (em x, por decisao)
    save_margin=16.0,           # defesa: a reta da bola pode passar ate isto fora da trave
    save_max_dist=600.0,        # defesa: a bola tem de ter saido a ate isto da linha de fundo (em x)
    # --- anti-cera (nao e recompensa: o ambiente aperta o botao no lugar do agente; 0 desliga) ---
    keeper_hold_steps=45,      # tiro de meta / goleiro com a bola por mais de 3 s (45): chutao forcado (frente + A)
    still_hold_steps=45,       # falta, saida de bola (bola parada com jogador de linha) por mais de 3 s: passe forcado (frente + B)
    throw_hold_steps=45,       # lateral nas maos do cobrador por mais de 3 s: cobranca forcada (frente + B)
)

# --- treino DQN ---
MODELO_PADRAO = Path(__file__).resolve().parents[1] / "runs" / "dqn" / "rede.pt"
REPETIR = 4                 # cada acao do agente fica apertada por 4 passos do ambiente (4 quadros cada) = 16 quadros
                            # = ~0,27 s (v3, pedido do Max: 0,25 s; ate a v2.3 eram 4 quadros = 0,07 s).
                            # Uma "decisao" abaixo = 1 acao do agente (225 por partida)
RAM = 58                    # tamanho do vetor lido da RAM (obs_type="pixels+ram"; ver _ram_features em iss_env.py)
TELAS = 6                   # telas empilhadas por decisao (as 6 ultimas telas do ambiente, ~0,4 s): mostra o movimento
MEMORIA = 100_000           # telas guardadas no replay, uma por passo do ambiente (84x84x3 = 21 KB -> ~2,1 GB;
                            # ~110 partidas, ~25.000 decisoes; a pilha e montada ao sortear). Ate a partida ~3920
                            # eram 20.000 (~22 partidas): um gol do agente saia da memoria antes do proximo
INICIO_TREINO = 1_000       # decisoes na memoria antes da primeira atualizacao (~4,5 partidas)
LOTE = 32                   # decisoes sorteadas da memoria por atualizacao (64 na v10, partidas 5439-5560: dobrava o tempo da partida)
# --- partidas jogadas pelo Max (v6): entram no treino junto com as do agente ---
PASTA_DEMOS = Path(__file__).resolve().parents[1] / "demos_dqn_v10"   # geradas por scripts/demos_para_dqn.py com a
                                                                     # recompensa da v9 (com potencial da bola); v8: demos_dqn_v8; ate a v7, demos_dqn
MAX_DEMOS = 40              # partidas carregadas (901 telas cada, ~19 MB -> ~760 MB); 0 = treina sem demos
LOTE_DEMOS = 8              # das LOTE decisoes de cada atualizacao, quantas vem das demos (as outras, do agente)
# --- imitacao das demos (v8, DQfD): nas decisoes do Max, a acao dele tem de valer MARGEM a mais que as outras ---
MARGEM = 0.8                # folga exigida, separada na direcao e no botao (cabecas da rede)
PESO_IMITACAO = 1.0         # peso da perda de margem somada a perda do Q; 0 desliga a imitacao
# --- replay prioritario (v9, PER): decisoes com erro grande (gol, vitoria, lance inesperado) sao sorteadas mais vezes ---
PRIORITARIO = False         # desligado desde a partida ~5080 (a v9 piorou a avaliacao fixa de 2-3 para 0-15)
PER_ALFA = 0.6              # 0 = sorteio uniforme; 1 = proporcional ao erro
PER_BETA = 0.6              # correcao do vies do sorteio (peso de importancia); 1 = correcao total
PER_EPS = 0.01              # prioridade minima (nenhuma decisao fica sem chance)
PER_EPS_DEMOS = 0.1         # bonus de prioridade das decisoes do Max (DQfD)
EMA_DECAIMENTO = 0.9998     # media movel dos pesos (Polyak): ema = d*ema + (1-d)*rede a cada atualizacao (~5000 = ~22 partidas;
                            # atualizacoes de memoria). A rede de treino muda a acao escolhida em ~10% das situacoes a
                            # cada atualizacao (policy churn, Schaul 2022); a media e a que vai para a avaliacao e a melhor
AVALIAR_CADA = 100          # a cada N partidas de treino, avaliacao fixa (20 sementes, epsilon 0); 0 = desliga
VOLTAR_SE_PIOR = 0          # 0 = nunca volta (desde a partida ~5560). Era 8: com a avaliacao de 20 sementes a 'melhor' (8-10) era sorte;
                            # nos 60 comecos todas as redes ficam entre -20 e -34 de saldo, e voltar travava o aprendizado
PRE_TREINO = 5_000          # atualizacoes so com as demos antes de jogar, feitas uma vez (marcado no checkpoint)
TREINAR_A_CADA = 1          # uma atualizacao por decisao (225 por partida, como na v2)
ATUALIZAR_ALVO_A_CADA = 1_000   # decisoes entre as copias da rede para a rede alvo (~4,5 partidas)
GAMMA = 0.997               # desconto por passo do ambiente (1/15 s): horizonte ~333 passos (~22 s). Era 0,99 (~7 s)
                            # ate a partida ~4180 da v8: o gol so pesava nos ultimos segundos antes dele
assert abs(RECOMPENSA.potential_gamma - GAMMA) < 1e-9, "potential_gamma tem de ser igual a GAMMA"
DOUBLE_DQN = True           # desde a partida 151 da v2 (ver ANNOITATIONS_DQN.md)
N_PASSOS = 3                # n-step: o alvo soma as recompensas reais das proximas 3 decisoes (~0,8 s) e so depois usa
                            # (6 desde a partida ~4930 da v9, para o valor do gol voltar mais rapido; era 3)
                            # a estimativa da rede. Era 10 (~2,7 s) da v4 a v6: nesse prazo o resultado dependia quase
                            # so da situacao e o efeito da acao tomada agora se perdia. 1 = DQN de um passo
ADVERSARIOS = ("argentina",)  # v27: joga contra a CPU no nivel NIVEL (estados states/lvl<N>/argentina)
NIVEL = 5                   # v27: nivel da CPU, 1 a 5. Ate a v26 era o nivel 1 (ISSEnv sem opponents)
TAXA_APRENDIZADO = 2.5e-6 # v26: 5e-6 -> 2,5e-6, recomecando da rede 115500 (103-11). v25: 1e-5 -> 5e-6, recomecando da rede 104500 (74-22). v14 (partida 13300): 1e-5 a partir da rede da 11700; era 3e-5 (v8b a v13) e 1e-4 ate a 5248
# Epsilon fixo: 0,3 por pedido do Max (desde a partida 282 da v2) ate a ~905 da v7; 0,05 desde entao. So mudar quando ele mandar
EPSILON_INICIO, EPSILON_FIM = 0.05, 0.05   # fixo; 0,3 ate a partida ~905 (2026-12-05), 0,05 a pedido do Max
EPSILON_DECISOES = 45_000   # decisoes ate epsilon chegar ao fim (~50 partidas)
EPSILON_JOGAR = 0.0         # sem treino: sempre a acao de maior pontuacao

# --- pontuacao inicial de cada acao (so vale para rede nova; rede carregada de arquivo ignora) ---
# Pontuacao inicial de uma acao = BASE + a da direcao + a de cada botao apertado.
# Alto = otimista: acao ainda nao tentada parece boa e o agente vai testar. As recompensas sao da ordem de
# gol +10, gol levado -5, avanco ate +1: valores bem acima disso fazem a rede demorar a "esquecer" o otimismo
# (com 100, em 100 partidas so caiu para ~80; ver ANNOITATIONS_DQN.md).
PONTUACAO_INICIAL_BASE = 10.0
PONTUACAO_INICIAL_DIRECAO = {
    "nada": 0.0,
    "cima": 0.0,
    "cima-direita": 0.0,
    "direita": 0.0,
    "baixo-direita": 0.0,
    "baixo": 0.0,
    "baixo-esquerda": 0.0,
    "esquerda": 0.0,
    "cima-esquerda": 0.0,
}
PONTUACAO_INICIAL_BOTAO = {   # somado quando o botao e o apertado ("nenhum botao" = 0)
    "A": 0.0,   # lancamento alto
    "B": 0.0,   # passe
    "X": 0.0,   # chute
    "Y": 0.0,   # correr
}


class RedeDueling(nn.Module):
    """CNN de 3 camadas -> 3 camadas densas -> pontuacao de cada acao.
      valor      V(estado):           quanto a situacao vale, seja qual for a acao (1 numero)
      vantagens  Ad(estado, direcao): quanto cada direcao e melhor ou pior que as outras (9 numeros)
                 Ab(estado, botao):   idem para cada botao (5 numeros)
      Q(estado, direcao, botao) = V + (Ad - media) + (Ab - media)
    Cabecas separadas de direcao e botao desde a v7. Ate a v6 havia uma saida por combinacao (144): cada uma so era
    treinada quando aquela combinacao era a escolhida (~0,5 vez por partida) e a rede acabou com uma preferencia fixa
    por acao, igual em toda situacao (88% da preferencia nao dependia do estado; ver ANNOITATIONS_DQN.md). Agora toda
    decisao treina a escolha da direcao e a do botao.
    Entradas (desde a v5):
      x:   as TELAS ultimas telas empilhadas, (N, 3 * TELAS, 84, 84) de 0 a 1 (use preparar_pilha())
      ram: dados lidos da memoria do jogo, (N, RAM) (use preparar_ram()): bola (posicao, altura, velocidade), os 22
           jogadores, lado de cada time, posse, jogador controlado, bola em jogo e relogio. Passa por uma camada propria
           e entra nas densas junto com a saida da CNN.
    Saida: (N, 45), na ordem de ACOES (indice = direcao * 5 + botao). Como Q e uma soma, a melhor acao e a melhor
    direcao junto com o melhor botao."""

    def __init__(self, altura: int = 84, largura: int = 84, canais: int = 3 * TELAS, ram: int = RAM):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(canais, 32, kernel_size=8, stride=4), nn.ReLU(),   # 84x84 -> 20x20
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),       # 20x20 -> 9x9
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),       # 9x9   -> 7x7
            nn.Flatten(),
        )
        with torch.no_grad():
            n_flat = self.cnn(torch.zeros(1, canais, altura, largura)).shape[1]
        self.ram = nn.Sequential(nn.Linear(ram, 128), nn.ReLU())
        self.densas = nn.Sequential(
            nn.Linear(n_flat + 128, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(),
        )
        self.valor = nn.Linear(256, 1)                       # 3a camada densa, cabeca do valor
        self.vantagem_direcao = nn.Linear(256, DIRECOES)     # 3a camada densa, cabeca da direcao
        self.vantagem_botao = nn.Linear(256, BOTOES)         # 3a camada densa, cabeca do botao
        # pontuacao inicial: BASE no valor; o que cada direcao e cada botao tem a mais (tabelas) nas vantagens
        with torch.no_grad():
            self.valor.bias.fill_(PONTUACAO_INICIAL_BASE)
            self.vantagem_direcao.bias.copy_(torch.tensor(list(PONTUACAO_INICIAL_DIRECAO.values())))
            self.vantagem_botao.bias.copy_(torch.tensor([0.0] + list(PONTUACAO_INICIAL_BOTAO.values())))

    def forward(self, x: torch.Tensor, ram: torch.Tensor) -> torch.Tensor:
        f = self.densas(torch.cat([self.cnn(x), self.ram(ram)], dim=1))
        ad, ab = self.vantagem_direcao(f), self.vantagem_botao(f)
        ad, ab = ad - ad.mean(1, keepdim=True), ab - ab.mean(1, keepdim=True)
        return (self.valor(f).unsqueeze(2) + ad.unsqueeze(2) + ab.unsqueeze(1)).flatten(1)   # (N, 9, 5) -> (N, 45)


def build_NN(altura: int = 84, largura: int = 84, canais: int = 3 * TELAS) -> RedeDueling:
    """Rede do DQN (valor + vantagem da direcao + vantagem do botao): uma pontuacao (valor Q) por acao."""
    return RedeDueling(altura, largura, canais).to(DISPOSITIVO)


def preparar_ram(ram) -> torch.Tensor:
    """Vetor da RAM (RAM,) ou um lote (N, RAM) -> tensor float (N, RAM)."""
    t = torch.tensor(np.array(ram), dtype=torch.float32, device=DISPOSITIVO)
    return t.unsqueeze(0) if t.ndim == 1 else t


def preparar_pilha(pilha) -> torch.Tensor:
    """Pilha de telas (TELAS, 84, 84, 3) uint8, ou um lote (N, TELAS, 84, 84, 3) -> (N, 3 * TELAS, 84, 84) de 0 a 1.
    Canais: as 3 cores da tela mais antiga, depois as da seguinte... ate a atual."""
    t = torch.tensor(np.array(pilha), device=DISPOSITIVO).float() / 255.0
    if t.ndim == 4:
        t = t.unsqueeze(0)
    n, k, h, w, c = t.shape
    return t.permute(0, 1, 4, 2, 3).reshape(n, k * c, h, w)


class Memoria:
    """Replay: guarda as ultimas telas (uma por passo do ambiente) e as decisoes do agente num buffer circular.

    Cada tela e guardada uma vez so; a pilha de TELAS e montada na hora de sortear, com as telas anteriores da mesma
    partida (no comeco da partida, repete a primeira). Uma decisao fica na posicao da tela em que foi tomada, com a
    acao, a recompensa do segundo inteiro (soma descontada dos passos), o desconto para a tela seguinte (GAMMA ** passos)
    e quantos passos ate a tela seguinte (`salto`, REPETIR, ou menos se a partida acabou antes). As telas do meio da acao
    ficam com `valida=False` (nao sao inicio de decisao)."""

    def __init__(self, capacidade: int, forma=(84, 84, 3)):
        self.n = capacidade
        self.telas = np.zeros((capacidade, *forma), dtype=np.uint8)
        self.rams = np.zeros((capacidade, RAM), dtype=np.float32)   # vetor da RAM de cada tela (so o da tela atual e usado)
        self.passos = np.zeros(capacidade, dtype=np.int64)   # numero do passo do ambiente na partida (0 = primeira tela)
        self.acoes = np.zeros(capacidade, dtype=np.int64)
        self.recompensas = np.zeros(capacidade, dtype=np.float32)
        self.descontos = np.zeros(capacidade, dtype=np.float32)
        self.fins = np.zeros(capacidade, dtype=np.float32)
        self.saltos = np.zeros(capacidade, dtype=np.int64)
        self.validas = np.zeros(capacidade, dtype=bool)
        self.prioridades = np.zeros(capacidade, dtype=np.float64)   # PER: |erro| + eps, elevado a PER_ALFA ao sortear
        self.prio_max = 1.0
        self.eps = PER_EPS
        self.ultimos, self.pesos = None, None   # indices e pesos de importancia do ultimo sorteio (para o PER)
        self.pos = 0
        self.tamanho = 0
        self.decisoes = 0      # decisoes guardadas desde o inicio

    def guardar_tela(self, tela, ram, passo: int) -> int:
        """Guarda a tela de um passo do ambiente e devolve a posicao dela."""
        i = self.pos
        self.telas[i], self.rams[i], self.passos[i], self.validas[i] = tela, ram, passo, False
        self.pos = (i + 1) % self.n
        self.tamanho = min(self.tamanho + 1, self.n)
        self.validas[self.pos] = False   # a posicao seguinte vai ser sobrescrita: deixa de ser inicio de decisao
        return i

    def guardar_decisao(self, i: int, acao: int, recompensa: float, desconto: float, fim: bool, salto: int):
        """Fecha a decisao tomada na tela da posicao i, depois que a acao terminou (salto passos depois)."""
        self.acoes[i], self.recompensas[i], self.descontos[i] = acao, recompensa, desconto
        self.fins[i], self.saltos[i], self.validas[i] = fim, salto, True
        self.prioridades[i] = self.prio_max      # decisao nova: prioridade maxima (sorteada logo pelo menos uma vez)
        self.decisoes += 1

    def _pilhas(self, idx: np.ndarray) -> np.ndarray:
        volta = np.minimum(np.arange(TELAS - 1, -1, -1)[None, :], self.passos[idx][:, None])   # nao passa do inicio
        return self.telas[(idx[:, None] - volta) % self.n]                                     # (k, TELAS, 84, 84, 3)

    def sortear(self, k: int, uniforme: bool = False):
        candidatas = np.flatnonzero(self.validas[:self.tamanho])
        idade = (self.pos - 1 - candidatas) % self.n    # 0 = a tela mais nova
        ok = (idade >= self.saltos[candidatas]) & (idade <= self.n - TELAS - 1)   # tela seguinte ja guardada; pilha inteira
        candidatas = candidatas[ok]
        if PRIORITARIO and not uniforme:
            pr = self.prioridades[candidatas] ** PER_ALFA
            prob = pr / pr.sum()
            sel = np.random.choice(len(candidatas), k, p=prob)
            i = candidatas[sel]
            w = (len(candidatas) * prob[sel]) ** -PER_BETA
            self.pesos = torch.as_tensor(w / w.max(), dtype=torch.float32, device=DISPOSITIVO)
        else:
            i = np.random.choice(candidatas, k)
            self.pesos = torch.ones(k, device=DISPOSITIVO)
        self.ultimos = i
        recompensa, desconto, fim, j = self._n_passos(i)
        return (preparar_pilha(self._pilhas(i)), preparar_ram(self.rams[i]), torch.as_tensor(self.acoes[i], device=DISPOSITIVO),
                torch.as_tensor(recompensa, device=DISPOSITIVO), torch.as_tensor(desconto, device=DISPOSITIVO),
                torch.as_tensor(fim, device=DISPOSITIVO),
                preparar_pilha(self._pilhas(j)), preparar_ram(self.rams[j]))

    def atualizar_prioridades(self, idx: np.ndarray, erros: np.ndarray):
        pr = np.abs(erros) + self.eps
        self.prioridades[idx] = pr
        self.prio_max = max(self.prio_max, float(pr.max()))

    def _n_passos(self, i: np.ndarray):
        """n-step: a partir da decisao i, soma as recompensas das proximas N_PASSOS decisoes (com desconto), parando no
        fim da partida ou numa decisao ainda nao fechada. Devolve (recompensa, desconto ate a tela final, fim, tela final),
        e o alvo fica recompensa + desconto * (1 - fim) * Q(tela final)."""
        k = len(i)
        atual = i.copy()
        recompensa = np.zeros(k, dtype=np.float32)
        desconto = np.ones(k, dtype=np.float32)
        fim = np.zeros(k, dtype=np.float32)
        final = i.copy()
        ativa = np.ones(k, dtype=bool)
        for _ in range(N_PASSOS):
            a = np.flatnonzero(ativa)
            c = atual[a]
            recompensa[a] += desconto[a] * self.recompensas[c]
            desconto[a] *= self.descontos[c]
            fim[a] = self.fins[c]
            prox = (c + self.saltos[c]) % self.n
            final[a] = prox
            continua = (self.fins[c] == 0) & self.validas[prox]   # a tela seguinte e uma decisao ja fechada
            atual[a] = prox
            ativa[a] = continua
            if not ativa.any():
                break
        return recompensa, desconto, fim, final


def carregar_demos(pasta: Path = PASTA_DEMOS, maximo: int = MAX_DEMOS):
    """Memoria fixa com as partidas do Max (nunca sobrescrita). Cada passo do ambiente e uma decisao (salto 1), porque
    ele muda de botao a cada passo; as do agente duram REPETIR passos, e a Memoria ja aceita os dois.

    Escolha das `maximo` partidas: primeiro as contra a Argentina no nivel 1 (o mesmo jogo do treino), depois as de mais
    gols do Brasil e maior recompensa. Devolve None se nao houver demos."""
    arquivos = sorted(Path(pasta).glob("*.npz")) if maximo else []
    if not arquivos:
        return None
    def nota(f):
        d = np.load(f)
        return (str(d["adversario"]) == "argentina" and int(d["nivel"]) == 1, int(d["placar"][0]), float(d["total"]))
    arquivos = sorted(arquivos, key=nota, reverse=True)[:maximo]
    dados = [np.load(f) for f in arquivos]
    demos = Memoria(sum(len(d["telas"]) for d in dados) + TELAS + 2)
    demos.eps = PER_EPS + PER_EPS_DEMOS
    for d in dados:
        telas, rams, recs = d["telas"], d["rams"], d["recompensas"]
        # os arquivos guardam o indice na lista antiga de 144 combinacoes (direcao * 16 + A*8 + B*4 + X*2 + Y);
        # o Max aperta um botao por vez, entao vira [direcao, botao] sem perda
        antigas = d["acoes"]
        acoes = (antigas // 16) * BOTOES + np.array([{0: 0, 8: 1, 4: 2, 2: 3, 1: 4}[int(b)] for b in antigas % 16])
        for t in range(len(acoes)):
            i = demos.guardar_tela(telas[t], rams[t], t)
            demos.guardar_decisao(i, int(acoes[t]), float(recs[t]), GAMMA, bool(d["fim"]) and t == len(acoes) - 1, 1)
        demos.guardar_tela(telas[len(acoes)], rams[len(acoes)], len(acoes))    # tela final: a "seguinte" da ultima
    print(f"demos: {len(dados)} partidas do Max, {demos.decisoes} decisoes ({LOTE_DEMOS} de cada {LOTE} do lote)")
    return demos


@torch.no_grad()
def medir_ligacao(rede, memoria: Memoria, k: int = 256) -> tuple[float, int]:
    """A escolha da acao depende da situacao? Em k situacoes sorteadas do replay, separa a preferencia entre acoes
    (Q menos a media do estado) em duas partes: a fixa (media de cada acao, igual em toda situacao) e a que muda com
    a situacao. Devolve (fracao fixa, de 0 a 1; quantas acoes diferentes sao a melhor em alguma das k situacoes).
    Fracao perto de 1 e 1 acao so = a rede escolhe sempre o mesmo, seja qual for a situacao (v6: 0,88 e 1 acao)."""
    telas, rams = memoria.sortear(k, uniforme=True)[:2]
    q = rede(telas, rams)
    pref = q - q.mean(1, keepdim=True)
    fixa = pref.mean(0, keepdim=True)
    v_fixa, v_estado = (fixa ** 2).mean().item(), ((pref - fixa) ** 2).mean().item()
    return v_fixa / max(v_fixa + v_estado, 1e-12), int(q.argmax(1).unique().numel())


def atualizar_dqn(rede, alvo, otimizador, memoria: Memoria, demos: Memoria | None = None, so_demos: bool = False) -> float:
    """Pontuacao da acao tomada -> recompensas das proximas N_PASSOS decisoes + desconto * pontuacao da melhor acao
    da tela depois delas (n-step).

    DOUBLE_DQN: a rede escolhe a melhor acao seguinte e a rede alvo da a nota dela. No DQN simples a rede alvo faz as
    duas coisas, e o maximo entre 144 notas com ruido sai sempre alto demais (o Q para de cair; ver ANNOITATIONS_DQN.md)."""
    if so_demos:    # pre-treino: o lote inteiro vem das demos (memoria = demos)
        lote, n_demos = memoria.sortear(LOTE), LOTE
        fontes, pesos = [(memoria, slice(0, LOTE))], memoria.pesos
    elif demos is None:
        lote, n_demos = memoria.sortear(LOTE), 0
        fontes, pesos = [(memoria, slice(0, LOTE))], memoria.pesos
    else:           # parte do lote vem das partidas do Max (v6)
        a, b = memoria.sortear(LOTE - LOTE_DEMOS), demos.sortear(LOTE_DEMOS)
        lote = [torch.cat(par) for par in zip(a, b)]
        n_demos = LOTE_DEMOS
        fontes = [(memoria, slice(0, LOTE - LOTE_DEMOS)), (demos, slice(LOTE - LOTE_DEMOS, LOTE))]
        pesos = torch.cat([memoria.pesos, demos.pesos])
    telas, rams, acoes, recompensas, descontos, fins, seguintes, rams_seguintes = lote
    q_todas = rede(telas, rams)
    q = q_todas.gather(1, acoes.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        q_alvo = alvo(seguintes, rams_seguintes)
        if DOUBLE_DQN:
            melhor = rede(seguintes, rams_seguintes).argmax(1, keepdim=True)
            q_seguinte = q_alvo.gather(1, melhor).squeeze(1)
        else:
            q_seguinte = q_alvo.max(1).values
        objetivo = recompensas + descontos * (1.0 - fins) * q_seguinte
    # Huber (erro grande nao explode o gradiente), ponderada pelos pesos de importancia do PER
    perda = (pesos * nn.functional.smooth_l1_loss(q, objetivo, reduction="none")).mean()
    erros = (objetivo - q).detach().cpu().numpy()
    for fonte, parte in fontes:
        fonte.atualizar_prioridades(fonte.ultimos, erros[parte])
    if n_demos and PESO_IMITACAO:   # as decisoes do Max ficam no fim do lote
        perda = perda + PESO_IMITACAO * perda_margem(q_todas[-n_demos:], acoes[-n_demos:])
    otimizador.zero_grad()
    perda.backward()
    nn.utils.clip_grad_norm_(rede.parameters(), 10.0)
    otimizador.step()
    return perda.item()


def perda_margem(q_todas: torch.Tensor, acoes: torch.Tensor) -> torch.Tensor:
    """Imitacao (DQfD): max_a [Q(s,a) + folga(a)] - Q(s, acao do Max), com folga = MARGEM nas acoes diferentes da dele.
    Feita em separado na direcao (com o botao dele) e no botao (com a direcao dele), como as duas cabecas da rede.
    Zero quando a direcao e o botao do Max ja valem MARGEM a mais que os outros; senao, empurra os dele para cima."""
    n = len(acoes)
    qd = q_todas.view(n, DIRECOES, BOTOES)
    d, b = acoes // BOTOES, acoes % BOTOES
    linhas = torch.arange(n, device=q_todas.device)
    q_dir = qd[linhas, :, b]                                                      # (n, 9)
    q_bot = qd[linhas, d, :]                                                      # (n, 5)
    folga_dir = MARGEM * (1.0 - nn.functional.one_hot(d, DIRECOES).float())
    folga_bot = MARGEM * (1.0 - nn.functional.one_hot(b, BOTOES).float())
    m_dir = (q_dir + folga_dir).max(1).values - q_dir.gather(1, d[:, None]).squeeze(1)
    m_bot = (q_bot + folga_bot).max(1).values - q_bot.gather(1, b[:, None]).squeeze(1)
    return (m_dir + m_bot).mean()


@torch.no_grad()
def avaliar_fixo(rede, env) -> dict:
    """Avaliacao fixa com epsilon 0 em TODOS os comecos possiveis da partida: os 2 pontapes iniciais x 1 a 30 quadros
    parados (noop 0 e 1 dao o mesmo comeco) = 60 partidas. Ate a partida 5500 eram 20 sementes (900000..), que
    repetiam comecos e davam uma amostra pequena: o melhor checkpoint escolhido assim saia com sorte (8-10)."""
    gf = gc = ch = vit = emp = der = 0; posse = []
    for estado in env.start_states:
        for noops in range(1, env.noop_max + 1):
            o, info = env.reset(seed=0, options={"state": estado, "noops": noops}); obs, ram = o["pixels"], o["ram"]
            pilha = collections.deque([obs] * TELAS, maxlen=TELAS); done = False; resta = 0
            while not done:
                if resta == 0:
                    with torch.no_grad():
                        k = int(rede(preparar_pilha(pilha), preparar_ram(ram))[0].argmax())
                    resta = REPETIR
                o, r, te, tr, info = env.step(ACOES[k]); done = te or tr; resta -= 1
                obs, ram = o["pixels"], o["ram"]; pilha.append(obs)
            a, b = info["score"]; gf += a; gc += b; ch += info["event_counts"].get("chute_bra", 0)
            posse.append(info["possession_bra"]); vit += a > b; emp += a == b; der += a < b
    return {"gf": gf, "gc": gc, "v": vit, "e": emp, "d": der, "posse": float(np.mean(posse)), "chutes": ch, "n": len(posse)}


def nota_avaliacao(av: dict) -> tuple:
    """Ordem das avaliacoes: saldo de gols, depois gols feitos, depois chutes."""
    return (av["gf"] - av["gc"], av["gf"], av["chutes"])


def medir_concordancia(rede, demos: Memoria, k: int = 1000) -> tuple[float, float]:
    """Em k decisoes sorteadas das demos: fracao em que a melhor acao da rede tem a mesma direcao e o mesmo botao
    que o Max apertou (direcao, botao)."""
    telas, rams, acoes = demos.sortear(k, uniforme=True)[:3]
    q = torch.cat([rede(telas[i:i + 250], rams[i:i + 250]) for i in range(0, k, 250)])
    melhor = q.argmax(1)
    return ((melhor // BOTOES) == (acoes // BOTOES)).float().mean().item(), ((melhor % BOTOES) == (acoes % BOTOES)).float().mean().item()


def pre_treinar(rede, alvo, otimizador, demos: Memoria, n: int = PRE_TREINO):
    """Atualizacoes so com decisoes das demos (perda do Q + margem), antes de jogar. A rede alvo e copiada a cada
    ATUALIZAR_ALVO_A_CADA, como no treino."""
    cd, cb = medir_concordancia(rede, demos)
    print(f"pre-treino com as demos: {n} atualizacoes | concordancia antes: direcao {cd:.0%} botao {cb:.0%}", flush=True)
    t0, perdas = time.perf_counter(), []
    for i in range(1, n + 1):
        perdas.append(atualizar_dqn(rede, alvo, otimizador, demos, None, so_demos=True))
        if i % ATUALIZAR_ALVO_A_CADA == 0:
            alvo.load_state_dict(rede.state_dict())
        if i % 1000 == 0 or i == n:
            cd, cb = medir_concordancia(rede, demos)
            print(f"  {i}: perda {np.mean(perdas):.4f} | concordancia direcao {cd:.0%} botao {cb:.0%} | {time.perf_counter() - t0:.0f}s", flush=True)
            perdas = []
    alvo.load_state_dict(rede.state_dict())


def epsilon_em(decisao: int) -> float:
    f = min(decisao / EPSILON_DECISOES, 1.0)
    return EPSILON_INICIO + f * (EPSILON_FIM - EPSILON_INICIO)


def desenhar_placar(screen, fonte, placar, resta_s: float):
    """Com --tela: placar (Brasil x Argentina) e tempo que falta da partida, numa faixa no alto da tela do jogo."""
    import pygame
    resta = max(int(np.ceil(resta_s)), 0)
    img = fonte.render(f"BRA {placar[0]} x {placar[1]} ARG    {resta // 60}:{resta % 60:02d}", True, (255, 255, 255))
    fundo = pygame.Surface((img.get_width() + 20, img.get_height() + 6), pygame.SRCALPHA)
    fundo.fill((0, 0, 0, 170))
    screen.blit(fundo, (8, 8))
    screen.blit(img, (18, 11))


def main():
    ap = argparse.ArgumentParser(description="ISS Deluxe com DQN: joga uma partida ou treina.")
    ap.add_argument("--tela", action="store_true", help="mostra a tela do jogo numa janela")
    ap.add_argument("--treinar", type=int, default=0, metavar="N",
                    help="treina por N partidas de 1 minuto; -1 = sem fim (ate Ctrl+C); 0 = so joga uma partida")
    ap.add_argument("--sem-rede", action="store_true",
                    help="com --tela: nao mostra o painel ao lado com as ativacoes da rede")
    ap.add_argument("--partidas", type=int, default=1, metavar="N",
                    help="sem --treinar: joga N partidas seguidas (sementes diferentes) em vez de uma")
    ap.add_argument("--modelo", default=str(MODELO_PADRAO),
                    help="checkpoint (rede, rede alvo, otimizador, contadores): carregado se existir e salvo ao fim "
                         "de cada partida de treino. Retomar continua o epsilon e a contagem de partidas")
    ap.add_argument("--minutos", type=float, default=1.0, metavar="M",
                    help="sem --treinar: duracao de cada partida em minutos de jogo (padrao 1, maximo 6). "
                         "O treino e a avaliacao seguem com 1 minuto")
    a = ap.parse_args()
    if not 0 < a.minutos <= 6:
        ap.error("--minutos tem de ser maior que 0 e no maximo 6")
    if a.treinar and a.minutos != 1.0:
        ap.error("--minutos so vale para jogar (sem --treinar): a rede treina e e avaliada em partidas de 1 minuto")
    segundos = 60.0 * a.minutos

    if a.tela:
        import pygame
        env = ISSEnv(obs_type="pixels+ram", render_mode="rgb_array", reward=RECOMPENSA, action_mode="single",
                     episode_seconds=segundos, opponents=ADVERSARIOS, level=NIVEL)
    else:
        env = ISSEnv(obs_type="pixels+ram", reward=RECOMPENSA, action_mode="single", episode_seconds=segundos,
                     opponents=ADVERSARIOS, level=NIVEL)

    rede, alvo, ema = build_NN(), build_NN(), build_NN()
    otimizador = torch.optim.Adam(rede.parameters(), lr=TAXA_APRENDIZADO)
    decisao, partida0 = 0, 0          # decisoes e partidas desde o inicio do treino (epsilon, rede alvo, sementes)
    pre_treino_feito = False
    melhor_aval = None                # melhor avaliacao fixa ate agora (ver avaliar_fixo); pesos em rede_melhor.pt
    modelo = Path(a.modelo)
    if modelo.exists():
        ck = torch.load(modelo, map_location=DISPOSITIVO)
        rede.load_state_dict(ck["rede"])
        alvo.load_state_dict(ck["alvo"])
        ema.load_state_dict(ck.get("ema", ck["rede"]))
        otimizador.load_state_dict(ck["otimizador"])
        for g in otimizador.param_groups:   # a taxa do codigo vale, nao a salva no checkpoint
            g["lr"] = TAXA_APRENDIZADO
        decisao, partida0 = ck["decisao"], ck["partida"]
        pre_treino_feito = ck.get("pre_treino_feito", False)
        melhor_aval = ck.get("melhor_aval")
        print(f"checkpoint carregado de {modelo}: {partida0} partidas, {decisao} decisoes, epsilon {epsilon_em(decisao):.2f}")
    else:
        alvo.load_state_dict(rede.state_dict())
        ema.load_state_dict(rede.state_dict())
        print("rede nova, sem treino")
    memoria = Memoria(MEMORIA) if a.treinar else None
    demos = carregar_demos() if a.treinar else None
    if demos is not None and PESO_IMITACAO and PRE_TREINO and not pre_treino_feito:
        pre_treinar(rede, alvo, otimizador, demos)
        pre_treino_feito = True

    if a.tela:
        pygame.init()
        env.reset(seed=0)
        h, w = env.render().shape[:2]
        painel = None
        if not a.sem_rede:
            from snesrl.painel_rede import PainelRede
            painel = PainelRede(rede, h * SCALE)      # ao lado do jogo: o que a rede ativa a cada decisao
        screen = pygame.display.set_mode((w * SCALE + (painel.largura if painel else 0), h * SCALE))
        pygame.display.set_caption("ISS Deluxe - DQN")
        clock = pygame.time.Clock()
        fonte_placar = pygame.font.SysFont("segoeui", 26, bold=True)

    n_partidas = max(a.partidas, 1) if a.treinar == 0 else (10**9 if a.treinar < 0 else a.treinar)
    fechou_janela = False
    for partida in range(partida0, partida0 + n_partidas):
        t0 = time.perf_counter()
        o, info = env.reset(seed=partida)
        obs, ram = o["pixels"], o["ram"]      # obs = tela 84x84x3; ram = vetor da memoria do jogo
        pilha = collections.deque([obs] * TELAS, maxlen=TELAS)
        total, steps, done = 0.0, 0, False
        perdas, q_max, escolhidas = [], [], collections.Counter()
        n_decisoes = 0
        resta = 0              # passos que ainda faltam da acao atual

        while not done:
            if resta == 0:     # nova decisao do agente
                with torch.no_grad():
                    q = rede(preparar_pilha(pilha), preparar_ram(ram))[0]
                q_max.append(q.max().item())
                eps = epsilon_em(decisao) if a.treinar else EPSILON_JOGAR
                sorteada = np.random.rand() < eps
                if sorteada:
                    k = np.random.randint(len(ACOES))
                else:
                    k = int(q.argmax().item())
                    escolhidas[k] += 1
                if a.tela and painel:
                    painel.atualizar(obs, ram, q.cpu().numpy(), k, BOTOES, sorteada)
                resta, n_decisoes = REPETIR, n_decisoes + 1
                soma, desconto, salto = 0.0, 1.0, 0
                inicio = memoria.guardar_tela(obs, ram, steps) if a.treinar else None
            elif a.treinar:
                memoria.guardar_tela(obs, ram, steps)

            obs_seguinte, reward, terminated, truncated, info = env.step(ACOES[k])
            total += reward
            done = terminated or truncated
            soma += desconto * float(reward)
            desconto *= GAMMA
            salto += 1
            resta -= 1
            steps += 1
            obs, ram = obs_seguinte["pixels"], obs_seguinte["ram"]
            pilha.append(obs)

            if a.treinar and (resta == 0 or done):      # acao terminou: fecha a decisao e treina
                memoria.guardar_decisao(inicio, k, soma, desconto, terminated, salto)
                decisao += 1
                if memoria.decisoes >= INICIO_TREINO and decisao % TREINAR_A_CADA == 0:
                    perdas.append(atualizar_dqn(rede, alvo, otimizador, memoria, demos))
                    with torch.no_grad():
                        for pe, pr in zip(ema.parameters(), rede.parameters()):
                            pe.mul_(EMA_DECAIMENTO).add_(pr, alpha=1 - EMA_DECAIMENTO)
                        for be, br in zip(ema.buffers(), rede.buffers()):
                            be.copy_(br)
                if decisao % ATUALIZAR_ALVO_A_CADA == 0:
                    alvo.load_state_dict(rede.state_dict())
                if done:
                    memoria.guardar_tela(obs, ram, steps)    # tela final: a "seguinte" da ultima decisao
                resta = 0

            if a.tela:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        done = fechou_janela = True
                surf = pygame.surfarray.make_surface(env.render().swapaxes(0, 1))
                screen.blit(pygame.transform.scale(surf, (w * SCALE, h * SCALE)), (0, 0))
                if painel:
                    screen.blit(painel.superficie, (w * SCALE, 0))
                desenhar_placar(screen, fonte_placar, info["score"], (env.episode_frames - info["frame"]) / 60)
                pygame.display.flip()
                if not a.treinar:
                    clock.tick(DECISIONS_PER_S)

        ev = info["event_counts"]
        forcados = sum(ev.get(f"forcado_{x}", 0) for x in ("goleiro", "lateral", "parado"))
        mais = escolhidas.most_common(1)
        linha = (f"partida {partida + 1}: placar {info['score'][0]}-{info['score'][1]}, recompensa {total:+.2f}"
                 f" | posse BRA {info['possession_bra']:.0%} ARG {info['possession_arg']:.0%}"
                 f" chutes {ev.get('chute_bra', 0)} forcados {forcados}"
                 f" | {n_decisoes} decisoes Q {np.mean(q_max):.2f} acoes {len(escolhidas)}"
                 + (f" (mais usada {'-'.join(map(str, ACOES[mais[0][0]]))} {mais[0][1] / max(sum(escolhidas.values()), 1):.0%})" if mais else ""))
        if a.treinar:
            linha += f" | epsilon {epsilon_em(decisao):.2f}"
            if perdas:
                linha += f" perda {np.mean(perdas):.4f}"
                fixa, melhores = medir_ligacao(rede, memoria)
                linha += f" | fixo {fixa:.0%} melhores {melhores}"     # ver medir_ligacao
            if demos is not None:
                cd, cb = medir_concordancia(rede, demos)
                linha += f" | imita dir {cd:.0%} bot {cb:.0%}"         # ver medir_concordancia
            modelo.parent.mkdir(parents=True, exist_ok=True)
            tmp = modelo.with_suffix(".tmp")
            torch.save({"rede": rede.state_dict(), "alvo": alvo.state_dict(), "otimizador": otimizador.state_dict(),
                        "decisao": decisao, "partida": partida + 1, "pre_treino_feito": pre_treino_feito,
                        "melhor_aval": melhor_aval, "ema": ema.state_dict()}, tmp)
            for tentativa in range(30):     # troca so depois de gravado: parar no meio nao estraga o checkpoint
                try:
                    tmp.replace(modelo)
                    break
                except PermissionError:     # no Windows, alguem lendo rede.pt (copia, --tela) impede a troca
                    time.sleep(1)           # espera e tenta de novo; se nao der, fica o checkpoint anterior
        linha += f" | {time.perf_counter() - t0:.0f}s"
        print(linha, flush=True)
        if a.treinar and AVALIAR_CADA and (partida + 1) % AVALIAR_CADA == 0:
            t1 = time.perf_counter()
            av = avaliar_fixo(ema, env)      # avalia a media movel dos pesos (ver EMA_DECAIMENTO)
            melhor_arq = modelo.with_name("rede_melhor.pt")
            texto = (f"avaliacao partida {partida + 1}: gols {av['gf']}-{av['gc']} | V/E/D {av['v']}/{av['e']}/{av['d']}"
                     f" | posse {av['posse']:.1%} | chutes {av['chutes']}")
            if melhor_aval is None or nota_avaliacao(av) > nota_avaliacao(melhor_aval):
                melhor_aval = av
                torch.save({"rede": ema.state_dict(), "alvo": alvo.state_dict(), "otimizador": otimizador.state_dict(),
                            "decisao": decisao, "partida": partida + 1, "pre_treino_feito": pre_treino_feito,
                            "melhor_aval": melhor_aval, "ema": ema.state_dict()}, melhor_arq)
                texto += " | nova melhor (rede_melhor.pt)"
            elif VOLTAR_SE_PIOR and (melhor_aval["gf"] - melhor_aval["gc"]) - (av["gf"] - av["gc"]) >= VOLTAR_SE_PIOR and melhor_arq.exists():
                ck_m = torch.load(melhor_arq, map_location=DISPOSITIVO, weights_only=False)
                rede.load_state_dict(ck_m["rede"]); alvo.load_state_dict(ck_m["rede"]); ema.load_state_dict(ck_m["rede"])
                texto += f" | voltou aos pesos da melhor ({melhor_aval['gf']}-{melhor_aval['gc']})"
            else:
                texto += f" | melhor segue {melhor_aval['gf']}-{melhor_aval['gc']}"
            print(texto + f" | {time.perf_counter() - t1:.0f}s", flush=True)
        if fechou_janela:
            break

    if a.tela:
        pygame.quit()
    env.close()


if __name__ == "__main__":
    main()
