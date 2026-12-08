"""ISS Deluxe (Brasil x Argentina, partidas de 1 minuto) com uma rede ator-critico treinada por A2C.

Uso (python = D:\\snesAgent\\rl\\.venv\\Scripts\\python.exe):
  python run.py                      joga uma partida com a rede salva (ou nova), sem tela
  python run.py --tela               idem, com janela em tempo real
  python run.py --treinar 50         treina por 50 partidas (salva em rl/runs/a2c/rede.pt ao fim de cada uma)
  python run.py --treinar 50 --tela  treina mostrando a tela (o mais rapido possivel, nao em tempo real)
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snesrl.envs import ISSEnv, RewardConfig  # noqa: E402

SCALE = 3              # tela do SNES (256x224) ampliada 3 vezes
DECISIONS_PER_S = 15   # 60 quadros/s / 4 quadros por decisao = tempo real

# --- treino A2C ---
MODELO_PADRAO = Path(__file__).resolve().parents[1] / "runs" / "a2c" / "rede.pt"
PASSOS_POR_ATUALIZACAO = 128   # decisoes jogadas antes de cada atualizacao da rede (~8,5 s de jogo)
GAMMA = 0.99                   # desconto: recompensa daqui a 100 decisoes vale ~37% da de agora
TAXA_APRENDIZADO = 2.5e-4
PESO_CRITICO = 0.5             # peso da perda do critico
PESO_ENTROPIA = 0.01           # premio por manter o ator variado (explorar)
MAX_GRAD = 0.5                 # limite do tamanho do gradiente (evita passos grandes demais)

# Todas as recompensas do ambiente, com os valores padrao de RewardConfig (snesrl/envs/iss_env.py).
# Positivo = premio, e os campos *_against / loss_* sao punicoes (o ambiente ja subtrai: coloque o valor positivo).
# "Por decisao" soma ~900 vezes numa partida de 1 minuto.
RECOMPENSA = RewardConfig(
    # --- placar ---
    goal=10.0,                  # gol do Brasil
    goal_against=5.0,           # gol da Argentina (punicao)
    win=0.0,                    # vitoria: premio na ultima decisao da partida
    draw=0.0,                   # empate: premio na ultima decisao da partida
    loss=0.0,                   # derrota: punicao na ultima decisao (com win, draw ou loss > 0 o fim vira `terminated`)
    # --- finalizacoes ---
    shot_on_target=1.0,         # finalizacao no gol (trave/linha ou defesa do goleiro); gol nao soma isto
    shot_against=0.0,           # finalizacao da Argentina (punicao)
    shot_hold=None,             # chute do Brasil que o goleiro segura (None = usa shot_on_target)
    shot_parry=None,            # goleiro espalma e a bola fica em jogo (None = shot_on_target)
    shot_corner=None,           # goleiro espalma para escanteio (None = shot_on_target; o escanteio ainda paga `corner`)
    shot_post=None,             # bola na linha/trave dentro da boca do gol, sem entrar (None = shot_on_target)
    # --- escala geral ---
    reward_scale=1.0,           # a recompensa de cada decisao sai multiplicada por isto
    # --- bola parada, faltas, cartoes ---
    corner=0.1,                 # ganhar escanteio
    corner_against=-0.1,         # ceder escanteio (punicao)
    card=0.1,                   # cartao para a Argentina
    card_against=-0.1,           # cartao (qualquer cor) para o Brasil (punicao)
    red_card=-0.2,               # cartao vermelho para o Brasil (punicao). Ainda sem detector
    foul=0.1,                   # sofrer falta (impedimento conta como falta)
    foul_against=-0.1,           # cometer falta (punicao)
    throw_in=0.1,               # ganhar lateral
    throw_in_against=-0.1,       # ceder lateral (punicao)
    # --- posse e avanco ---
    possession_bra=0.001,       # por decisao com a bola com o Brasil (bola andando; goleiro nao conta)
    possession_arg=-0.001,         # por decisao com a bola com a Argentina (punicao)
    half_step=0.0,              # por decisao com a bola com o Brasil no campo adversario
    ball_progress=0.1,          # avanco da bola com o Brasil, por campo inteiro
    progress_record=True,       # True: so paga o que passa do ponto mais avancado da posse; False: recuo desconta
    progress_against=-0.1,       # avanco da bola com a Argentina (punicao; so com progress_record=False)
    # --- roubadas e perdas de bola ---
    steal=0.2,                  # tomar a bola do adversario (inclui o goleiro pegar a bola)
    steal_against=-0.2,          # perder a bola para o adversario (punicao)
    steal_active=0.0,           # roubada pelo jogador controlado (substitui `steal`, que fica para as sem merito)
    chase_ball=0.0,             # jogador controlado correndo rumo a bola quando o Brasil nao a tem
    loss_dribble=0.0,           # perder a bola driblando ou em passe interceptado (punicao)
    loss_out=0.0,               # Brasil por a bola para fora sem chutar (punicao)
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
    keeper_hold_steps=0,       # goleiro do Brasil com a bola por mais que isto (45 = 3 s): chutao forcado
    still_hold_steps=0,        # bola parada com jogador de linha do Brasil por mais que isto: passe forcado
    throw_hold_steps=0,        # lateral nas maos do cobrador por mais que isto: cobranca forcada
)


ACOES = (9, 2, 2, 2, 2)   # action_space do ambiente: direcao (9), A, B, X, Y (solto/apertado)


def _densas(entrada: int, saida: int) -> nn.Sequential:
    """3 camadas densas: entrada -> 512 -> 256 -> saida."""
    return nn.Sequential(
        nn.Linear(entrada, 512), nn.ReLU(),
        nn.Linear(512, 256), nn.ReLU(),
        nn.Linear(256, saida),
    )


class AtorCritico(nn.Module):
    """CNN de 3 camadas compartilhada, e duas cabecas de 3 camadas densas:
      ator   -> uma nota (logit) para cada opcao de cada parte do controle (9 + 2 + 2 + 2 + 2 = 17 numeros)
      critico -> pontuacao da tela (quanto de recompensa ainda vem pela frente)

    Entrada: tensor float (N, canais, altura, largura) com valores de 0 a 1 (use preparar_obs()).
    """

    def __init__(self, altura: int = 84, largura: int = 84, canais: int = 3, acoes: tuple[int, ...] = ACOES):
        super().__init__()
        self.acoes = tuple(acoes)
        self.cnn = nn.Sequential(
            nn.Conv2d(canais, 32, kernel_size=8, stride=4), nn.ReLU(),   # 84x84 -> 20x20
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),       # 20x20 -> 9x9
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),       # 9x9   -> 7x7
            nn.Flatten(),
        )
        with torch.no_grad():   # tamanho da saida da CNN (64*7*7 = 3136 para 84x84)
            n_flat = self.cnn(torch.zeros(1, canais, altura, largura)).shape[1]
        self.ator = _densas(n_flat, sum(self.acoes))
        self.critico = _densas(n_flat, 1)

    def forward(self, x: torch.Tensor) -> tuple[list[torch.distributions.Categorical], torch.Tensor]:
        """Devolve (distribuicoes, pontuacao): uma distribuicao por parte do controle e a pontuacao (N,)."""
        f = self.cnn(x)
        logits = torch.split(self.ator(f), self.acoes, dim=1)
        dists = [torch.distributions.Categorical(logits=l) for l in logits]
        return dists, self.critico(f).squeeze(1)

    def agir(self, x: torch.Tensor, acao: torch.Tensor | None = None):
        """Sorteia uma acao (ou avalia `acao`, (N, 5)) e devolve (acao, log_prob, entropia, pontuacao).
        log_prob e entropia sao a soma das 5 partes do controle; e o que o PPO/A2C usa no treino."""
        dists, valor = self(x)
        if acao is None:
            acao = torch.stack([d.sample() for d in dists], dim=1)
        log_prob = sum(d.log_prob(acao[:, i]) for i, d in enumerate(dists))
        entropia = sum(d.entropy() for d in dists)
        return acao, log_prob, entropia, valor


def build_NN(altura: int = 84, largura: int = 84, canais: int = 3) -> AtorCritico:
    """Rede do treino por reforco (ator-critico): CNN de 3 camadas -> 3 camadas densas -> acao (ator) e pontuacao (critico)."""
    return AtorCritico(altura, largura, canais)


def preparar_obs(obs) -> torch.Tensor:
    """Tela do ambiente (84, 84, 3) uint8, ou um lote (N, 84, 84, 3), -> tensor (N, 3, 84, 84) float de 0 a 1."""
    t = torch.tensor(np.array(obs), dtype=torch.float32) / 255.0
    if t.ndim == 3:
        t = t.unsqueeze(0)
    return t.permute(0, 3, 1, 2)


def atualizar_a2c(rede, otimizador, telas, acoes, recompensas, fins, obs_seguinte, fim_de_verdade) -> dict:
    """Uma atualizacao do A2C com o trecho jogado (listas de mesmo tamanho, uma entrada por decisao).

    Retorno de cada decisao = recompensa + GAMMA * retorno da seguinte. No fim do trecho o critico estima o resto,
    a menos que a partida tenha acabado de verdade. Vantagem = retorno - pontuacao prevista pelo critico."""
    with torch.no_grad():
        resto = 0.0 if fim_de_verdade else rede(preparar_obs(obs_seguinte))[1].item()
    retornos = []
    for r, fim in zip(reversed(recompensas), reversed(fins)):
        resto = r + GAMMA * resto * (1.0 - fim)
        retornos.append(resto)
    retornos = torch.tensor(retornos[::-1], dtype=torch.float32)

    _, log_prob, entropia, valor = rede.agir(torch.cat(telas), torch.stack(acoes))
    vantagem = (retornos - valor).detach()

    perda_ator = -(log_prob * vantagem).mean()            # reforca acoes que renderam mais que o esperado
    perda_critico = (retornos - valor).pow(2).mean()      # critico aprende a prever o retorno
    perda = perda_ator + PESO_CRITICO * perda_critico - PESO_ENTROPIA * entropia.mean()

    otimizador.zero_grad()
    perda.backward()
    nn.utils.clip_grad_norm_(rede.parameters(), MAX_GRAD)
    otimizador.step()
    return {"ator": perda_ator.item(), "critico": perda_critico.item(), "entropia": entropia.mean().item()}


def main():
    ap = argparse.ArgumentParser(description="ISS Deluxe com a rede ator-critico: joga uma partida ou treina com A2C.")
    ap.add_argument("--tela", action="store_true", help="mostra a tela do jogo numa janela")
    ap.add_argument("--treinar", type=int, default=0, metavar="N",
                    help="treina com A2C por N partidas de 1 minuto (0 = so joga uma partida, sem treinar)")
    ap.add_argument("--modelo", default=str(MODELO_PADRAO),
                    help="arquivo da rede: carregado se existir e salvo ao fim de cada partida de treino")
    a = ap.parse_args()

    if a.tela:
        import pygame
        env = ISSEnv(obs_type="pixels", render_mode="rgb_array", reward=RECOMPENSA)
    else:
        env = ISSEnv(obs_type="pixels", reward=RECOMPENSA)   # o ator joga olhando a tela

    rede = build_NN()
    modelo = Path(a.modelo)
    if modelo.exists():
        rede.load_state_dict(torch.load(modelo))
        print(f"rede carregada de {modelo}")
    else:
        print("rede nova, sem treino (joga praticamente ao acaso)")
    otimizador = torch.optim.Adam(rede.parameters(), lr=TAXA_APRENDIZADO)

    if a.tela:
        pygame.init()
        env.reset(seed=0)
        h, w = env.render().shape[:2]
        screen = pygame.display.set_mode((w * SCALE, h * SCALE))
        pygame.display.set_caption("ISS Deluxe - A2C")
        clock = pygame.time.Clock()

    fechou_janela = False
    for partida in range(max(a.treinar, 1)):
        obs, info = env.reset(seed=partida)
        total, steps, done = 0.0, 0, False
        telas, acoes, recompensas, fins = [], [], [], []   # trecho ainda nao usado no treino
        perdas = []
        quadros = []

        while not done:
            x = preparar_obs(obs)
            with torch.no_grad():
                acao, _, _, _ = rede.agir(x)
            obs, reward, terminated, truncated, info = env.step(acao[0].numpy())
            total += reward
            steps += 1
            done = terminated or truncated
            quadros.append(obs)

            if a.treinar:
                telas.append(x)
                acoes.append(acao[0])
                recompensas.append(float(reward))
                fins.append(float(terminated))
                if len(telas) == PASSOS_POR_ATUALIZACAO or done:
                    perdas.append(atualizar_a2c(rede, otimizador, telas, acoes, recompensas, fins, obs, terminated))
                    telas, acoes, recompensas, fins = [], [], [], []

            if a.tela:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        done = fechou_janela = True
                surf = pygame.surfarray.make_surface(env.render().swapaxes(0, 1))
                screen.blit(pygame.transform.scale(surf, screen.get_size()), (0, 0))
                pygame.display.flip()
                if not a.treinar:
                    clock.tick(DECISIONS_PER_S)   # so jogando: tempo real. Treinando: o mais rapido possivel

        linha = (f"partida {partida + 1}: {steps} decisoes, placar {info['score'][0]}-{info['score'][1]}, "
                 f"recompensa {total:+.2f}")
        if perdas:
            media = {k: np.mean([p[k] for p in perdas]) for k in perdas[0]}
            linha += f"  | perda ator {media['ator']:+.3f} critico {media['critico']:.3f} entropia {media['entropia']:.2f}"
            modelo.parent.mkdir(parents=True, exist_ok=True)
            torch.save(rede.state_dict(), modelo)
        print(linha, flush=True)
        if fechou_janela:
            break

    if a.tela:
        pygame.quit()
    env.close()


if __name__ == "__main__":
    main()
