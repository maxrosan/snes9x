"""Painel ao lado do jogo (run_dqn.py --tela): o que a rede do DQN esta ativando a cada decisao.

Em cima, o caminho da imagem: a tela que entra, os mapas das 3 camadas da CNN. Embaixo, o caminho ate a escolha: a
camada da RAM, as duas camadas densas e as saidas (9 direcoes e 5 botoes), com a direcao e o botao escolhidos em
destaque. As linhas ligam a escolha aos neuronios da ultima camada densa que mais empurraram para ela (ativacao x peso)
e esses aos da camada anterior.

Cores: preto = neuronio apagado; laranja -> branco = cada vez mais ativo (em relacao ao mais ativo da camada).
Nas saidas e na RAM de entrada: vermelho/laranja = positivo, azul = negativo.
"""

import numpy as np
import pygame
import torch

LARGURA = 748
FUNDO = (16, 17, 24)
TEXTO = (205, 208, 220)
FRACO = (120, 124, 140)
COR_DIRECAO = (255, 214, 64)
COR_BOTAO = (80, 220, 255)

NOMES_DIRECAO = ["parado", "cima", "cima-dir", "direita", "baixo-dir", "baixo", "baixo-esq", "esquerda", "cima-esq"]
NOMES_BOTAO = ["nenhum", "A", "B", "X", "Y"]
# direcao -> (coluna, linha) no quadro 3x3
CELULA_DIRECAO = [(1, 1), (1, 0), (2, 0), (2, 1), (2, 2), (1, 2), (0, 2), (0, 1), (0, 0)]
# botao -> (dx, dy) em relacao ao centro do losango (posicao no controle do SNES)
POSICAO_BOTAO = [(0, 0), (1, 0), (0, 1), (0, -1), (-1, 0)]


def _quente(v: np.ndarray) -> np.ndarray:
    """0..1 -> preto, laranja, branco (uint8, ultimo eixo = RGB)."""
    v = np.clip(v, 0.0, 1.0)[..., None] * 3.0
    return (np.clip(v - np.array([0.0, 1.0, 2.0]), 0.0, 1.0) * 255).astype(np.uint8)


def _com_sinal(v: np.ndarray) -> np.ndarray:
    """-1..1 -> azul (negativo), escuro (zero), laranja (positivo)."""
    v = np.clip(v, -1.0, 1.0)[..., None]
    pos, neg = np.clip(v, 0, 1), np.clip(-v, 0, 1)
    return (30 + pos * np.array([225, 150, 20]) + neg * np.array([10, 90, 225])).astype(np.uint8)


def _normalizar(x: np.ndarray) -> np.ndarray:
    m = float(x.max())
    return np.sqrt(np.clip(x, 0, None) / m) if m > 1e-8 else np.zeros_like(x)


class PainelRede:
    def __init__(self, rede, altura: int):
        self.rede = rede
        self.largura, self.altura = LARGURA, altura
        self.superficie = pygame.Surface((LARGURA, altura))
        self.superficie.fill(FUNDO)
        self.fonte = pygame.font.SysFont("segoeui", 14)
        self.fonte_p = pygame.font.SysFont("segoeui", 12)
        self.fonte_g = pygame.font.SysFont("segoeui", 20, bold=True)
        self.at = {}
        alvos = {"conv1": rede.cnn[1], "conv2": rede.cnn[3], "conv3": rede.cnn[5], "ram": rede.ram[1],
                 "d1": rede.densas[1], "d2": rede.densas[3], "valor": rede.valor,
                 "direcao": rede.vantagem_direcao, "botao": rede.vantagem_botao}
        for nome, modulo in alvos.items():
            modulo.register_forward_hook(self._gancho(nome))

    def _gancho(self, nome):
        def guardar(_modulo, _entrada, saida):
            if saida.shape[0] == 1:                 # so a decisao do jogo, nao os lotes de treino
                self.at[nome] = saida[0].detach().cpu().numpy()
        return guardar

    # ---------- pecas do desenho ----------
    def _texto(self, s, x, y, cor=TEXTO, fonte=None, centro=False):
        img = (fonte or self.fonte).render(s, True, cor)
        self.superficie.blit(img, (x - img.get_width() // 2, y - img.get_height() // 2) if centro else (x, y))

    def _imagem(self, rgb: np.ndarray, x: int, y: int, largura: int, altura: int):
        surf = pygame.surfarray.make_surface(np.ascontiguousarray(rgb.swapaxes(0, 1)))
        self.superficie.blit(pygame.transform.scale(surf, (largura, altura)), (x, y))

    def _mapas(self, mapas: np.ndarray, colunas: int, x: int, y: int, lado: int):
        """Grade com os mapas (C, H, W) de uma camada da CNN; cada mapa ocupa lado x lado pixels (2 de folga)."""
        c, h, w = mapas.shape
        cores = _quente(_normalizar(mapas))
        for i in range(c):
            self._imagem(cores[i], x + (i % colunas) * (lado + 2), y + (i // colunas) * (lado + 2), lado, lado)

    def _grade(self, valores: np.ndarray, colunas: int, x: int, y: int, celula: int, sinal: bool = False):
        """Neuronios de uma camada densa como quadradinhos. Devolve a funcao indice -> centro do quadradinho."""
        n = len(valores)
        linhas = -(-n // colunas)
        cheio = np.zeros(linhas * colunas, dtype=np.float32)
        cheio[:n] = valores if sinal else _normalizar(valores)
        img = (_com_sinal if sinal else _quente)(cheio.reshape(linhas, colunas))
        self._imagem(img, x, y, colunas * celula, linhas * celula)
        pygame.draw.rect(self.superficie, (60, 62, 76), (x - 1, y - 1, colunas * celula + 2, linhas * celula + 2), 1)
        return lambda i: (x + (i % colunas) * celula + celula // 2, y + (i // colunas) * celula + celula // 2)

    def _ligacoes(self, origem, destino, contribuicao: np.ndarray, cor, quantas: int):
        """Linhas dos `quantas` neuronios que mais empurraram para o destino. Devolve os indices deles."""
        ordem = np.argsort(contribuicao)[::-1][:quantas]
        ordem = [int(i) for i in ordem if contribuicao[i] > 0]
        if not ordem:
            return ordem
        maior = float(contribuicao[ordem[0]])
        for i in reversed(ordem):
            f = float(contribuicao[i]) / maior
            tom = tuple(int(c * (0.35 + 0.65 * f)) for c in cor)
            pygame.draw.line(self.superficie, tom, origem(i), destino, 1 + int(2 * f))
            pygame.draw.circle(self.superficie, cor, origem(i), 3, 1)
        return ordem

    # ---------- desenho completo ----------
    def atualizar(self, tela: np.ndarray, ram: np.ndarray, q: np.ndarray, k: int, n_botoes: int, aleatoria: bool):
        """Redesenha o painel com as ativacoes da ultima decisao. tela: 84x84x3 que entrou; q: pontuacoes (45,);
        k: acao escolhida (indice = direcao * n_botoes + botao)."""
        if not {"conv1", "conv2", "conv3", "ram", "d1", "d2", "direcao", "botao", "valor"} <= self.at.keys():
            return
        s, at = self.superficie, self.at
        s.fill(FUNDO)
        d, b = k // n_botoes, k % n_botoes

        # --- em cima: a imagem pela CNN ---
        self._texto("entrada: tela atual (de 6)", 8, 6, FRACO, self.fonte_p)
        self._imagem(tela, 8, 26, 126, 126)
        self._texto("RAM do jogo (58)", 8, 160, FRACO, self.fonte_p)
        self._grade(ram, 10, 8, 180, 12, sinal=True)
        self._texto("conv 1: 32 mapas 20x20", 150, 6, FRACO, self.fonte_p)
        self._mapas(at["conv1"], 4, 150, 26, 30)
        self._texto("conv 2: 64 mapas 9x9", 296, 6, FRACO, self.fonte_p)
        self._mapas(at["conv2"], 8, 296, 26, 18)
        self._texto("conv 3: 64 mapas 7x7", 474, 6, FRACO, self.fonte_p)
        self._mapas(at["conv3"], 8, 474, 26, 14)
        for x in (139, 285, 463):
            self._texto(">", x, 80, FRACO)

        # --- embaixo: das camadas densas ate a escolha ---
        y0 = 316
        pygame.draw.line(s, (44, 46, 58), (8, y0 - 14), (LARGURA - 8, y0 - 14), 1)
        self._texto("RAM (128)", 8, y0 - 8, FRACO, self.fonte_p)
        self._grade(at["ram"], 8, 8, y0 + 12, 9)
        self._texto("CNN + RAM", 8, y0 + 168, FRACO, self.fonte_p)
        self._texto("entram na", 8, y0 + 184, FRACO, self.fonte_p)
        self._texto("densa 1  >", 8, y0 + 200, FRACO, self.fonte_p)
        self._texto("densa 1 (512)", 104, y0 - 8, FRACO, self.fonte_p)
        pos1 = self._grade(at["d1"], 16, 104, y0 + 12, 10)
        self._texto("densa 2 (256)", 300, y0 - 8, FRACO, self.fonte_p)
        pos2 = self._grade(at["d2"], 16, 300, y0 + 12, 11)

        # saidas: quadro 3x3 das direcoes e losango dos botoes
        ad, ab = at["direcao"] - at["direcao"].mean(), at["botao"] - at["botao"].mean()
        xd, yd, cel = 566, y0 + 12, 50
        self._texto("direcao (vantagem)", xd, y0 - 8, FRACO, self.fonte_p)
        escala = max(float(np.abs(ad).max()), 1e-6)
        for i, (cx, cy) in enumerate(CELULA_DIRECAO):
            r = pygame.Rect(xd + cx * cel, yd + cy * cel, cel - 3, cel - 3)
            pygame.draw.rect(s, tuple(int(v) for v in _com_sinal(np.array(ad[i] / escala))), r, border_radius=6)
            if i == d:
                pygame.draw.rect(s, COR_DIRECAO, r.inflate(4, 4), 3, border_radius=8)
            self._texto(f"{ad[i]:+.2f}", r.centerx, r.centery, (255, 255, 255), self.fonte_p, centro=True)
        xb, yb, passo, raio = xd + 73, y0 + 248, 44, 20
        self._texto("botao (vantagem)", xd, y0 + 172, FRACO, self.fonte_p)
        escala = max(float(np.abs(ab).max()), 1e-6)
        centro_botao = {}
        for i, (dx, dy) in enumerate(POSICAO_BOTAO):
            c = (xb + dx * passo, yb + dy * passo)
            centro_botao[i] = c
            rr = raio if i else 13
            pygame.draw.circle(s, tuple(int(v) for v in _com_sinal(np.array(ab[i] / escala))), c, rr)
            if i == b:
                pygame.draw.circle(s, COR_BOTAO, c, rr + 4, 3)
            self._texto(NOMES_BOTAO[i] if i else "-", c[0], c[1] - 6 if i else c[1], (255, 255, 255), self.fonte_p, centro=True)
            if i:
                self._texto(f"{ab[i]:+.2f}", c[0], c[1] + 7, (255, 255, 255), self.fonte_p, centro=True)

        # linhas: densa 2 -> escolha (ativacao x peso, descontada a media das outras opcoes); densa 1 -> esses neuronios
        with torch.no_grad():
            wd = self.rede.vantagem_direcao.weight.detach().cpu().numpy()
            wb = self.rede.vantagem_botao.weight.detach().cpu().numpy()
            w2 = self.rede.densas[2].weight.detach().cpu().numpy()
        alvo_d = (xd + CELULA_DIRECAO[d][0] * cel - 4, yd + CELULA_DIRECAO[d][1] * cel + cel // 2)
        alvo_b = (centro_botao[b][0] - (raio if b else 13) - 5, centro_botao[b][1])
        fortes = []
        for w, alvo, cor, escolhido in ((wd, alvo_d, COR_DIRECAO, d), (wb, alvo_b, COR_BOTAO, b)):
            contrib = at["d2"] * (w[escolhido] - w.mean(0))
            fortes += [(i, cor) for i in self._ligacoes(pos2, alvo, contrib, cor, 8)[:3]]
        for i, cor in fortes:
            self._ligacoes(pos1, pos2(i), at["d1"] * w2[i], tuple(c // 2 for c in cor), 4)

        # resumo
        x, y = 612, 26
        self._texto("escolha", x, y, FRACO, self.fonte_p)
        self._texto(NOMES_DIRECAO[d], x, y + 18, COR_DIRECAO, self.fonte_g)
        self._texto("+ " + NOMES_BOTAO[b], x, y + 44, COR_BOTAO, self.fonte_g)
        self._texto("(sorteada)" if aleatoria else "(a de maior pontuacao)", x, y + 74, FRACO, self.fonte_p)
        self._texto(f"valor V   {float(at['valor'][0]):+.2f}", x, y + 104)
        self._texto(f"Q escolha {float(q[k]):+.2f}", x, y + 124)
        self._texto(f"Q maximo  {float(q.max()):+.2f}", x, y + 144)
        ativos = [int((at[n] > 0).sum()) for n in ("d1", "d2")]
        self._texto(f"ativos: {ativos[0]}/512", x, y + 176, FRACO, self.fonte_p)
        self._texto(f"             {ativos[1]}/256", x, y + 192, FRACO, self.fonte_p)
        self._texto("preto = apagado", x, y + 224, FRACO, self.fonte_p)
        self._texto("laranja/branco = ativo", x, y + 240, FRACO, self.fonte_p)
        self._texto("azul = negativo", x, y + 256, FRACO, self.fonte_p)
