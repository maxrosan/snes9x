# Mapa da RAM: International Superstar Soccer Deluxe (USA)

Endereços relativos ao início da WRAM (`$7E0000`); o código fica em `snesrl/games/iss_ram.py` e o teste em
`scripts/test_iss_ram.py`. Como foram encontrados: gravações de partidas (ações aleatórias, um atacante por
script e CPU x CPU), comparadas com o radar (mini-mapa da tela), o relógio e os gols.

## Coordenadas do campo

As mesmas do radar: `x` de 0 (gol da esquerda) a ~1856 (gol da direita), centro 928; `y` de 0 (lateral de
cima) a ~640 (lateral de baixo), centro 320. A boca do gol fica em torno de y = 320.

## Entidades (blocos de 0x100 bytes)

| Endereço | O que é |
|---|---|
| `$0400` | bola |
| `$0500`–`$0F00` | Brasil, índices 0–10 (`$0500` = goleiro) |
| `$1000`–`$1A00` | Argentina, índices 11–21 (`$1000` = goleiro) |

| Campo | Tipo | O que é | Certeza |
|---|---|---|---|
| `+2A` | int16 | x no campo | confirmado: bate com o radar, mediana 0,46 px |
| `+2C` | int16 | y no campo | confirmado (idem) |
| `+10` (bola) | int16 | altura com sinal trocado (0 no chão, negativo no ar) | provável |
| `+08`, `+0C` | int16 | posição relativa à câmera (não usar) | — |

## Estado da partida

| Endereço | O que é | Certeza |
|---|---|---|
| `$00A7` | dono da bola: 0 = solta, 5–15 = Brasil, 16–26 = Argentina (5 + índice) | confirmado: é o mais próximo da bola em 95% dos casos |
| `$045D` | último jogador que tocou na bola (mesmo formato) | provável |
| `$16DA` | índice × 2 do brasileiro que o controle 1 move | confirmado: cosseno movimento × direcional 0,52 contra 0,05 dos outros |
| `$0EA2` | gols da Argentina | confirmado em 6 gols, nos dois tempos |
| `$0DA2` | gols do Brasil | confirmado em 75 gols por script (tela 1-0); não muda nos gols da Argentina. O antigo `$0EA1` era inferido e estava errado |
| `$16D3` / `$16D2` | relógio da tela: minutos / segundos em BCD; para com a bola parada | confirmado |
| `$006C` | 0 = bola em jogo; ≠ 0 = parada | provável (95% de acordo com o relógio) |
| goleiro do Brasil (`$052A`) | se x < 928, o Brasil ataca para a direita (vale nos dois estados iniciais) | confirmado |

## Comportamentos do jogo que importam para o RL

- **Gol:** depois do gol vêm a comemoração e um **replay**. No replay a tela repete o lance antigo, que não
  bate com a RAM, e é preciso START para sair. O ambiente deve recomeçar do estado de saída de bola logo
  após o gol (quem sofreu o gol dá a saída) em vez de passar pelo replay.
- **Quem marcou:** por segurança, o ambiente detecta o gol pela soma dos dois
  placares e decide o autor pelo gol em que a bola entrou (comparado com o lado do goleiro do Brasil).
- **Goleiro segurando a bola:** o goleiro do Brasil (automático) segura a bola até o controle 1 apertar um
  botão de passe; parado, o jogo trava e o relógio continua.
- **Relógio:** tempo de jogo 7 → 1 s de relógio por segundo de bola em jogo.
- **Boca do gol e travessão** (medido em 2026-11-20, 160 partidas aleatórias, 119 gols no gol da esquerda): o
  placar sobe 1 quadro depois de a bola cruzar x = 0. Gols entraram com y de 279 a 366 (rasteiras em y = 366,3
  não entraram; do outro lado a trave fica entre 272 e 279) e altura z até 50 (por cima a partir de z = 63).
  Constantes `GOAL_Y_MIN`, `GOAL_Y_MAX` e `CROSSBAR_Z` em `snesrl/games/iss_ram.py` (valores conservadores).
- **Defesa do goleiro:** não há sinal próprio. O goleiro que segura a bola vira dono (`$00A7` = 5 ou 16, índice
  0 ou 11); o que espalma deixa a bola solta e vira o último toque (`$045D`). Defesas de chutes vêm a ~20 px por
  decisão de 4 quadros (mediana); bolas que só rolam até ele ficam abaixo de ~5.
- **Ações aleatórias** sofrem gol da Argentina em ~450 quadros (7,5 s) a partir das saídas de bola.
