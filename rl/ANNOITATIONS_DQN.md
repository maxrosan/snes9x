# Anotações do DQN (`snesrl/run_dqn.py`)

Registro de cada mudança no DQN: o que mudou, por quê e o que aconteceu. Mais recente embaixo.

Comandos:

```powershell
D:\snesAgent\rl\.venv\Scripts\python.exe D:\snesAgent\rl\snesrl\run_dqn.py --treinar -1     # treina sem fim, retoma do checkpoint
D:\snesAgent\rl\.venv\Scripts\python.exe D:\snesAgent\rl\snesrl\run_dqn.py --tela           # ver a rede jogando
```

Log do treino: `runs/dqn/treino.log`. Checkpoint: `runs/dqn/rede.pt`.

---

## v1 — 2026-12-04 20:21–20:37 (100 partidas, `runs/dqn_v1/`)

Configuração:
- 1 tela por decisão (84x84x3), 144 ações, replay de 20 mil, lote 32, atualização a cada 4 decisões, rede alvo a cada
  2 mil, gamma 0,99, Adam 1e-4, epsilon 1,0 → 0,05 em 45 mil decisões.
- Pontuação inicial de todas as ações: 100.
- Anti-cera desligado (`keeper_hold_steps`, `still_hold_steps`, `throw_hold_steps` = 0).
- Recompensas: as da `RECOMPENSA` do run_dqn.py, já com os sinais das punições corrigidos (estavam negativos e
  viravam prêmio).

Resultado: não aprendeu, piorou.
- 0 gols feitos e 81 levados; a recompensa média caiu de −5,5 (partidas 1–10) para cerca de −8 a −10 (partidas 51–90).
- As pontuações (Q) só desceram de 100 para ~80: o otimismo não saiu, e a diferença entre as ações virou ruído.
- Sem acaso, a rede repetia a mesma ação nas 900 decisões (parado + B + X + Y) e ficava parada com a bola na saída
  (sem anti-cera, nada a obrigava a jogar).

## v2 — 2026-12-04 (pedido do Max)

Mudanças:
1. **Pontuação inicial 100 → 10.** Fica perto da escala das recompensas (gol +10), para o otimismo sair em poucas
   partidas.
2. **Anti-cera de 3 s ligado:** `keeper_hold_steps=45` (tiro de meta / goleiro com a bola: chutão forçado, frente + A),
   `still_hold_steps=45` (falta e saída de bola: passe forçado, frente + B), `throw_hold_steps=45` (lateral: cobrança
   forçada, frente + B). 45 decisões = 3 s.
3. **6 telas empilhadas** (a atual e as 5 anteriores, ~0,4 s): a rede recebe 18 canais e passa a ver o movimento.
   O replay guarda cada tela uma vez só e monta a pilha ao sortear, sem misturar partidas (no começo da partida
   repete a primeira tela). Mesma memória: 20 mil telas, ~420 MB.
4. **Checkpoint retomável:** `rede.pt` guarda rede, rede alvo, otimizador, decisões e partidas. Retomar continua o
   epsilon e a contagem de partidas; só o replay recomeça vazio (o treino volta depois de 2 mil decisões, ~2 partidas).
5. **`--treinar -1`:** treina sem fim, até ser parado.
6. **Log mais completo** por partida: posse, finalizações no gol (`chutes`), jogadas forçadas pelo anti-cera, Q médio
   (maior pontuação de cada tela), quantas ações diferentes a rede escolheu sem acaso e a mais usada, tempo.
7. A rede da v1 (1 tela) foi movida para `runs/dqn_v1/` (não serve mais: a entrada mudou de 3 para 18 canais).

Teste: 3 partidas + retomada de 1 partida, ~13 s por partida com treino (~270 partidas por hora).

Treino iniciado: ver a seção seguinte.

## Treino v2 — iniciado 2026-12-04 20:44 (`--treinar -1`, sem fim)

Acompanhamento (resumo por blocos de partidas):

- **Partidas 1–50 (até ~20h56):** recompensa média −6,1 (1–25) e −7,2 (26–50); 0 gols feitos, 0,6–0,8 levados por
  partida; posse do Brasil 6–7% contra 42–44% da Argentina; nenhuma finalização. Q caiu de 10 para ~9,2 (o otimismo
  está saindo, bem mais rápido que na v1). A rede já escolhe 25–33 ações diferentes por partida (na v1 travou em 1).
  O epsilon chegou a 0,05 na partida 50: a partir daqui é a rede quem decide. Sem mudança por enquanto.
- **Partidas 51–100 (até ~21h07):** recompensa −7,8 e −7,4; ainda 0 gols e nenhuma finalização; gols levados subiram
  para ~0,85 por partida. Posse do Brasil subindo devagar (6–7% → 10–11%). O anti-cera funciona: dispara 0,1–0,2 vez
  por partida, agora que o Brasil fica mais com a bola. Q caindo ~0,3 a cada 25 partidas (9,7 → 8,6): ainda muito
  acima do valor real das telas (as partidas rendem −6 a −8 no total), então a escolha entre as ações ainda é guiada
  pelo otimismo. Suspeita: o `max` sobre 144 ações no alvo superestima Q e segura a descida. Plano: se até a partida
  ~200 o Q continuar alto e sem finalizações, trocar para Double DQN (a rede escolhe a ação seguinte, a rede alvo
  avalia).
- **Partidas 101–150 (até ~21h20):** recompensa −8,7 e −7,4; gols levados 0,84–1,16; posse do Brasil ~10%; a
  primeira finalização apareceu (0,08 por partida em 126–150). **Q parou de cair:** 8,59 → 8,35 → 8,40. Confirma a
  suspeita de superestimação pelo `max` no alvo.

### Mudança v2.1 — partida 151 (~21h21): Double DQN

- `DOUBLE_DQN = True`: no alvo, a rede escolhe a melhor ação da tela seguinte e a rede alvo dá a nota dela
  (antes a rede alvo fazia as duas coisas, e o máximo entre 144 notas com ruído sai sempre alto demais).
- Treino parado na partida 150 e retomado do checkpoint (mesma rede, epsilon 0,05; o replay recomeça vazio, então as
  ~2 primeiras partidas depois da retomada não treinam).
- Esperado: Q descer para perto do valor real das telas (negativo a ~0) nas próximas 50–100 partidas.
- **Partidas 151–200 (Double DQN, até ~21h34):** Q voltou a cair, e mais rápido: 8,40 → 7,82 → 6,96 (na partida 200,
  6,68). Recompensa melhorou um pouco: −7,2 → −5,8; gols levados 0,84 → 0,64. Posse do Brasil ~9%, ainda sem
  finalizações nem gols. Mantido.
- **Partidas 201–250 (até ~21h48):** Q segue caindo ~0,8 a cada 25 partidas (6,96 → 6,32 → 5,32; 4,90 na 250).
  Recompensa voltou a −8,0/−8,3, com ~1 gol levado por partida; posse do Brasil 11–12%; 1 finalização em 50
  partidas. O otimismo ainda não saiu (Q > 0 enquanto as partidas rendem −6 a −8), então mantenho até o Q chegar
  perto do real (~mais 100 partidas). Se depois disso ainda não houver ataque, a próxima mudança é na exploração
  (epsilon mínimo maior ou ação aleatória segurada por várias decisões, para conseguir sequências como correr e chutar).
- **Partidas 251–260:** Q 4,9 → 4,6; recompensa ainda −7 a −21 (partida 260: 0-3). Rede da partida 252 jogando sem
  acaso (`--tela`): 0-0, recompensa −2,00, posse 17% x 34%, usou só 2 ações (quase sempre esquerda + A + X + Y).

### Mudança v2.2 — partida 261 (~21h57): resultado da partida na recompensa (pedido do Max)

- `win=10.0` (vitória +10), `draw=-5.0` (empate −5), `loss=10.0` (derrota −10), pagos na última decisão.
  Atenção ao sinal: no ambiente a derrota é **subtraída** (`-loss`) e o empate é **somado** como está (`+draw`); por
  isso `loss` é positivo e `draw` negativo. Conferido numa partida 0-0: evento `empate`, termo −5,0.
- Efeito colateral: com `win`, `draw` ou `loss` diferente de 0, o fim da partida vira `terminated` (fim de verdade);
  o DQN deixa de somar a estimativa de depois do apito na última decisão (o que agora é o certo).
- As recompensas não ficam no checkpoint: treino parado na partida 260 e retomado com a mesma rede (o replay recomeça
  vazio). Os números de recompensa daqui em diante não são comparáveis com os anteriores (empate passa a custar −5,
  derrota −10 a mais).
- **Partidas 261–281 (v2.2):** recompensa −7 a −24 (escala nova, com derrota −10 e empate −5); 1–2 gols levados por
  partida, nenhuma finalização. Q 4,6 → 4,25. Rede da partida 272 sem acaso (`--tela`): 0-3, posse 40% x 36% (a
  maior até agora), 96% do tempo a mesma ação (cima-esquerda + A + B).

### Mudança v2.3 — partida 282 (~22h04): epsilon fixo em 0,3 (pedido do Max)

- `EPSILON_FIM` 0,05 → 0,3. Como o treino já passou das 45 mil decisões, o epsilon fica em 0,3 direto: 30% das
  decisões são uma ação ao acaso (cada uma ainda dura 1 decisão só; ação segurada por várias decisões **não** foi
  aplicada).
- **Regra do Max: o epsilon só muda de novo quando ele mandar.**
- Treino parado na partida 281 e retomado do checkpoint (replay recomeça vazio).
- Lembrete: com 30% de acaso, as partidas do treino ficam mais "aleatórias"; para ver o que a rede sabe, olhar as
  partidas sem acaso (`--tela`).
- **Exibição a cada 5 partidas (desde ~22h06, pedido do Max):** `runs/dqn/mostrar_a_cada_5.sh` espera 5 partidas de
  treino, abre a janela com a rede mais recente jogando 1 partida sem acaso e anota o resultado em
  `runs/dqn/mostrar.log`; repete até o Max mandar parar.
- **Partidas 282–323 (epsilon 0,3):** sem melhora; nas exibições sem acaso (a cada 5 partidas) a rede usou 1 ação em
  96–100% do tempo, mudando qual de checkpoint para checkpoint. Teve um 0-9 (partida 298) com posse 43% x 0%: gols
  contra seguidos, correndo e chutando para o próprio gol com a ação fixa.
- **Diagnóstico (rede da partida 293, uma partida inteira):** o Q médio por tela varia de 2,5 a 4,1 (a rede aprendeu
  quanto a tela vale), mas na mesma tela as 144 ações diferem só ~0,04 (melhor − 2ª melhor: 0,05), e 99% dessa
  diferença não depende da tela; a mesma ação ganhou em 896 de 900 telas. Causa provável: cada ação durava 4 quadros
  (0,07 s) e quase não mudava o futuro, então Q(tela, ação) ≈ valor da tela + ruído.
- Treino parado na partida 323 a pedido do Max (~22h12). Cópia do checkpoint: `runs/dqn/rede_v2.3_partida323.pt`.

### Mudança v3 — depois da partida 323: ação de ~0,25 s (pedido do Max)

- O Max pediu 1 s e logo depois trocou para 0,25 s. `REPETIR = 4`: a ação escolhida fica apertada por 4 passos do
  ambiente (16 quadros, ~0,27 s; 0,25 s exato não cabe, o passo do ambiente tem 4 quadros). 225 decisões por partida.
- Feito no agente, não no ambiente: o ambiente continua com passos de 4 quadros, então o anti-cera (3 s = 45 passos) e
  a detecção de eventos (gol, chute, roubada) seguem iguais. A tecla forçada pelo anti-cera ainda tem prioridade.
- Recompensa de uma decisão = soma dos 4 passos com desconto 0,99 por passo; a tela seguinte vale 0,99⁴ = 0,96.
- A pilha de 6 telas continua sendo das 6 últimas telas do ambiente (~0,4 s).
- Replay: guarda todas as telas do ambiente (20 mil, ~22 partidas, ~5.000 decisões); cada decisão fica na tela em que
  foi tomada, com ação, recompensa somada, desconto, fim e o salto até a tela seguinte.
- Ajustes por causa da nova contagem de decisões: `INICIO_TREINO` 2.000 → 1.000 decisões (~4,5 partidas),
  `TREINAR_A_CADA` 4 → 1 (225 atualizações por partida, como antes), `ATUALIZAR_ALVO_A_CADA` 2.000 → 1.000 decisões.
- Mesma rede (18 canais, 144 saídas), continua do checkpoint da partida 323; epsilon segue 0,3.
- Teste (6 partidas numa cópia do checkpoint): ~4 s por partida sem treino, ~11–18 s com treino; nas 2 partidas com
  treino a rede já passou a variar mais (13 e 19 ações diferentes, a mais usada 44% e 16%).
- Treino retomado às 22h20 (v3) com as exibições a cada 5 partidas, a pedido do Max.
- **v3, partidas 324–350:** exibições sem acaso (328, 329, 337, 345): 0-0, 0-2, 0-1, 0-2; posse do Brasil subiu
  (27–42% nas exibições), mas ainda 1 ação em 95–100% do tempo e nenhuma finalização. Q caiu de 3,2 para ~2,5. No
  treino (com 30% de acaso), partida 350: 0-1, posse 5% x 51%. Ainda cedo (treino da v3 começou na ~328).
- Correção: o laço de exibições antigo (22h04) continuou vivo depois de parado (TaskStop não matou o bash no
  Windows) e abriu janelas em dobro até ~22h23; encerrado pelo processo.
- **v3, partidas 351–366:** exibições sem acaso (353, 361): 0-1 e 0-1; ainda 1 ação em 97–99% do tempo. Treino da v3
  parado na partida 366 (~22h30) para a v4. Tudo da v2/v3 arquivado em `runs/dqn_v3/` (rede, logs, cópia da 323).
  Ao parar, sobraram vários `tail` dos monitores e o laço de exibições: encerrados pelo processo.

## v4 — 2026-12-04 ~22h36: dueling + n-step (pedido do Max), treino do zero em `runs/dqn/`

1. **Dueling:** depois da CNN e das 2 primeiras camadas densas, a 3ª camada vira duas cabeças: valor da tela V (1
   número) e vantagem de cada ação A (144). Q = V + A − média(A). Objetivo: a rede ter uma parte dedicada à diferença
   entre as ações, que na v2/v3 ficou perdida no ruído. Pontuação inicial: V começa em 10 (`PONTUACAO_INICIAL_BASE`),
   A começa com o que as tabelas dão a mais ou a menos para cada ação (hoje tudo 0).
2. **n-step, `N_PASSOS = 10`:** o alvo soma as recompensas reais das próximas 10 decisões (~2,7 s) com desconto
   0,96 por decisão e só depois usa a estimativa da rede (Double DQN continua: a rede escolhe, a rede alvo dá a nota).
   Para no fim da partida (sem estimativa depois) ou numa decisão ainda não fechada (usa a estimativa dali).
   Conferido: 10 decisões com recompensa 1 somam 8,40 e o desconto final é 0,669.
3. **Epsilon:** `EPSILON_INICIO` também em 0,3, então a v4 já começa e fica em 0,3 (regra do Max: só muda quando ele
   mandar).
4. A rede mudou de formato (duas cabeças), então o checkpoint antigo não serve: treino recomeça do zero (partida 1).
   Mantidos: ação de ~0,27 s (`REPETIR = 4`), 6 telas, replay de 20 mil telas, anti-cera de 3 s, recompensas da v2.2.
5. Teste (6 + 1 partidas numa rede nova, fora de `runs/dqn`): Q caiu de 10,0 para 7,0 já nas 2 primeiras partidas com
   treino (na v2, de 10 para 9,2 em 50 partidas): o n-step traz as recompensas reais mais rápido.

Treino v4 iniciado com as exibições a cada 5 partidas (`runs/dqn/mostrar_a_cada_5.sh`, resultado em
`runs/dqn/mostrar.log`).

Acompanhamento v4:
- **v4, partidas 1–25:** Q caiu de 10 para ~2 em 20 partidas. Exibições sem acaso: após a 5: 0-1 (1 ação, 100%); após
  a 13: 0-2 (2 ações, a mais usada 64%); após a 21: 0-1 (3 ações, a mais usada 96%). Sem finalizações.
- **Diagnóstico da CNN (rede v4 da partida 25, 225 telas de uma partida; pergunta do Max: "é como se visse um cenário
  só"):**
  - Características muito parecidas entre telas diferentes: semelhança média (cosseno) 0,93 na saída da CNN e 0,97 na
    saída das densas (rede nova, sem treino: 0,99 e 1,00). 44% das saídas da CNN e 66% das densas nunca ativam.
  - A posição da bola quase não está nas características: prever x e y da bola a partir das 256 dá correlação 0,44 e
    0,28.
  - O dueling ajudou: a parte da vantagem que não depende da tela caiu de 99% (v3) para 67%; 4 ações vencedoras
    diferentes na partida (v3: praticamente 1). V varia pouco entre telas (0,78 a 1,49).
  - Causa provável (imagem `runs/dqn/o_que_a_rede_ve.png`): a câmera mostra um pedaço pequeno do campo, quase tudo
    grama; em 84x84 o radar (onde estão todos os jogadores) vira um borrão e a bola tem ~1 pixel. Telas de situações
    bem diferentes ficam quase iguais.
  - Correções possíveis: dar à rede também os dados da RAM (`obs_type="pixels+ram"`: bola, 22 jogadores, posse,
    lado, relógio) ou aumentar a resolução da tela. Esperando a decisão do Max.
- **v4, partidas 26–31:** treino parado na partida 31 (~22h58) para a v5. Arquivado em `runs/dqn_v4/` (rede, logs e
  a imagem `o_que_a_rede_ve.png`).

## v5 — 2026-12-04 ~23h00: tela + dados da RAM (decisão do Max), treino do zero em `runs/dqn/`

1. **Ambiente com `obs_type="pixels+ram"`:** além da tela 84x84, cada passo traz um vetor de 58 números lidos da
   memória do jogo, já normalizados (~−1 a 1): bola (x, y, altura, velocidade x e y), x e y dos 11 do Brasil e dos 11
   da Argentina, lado de cada time, posse (Brasil / Argentina / ninguém), x e y do jogador controlado, bola em jogo e
   fração do tempo decorrido.
2. **Rede:** o vetor da RAM passa por uma camada própria (58 → 128, ReLU) e entra nas densas junto com a saída da CNN
   (3136 + 128 → 512 → 256 → V e A). O resto igual à v4 (dueling, 6 telas, pontuação inicial 10).
3. **Replay:** guarda o vetor da RAM de cada tela (20 mil × 58 float32, ~5 MB a mais); a rede usa só o da tela atual
   (a velocidade da bola já vem no vetor).
4. Mantidos: n-step 10, Double DQN, ação de ~0,27 s, epsilon fixo 0,3, anti-cera de 3 s, recompensas da v2.2.
5. Rede de formato novo: treino do zero (partida 1).
6. Teste (7 + 1 partidas fora de `runs/dqn`): roda e retoma do checkpoint; ~4 s por partida sem treino, 11–17 s com
   treino. Mesmo sem treino a rede já escolheu 2 ações diferentes por partida (a entrada da RAM muda com a situação).

Treino v5 iniciado com as exibições a cada 5 partidas.

Acompanhamento v5:
- **Exibições v5:** após a partida 5: 0-3, posse BRA 20%, 0 chutes, 1 ação só (1-0-0-0-1). Após a 13: 0-2, posse 24%,
  0 chutes, 3 ações (3-0-0-1-0 em 96%).
- **~22h51, partida 18:** Max pediu para continuar treinando **sem exibir**. Laço `mostrar_a_cada_5.sh` parado
  (conferido: nenhum processo sobrando). O treino segue sozinho; acompanhamento só pelo `treino.log`, a cada 50 partidas.
- **Partida 50 (~23h00):** 1–25: gols 0-24, 9 empates, posse BRA 10%, 0 chutes, Q 4,93, ~11 ações por partida.
  26–43: gols 0-11, 11 empates, posse 8%, 0 chutes, Q 0,65, ~19 ações (mais usada ~22%). A rede passou a variar a
  ação conforme a situação (na v4 era 96–100% numa só), mas ainda não ataca. Exibição pedida pelo Max após a 44:
  0-3, 8 ações, 48% em 0-1-0-0-0. Sem mudança no código; é cedo.
- **Partida 99 (~23h16):** 26–50: gols 1-15 (1 vitória, o primeiro gol do DQN), 13 empates, posse 8%, 1 chute, Q 0,51.
  51–75: gols 0-20, 10 empates, posse 7%, 0 chutes, Q −0,13. 76–99: gols 0-14, 13 empates, posse 8%, 0 chutes,
  Q −0,40, ~23 ações por partida (mais usada ~22%). Sem tendência de melhora no ataque: posse parada em 7–8%.
  Sem mudança no código por enquanto; reavaliar na 150.
- **Partida 150 (~23h35):** 105–129: gols 0-17, 9 empates, posse 9%, 0 chutes, Q −0,63. 130–150: gols 0-11,
  12 empates, posse 8%, 0 chutes, Q −0,92, perda 0,12. Platô: a rede varia as ações (~20 por partida), mas nunca
  fica com a bola, então não há o que aprender sobre atacar.

## v5.1 — 2026-12-04 ~23h37: recompensa por correr atrás da bola (`chase_ball=1.0`)

1. **Motivo:** em 150 partidas a posse do Brasil ficou em 7–10% e houve 1 chute. As recompensas só pagavam por
   coisas que acontecem **com a bola** (avanço, passe, chute, gol); para quem está sem ela, o único sinal era a
   punição de posse da Argentina, igual para qualquer ação. Faltava um sinal que diga para onde ir.
2. **Mudança:** `chase_ball` de 0 para 1.0 no `RECOMPENSA` do `run_dqn.py`. O ambiente já tinha esse termo: quando o
   Brasil não tem a bola, paga a cada passo quanto o jogador controlado andou na direção da bola (fração do
   comprimento do campo; atravessar o campo inteiro rumo à bola = +1,0; afastar-se desconta).
3. Nada mais mudou (rede, epsilon 0,3, n-step, demais recompensas). Retomado do checkpoint da partida 151; cópia
   da rede de antes em `runs/dqn/rede_v5_partida151.pt`. O replay recomeça vazio (não é salvo) e enche em ~5 partidas.
4. O que observar: posse do Brasil e chutes subindo. A recompensa total por partida fica um pouco maior só pelo
   termo novo, então não comparar a recompensa com a de antes da 151.

Acompanhamento v5.1:
- **Partida 200 (~23h52):** 152–175: gols 0-17, 8 empates, posse 7,1%, 0 chutes, Q −0,76. 176–200: gols 0-19,
  13 empates, posse 8,4%, 0 chutes, Q −0,97. Nenhum efeito do `chase_ball=1.0` em 50 partidas.
- **Diagnóstico (6 partidas por modo, sementes 1000–1005, rede da partida 201):**

  | Quem joga | Posse BRA | Perseguição por partida* | Gols sofridos | Chutes |
  |---|---|---|---|---|
  | acaso puro | 6,2% | +0,28 | 0 | 0 |
  | rede + 30% de acaso | 8,8% | −0,15 | 5 | 0 |
  | rede sem acaso | 11,2% | −0,38 | 3 | 0 |

  \* soma, na partida, de quanto o jogador controlado andou rumo à bola, em comprimentos de campo.
  Conclusões: (a) com peso 1.0 o termo vale ±0,3 de recompensa por partida, some no meio da punição de posse
  (−0,01 por passo) e dos gols (−5); (b) a rede anda **para longe** da bola mais do que o acaso e sofre mais gols
  que o acaso, ou seja, depois de 200 partidas a política aprendida não é melhor que apertar botões ao acaso.

## v5.2 — 2026-12-04 ~23h58: `chase_ball` de 1.0 para 10.0

1. **Motivo:** o diagnóstico acima; o sinal de perseguir a bola era pequeno demais para aparecer.
2. **Mudança:** `chase_ball=10.0`. Correr direto para a bola passa a render algo como +0,05 a +0,1 por passo
   (antes ~0,01), acima da punição de posse da Argentina (−0,01 por passo). Atravessar o campo rumo à bola = +10.
3. **Risco conhecido:** como só paga sem a bola, a rede pode aprender a seguir quem está com a bola sem tomar dela.
   Mesmo assim é melhor do que fugir da bola; se acontecer, o próximo passo é pagar mais pela roubada (`steal`).
4. Nada mais mudou. Retomado do checkpoint da partida 207; cópia em `runs/dqn/rede_v5.1_partida207.pt`.
5. O que observar: posse do Brasil, chutes, e a recompensa por partida (agora inclui o termo novo; não comparar
   com a de antes).

Acompanhamento v5.2:
- **Partidas 208–221 (v5.2 no Lenovo):** só 14 partidas, sem conclusão. Exibição após a 215: 0-0, posse BRA 22%,
  0 chutes, 8 ações (1-0-1-1-1 em 52%).

## 2026-12-05 ~00h10: treino do DQN passou do Lenovo para o Asus (pedido do Max)

1. **Lenovo:** treino parado na partida 221 (conferido: nenhum processo sobrando). Os arquivos de `runs/dqn/` ficaram
   como estavam; a partir daqui o log e o checkpoint que valem são os do Asus.
2. **Asus:** o PPO `ppo17lenovo` ainda rodava (rodada 969); parado a pedido do Max (laço `treino.ps1` e o `train.py`).
   A tarefa agendada `treino-snesrl` já estava desativada, então ele não volta sozinho. A página de status
   (`status_server.py`, porta 7011) ficou no ar. Nada em `runs\ppo17lenovo` foi alterado além de uma linha no `train.log`.
3. **Copiado para `C:\snesrl\snesAgent\rl`:** `snesrl/run.py`, `snesrl/run_dqn.py` (arquivos novos lá; o `iss_env.py`
   já era idêntico), `runs/dqn/` (rede.pt, treino.log e as duas cópias de rede) e este arquivo.
4. **Como roda lá:** `C:\snesrl\treino_dqn.ps1`, iniciado por WMI (fora da sessão SSH), prioridade abaixo do normal,
   log em `C:\snesrl\snesAgent\rl\runs\dqn\treino.log`. Sem tarefa agendada: se o Asus reiniciar, é preciso subir de
   novo (o comando está no cabeçalho do script).
5. **Velocidade:** ~66 s por partida no Asus (i7-3610QM, 7,5 GB de RAM), contra ~20 s no Lenovo. 50 partidas ≈ 55 min.
6. Nenhuma mudança no código nem nas recompensas (v5.2, `chase_ball=10`, epsilon 0,3). Retomado na partida 222; o
   replay recomeçou vazio.

Acompanhamento v5.2 no Asus:
- **Partida 250 (~00h32, Asus):** 227–250: gols 0-19, 11 empates, posse BRA 7,7%, 1 chute, Q −0,63, ~11 ações por
  partida (mais usada ~36%). Em ~40 partidas com `chase_ball=10` ainda sem efeito na posse; a recompensa média
  (−14,4) também não subiu, sinal de que a rede ainda não está correndo para a bola. Sem mudança; reavaliar na 300.
- **Partida 684 (2026-12-05 ~08h43, Asus; treino rodou a noite toda sem erro):** blocos de 100 partidas:
  285–384: gols 0-66, 47 empates, posse BRA 7,6%, 2 chutes, recompensa −12,6.
  385–484: gols 1-53, 57 empates, posse 7,5%, 2 chutes, recompensa −7,7.
  485–584: gols 0-66, 52 empates, posse 8,7%, 1 chute, recompensa −12,0.
  585–684: gols 1-61, 50 empates, posse 7,7%, 2 chutes, recompensa −11,8.
  Nenhuma tendência em ~460 partidas com `chase_ball=10`: posse parada em ~8%, nenhuma vitória, Q em −0,7.
  Conclusão: o DQN v5.2 não está aprendendo; mais partidas iguais não devem mudar isso.
- **08h45, queda e correção:** ao copiar `rede.pt` do Asus para o Lenovo (para o Max ver a rede jogando), o `scp`
  estava lendo o arquivo na hora em que o treino ia trocá-lo; o Windows negou a troca (`PermissionError`) e o
  `run_dqn.py` caiu na partida 686. Nada se perdeu além do replay (checkpoint da 685 intacto).
  **Mudança no código:** a troca `rede.tmp → rede.pt` agora tenta de novo por até 30 s em vez de derrubar o treino.
  Treino retomado no Asus da partida 685. No Lenovo: `runs/dqn/rede.pt` passou a ser a rede da partida 685 do Asus;
  a rede local da partida 221 ficou em `runs/dqn/rede_v5.2_partida221_lenovo.pt`.
- **Partida 685, exibição no Lenovo:** 0-0, posse BRA 8%, 0 chutes, 5 ações (4-1-0-1-1 em 87%).

## v6 — 2026-12-05 ~08h57: o treino passa a usar as partidas jogadas pelo Max (decisão do Max)

1. **Motivo:** em 697 partidas o agente quase nunca teve a bola (posse ~8%, 2 gols), então o replay não tinha
   exemplos de dominar, passar, chutar e marcar. As partidas do Max têm.
2. **Conversão (`scripts/demos_para_dqn.py`, novo):** cada demo de `rl/demos` é jogada de novo no emulador com as
   mesmas ações (semente, adversário e nível gravados), no ambiente do `run_dqn.py`. A tela sai em 84x84, a RAM vem
   junto e a recompensa é a do `RECOMPENSA` atual (inclui `chase_ball=10`). A RAM reproduzida é comparada passo a
   passo com a gravada: nas 14 demos contra a Argentina no nível 1 bateu 900 de 900 passos. Resultado em `rl/demos_dqn`.
   A ação "direção + um botão" vira a combinação equivalente das 144 do DQN.
3. **As 14 demos usadas** (20/11, Brasil x Argentina nível 1, o mesmo jogo do treino): 6 vitórias, 8 gols a favor,
   1 contra, posse 11–31%, 21 chutes, recompensa de −7 a +51 por partida (o agente faz −12 em média).
4. **No treino (`run_dqn.py`):** as demos ficam numa memória fixa separada (`carregar_demos`), nunca sobrescrita.
   Cada passo do Max é uma decisão de 1 passo (as do agente duram 4). De cada lote de 32, **8 vêm das demos**
   (`LOTE_DEMOS`) e 24 do agente. `MAX_DEMOS = 40` (prioridade: Argentina nível 1, depois gols e recompensa).
5. Nada mais mudou: rede, recompensas, epsilon 0,3, n-step 10. Sem termo de imitação por enquanto; se em ~100
   partidas a rede não mudar, o próximo passo é a margem do DQfD (punir nota maior para ação diferente da do Max).
6. **Teste no Lenovo** (cópia da rede da 685, 2 demos): 7 partidas, carrega, treina e a perda fica normal.
7. **Asus:** treino parado na partida 697 e retomado com a v6 (carregou "14 partidas do Max, 12600 decisoes").
   Não ficou cópia da rede de antes da v6 no Asus; a mais próxima é a da partida 685 no Lenovo (`runs/dqn/rede.pt`).
8. **Pendente:** as 184 demos de nível 5 (outros adversários) estão sendo convertidas no Lenovo. Só entram se eu
   copiar para o Asus e reiniciar o treino; decidir depois de ver o efeito das 14.

Acompanhamento v6:
- **Conversão das demos de nível 5 (Lenovo, ~09h20):** as 184 convertidas; 179 reproduziram os 900 passos e 5
  divergiram no meio (cortadas em 177–894 passos). Total em `rl/demos_dqn`: 198 arquivos, ~1 GB.
  Resumo das 184: gols 2-80, posse média 40%, 10 chutes, recompensa média −4,3 (de −32 a +34). São bem piores como
  exemplo do que as 14 contra a Argentina nível 1 (8-1 em gols): no nível 5 o Max tem a bola mas quase não finaliza
  e sofre muitos gols. **Não foram para o Asus**; continuam fora do treino até ver o efeito das 14.
- **Exibição da rede da partida 735 (v6, 38 partidas com demos):** 0-1, posse BRA 27%, 0 chutes, **1 ação só**
  (2-1-1-1-0 em 100%).

### Diagnóstico de 2026-12-05 ~09h50 (pergunta do Max: a CNN não consegue memorizar os cenários?)

Rede da partida 735; 900 estados de 4 partidas jogadas com epsilon 0,3 e 900 estados das demos
(script: scratchpad `diag_v6.py`).

1. **A rede distingue os cenários.** O Q médio muda muito de um estado para outro (desvio 1,69). As saídas da CNN são
   bem diferentes entre estados (cosseno médio 0,12; na v4 era 0,93–0,97) e uma sonda linear lê nelas a posição da
   bola (correlação 0,90 em x, 0,94 em y) e a posse (0,80). Nenhuma unidade morta na CNN. Então não é a CNN.
2. **O que não depende do estado é a preferência entre ações.** Decomposição do Q: diferença fixa entre ações (igual
   em todo estado) 0,186; parte que muda com o estado 0,067 → **88% da preferência por ação não depende do estado**
   (90% nos estados das demos). A melhor ação é a mesma (2-1-1-1-0) em 100% dos 900 estados, com folga de 0,21 para
   a segunda. Trocar as telas ou a RAM entre estados muda o Q em 1–2 pontos, mas muda a melhor ação em só 1% deles.
3. **Nas densas a informação se perde em parte:** 59% das 256 unidades finais mortas, cosseno 0,99 entre estados.
4. **Demos:** a ação do Max fica em média na posição 19 de 144 (acaso = 72), entre as 10 melhores em 36% e nunca é a
   melhor. A rede dá V = +0,59 para demos com a bola, −0,49 sem a bola e −1,14 para os estados do agente: ela
   aprendeu **que** ter a bola é bom, não **o que apertar**.
5. **Causa provável (interpretação minha):** (a) com 144 ações e uma saída por ação, cada ação é treinada só quando
   foi a escolhida; ao acaso isso dá ~0,5 vez por partida por ação (mediana de 2 vezes em 4 partidas). (b) O retorno
   dos próximos 2,7 s (n-step 10) depende muito da situação e quase nada da ação de 0,27 s tomada agora, ainda mais
   com 30% de acaso nas 9 decisões seguintes. Resultado: a rede acerta V(s) e a vantagem vira uma média fixa por
   ação. A média favorece "apertar todos os botões de bola", e o argmax escolhe isso sempre.
6. **Por que o PPO variava:** a política do PPO é sorteada de uma distribuição (e o bônus de entropia a mantém
   espalhada), então ele varia mesmo sem saber muito; e usava ação fatorada (direção + botão), em que toda decisão
   treina as duas saídas. O DQN joga sempre o argmax: qualquer viés fixo vira 100% da mesma ação.
7. **Proposta (v7, aguardando o Max):** cabeças separadas — direção (9) e botão (5, como nas demos e no PPO) — em
   vez de 144 combinações, para toda decisão treinar a escolha de direção; mais a margem do DQfD nas demos; n-step
   menor (3) para o crédito da ação não se diluir.

## v7 — 2026-12-05 ~10h00: cabeças de direção e botão, n-step 3; teste no RunPod (decisão do Max: itens 1 e 3)

1. **Ações:** de 144 combinações `[direção, A, B, X, Y]` para 45 `[direção, botão]` (um botão por vez, `action_mode
   ="single"`, como no PPO e nas demos). **Rede:** as 144 saídas viraram duas cabeças, direção (9) e botão (5):
   `Q = V + (Ad − média) + (Ab − média)`. Toda decisão treina a escolha da direção e a do botão; a melhor ação é a
   melhor direção com o melhor botão. O resto do código (replay, Double DQN) não mudou, porque a rede devolve a tabela
   das 45 notas.
2. **n-step de 10 para 3** (~0,8 s em vez de ~2,7 s), para o efeito da ação tomada agora não se diluir.
3. **Não entrou** a margem do DQfD (item 2 da proposta; o Max pediu só 1 e 3). As demos continuam como na v6
   (8 de cada 32 do lote); ao carregar, o índice antigo de 144 vira `[direção, botão]`.
4. **GPU:** `DISPOSITIVO` (cuda se houver). **Medida nova no log, por partida:** `fixo X% melhores N` = em 256
   situações do replay, que fração da preferência entre ações é fixa (igual em toda situação) e quantas ações
   diferentes são a melhor em alguma delas. Na v6 (partida 735) o equivalente era 88% e 1 ação.
5. Rede de formato novo: treino do zero. No Lenovo, `runs/dqn` (cópias da v6 vindas do Asus) virou `runs/dqn_v6`.
   **O treino v6 no Asus continua rodando, com o código antigo; não foi tocado.**
6. Teste no Lenovo (8 partidas, 2 demos): roda; nas primeiras partidas com treino `fixo` caiu de 100% para ~37%.
7. **RunPod:** pod `wneyhvndtnvc0j`, RTX 3090, US$ 0,22/h (3070, 3080 e A4000 sem vaga). Pacote
   `dist/snesrl-dqn7.tar.gz` + as 14 demos. O emulador confere com o Windows (hash 3600:63421ac8a605).
   ~5 s por partida com treino. Dois treinos em paralelo, 1000 partidas cada:
   `runs/dqn` (v7 **com** as demos) e `runs/dqn_semdemos` (v7 **sem** demos, controle).
   Trava de custo: o pod para sozinho 60 min depois do fim dos treinos, ou em ~4 h no máximo.

Acompanhamento v7 (RunPod):
- **Orientação do Max (10h02):** o RunPod é só para estudar se as melhorias acontecem (rede ligando situação à
  ação); não é para ficar treinando lá indefinidamente.
- **Partida ~62, diagnóstico no pod (`scripts/diag_dqn.py`, novo; `scripts/resumo_dqn.py`, novo):**

  | Medida | v6 (partida 735) | v7 sem demos (68) | v7 com demos (62) |
  |---|---|---|---|
  | Preferência entre ações que é fixa | 88% | 61% | **6%** |
  | Ações diferentes que são a melhor em 900 situações | 1 | 17 | **39** |
  | Jogando sem acaso: ações diferentes por partida | 1 | 9–12 | **24–31** |
  | Ação mais usada sem acaso | 100% | ~52% (esquerda+A) | 12–29% |
  | Trocar as telas muda a melhor ação em | 1% | 49% | 93% |
  | Trocar a RAM muda a melhor ação em | 1% | 47% | 68% |
  | Ação do Max é a melhor da rede em (acaso 2%) | 0% | 2% | **28%** |
  | Mesma direção do Max (acaso 11%) / mesmo botão (acaso 20%) | – | 10% / 8% | **42% / 55%** |

  Com demos e com a bola, as preferidas são direita+Y e direita (correr para o ataque); sem a bola variam.
  Resultado em campo ainda igual (0 gols, posse 11–13%, quase nenhum chute). É cedo (62 partidas): a v5 também
  variava no começo e depois fixou; falta ver se isto se mantém em 300+ partidas.
- **Partidas 100–417 (v7 no pod):** com demos, `fixo` ficou em 13–17% e ~37 melhores ações em todos os blocos de 50
  (não voltou a travar; a v5 já tinha travado a esta altura). Sem demos: 36–45% e ~22. Em campo sem melhora: com
  demos, gols 2-180 em 373 partidas, 1 vitória, posse 9–11%, 2–4 chutes a cada 50 partidas.
  Exibições no Lenovo: rede 278 → 0-0, 39 ações (a mais usada 11%); rede 373 → 0-0, 32 ações (12%), posse 15%.
  O Max notou muito chutão e carrinho (botão A); a medição dos botões foi interrompida e está pendente.
- **Falha na recompensa de perseguir (`chase_ball`):** a partida 404 do treino com demos deu recompensa **+259,44**
  com placar 0-1 e posse de 6%. Só o termo de perseguição chega a esse tamanho: com peso 10, cada "salto" do jogador
  controlado na direção da bola (troca de posição que não é corrida de verdade) rende até +10. É um caso em ~400
  partidas, mas distorce as notas (o Q médio daquela partida foi 6,7 contra ~1). Pendente: limitar o passo de
  perseguição ao que um jogador consegue correr numa decisão.

## 2026-12-05 — fim do estudo no RunPod; v7 volta para o Asus

Pedido do Max: "coloque no asus novamente, pare no runpod, eu vi que está evoluindo".

- **RunPod, números finais.** v7 com demos parou na partida 571: parte fixa da preferência 13–15%, ~37 melhores
  ações diferentes, 2 gols a favor em ~570 partidas, posse ~10%. Controle sem demos parou na 621: parte fixa
  37–45%, ~22 melhores ações. Conclusão do estudo: as cabeças separadas (direção + botão) com n-step 3 acabaram com a
  "ação única" da v6 (88% fixa), e as demos ajudam a manter a escolha ligada à situação. O resultado em campo ainda
  não mudou.
- **Pod parado** (`podStop`, estado EXITED, ~51 min nesta última subida, ~US$ 0,19). Não foi apagado: o volume
  continua lá. Apagar é decisão do Max.
- **Cópias no Lenovo:** `runs/dqn` (v7 com demos, partida 571; cópia `rede_v7_partida571_runpod.pt`) e
  `runs/dqn_v7_semdemos` (controle, partida 621).
- **Asus:** a v6 foi parada na partida 788 e guardada em `runs\dqn_v6` (`run_dqn.py` antigo em
  `snesrl\run_dqn_v6.py.bak`). A v7 foi copiada (`run_dqn.py`, `rede.pt` da partida 571, `treino.log`, scripts;
  MD5 conferido) e o treino retomado por `C:\snesrl\treino_dqn.ps1`, com as 14 demos contra a Argentina nível 1.
  Nada mudou no código nem na recompensa; epsilon segue 0,30.
- **Primeiras partidas no Asus (572–577):** sem erro; ~68 s por partida com treino (CPU). A memória de repetição
  recomeça vazia (não vai no checkpoint), então "fixo" e "melhores" das primeiras partidas (27%/26, 22%/27) são
  medidos sobre poucas situações e não se comparam ainda com os do pod.
- **Em aberto, esperando o Max:** 4 atualizações por decisão, medir o uso dos botões (chutão/carrinho no A),
  limitar o pagamento da perseguição por decisão (partida 404 do pod: +259 com placar 0-1), duas redes para o
  Double Q, 4 atores para uma rede.
- **Pod apagado** (`podTerminate`, a pedido do Max, depois de conferir as cópias no Lenovo); a conta ficou sem pods. `~/.snesrl_runpod.json` ainda aponta para o pod antigo: para voltar ao RunPod é preciso criar outro com `scripts/runpod_create.ps1`.
- **Exibição (só no Lenovo):** `run_dqn.py` ganhou `--partidas N` (sem `--treinar`: joga N partidas seguidas com sementes diferentes). Não afeta o treino; a cópia do Asus não foi alterada.
- **Painel da rede na exibição (só no Lenovo):** novo `snesrl/painel_rede.py`; `run_dqn.py --tela` abre ao lado do jogo um painel com a tela de entrada, a RAM, os mapas das 3 camadas da CNN, as duas densas e as saídas (direção e botão escolhidos em destaque, com linhas dos neurônios que mais empurraram para a escolha). `--sem-rede` desliga. Não muda o treino nem a rede. Observação de um quadro só (rede 625): boa parte dos 32 mapas da conv 1 aparece apagada e 63 de 512 neurônios da densa 1 estavam ativos; vale medir com mais situações antes de concluir.

## 2026-12-05 (tarde) — pausa no Asus, tentativa de RTX 2000 Ada no RunPod

- Pedido do Max: "Pause no Asus, e suba em um RTX 2000 Ada, Runpod".
- **Asus pausado** na partida 770 (processos do treino encerrados; nada apagado). Rede e log copiados para `runs/dqn` do Lenovo (MD5 conferido). Do 572 ao 770 no Asus: 1 gol a favor, posse ~10%, parte fixa 11–15%, ~35 melhores ações.
- **RunPod:** a RTX 2000 Ada só existe na nuvem segura (US$ 0,24/h) e estava sem estoque. `scripts/runpod_create.ps1` ganhou `-Cloud SECURE`. Ficou uma tentativa automática a cada 60 s por 30 min.
- **RTX 2000 Ada continuou sem estoque; o Max escolheu a RTX 4070 Ti** (nuvem comunitária, US$ 0,19/h, 112 vCPUs, pod `vmu0cku2fs27sf`). Enviados os pacotes `snesrl-dqn7*.tar.gz` mais `rede.pt` (partida 770), `treino.log` e o `run_dqn.py` atual (MD5 conferido; hash do emulador igual ao esperado; 14 demos, as mesmas do Asus). Treino retomado com `--treinar -1`, ~5 s por partida (~700 por hora). Nada mudou na rede, na recompensa nem no epsilon (0,30). **Trava de custo:** o pod para sozinho 8 h depois do início (~US$ 1,50); o checkpoint fica no volume `/workspace`.
- **Medição: o epsilon 0,30 atrapalha?** Mesma rede (partida ~905), as mesmas 30 sementes, só jogando (sem treinar), em processos à parte no pod: com epsilon 0 → gols 3-6, 27 empates e 3 derrotas, posse 15,8%, 3 chutes; com epsilon 0,30 → gols 0-8, 23 empates e 7 derrotas, posse 10,0%, 1 chute. As ações sorteadas custam ~6 pontos de posse e a maior parte dos chutes. O epsilon do treino não foi alterado (só o Max decide).

## 2026-12-05 (noite) — epsilon 0,30 → 0,05

- Pedido do Max: "coloque 5% de epsilon" (depois da medição acima).
- `run_dqn.py`: `EPSILON_INICIO, EPSILON_FIM = 0.05, 0.05` (fixo). Nada mais mudou. Treino no pod parado na partida 997 e retomado do checkpoint com o arquivo novo (MD5 2989abe4… igual no Lenovo e no pod). Primeiras partidas (1003–1006): epsilon 0,05, posse 11–18%, 2 chutes em 4 partidas, sem erro. A cópia do Asus (pausado) continua com 0,30.
- Atenção ao comparar: a memória de repetição recomeçou vazia ao retomar, então "fixo"/"melhores" das primeiras dezenas de partidas são medidos sobre pouca memória. A posse deve subir só por haver menos ações sorteadas (na medição, ~10% → ~16% com a mesma rede); melhora de verdade é o que vier além disso.
- **Acompanhamento (partida 1270, epsilon 0,05):** posse estável em 14–16% (o efeito direto do epsilon) e chutes subindo: 1 por bloco de 25 antes, 2–7 nos primeiros blocos com 0,05, 10 em cada um dos blocos 1201–1225 e 1226–1250. O bloco 1226–1250 foi o melhor até hoje: 6 gols a favor e 4 vitórias. O seguinte (1251–1270) voltou a 1 gol; ainda é cedo para chamar de tendência. Novos: `scripts/pod_log.ps1` (log do pod; `-Seguir`, `-Resumo`) e `scripts/pod_rede.ps1` (baixa a rede do pod com MD5 conferido).
- **Acompanhamento (partida 1757): a melhora não se sustentou.** Pico entre 1226 e 1425 (6, 3, 2, 2, 1, 2, 2, 3 gols a favor por bloco; até 12 chutes por bloco; posse até 18,7%). De 1426 a 1757: 0–1 gol por bloco, 1–7 chutes, posse voltando a 12–14%, Q caindo para perto de 0. Os chutes forçados pela regra anti-cera subiram de ~3–8 para 12–21 por bloco (a rede passou a segurar/parar mais). O checkpoint do pico não existe mais (rede.pt é sobrescrito a cada partida).
- **Histórico de redes (não muda o treino):** no pod, `/workspace/historico.sh` guarda uma cópia de `rede.pt` a cada 100 partidas em `runs/dqn/historico/rede_<partida>.pt` (~30 MB cada; volume com 9,2 GB livres). Primeira: `rede_1700.pt`. Assim, se houver outro pico, dá para voltar a ele.
- **Acompanhamento (partida 2007):** a piora continuou. De 1776 a 2000: 0–1 gol por bloco, 1–5 chutes, posse de volta a 10,5–13,8% (o mesmo nível de quando o epsilon era 0,30), Q em torno de 0. A parte fixa (8–15%) e as ~36 melhores ações seguem iguais: a rede continua reagindo à situação, mas o que ela aprendeu no pico se perdeu. Nada foi alterado no treino; histórico de redes a cada 100 partidas em `runs/dqn/historico` no pod.
- **Acompanhamento (partida 2529):** sem recuperação. De 2251 a 2525: 0–1 gol por bloco, 0–5 chutes, posse 8,8–11,2% (abaixo até da fase com epsilon 0,30), Q levemente negativo. Leitura: com epsilon 0,05 a rede viu menos situações novas; depois do pico, a memória de repetição passou a ter quase só as jogadas dela mesma e o aprendizado regrediu. Redes de cada 100 partidas desde a 1700 guardadas no pod (`runs/dqn/historico`). Nada alterado; o pod para sozinho ao completar 8 h.
- **Acompanhamento (partida 2782): defeito na recompensa voltou com força.** Nenhum gol a favor desde a partida 2525. Partidas com recompensa acima de +30 sem gol: 280 (+146), 404 (+259), 826 (+135), 1372 (+120, placar 0-3), 1395 (+220), 2269 (+138), 2564 (+130) e **2724 (+693, placar 0-0, posse 3%/1%, Q médio 39,7)**. Causa provável: o termo `perseguir` (`chase_ball=10`, `iss_env.py` linha ~862) paga 10 × deslocamento/1856 por passo sem limite; quando a posição do jogador controlado salta (reposicionamento com a bola ainda "em jogo"), um único passo paga vários pontos. Uma partida normal soma de −5 a −15; essas valem dezenas de partidas e puxam o Q para cima de forma errada. Duas delas (1372 e 1395) caíram logo antes do fim do pico. Proposta (não aplicada, espera o Max): limitar o deslocamento contado por passo (ex.: 12 pixels em 4 quadros).

## 2026-12-05 (noite) — limite na perseguição

- Pedido do Max: "Limite a perseguição".
- **Medição antes de mudar** (4 partidas com ações sorteadas no Lenovo): o jogador controlado anda até ~5 px por passo (mediana), 13 px no percentil 99, 20 px no 99,9; o termo de perseguição por passo fica entre −14 e +19,5 px. Nenhum salto nessas 4 partidas: os saltos que pagaram +693 são raros.
- **Mudança:** `RewardConfig.chase_step_max` (novo, em `snesrl/envs/iss_env.py`; 0 = sem limite, padrão, então o PPO e o resto não mudam) corta o deslocamento contado por passo em ±chase_step_max pixels. `run_dqn.py`: `chase_step_max=16.0`. Teste com um salto falso de 1000 px em todo passo: sem limite, 300 passos somaram +893; com limite, +13,3 (maior passo +0,21 com os outros termos).
- **Pod:** treino parado na partida 2822 e retomado do checkpoint com os dois arquivos novos (MD5 864682b9… e 50d66166… iguais no Lenovo e no pod); um único processo de treino rodando, sem erro. Epsilon segue 0,05. A trava de 8 h e a cópia das redes a cada 100 partidas continuam. A cópia do Asus (pausado) não tem essa mudança.

## 2026-12-05 (noite) — RunPod parado, v7 volta ao Asus

- Pedido do Max: "pare no runpod, e traga para o asus".
- **Pod:** treino parado na partida 3141 (checkpoint 3141, MD5 bce54ab8…); cópia das redes a cada 100 partidas também parada. Baixados para o Lenovo `runs/dqn/rede.pt`, `treino.log`, `historico/rede_1700.pt` … `rede_3100.pt` e a cópia `rede_v7_partida3141_runpod.pt`. Pod `vmu0cku2fs27sf` parado (`podStop`, EXITED; ~3,3 h, ~US$ 0,65). **Não foi apagado**: o volume continua (cobrança pequena de armazenamento). Apagar é decisão do Max.
- **Resultado do período no pod (770–3141):** com epsilon 0,30 até 997, sem melhora; com 0,05, pico em 1226–1425 (até 6 gols e 4 vitórias num bloco de 25) e depois queda até ~0 gol e posse 9–11%; o limite na perseguição (desde 2822) ainda não mostrou efeito em ~320 partidas.
- **Asus:** cópias de segurança `snesrl\run_dqn_v7eps30.py.bak`, `snesrl\envs\iss_env.py.bak`, `runs\dqn\rede_partida770_asus.pt`, `runs\dqn\treino_ate770_asus.log`. Copiados `run_dqn.py` (epsilon 0,05, `chase_step_max=16`, `--partidas`, painel), `envs\iss_env.py` (`chase_step_max`), `painel_rede.py`, `rede.pt` (3141) e `treino.log`; MD5 conferido nos quatro. Treino retomado por `C:\snesrl\treino_dqn.ps1`. O PPO e o `status_server` do Asus não foram mexidos.
- **Asus rodando:** "checkpoint carregado … 3141 partidas", "demos: 14 partidas do Max", partidas 3142 e 3143 sem erro (8–10 s antes de começar a treinar; ~70 s por partida com treino).
- **Pod `vmu0cku2fs27sf` apagado** (`podTerminate`, a pedido do Max); a conta ficou sem pods. Tudo o que importava já estava no Lenovo e no Asus. `scripts/pod_log.ps1` e `scripts/pod_rede.ps1` só funcionam com um pod novo (`scripts/runpod_create.ps1`).

## 2026-12-06 — memória de repetição 20.000 → 100.000 telas

- **Acompanhamento antes (3141–3932, no Asus):** posse ~10%, 0–2 gols a cada 50 partidas, fixo 5–7%, ~41 melhores ações. Sem evolução.
- **Diagnóstico:** `MEMORIA = 20_000` telas, uma por passo do ambiente (900 por partida), cabia só ~22 partidas, menos que o intervalo entre dois gols da rede. Um gol do agente saía da memória antes do próximo, e o que ela aprendia com ele se perdia (esquecimento rápido).
- Pedido do Max: "aumente a memória para 100 mil".
- **Mudança:** `run_dqn.py`: `MEMORIA = 100_000` (~110 partidas, ~25.000 decisões; 84×84×3 = 21 KB por tela, ~2,1 GB). MD5 c7c867ed… igual no Lenovo e no Asus. Cópia da versão anterior no Asus: `snesrl\run_dqn_mem20k.py.bak` (864682b9…). Nada mais mudou (epsilon 0,05, `chase_step_max=16`, mesmas demos).
- **Asus:** treino parado na partida 3932 e retomado do checkpoint por `C:\snesrl\asus_reinicia.ps1` (marcador no log). A memória recomeça vazia (não é salva no checkpoint): partidas 3933–3936 sem treino, 3937 em diante treinando, sem erro, ~72 s por partida.
- **RAM (partida 3939):** python do treino com ~3,0 GB reservados e 0,9 GB em uso; 1,2 GB livres de 7,5 GB. A memória enche em ~110 partidas (~2 h) e vai ocupar mais ~2 GB de RAM física: pode haver paginação e o treino ficar mais lento. Vigiar; se ficar lento demais, voltar para ~60.000.
- Max perguntou sobre usar a placa de vídeo do Asus: não dá (GT 630M Fermi; o PyTorch atual não aceita). O Pichau (RTX 5060 Ti 16 GB, 31 GB de RAM) serviria, mas o Max decidiu: "Não, fica no Asus".

## 2026-12-06 — v8: sem perseguição, imitação das demos (DQfD), treino no Lenovo

- **Diagnóstico do Q positivo** (pergunta do Max: "se ele quase nunca ganhou, como o Q sai positivo?"). Medido com a rede 4005 em 2 partidas (sementes 11 e 12, ambas 0-0): o retorno real descontado a partir de cada decisão foi **+0,49 e +0,34** (positivo em 91% e 85% das decisões), e a rede previa +0,66 e +0,20. Ou seja, o Q estava certo. Com GAMMA 0,99 por passo, o horizonte é de ~100 passos (~7 s), e nesse prazo o termo **perseguir** (+6,8 e +7,0 por partida, o maior de todos) pagava mais do que os gols e o empate (−5 no último instante) custavam. A rede tinha aprendido a perseguir a bola, não a ganhar.
- **Treino no Asus parado** na partida 4024 (rede MD5 5f384161…, cópia `runs/dqn/rede_v7_partida4024_asus_comperseguicao.pt` no Lenovo; código anterior em `snesrl/run_dqn_v7_comperseguicao.py.bak`). Nada mais mexido no Asus (PPO e status_server intactos).
- Pedidos do Max: "melhor tirar essa pontuação de perseguir" e "sim, pause lá no asus e inicie aqui".
- **Mudanças em `run_dqn.py` (v8):**
  - `chase_ball = 0` (era 10). Ir na bola passa a valer só pelo que vem depois: roubada, posse, avanço e gol.
  - **Perda de imitação (DQfD)** em `perda_margem`: nas 8 decisões do Max de cada lote, soma `max_a[Q + folga] − Q(ação do Max)`, separada na direção (com o botão dele) e no botão (com a direção dele). `MARGEM = 0,8`, `PESO_IMITACAO = 1,0`. A perda do Q continua.
  - **Pré-treino** (`pre_treinar`): 5.000 atualizações só com as demos, antes de jogar, feitas uma vez (marcado no checkpoint como `pre_treino_feito`).
  - **Log:** `imita dir X% bot Y%` (`medir_concordancia`): em 1.000 decisões das demos, em quantas a melhor ação da rede tem a mesma direção e o mesmo botão que o Max.
  - Demos regravadas com a recompensa nova em `demos_dqn_v8` (`scripts/demos_para_dqn.py --out demos_dqn_v8`; só as 14 contra a Argentina nível 1; 900/900 passos reproduzidos em todas). Placar delas: 8 gols a favor e 1 contra, 6 vitórias. A recompensa agora vai de −15,9 a +34,8. `demos_dqn` (com 184 arquivos de nível 5, todos sem nenhum botão apertado) não é mais usada.
- **Antes da mudança** (rede 4024): concordância de 35% na direção e 55% no botão; perda de margem 1,72.
- **Lenovo:** Ryzen 7 7735HS (16 threads), 13,7 GB de RAM. O treino roda pelo `scripts/treino_lenovo.ps1` (sem janela, prioridade BelowNormal) e a saída vai para `runs/dqn/treino_atual.log` (erros em `treino_erros.log`). Epsilon segue 0,05, memória de 100 mil telas, GAMMA 0,99 (mudar uma coisa de cada vez; aumentar para 0,997 se ela tiver bola mas não pensar em gol).

## 2026-12-06 — v8: gamma 0,99 → 0,997

- **Acompanhamento da v8 (4025–4180, sem perseguição e com imitação):**
  - posse do Brasil subiu de ~10% (v7) para ~30–40% logo após o pré-treino, depois caiu e se estabilizou em ~21%;
  - chutes subiram de ~2 para 5–6 por bloco de 25;
  - fixo caiu de 53% para ~17–24%;
  - concordância com as demos de 99–100%;
  - gols: 1 a favor em ~155 partidas, ~14–15 contra por bloco;
  - ~19–22 s por partida no Lenovo.
- **Exibições:** rede 4030: posse ~30%, 0 gol. Rede 4067: 1-1 numa partida, posse média 28%. Rede 4162: posse 21%, 1 chute em 5 partidas. A rede vai na bola, mas não sabe o que fazer com ela.
- **Partidas repetidas:** as sementes 4162 e 4164 deram partidas idênticas (o mesmo vale para 4030/4031 e 4032/4033 numa exibição anterior). O jogo pode ter poucos começos possíveis; investigar depois, porque isso reduz a variedade do treino.
- Pedido do Max: "sim, mude o gamma para 0,997".
- **Mudança:** `GAMMA = 0,997` por passo do ambiente. O horizonte efetivo vai de ~100 passos (~7 s) para ~333 (~22 s): um gol a 20 s pesa 0,997³⁰⁰ ≈ 40% em vez de 5%. O valor do Q deve crescer em módulo. As demos são carregadas de novo ao retomar, então o desconto delas já sai com o gamma novo.
- **Treino:** parado na partida 4180 (cópia `runs/dqn/rede_v8_gamma099.pt`) e retomado do checkpoint; o pré-treino não se repete (marcado no checkpoint). As partidas 4181 e 4182 rodaram sem erro. A saída da v8 até a 4180 foi acrescentada ao fim do `runs/dqn/treino.log`, com um marcador.

## 2026-12-06 — v9: replay prioritário (PER) e potencial da posição da bola

- **Avaliação antes de mudar** (pedido do Max: "parece que a IA não tá aprendendo; verifique se é necessário outra implementação e seguir do zero"). 20 partidas fixas (sementes 900000–900019), epsilon 0:

  | Rede | Gols | V/E/D | Posse BRA | Chutes |
  |---|---|---|---|---|
  | v7, partida 4024 (com perseguição) | 0-11 | 0/12/8 | 11,6% | 3 |
  | v8, partida 4180 (gamma 0,99) | 0-13 | 0/8/12 | 22,2% | 9 |
  | **v8, partida ~4600 (gamma 0,997)** | **2-3** | **2/15/3** | 13,6% | 4 |

  **A rede está aprendendo**, sobretudo a defender: sofreu 3 gols contra 11–13 das outras e teve só 3 derrotas em 20. No treino isso não aparece porque o epsilon 0,05 (ações aleatórias) piora muito o resultado. Recomeçar do zero jogaria fora esse aprendizado.
- **Gols no treino por fase:** v7 com eps 0,3: 1 gol a cada 200 partidas; v7 com eps 0,05: 1/29 (o pico); v7 depois: 1/101; v8: 1/64. Vitórias: 4 em 576 partidas da v8.
- **Por que ela "não aprende com as vitórias":**
  1. Sorteio uniforme: um gol é 1 decisão entre ~25.000 na memória; cada decisão é sorteada ~24 vezes na vida e, com n-step 3, só as 3 decisões antes do gol recebem o valor real (o resto depende de estimativas encadeadas). Um gol a cada ~60 partidas quase não pesa.
  2. Nenhum sinal entre "tenho a bola" e "gol": `ball_progress` 0,1 por campo (o gol vale +10).
- Pedido do Max: "quando terminar a avaliação, faça a implementação que achar necessária".
- **Mudanças (v9):**
  - **Replay prioritário (PER)** em `Memoria`: a chance de sortear uma decisão é proporcional a (|erro do Q| + eps)^0,6, com peso de importância (beta 0,6) na perda. Decisão nova entra com a prioridade máxima. Demos com bônus de prioridade 0,1 (como no DQfD). As medições (fixo, concordância) usam sorteio uniforme. Constantes: `PRIORITARIO`, `PER_ALFA`, `PER_BETA`, `PER_EPS`, `PER_EPS_DEMOS`.
  - **Potencial da posição da bola** em `iss_env.py` (`ball_potential`, `potential_gamma`; padrão 0, o PPO não muda): `k·(γ·φ(depois) − φ(antes))`, com φ = posição da bola rumo ao gol adversário (0 a 1) quando a posse é do Brasil (bola solta conta para quem a teve por último) e a bola está em jogo; φ do estado final = 0. Não muda qual é a melhor política (Ng et al., 1999), só antecipa o sinal de levar a bola ao gol. `run_dqn.py`: `ball_potential=3`, `potential_gamma=0,997` (conferido igual a GAMMA). Teste com ações sorteadas: −0,5 e −0,8 por partida no total (quase só o desconto).
  - Demos regravadas em `demos_dqn_v9` (900/900 passos nas 14).
  - Cópias: `snesrl/run_dqn_v8.py.bak`, `snesrl/envs/iss_env_v8.py.bak`, `runs/dqn/rede_v8_final.pt` (partida 4626).
- **Treino:** retomado do checkpoint 4626 no Lenovo; partidas 4627–4632 sem erro, ~19 s por partida com treino. Epsilon segue 0,05 (só o Max muda).
- Partidas idênticas com sementes diferentes de novo (4628 = 4632). Pendente investigar.
- **Partidas repetidas, investigado:** não é defeito. O `reset` sorteia só 2 estados iniciais (saída do Brasil ou da Argentina) × 31 esperas iniciais (0 a 30 passos), ou seja, 62 começos possíveis. Sem epsilon (exibição, avaliação) a rede é determinística, então duas sementes que caem no mesmo começo dão a mesma partida. No treino o epsilon 0,05 já faz as partidas divergirem. Nada alterado.
- **Avaliação fixa** (20 sementes, epsilon 0, `scripts/avaliar_dqn.py`) passa a ser a medida principal de progresso, porque o resultado do treino é muito afetado pelo epsilon. Repetir a cada ~150 partidas.
- **Avaliação fixa da v9, partida 4775** (~150 partidas depois da mudança): gols 1-6, V/E/D 1/14/5, posse 16,8%, 5 chutes. A v8 final (~4600) tinha feito 2-3, 2/15/3, 13,6%, 4 chutes. Em 20 partidas a diferença está dentro do ruído: um pouco mais de posse e chutes, um pouco mais de gols sofridos. Treino 4676–4775: 1-55, posse 14,8%, 6 chutes (igual à v8). Ainda sem efeito claro; nada alterado. Próxima avaliação por volta da partida 4925.
- **Avaliação fixa da v9, partida 4925:** gols 0-7, V/E/D 0/13/7, posse 16,8%, **0 chutes**. Pior que a 4775 (1-6) e que a v8 final (2-3). Treino 4776–4925: 1-89, posse 13,3%, 11 chutes. Em ~300 partidas, o PER e o potencial não melhoraram o ataque.
- **Mudança:** `N_PASSOS` 3 → 6 (~1,6 s de recompensa real antes da estimativa), para o valor do gol e do avanço voltar mais rápido pelas decisões. O resto da v9 continua. Cópia `runs/dqn/rede_v9_nstep3.pt` (partida 4932); treino retomado do checkpoint.
- **Avaliação fixa, partida 5080** (n-step 6 há ~150 partidas): gols **0-15**, V/E/D 0/10/10, posse 14,6%, 4 chutes. Treino 4933–5080: 3-84, posse 14,2%, 23 chutes (mais chutes que antes, mas a defesa desabou).
- **Sequência das avaliações desde a v9:** 4626 (v8 final) 2-3 → 4775 1-6 → 4925 0-7 → 5080 0-15. A defesa piorou a cada avaliação depois da v9, sem ganho no ataque. **v9 desfeita.**
- **Mudança:** volta à configuração da v8: `PRIORITARIO = False`, `ball_potential = 0`, `N_PASSOS = 3`, demos de `demos_dqn_v8`. O código do PER e do potencial fica, desligado. Pesos de volta para a rede v8 final (`rede_v8_final.pt`, partida 4626), com a contagem de partidas e decisões continuando de 5088 (cópia da última v9 em `runs/dqn/rede_v9_final.pt`). A memória de repetição recomeça vazia. Próxima avaliação por volta da partida 5240, para ver se a v8 retomada mantém ou melhora o 2-3.

## Avaliação 5240 da v8 retomada e v8c: taxa de aprendizado 3e-5 (2026-12-06)

**Avaliação fixa** (20 seeds, epsilon 0):

| Rede | Gols | V/E/D | Posse | Chutes |
|---|---|---|---|---|
| `rede_v8b_5240.pt` (v8 retomada, partida 5240) | 0-18 | 0/9/11 | 19,1% | 1 |
| `rede_v8_final.pt` (v8, partida 4626), reavaliada | 8-10 | 2/14/4 | 17,5% | 9 |

- **Treino 5089-5246:** 158 partidas, gols 0-91, posse média 17,1%, 13 chutes.
- **O que isso mostra:** voltar à configuração v8 não segurou a política. Com a mesma configuração do v8, os pesos v8 final se degradaram em cerca de 150 partidas. A queda do v9 não foi só culpa do PER, do termo de potencial ou do n-step: a política deriva com o treino.
- **Pista:** `rede_v8_final.pt` é a melhor rede já avaliada.
  - A `rede_aval_atual.pt`, de poucas partidas antes, deu 2-3.
  - A diferença entre checkpoints vizinhos é grande.
  - Ou seja, a política oscila muito de um checkpoint para outro.

**Mudanças (v8c):**
- `TAXA_APRENDIZADO`: 1e-4 → 3e-5, para mudar a política mais devagar e reduzir a deriva.
- Ao carregar um checkpoint, a taxa do código passa a valer. Antes, valia a taxa gravada no estado do Adam.
- Treino retomado dos pesos `rede_v8_final.pt`, com os contadores mantidos (partida 5255, decisão 1182375).
- A rede anterior foi guardada em `rede_v8b_final.pt`; o código anterior, em `run_dqn_v8b.py.bak`.

**Próximo passo:**
- Avaliação fixa na partida ~5400.
- Se a rede piorar de novo em relação a 8-10, a próxima medida é guardar o melhor checkpoint por avaliação periódica e voltar a ele.

## Avaliação 5350 da v8c e v8d: avaliação fixa automática e melhor rede (2026-12-06)

**Avaliação fixa de `rede_v8c_5350.pt`** (cerca de 95 partidas depois da retomada da v8 final):
- resultado: gols 2-8, V/E/D 2/10/8, posse 15,4%, 5 chutes;
- treino v8c, 101 partidas: gols 6-59, posse 14,5%, 16 chutes.

**Leitura:**
- A taxa 3e-5 freou a deriva, mas não a evitou: a rede caiu de 8-10 para 2-8. A v8b, com taxa 1e-4, tinha caído para 0-18.
- O treino online afasta a rede da melhor política. Sem uma guarda, a rede que fica no fim é sempre pior do que a melhor que já passou.

**Mudanças (v8d), em `run_dqn.py`:**
- **Avaliação automática:** `avaliar_fixo(rede, env)` faz a mesma avaliação de `scripts/avaliar_dqn.py`. O treino a roda a cada `AVALIAR_CADA = 100` partidas e imprime uma linha `avaliacao partida N: ...` no log. Ela leva cerca de 5 min.
- **Nota da avaliação:** `nota_avaliacao` ordena por saldo de gols, depois gols feitos, depois chutes.
- **Melhor rede:** quando a nota supera a melhor até então, a rede é salva em `runs/dqn/rede_melhor.pt`. A melhor avaliação também fica gravada no checkpoint (`melhor_aval`).
- **Volta automática:** se o saldo de gols da avaliação ficar `VOLTAR_SE_PIOR = 8` ou mais abaixo do melhor, a rede e a rede alvo voltam aos pesos de `rede_melhor.pt`. O otimizador e a memória continuam os mesmos.
- **Ponto de partida da guarda:**
  - `rede_melhor.pt` recebeu os pesos da v8 final, com a avaliação 8-10.
  - O treino seguiu dos pesos atuais da v8c, a partir da partida 5359. A diferença de saldo era 4, então não voltou.
- **Backup:** `run_dqn_v8c.py.bak`.

**Observação:** ao juntar `treino_atual.log` em `treino.log`, as linhas `avaliacao` ficam de fora, porque o filtro pega só as linhas que começam com `partida`. O resultado de cada avaliação vai anotado aqui.
- **Avaliação automática, partida 5400:** gols 0-15, V/E/D 0/8/12, posse 14,4%, 5 chutes.
  - A guarda funcionou: a rede voltou aos pesos da melhor (8-10).
  - A avaliação levou 90 s, menos que os ~5 min estimados.
  - A deriva continua rápida: a rede caiu de 2-8 (partida 5350) para 0-15 (partida 5400) em cerca de 50 partidas, mesmo com taxa 3e-5.

## v10: EMA dos pesos, lote 64 e recompensa por faixas do campo (2026-12-06, partida 5439)

**Pesquisa feita antes**, a pedido do Max. Fontes:
- Google Research Football: arXiv 1907.11180 e 2309.12951;
- Implementing the DQN: arXiv 1711.07478;
- Policy Churn: Schaul et al., 2022, arXiv 2206.00730;
- CHAIN: arXiv 2409.04792;
- DQfD: arXiv 1704.03732.

O que a pesquisa diz:
- **Volume de jogo:** no Google Research Football, o DQN precisou de cerca de 20 milhões de passos para vencer o adversário fácil. Nós estamos em cerca de 5 milhões.
- **Quedas são esperadas:** no DQN, quedas depois de aprender são comuns ("esquecimento catastrófico"). A solução dos autores originais é guardar a melhor rede por avaliação, o que a v8d já faz.
- **Policy churn:** a ação gulosa do DQN muda em cerca de 10% das situações a cada atualização. A causa provável são atualizações com muita variância.
- **Recompensa CHECKPOINT:** 10 faixas, +0,1 cada, uma vez por partida. Ajuda muito o PPO e o IMPALA, mas pouco o DQN.

**Confirmação aqui:**
- A avaliação fixa é determinística: `rede_v8_final.pt` deu 8-10 três vezes.
- Mesmo assim, a rede que tinha acabado de voltar para a melhor, com 3 partidas de treino por cima (cerca de 675 atualizações, taxa 3e-5), deu 0-10 numa avaliação de teste.
- Ou seja, a oscilação é enorme e rápida: é o policy churn.

**Mudanças:**
- **A. Média móvel dos pesos (EMA, Polyak).**
  - `ema = 0,9998·ema + 0,0002·rede` a cada atualização, o que equivale a cerca de 5000 atualizações, ou cerca de 22 partidas.
  - A avaliação automática e `rede_melhor.pt` usam a EMA.
  - O agente continua jogando com a rede de treino.
  - Quando a avaliação manda voltar, a rede, a rede alvo e a EMA recebem a melhor.
  - A EMA vai para o checkpoint (`"ema"`).
- **B. Lote maior.** `LOTE` passou de 32 para 64 e `LOTE_DEMOS` de 8 para 16, mantendo 25% de demos. Objetivo: menos variância por atualização.
- **C. Faixas do campo adversário** (`checkpoint=1.0`, `checkpoint_regions=10` no `RewardConfig` de `iss_env.py`).
  - O campo de ataque, do meio ao gol, é dividido em 10 faixas. A divisão usa `attack_x`, e não a distância euclidiana ao gol como no Google.
  - Paga +1 na primeira posse do Brasil em cada faixa, por partida. A posse precisa ser real, com a bola em jogo.
  - Um gol do Brasil paga as faixas que ainda faltam.
  - O total é 10, o mesmo que um gol, na mesma proporção do Google.
  - O termo aparece como `faixas` em `reward_terms`.
- **Demos:** regravadas em `demos_dqn_v10`, com 900/900 passos reproduzidos em todas. A recompensa delas agora vai de −9,9 a +63,8.
- **Ponto de partida:** o treino retomou dos pesos da melhor rede (v8 final, 8-10), na partida 5439. A rede anterior ficou em `rede_v8d_final.pt`.
- **Backups:** `run_dqn_v8d.py.bak` e `iss_env_v8c.py.bak`.
- **Custo:** a partida sobe de cerca de 19 s para algo entre 25 e 30 s, por causa do lote 64. Ainda falta medir sem nada rodando em paralelo.
- **Avaliação v8d na partida 5400:** 0-15. A guarda voltou para a melhor (8-10).

## v10b: avaliação nos 60 começos, sem volta automática, lote 32 (2026-12-06, partida 5571)

**Avaliação automática na partida 5500 (v10, EMA):** gols 0-11, V/E/D 0/9/11, 7 chutes. A guarda voltou de novo para a "melhor" (8-10).

**Suspeita:** o 8-10 foi sorte, o maior entre cerca de 10 checkpoints avaliados com só 20 partidas cada.
- Uma partida só pode começar de 2 × 30 = 60 jeitos: os 2 pontapés iniciais × 1 a 30 quadros parados (0 e 1 quadro dão o mesmo começo).
- As 20 sementes repetiam começos.
- Para testar, criei a avaliação em todos os 60 começos:
  - `avaliar_fixo` foi reescrita;
  - `ISSEnv.reset` aceita `options={"noops": n}`;
  - `scripts/avaliar_dqn.py` foi refeito, agora em cima de `avaliar_fixo`.

**Resultado nos 60 começos:**

| Rede | 20 sementes | 60 começos | V/E/D | Chutes | Saldo |
|---|---|---|---|---|---|
| `rede_v9_4775.pt` | 1-6 | 4-24 | 3/37/20 | 8 | −20 |
| `rede_v8_final.pt` | 8-10 | 9-33 | 1/39/20 | 18 | −24 |
| `rede_aval_atual.pt` | 2-3 | 3-28 | 2/34/24 | 8 | −25 |
| `rede_v8c_5350.pt` | 2-8 | 5-32 | 2/32/26 | 13 | −27 |
| `rede_v8b_5240.pt` | 0-18 | 1-32 | 0/35/25 | 11 | −31 |
| `rede_v8_gamma099.pt` | 0-13 | 1-35 | 1/26/33 | 23 | −34 |

**Leitura:**
- Todas as redes estão na mesma faixa: cerca de 0,1 gol feito e 0,5 gol sofrido por partida.
- As "quedas" medidas com 20 sementes (8-10 → 0-18, 2-8 → 0-15) eram, em boa parte, ruído da amostra pequena e o efeito de escolher o maior valor ("maldição do vencedor").
- Não havia uma política boa sendo destruída pelo treino: o agente ainda não aprendeu a atacar em nenhum momento.
- A volta automática para a "melhor" travava o treino num checkpoint de sorte.
- O "policy churn" existe, mas o tamanho dele na nossa medida estava inflado pelo ruído.

**Mudanças (v10b):**
- **Avaliação automática** a cada 100 partidas, agora nos 60 começos. Leva cerca de 5 min sozinha e mais com o treino em paralelo.
- **Sem volta automática:** `VOLTAR_SE_PIOR = 0`. A melhor rede continua sendo salva em `rede_melhor.pt`, usando a EMA.
- **Lote de volta a 32** (8 de demos). O lote 64 dobrava o tempo da partida, de 19 s para cerca de 40 s, e a motivação dele (oscilação da política) era sobretudo ruído de medida.
- **Mantidos:** a EMA dos pesos (custo quase zero) e a recompensa por faixas, em teste.
- **Referência de melhor:** `rede_melhor.pt` passou a ser a `rede_v9_4775.pt`, com saldo −20 nos 60 começos.
  - A referência anterior está guardada em `rede_melhor_v8final_ref.pt`.
  - O treino seguiu dos pesos atuais da v10, guardados em `rede_v10_final.pt`.
  - Contagem na retomada: partida 5571.
- **Backup do código:** `run_dqn_v10.py.bak`.
- **Atenção:** as avaliações de 20 sementes anotadas antes desta seção não são comparáveis com as de 60 começos.
- **Avaliação automática na partida 5600** (v10b, EMA, 60 começos): gols 3-34, V/E/D 1/31/28, posse 20,0%, 24 chutes. Saldo −31; a melhor segue a v9 4775 (−20). Levou 242 s.
  - Comparada com as redes antigas: mais posse e mais chutes, que é o que a recompensa por faixas empurra. Ainda sem gols.
- **Avaliação automática na partida 5700** (60 começos): gols 5-23, V/E/D 3/36/21, posse 18,3%, 20 chutes. Saldo −18.
  - É a nova melhor; supera a v9 4775 (−20). Cópia em `rede_v10b_5700.pt`.
  - É a primeira vez que a EMA com faixas fica à frente das redes antigas. A melhora é pequena: 2 gols de saldo, dentro do que pode ser ruído.
- **Avaliação automática na partida 5800** (60 começos): gols 3-22, V/E/D 2/38/20, posse 19,4%, 18 chutes. Saldo −19.
  - A melhor segue a da partida 5700 (−18).
  - As duas últimas ficaram estáveis em −18/−19. A v10b se mantém no topo da faixa antiga (−20 a −34) e chuta mais do que as redes antigas (18 a 24 chutes contra 8 a 23).
- **Avaliação automática na partida 5900** (60 começos): gols 2-32, V/E/D 0/33/27, posse 20,1%, 22 chutes. Saldo −30.
  - A melhor segue a da partida 5700 (−18).
  - Série v10b: 5600 −31, 5700 −18, 5800 −19, 5900 −30.
  - Não há tendência clara. Mesmo com 60 partidas, redes vizinhas variam mais de 10 gols de saldo.
  - O ataque não sai de 2 a 5 gols por 60 partidas.
- **Avaliação automática na partida 6000** (60 começos): gols 7-19, V/E/D 3/43/14, posse 17,0%, 14 chutes. Saldo −12.
  - É a nova melhor e o melhor saldo já medido nos 60 começos. Cópia em `rede_v10b_6000.pt`.
  - Série v10b: −31, −18, −19, −30, −12.
  - Ainda oscila muito, mas três das cinco avaliações ficaram acima de todas as redes antigas (a melhor delas tinha −20).
- **Avaliação automática na partida 6100** (60 começos): gols 4-23, V/E/D 0/42/18, posse 17,2%, 23 chutes. Saldo −19.
  - A melhor segue a da partida 6000 (−12).
  - Série v10b: −31, −18, −19, −30, −12, −19. Média −21,5.
  - As redes antigas tinham média −27 (de −20 a −34).
  - Ganho pequeno e consistente: menos gols sofridos e mais chutes. O ataque ainda converte pouco.
- **Avaliação automática na partida 6200** (60 começos): gols 8-22, V/E/D 3/41/16, posse 16,7%, 21 chutes. Saldo −14.
  - É o maior número de gols feitos até agora. A melhor segue a da partida 6000 (−12).
  - Série v10b: −31, −18, −19, −30, −12, −19, −14.
  - Média das últimas 3: −15.
- **Avaliação automática na partida 6300** (60 começos): gols 15-18, V/E/D 6/45/9, posse 15,2%, 24 chutes. Saldo −3.
  - É a nova melhor, de longe. Cópia em `rede_v10b_6300.pt`.
  - Primeira vez com mais vitórias (6) do que um terço das derrotas (9), e o dobro de gols de qualquer avaliação anterior.
  - Série v10b: −31, −18, −19, −30, −12, −19, −14, −3.
  - Tendência clara de melhora desde a partida 6000.
- **Avaliação automática na partida 6400** (60 começos): gols 7-29, V/E/D 0/41/19, posse 15,0%, 28 chutes. Saldo −22.
  - A melhor segue a da partida 6300 (−3).
  - Série v10b: −31, −18, −19, −30, −12, −19, −14, −3, −22.
  - A oscilação entre redes vizinhas continua grande; o −3 pode ter sido um pico.
  - A média das últimas 4 é −14, contra −27 das redes antigas.
  - O número de chutes sobe (28, o maior até agora).
- **Avaliação automática na partida 6500** (60 começos): gols 8-37, V/E/D 0/33/27, posse 16,3%, 29 chutes. Saldo −29.
  - A melhor segue a da partida 6300 (−3).
  - Série v10b: −31, −18, −19, −30, −12, −19, −14, −3, −22, −29.
  - Depois do pico em 6300, duas quedas seguidas.
  - Os chutes continuam subindo (24 → 28 → 29) e os gols feitos se mantêm (7 a 8), mas os gols sofridos subiram (18 → 29 → 37).
  - Hipótese: a recompensa por faixas empurra para o ataque e a defesa fica descoberta.
  - Ação: esperar mais uma avaliação (6600). Se seguir abaixo de −20, testar faixas com peso menor (0,5).
- **Avaliação automática na partida 6600** (60 começos): gols 17-33, V/E/D 3/42/15, posse 16,4%, 27 chutes. Saldo −16.
  - São 17 gols feitos, o maior número até agora. A melhor segue a da partida 6300 (−3).
  - O saldo ficou acima do limite de −20, então as faixas continuam com peso 1,0.
  - Série de gols feitos desde 6000: 7, 4, 8, 15, 7, 8, 17. O ataque melhora.
  - Os gols sofridos seguem altos (29 a 37 nas três últimas). Vale acompanhar se a defesa volta.
- **Avaliação automática na partida 6700** (60 começos): gols 17-23, V/E/D 5/45/10, posse 14,8%, 30 chutes. Saldo −6.
  - É a segunda melhor da série. A melhor segue a da partida 6300 (−3).
  - Série v10b: −31, −18, −19, −30, −12, −19, −14, −3, −22, −29, −16, −6.
  - Média das últimas 5: −15. Gols feitos nas duas últimas: 17 e 17.
  - Checkpoint completo da partida 6700 guardado em `rede_v10b_6700_ck.pt` (rede de treino mais EMA).
- **Avaliação automática na partida 6800** (60 começos): gols 18-33, V/E/D 2/42/16, posse 15,3%, 33 chutes. Saldo −15.
  - Recorde de gols feitos (18) e de chutes (33). A melhor segue a da partida 6300 (−3).
  - Gols feitos nas três últimas: 17, 17, 18. O ataque está firme.
  - Gols sofridos nas três últimas: 33, 23, 33. A defesa oscila.
- **Avaliação automática na partida 6900** (60 começos): gols 13-29, V/E/D 4/38/18, posse 13,3%, 26 chutes. Saldo −16.
  - A melhor segue a da partida 6300 (−3).
  - Série desde 6300: −3, −22, −29, −16, −6, −15, −16. Média −15.
  - Média do ataque: 13 gols feitos e 29 sofridos por 60 partidas, contra 2 a 8 gols feitos antes da partida 6300.
  - Parece um patamar: o ataque melhorou e se mantém, e a defesa continua sofrendo cerca de 0,5 gol por partida.
- **Avaliação automática na partida 7000** (60 começos): gols 22-33, V/E/D 4/41/15, posse 13,8%, 33 chutes. Saldo −11.
  - Recorde de gols feitos: 22, contra 2 a 8 antes da partida 6300. A melhor segue a da partida 6300 (−3).
  - Gols feitos desde 6600: 17, 17, 18, 13, 22. O ataque continua subindo.
  - Gols sofridos desde 6600: 33, 23, 33, 29, 33. A defesa está parada perto de 30 por 60 partidas.
  - **Próximo passo** (se as avaliações de 7100 e 7200 seguirem iguais): dar mais peso à defesa, subindo o gol sofrido de −5 para −10, simétrico ao gol feito.

## v11: defesa — punições maiores para perder a bola e sofrer gol (2026-12-07, partida 7059)

**Motivo:**
- O Max assistiu à rede (EMA, partida 7045) e viu que ela "chuta bola pra trás, chuta bola pra lateral".
- As avaliações confirmam: o ataque subiu para 13 a 22 gols por 60 partidas, mas a defesa ficou parada em cerca de 30 gols sofridos por 60 partidas.
- Na recompensa, perder a bola quase não custava nada perto do que o ataque paga:
  - lateral cedido: −0,1;
  - escanteio cedido: −0,1;
  - perder a bola: −0,2;
  - gol sofrido: −5;
  - do outro lado: gol feito +10 e faixas até +10.

**Mudanças (`RECOMPENSA` em `run_dqn.py`):**

| Termo | Antes | Agora |
|---|---|---|
| `goal_against` (gol sofrido) | −5 | −10 (simétrico ao gol feito) |
| `corner_against` (escanteio cedido) | −0,1 | −1,0 |
| `throw_in_against` (lateral cedido) | −0,1 | −0,5 |
| `steal_against` (perder a bola) | −0,2 | −0,5 |

- **Demos:** regravadas em `demos_dqn_v11`, 14 de 14 com 900/900 passos.
- **Retomada:** dos pesos e da EMA atuais, na partida 7059. Os mesmos pesos estão guardados em `rede_v10b_final.pt`; o código anterior, em `run_dqn_v10b.py.bak`.
- **Melhor rede:** `rede_melhor.pt` segue sendo a da partida 6300 (15-18). A avaliação conta gols, não recompensa, então continua comparável.
- **Medida de sucesso:** gols sofridos nos 60 começos abaixo de cerca de 25, sem derrubar os gols feitos (13 a 22).
- **Avaliação automática na partida 7100** (v11, 41 partidas depois da mudança; 60 começos): gols 11-27, V/E/D 2/41/17, posse 12,9%, 21 chutes. Saldo −16.
  - Ainda cedo para medir o efeito: a EMA de cerca de 22 partidas mal absorveu a recompensa nova.
  - Gols sofridos 27, abaixo da média de cerca de 30 da v10b.
- **Pausa** (pedido do Max): treino parado no Lenovo depois da avaliação da partida 7100.
  - Para retomar: `powershell -ExecutionPolicy Bypass -File scripts/treino_lenovo.ps1`. O treino continua do `rede.pt`, com pesos, EMA e contadores.
- **Retomada** (pedido do Max, 2026-12-07): treino reiniciado no Lenovo a partir da partida 7108 (pid 5188), v11 sem mudanças.
- Avaliação 7200 (v11): 9-27, V/E/D 4/38/18, posse 13,1%, 22 chutes. A defesa segue em 27 gols sofridos (igual a 7100) e o ataque caiu abaixo da faixa 13-22. A melhor continua sendo a 6300 (15-18). Decisão: esperar a 7300 antes de mexer.
- Avaliação 7300 (v11): 14-28, V/E/D 3/43/14, posse 13,8%, 29 chutes. O ataque voltou à faixa (14 gols), mas a defesa não melhorou: 27, 27, 28 gols sofridos nas três avaliações da v11, contra ~30 na v10b. O critério da v11 (menos de ~25 sofridos) não foi atingido. Decisão: manter a v11 rodando, porque não piorou nada, e não aumentar mais as penalidades, porque o sinal de recompensa sozinho não está ensinando defesa. Próxima alavanca: demos de defesa (Max jogando).
- Avaliação 7400 (v11): 22-38, V/E/D 4/37/19, posse 12,5%, 29 chutes, 435 s (PC carregado). O ataque está no melhor nível já medido (22), mas a defesa piorou (38 sofridos). Os jogos ficaram mais abertos. A melhor continua sendo a 6300 (15-18), pelo saldo. Sem mudanças por enquanto.
- **Pausa** (pedido do Max): treino parado na partida 7438, com o checkpoint salvo em `rede.pt`. Para retomar, rodar `scripts/treino_lenovo.ps1`.
- **Retomada** (pedido do Max, 2026-12-08): treino reiniciado no Lenovo a partir da partida 7439 (pid 50528). A v11 segue sem mudanças.
- Avaliação 7500 (v11): 7-26, V/E/D 1/41/18, posse 13,5%, 16 chutes.
  - Resumo da v11 (5 avaliações): 11-27, 9-27, 14-28, 22-38, 7-26. Média de ~13 a favor e ~29 contra.
  - Punir a perda de bola não melhorou a defesa.

## v12 — recompensa por roubada ativa (2026-12-08, partida 7506)
- **Motivo:** a v11 tentou ensinar defesa só com punições, e não funcionou. A posse segue em ~13%, porque o time quase nunca recupera a bola. A v12 passa a dar um prêmio claro por recuperar a bola.
- **Mudanças:**
  - `steal_active` (roubada feita pelo jogador controlado): de 0 para **1,5**. O detector já existia no `iss_env` e é usado pelo PPO, que usa 2,5.
  - `steal` (roubada sem mérito, como o goleiro pegar a bola): de 0,2 para 0,3.
  - Demos regeradas em `demos_dqn_v12`: as 14 reproduziram 900/900. `PASTA_DEMOS` agora aponta para elas.
- **Backups:** `run_dqn_v11.py.bak` e `runs/dqn/rede_v11_final.pt`, com os pesos na partida 7506.
- **Critério de sucesso:** posse acima de 15% e menos de ~25 gols sofridos nas avaliações 7600 a 7800.
- Avaliação 7600 (v12, 94 partidas depois da mudança): 13-40, V/E/D 3/32/25, posse 14,2%, 31 chutes. A defesa piorou (40 sofridos). Pode ser que o prêmio por roubada leve o time a dar botes e abrir espaço. Ainda é cedo. Regra: se a 7700 também sofrer 35 gols ou mais, volto as recompensas da v11.
- Avaliação 7700 (v12): 18-34, V/E/D 0/46/14, posse 14,7%, 26 chutes. Ficou abaixo do limite de 35 sofridos, então a v12 continua. Sinais: a posse sobe aos poucos (13,5 -> 14,2 -> 14,7) e o ataque foi bem (18). A defesa ainda está longe da meta de 25. A decisão final fica para a 7800.
- Avaliação 7800 (v12): 14-39, V/E/D 3/36/21, posse 14,8%, 29 chutes.
  - Resumo da v12 (3 avaliações): 13-40, 18-34, 14-39. Média de ~15 a favor e ~38 contra.
  - A posse subiu pouco (14,5% contra 13,5%) e a defesa ficou bem pior que na v11 (~29 contra). Conclusão: o prêmio por roubada fez o time dar mais botes e abrir espaço.

## v12b — volta à v11 (2026-12-08, partida 7801)
- **Revertido:** o código voltou ao `run_dqn_v11.py.bak` (`steal` 0,2, `steal_active` 0, `demos_dqn_v11`).
- **Pesos:** `rede.pt` recebeu os pesos e a EMA de `rede_v11_final.pt` (partida 7506), descartando as 295 partidas da v12. Os contadores (`partida` 7801, `decisao`) e `melhor_aval` foram mantidos.
- **Backups da v12:** `run_dqn_v12.py.bak` e `runs/dqn/rede_v12_final.pt`.
- **Lição:** mexer na recompensa não está ensinando defesa. Foram três tentativas: v11 com punições, v12 com prêmio por roubada, e as penalidades de lateral e escanteio. Próximos passos possíveis: demos de defesa, ou deixar a v11 treinar mais tempo, já que o GRF precisou de ~20M passos e estamos em ~7M.
- Avaliação 7900 (v12b = v11, 94 partidas depois da volta): 9-35, V/E/D 2/31/27, posse 14,3%, 28 chutes. Saldo −26.
  - Desde a 6300, o saldo oscila entre −6 e −29, com média de ~−17 em todas as versões. Uma avaliação isolada não diz muito.
  - A política está num platô. Sem mudanças: deixo treinar e julgo pela média de várias avaliações.
- Avaliação 8000 (v12b = v11): 4-41, V/E/D 0/28/32, posse 12,8%, 21 chutes. Saldo −37, o pior já medido.
  - Desde a volta à v11, os saldos foram −26 e −37: a rede piora com o treino.
  - O Q médio caiu de ~−1,5 para ~−2,5, um sinal de que as recompensas da v11 (mais punições) puxam os valores para baixo.

## v13 — volta à v10b a partir da rede da partida 6300 (2026-12-08, partida 8001)
- **Motivo:** a 6300 (15-18) é o melhor ponto medido. Na v10b, depois dela, o saldo médio foi ~−16, bem melhor que o ~−30 atual.
- **Código:** voltou ao `run_dqn_v10b.py.bak` (`goal_against` 5, `corner_against` 0,1, `throw_in_against` 0,1, `steal_against` 0,2, `demos_dqn_v10`).
- **Pesos:** `rede.pt` recebeu o checkpoint completo `rede_v10b_6300.pt` (rede, alvo, otimizador e EMA). Os contadores (partida 8001) e `melhor_aval` foram mantidos.
- **Backup do estado anterior:** `runs/dqn/rede_v12b_final.pt`.
- **Critério:** se as avaliações 8100 a 8300 tiverem saldo médio melhor que −20, a v13 fica. Se piorarem como na v11, o problema é o próprio treino (deriva), e não a recompensa. Nesse caso, próximo passo: lr menor ou parar de treinar a partir da 6300.
- Avaliação 8100 (v13, 100 partidas depois da volta à 6300 com as recompensas da v10b): 15-29, V/E/D 6/34/20, posse 15,3%, 28 chutes. Saldo −14, bem melhor que o −37 da 8000 e dentro do critério (melhor que −20). O Q médio voltou a ~−1. Segue.
- Avaliação 8200 (v13): 12-26, V/E/D 3/42/15, posse 14,4%, 23 chutes. Saldo −14, igual à 8100. A v13 está estável e dentro do critério. Segue.
- Avaliação 8300 (v13): 15-26, V/E/D 3/44/13, posse 15,1%, 30 chutes. Saldo −11.
  - A v13 passou no critério: as avaliações 8100 a 8300 deram −14, −14 e −11, com média de −13. É o período mais estável e melhor desde a 6300 (v11 ~−16, v12 ~−23).
  - Conclusão: as recompensas da v10b são as melhores para o DQN. A v13 fica, e o treino segue sem mudanças.
- Avaliação 8400 (v13): 13-27, V/E/D 3/41/16, posse 12,7%, 15 chutes. Saldo −14. A v13 segue estável (−14, −14, −11, −14). Sem mudanças.
- Avaliação 8500 (v13): 19-25, V/E/D 5/44/11, posse 14,0%, 25 chutes. Saldo −6, o melhor da v13 e o segundo melhor já medido (a 6300 tem −3). Checkpoint copiado para `runs/dqn/rede_v13_8500.pt` (rede e EMA).
- Avaliação 8600 (v13): 22-34, V/E/D 5/38/17, posse 14,3%, 27 chutes. Saldo −12. A média da v13 segue em ~−12 (−14, −14, −11, −14, −6, −12). Sem mudanças.
- Avaliação 8700 (v13): 12-30, V/E/D 2/38/20, posse 14,8%, 25 chutes. Saldo −18. A média da v13 é ~−13 (−14, −14, −11, −14, −6, −12, −18). O platô continua. Sem mudanças.
- Avaliação 8800 (v13): 19-33, V/E/D 5/38/17, posse 15,6%, 31 chutes. Saldo −14. Média da v13: ~−13. O platô continua. Sem mudanças.

## Treino movido para Docker no Pichau (2026-12-08, partida 8864)
- **Pedido do Max:** treino num container Docker no Pichau, com 4 threads, para liberar o Lenovo.
- **Lenovo:** treino parado na partida 8863. O `rede.pt` local ficou como cópia de segurança desse ponto.
- **Pichau:** Docker dentro do WSL (Ubuntu-24.04, usuário `max`).
  - Imagem `snesdqn` (python:3.12-slim + torch CPU). Contém o código, o core Linux, os estados de início, a ROM e `demos_dqn_v10`. Fontes em `dist/dqn_docker/` (Dockerfile + app.tgz).
  - Container `snesdqn`: `--cpus=4 --memory=6g --restart unless-stopped`, com `OMP_NUM_THREADS=4`.
  - Checkpoints e log: `~/snesdqn/runs/dqn/` no WSL, montado em `/app/rl/runs`.
  - Código v13 sem mudanças, retomado de `rede.pt` (partida 8863) e `rede_melhor.pt` (6300).
- **Desempenho:** ~11 s por partida (no Lenovo eram 21 a 41 s), uso de ~380% de CPU (4 núcleos) e ~1 GB de RAM.
- **Ver o log:** `ssh pichau "wsl -d Ubuntu-24.04 -- tail -5 /home/max/snesdqn/runs/dqn/treino_atual.log"`
- **Parar / retomar:** `wsl -d Ubuntu-24.04 -- docker stop snesdqn` / `docker start snesdqn`.
- **Mudança de código:** editar localmente, regerar `app.tgz`, rodar `docker build -t snesdqn .` e recriar o container. O container usa a cópia do código que está na imagem.
- **Limpeza no Lenovo** (pedido do Max, 2026-12-08): apagados 694 arquivos de rede antigos em `rl/runs` (~41 GB), entre eles as redes v7 a v12 do DQN, a pasta `historico` e os checkpoints antigos do PPO. Logs, `.csv` e vídeos ficaram. Redes mantidas: `dqn/rede.pt` (8863), `dqn/rede_melhor.pt` e `dqn/rede_v10b_6300.pt` (6300), `dqn/rede_v13_8500.pt`, `ppo17asus/ckpt/last.zip`, `ppo17lenovo/ckpt/last.zip` e `ppo17lenovo/ckpt/asus/last.zip`. No Pichau não havia redes antigas.

## Treino passa para a GPU no Pichau (2026-12-08, partida 9819)
- **Pedido do Max:** treinar na RTX 5060 Ti do Pichau.
- **Por que rodava na CPU:** a imagem instalava o torch só de CPU (`whl/cpu`) e o container foi criado sem `--gpus all`.
- **Arquivo mudado:** `/home/max/snesdqn/Dockerfile`, com o índice do torch passando de `whl/cpu` para `whl/cu128`. Backup em `Dockerfile.cpu.bak`. O código Python (`app/rl/`) não mudou. O Dockerfile fica fora da branch: atualizar também `dist/dqn_docker/Dockerfile` no Lenovo.
- **Imagens:** `snesdqn:gpu` (= `snesdqn:latest`, torch 2.11.0+cu128, 11,6 GB). A antiga ficou como `snesdqn:cpu`.
- **Container:** recriado às 14h30 com `docker run -d --name snesdqn --restart unless-stopped --gpus all --cpus 4 --memory 6g -v /home/max/snesdqn/runs:/app/rl/runs snesdqn:gpu`. Retomou de `rede.pt` (partida 9819).
- **Desempenho:** ~5 s por partida (eram ~11 s na CPU), GPU em ~18%.
- **Atenção:** ao recriar o container, sempre incluir `--gpus all`. Sem isso o treino volta para a CPU sem avisar. Para voltar à CPU de propósito, usar a imagem `snesdqn:cpu`.

## Avaliações 8900 a 13100 (v13, sem mudanças)
- Saldos: 8900 −20, 9000 −21, 9100 −23, 9200 −10, 9300 −14, 9400 −19, 9500 −10, 9600 −17, 9700 −8, 9800 −11, 9900 −18, 10000 −18, 10100 −21, 10200 −19, 10300 −11, 10400 −16, 10500 −23, 10600 −8, 10700 −14, 10800 −15, 10900 −10, 11000 −18, 11100 −24, 11200 −20, 11300 −18, 11400 −25, 11500 −17, 11600 −17, 11700 −3, 11800 −9, 12000 −11, 12100 −17, 12200 −19, 12300 −18, 12400 −20, 12500 −22, 12600 −18, 12700 −6, 12800 −14, 12900 −21, 13000 −10, 13100 −10. A avaliação 11900 não aparece no log.
- Médias por bloco: 8900–9800 ~−15, 9900–10800 ~−16, 10900–11600 ~−19, 11700–13100 ~−14. É o mesmo platô da v13 (~−15), com uma piora passageira entre 11100 e 11500.
- **Nova melhor, avaliação 11700:** 23-26, V/E/D 4/49/7, posse 12,8%, 33 chutes. Saldo −3, igual ao da 6300 (15-18), mas com mais gols. O treino gravou essa rede em `rede_melhor.pt` por conta própria, sobrescrevendo a 6300, que não existe mais no Pichau (cópia só no Lenovo: `rede_v10b_6300.pt`). Copiado `rede_melhor.pt` → `runs/dqn/rede_v13_11700.pt`.
- Últimas 3 avaliações (12900–13100): −21, −10, −10, média ~−14. Fica acima de −20, então o treino segue sem mudanças.

## v14 — taxa de aprendizado 1e-5 a partir da rede da partida 11700 (2026-12-08, partida 13300)
- **Motivo:** a v13 ficou parada em ~−15 de saldo por ~5.000 partidas. A melhor avaliação (11700, 23-26, −3) se perdeu 100 partidas depois (−9, −11, −17, −19): os pesos bons aparecem e somem. Taxa menor a partir da melhor rede é a primeira das ideias não testadas.
- **Arquivo mudado:** `app/rl/snesrl/run_dqn.py`, linha 156: `TAXA_APRENDIZADO` de 3e-5 para 1e-5. Nada mais mudou. O código já força a taxa do arquivo ao carregar o otimizador do checkpoint.
- **Pesos:** `rede.pt` recebeu o checkpoint completo da 11700 (`rede_v13_11700.pt`: rede, alvo, otimizador e EMA). Os contadores (partida 13300, decisão 2.992.500) e `melhor_aval` (23-26) foram mantidos.
- **Backups:** `app/rl/snesrl/run_dqn_v13.py.bak` e `runs/dqn/rede_v13_final.pt` (estado da partida 13300).
- **Container:** imagem refeita (`snesdqn:gpu` = `snesdqn:latest`) e recriada com `--gpus all --cpus 4 --memory 6g`. Primeiras partidas (13301–13310): sem erro, perda ~0,06, 5 s por partida.
- **Critério:** julgar pela média das avaliações 13400 a 13600. Se ficar melhor que −10, a v14 fica. Se ficar igual à v13 (~−15), a taxa menor não ajuda: próximo passo é testar epsilon maior (0,15–0,20, pedido do Max) ou gravar demos de defesa.
- Avaliação 13200 (v13, última antes da v14): 25-51, V/E/D 6/27/27, posse 13,1%, 41 chutes. Saldo −26. A 13300 não foi feita (treino parado para aplicar a v14).
- Avaliação 13400 (v14, 100 partidas com lr 1e-5 a partir da 11700): 16-27, V/E/D 4/41/15, posse 13,6%, 33 chutes. Saldo −11. Primeira das 3 do critério. Segue.
- Avaliação 13500 (v14): 22-34, V/E/D 3/42/15, posse 13,7%, 39 chutes. Saldo −12.
- Avaliação 13600 (v14): 16-26, V/E/D 3/44/13, posse 12,7%, 35 chutes. Saldo −10.
  - Critério da v14 (13400–13600): −11, −12, −10, média −11. Não passou de −10, mas ficou melhor que a v13 (~−15) e bem mais estável (faixa de 2 pontos, contra −3 a −26 na v13). A v14 segue rodando; a v15 (epsilon 0,15–0,20) fica proposta, esperando a decisão do Max.
- Avaliação 13700 (v14): 25-33, V/E/D 5/44/11, posse 12,5%, 44 chutes. Saldo −8, o melhor da v14 até agora. Últimas 3: −12, −10, −8 (média −10). Sem mudanças.

## v15 — epsilon 0,15 (2026-12-08, partida 13800)
- **Pedido do Max:** "aplique v15 com epsilon 0,15".
- **Motivo:** com epsilon 0,05 a memória de repetição tem quase só as jogadas da própria rede (ver a seção de 2026-12-05 sobre epsilon). Mais exploração para tentar sair do patamar. A v14 ficou estável (−11, −12, −10, −8), mas abaixo do critério de −10 na média das 3 primeiras.
- **Arquivo mudado:** `app/rl/snesrl/run_dqn.py`, linha 158: `EPSILON_INICIO, EPSILON_FIM` de 0,05/0,05 para 0,15/0,15 (fixo). A taxa de aprendizado continua 1e-5 (v14). Nada mais mudou.
- **Pesos:** continua do `rede.pt` da v14 (partida 13800), sem troca de rede. A avaliação 13800 não chegou a ser feita (treino parado para aplicar a v15).
- **Backups:** `app/rl/snesrl/run_dqn_v14.py.bak` e `runs/dqn/rede_v14_final.pt`.
- **Container:** imagem refeita (`snesdqn:gpu` = `snesdqn:latest`) e recriada com `--gpus all --cpus 4 --memory 6g`. Primeiras partidas (13801–13809): epsilon 0,15, sem erro, perda ~0,10–0,12.
- **Atenção ao comparar:** a avaliação usa epsilon 0, então mede só a rede. As partidas de treino vão ter posse e placar piores só por causa das ações sorteadas; isso não é piora da rede.
- **Critério:** média das avaliações 13900 a 14100 contra a v14 (~−10). Se ficar melhor, a v15 fica. Se ficar igual ou pior, voltar o epsilon para 0,05 (v14) e partir para demos de defesa.
- Avaliação 13900 (v15, 100 partidas com epsilon 0,15): 18-31, V/E/D 0/49/11, posse 13,6%, 33 chutes. Saldo −13. Primeira das 3 do critério. Segue.
- Avaliação 14000 (v15): 10-29, V/E/D 4/34/22, posse 11,8%, 30 chutes. Saldo −19. Até aqui a v15 está pior que a v14 (−13 e −19 contra ~−10). Falta a 14100 para fechar o critério.
- Avaliação 14100 (v15): 8-43, V/E/D 1/28/31, posse 12,6%, 24 chutes. Saldo −35, o pior desde a v11.
  - **Critério da v15 (13900–14100): −13, −19, −35, média −22.** Bem pior que a v14 (~−10) e abaixo do limite de −20. A v15 não passou: com epsilon 0,15 a rede piorou a cada avaliação.
  - Proposta ao Max (não aplicada): voltar à v14 (epsilon 0,05, lr 1e-5) a partir de `runs/dqn/rede_v14_final.pt` (partida 13800), mantendo os contadores atuais. Depois disso, o próximo passo é gravar demos de defesa.

## v14b — volta à v14 (2026-12-08, partida 14186)
- **Pedido do Max:** "Volte para v14", depois da v15 reprovada (−13, −19, −35).
- **Código:** `app/rl/snesrl/run_dqn.py` voltou ao `run_dqn_v14.py.bak` (epsilon 0,05, lr 1e-5). MD5 79bec748…, igual ao da v14 já commitada no Lenovo; nenhuma mudança de código em relação a ela.
- **Pesos:** `rede.pt` recebeu o checkpoint completo `rede_v14_final.pt` (partida 13800: rede, alvo, otimizador e EMA). Contadores atuais (partida 14186, decisão 3.191.850) e `melhor_aval` (23-26) mantidos.
- **Backups da v15:** `app/rl/snesrl/run_dqn_v15.py.bak` e `runs/dqn/rede_v15_final.pt` (partida 14186).
- **Container:** imagem refeita e recriada com `--gpus all --cpus 4 --memory 6g`. Primeiras partidas (14187–14195): epsilon 0,05, sem erro.
- **Lição da v15:** epsilon 0,15 piorou a rede rápido (−35 em 300 partidas). Mais ações sorteadas não ajudaram este DQN; junta-se às tentativas de recompensa (v11, v12, v12b) que também falharam.
- **Critério:** as avaliações 14200 a 14400 devem voltar ao nível da v14 (~−10). Próximo passo sugerido: demos de defesa gravadas pelo Max.
- Avaliação 14200 (v14b, ~14 partidas depois da volta à rede da v14): 31-37, V/E/D 5/44/11, posse 13,8%, 49 chutes. Saldo −6. De volta ao nível da v14, com o maior número de chutes desde a v13.
- Avaliação 14300 (v14b): 23-35, V/E/D 4/41/15, posse 12,5%, 39 chutes. Saldo −12. Média da v14b até aqui: −9 (−6, −12), no nível da v14.
- Avaliação 14400 (v14b): 15-45, V/E/D 2/31/27, posse 13,6%, 38 chutes. Saldo −30.
  - **Critério da v14b (14200–14400): −6, −12, −30, média −16.** Não voltou ao nível da v14 (~−10). Ficou acima do limite de −20, então nada foi mudado.
  - Leitura: a mesma rede da v14 (13800) começou bem (−6) e caiu para −30 em 200 partidas. É a deriva já descrita no histórico ("a rede tende a piorar com o tempo de treino, mesmo sem mudança"); a lr 1e-5 só atrasa.
  - Propostas ao Max (não aplicadas): (a) parar o treino e ficar com a melhor rede (`rede_melhor.pt`, 11700, 23-26); (b) gravar demos de defesa e só então retomar o treino.
- Avaliação 14500 (v14b): 24-29, V/E/D 4/47/9, posse 13,0%, 43 chutes. Saldo −5. Últimas 3: −12, −30, −5 (média −16). Sem mudanças; propostas (parar com a melhor rede ou gravar demos de defesa) seguem esperando o Max.
- Avaliação 14600 (v14b): 17-25, V/E/D 5/45/10, posse 12,4%, 38 chutes. Saldo −8. Últimas 3: −30, −5, −8 (média −14). Sem mudanças.
- Avaliação 14700 (v14b): 16-33, V/E/D 5/35/20, posse 13,4%, 42 chutes. Saldo −17. Últimas 3: −5, −8, −17 (média −10). Sem mudanças.
- Avaliação 14800 (v14b): 21-39, V/E/D 1/43/16, posse 13,3%, 51 chutes. Saldo −18.
- Avaliação 14900 (v14b): 30-39, V/E/D 5/41/14, posse 14,2%, 50 chutes. Saldo −9. Últimas 3: −17, −18, −9 (média −15). Chutes subiram para ~50 por avaliação (eram ~35 na v13), mas o saldo segue no patamar. Sem mudanças.
- Avaliação 15000 (v14b): 28-37, V/E/D 5/43/12, posse 13,6%, 48 chutes. Saldo −9. Últimas 3: −18, −9, −9 (média −12). Sem mudanças.
- Avaliação 15100 (v14b): 22-33, V/E/D 3/43/14, posse 13,8%, 47 chutes. Saldo −11. Últimas 3: −9, −9, −11 (média −10). Sem mudanças.
- Avaliação 15200 (v14b): 27-35, V/E/D 4/44/12, posse 13,5%, 44 chutes. Saldo −8. Últimas 3: −9, −11, −8 (média −9). Sem mudanças.
- Avaliação 15300 (v14b): 18-34, V/E/D 1/43/16, posse 13,0%, 35 chutes. Saldo −16. Últimas 3: −11, −8, −16 (média −12). Sem mudanças.
- Avaliação 15400 (v14b): 28-34, V/E/D 4/46/10, posse 13,3%, 46 chutes. Saldo −6. Últimas 3: −8, −16, −6 (média −10). Sem mudanças.
- Avaliação 15500 (v14b): 16-25, V/E/D 4/43/13, posse 14,7%, 41 chutes. Saldo −9. Últimas 3: −16, −6, −9 (média −10). Sem mudanças.
- Avaliação 15600 (v14b): 26-36, V/E/D 5/40/15, posse 14,2%, 41 chutes. Saldo −10. Últimas 3: −6, −9, −10 (média −8). Sem mudanças.
- Avaliação 15700 (v14b): 32-38, V/E/D 1/52/7, posse 13,8%, 49 chutes. Saldo −6.
- Avaliação 15800 (v14b): 43-54, V/E/D 5/40/15, posse 14,9%, 68 chutes. Saldo −11. Recorde de gols a favor (43) e de chutes (68) numa avaliação, mas a defesa sofreu 54. Últimas 3: −10, −6, −11 (média −9). Sem mudanças.
- Avaliação 15900 (v14b): 24-42, V/E/D 3/39/18, posse 13,4%, 52 chutes. Saldo −18. Últimas 3: −6, −11, −18 (média −12). Sem mudanças.
- Avaliação 16000 (v14b): 20-39, V/E/D 1/40/19, posse 12,9%, 45 chutes. Saldo −19. Últimas 3: −11, −18, −19 (média −16), piorando de novo. Ainda acima de −20; sem mudanças.
- Avaliação 16100 (v14b): 26-45, V/E/D 1/40/19, posse 13,7%, 52 chutes. Saldo −19. Últimas 3: −18, −19, −19 (média −19), perto do limite de −20. Sem mudanças; Max avisado.
- Avaliação 16200 (v14b): 30-50, V/E/D 4/33/23, posse 14,1%, 62 chutes. Saldo −20. Últimas 3: −19, −19, −20 (média −19,3), no limite. Sem mudanças; esperando decisão do Max.
- Avaliação 16300 (v14b): 21-28, V/E/D 5/44/11, posse 12,7%, 40 chutes. Saldo −7. Últimas 3: −19, −20, −7 (média −15). Saiu do limite. Sem mudanças.
- Avaliação 16400 (v14b): 28-38, V/E/D 3/45/12, posse 14,4%, 47 chutes. Saldo −10. Últimas 3: −20, −7, −10 (média −12). Sem mudanças.
- Avaliação 16500 (v14b): 23-32, V/E/D 2/47/11, posse 14,7%, 42 chutes. Saldo −9.
- Avaliação 16600 (v14b): 22-37, V/E/D 3/40/17, posse 14,1%, 51 chutes. Saldo −15. Últimas 3: −10, −9, −15 (média −11). Sem mudanças.
- Avaliação 16700 (v14b): 23-37, V/E/D 4/38/18, posse 13,6%, 50 chutes. Saldo −14. Últimas 3: −9, −15, −14 (média −13). Sem mudanças.
- Avaliação 16800 (v14b): 32-43, V/E/D 5/40/15, posse 14,5%, 55 chutes. Saldo −11. Últimas 3: −15, −14, −11 (média −13). Sem mudanças.
- Avaliação 16900 (v14b): 21-32, V/E/D 3/44/13, posse 13,0%, 45 chutes. Saldo −11. Últimas 3: −14, −11, −11 (média −12). Sem mudanças.
- Avaliação 17000 (v14b): 32-43, V/E/D 5/41/14, posse 14,6%, 63 chutes. Saldo −11. Últimas 3: −11, −11, −11 (média −11). Sem mudanças.
- Avaliação 17100 (v14b): 35-42, V/E/D 5/43/12, posse 14,0%, 60 chutes. Saldo −7. Últimas 3: −11, −11, −7 (média −10). Sem mudanças.
- Avaliação 17200 (v14b): 25-31, V/E/D 6/42/12, posse 12,1%, 44 chutes. Saldo −6. Últimas 3: −11, −7, −6 (média −8). Sem mudanças.
- Avaliação 17300 (v14b): 29-36, V/E/D 4/45/11, posse 14,0%, 53 chutes. Saldo −7.
- Avaliação 17400 (v14b): 28-45, V/E/D 0/43/17, posse 14,2%, 55 chutes. Saldo −17. Últimas 3: −6, −7, −17 (média −10). Sem mudanças.
- Avaliação 17500 (v14b): 29-35, V/E/D 5/44/11, posse 13,0%, 47 chutes. Saldo −6. Últimas 3: −7, −17, −6 (média −10). Sem mudanças.
- **Avaliação 17600 (v14b): 32-34, V/E/D 4/50/6, posse 13,0%, 51 chutes. Saldo −2 — nova melhor rede**, superando a 11700 (23-26, −3) e a 6300 (15-18, −3). Só 6 derrotas em 60 jogos. O treino gravou em `rede_melhor.pt`; copiado para `runs/dqn/rede_v14b_17600.pt` (o `rede.pt` já tinha avançado 42 partidas). Últimas 3: −17, −6, −2 (média −8). Max avisado.
- Avaliação 17700 (v14b): 25-29, V/E/D 5/46/9, posse 13,8%, 51 chutes. Saldo −4. Últimas 3: −6, −2, −4 (média −4), a melhor sequência já medida. Sem mudanças.
- Avaliação 17800 (v14b): 27-33, V/E/D 2/50/8, posse 13,3%, 54 chutes. Saldo −6. Últimas 3: −2, −4, −6 (média −4). Sem mudanças.
- Avaliação 17900 (v14b): 27-32, V/E/D 3/49/8, posse 13,6%, 52 chutes. Saldo −5. Últimas 3: −4, −6, −5 (média −5). Sem mudanças.
- Avaliação 18000 (v14b): 24-35, V/E/D 5/39/16, posse 12,8%, 52 chutes. Saldo −11. Últimas 3: −6, −5, −11 (média −7). Sem mudanças.
- Avaliação 18100 (v14b): 24-30, V/E/D 7/40/13, posse 15,0%, 51 chutes. Saldo −6. Recorde de vitórias numa avaliação (7) e maior posse da v14b. Últimas 3: −5, −11, −6 (média −7). Sem mudanças.
- Avaliação 18200 (v14b): 26-41, V/E/D 3/40/17, posse 13,8%, 52 chutes. Saldo −15.
- Avaliação 18300 (v14b): 30-38, V/E/D 5/42/13, posse 13,7%, 56 chutes. Saldo −8. Últimas 3: −6, −15, −8 (média −10). Sem mudanças.
- Avaliação 18400 (v14b): 35-47, V/E/D 4/42/14, posse 13,9%, 57 chutes. Saldo −12. Últimas 3: −15, −8, −12 (média −12). Sem mudanças.
- Avaliação 18500 (v14b): 22-32, V/E/D 5/41/14, posse 13,8%, 50 chutes. Saldo −10. Últimas 3: −8, −12, −10 (média −10). Sem mudanças.
- Avaliação 18600 (v14b): 23-40, V/E/D 4/38/18, posse 12,3%, 61 chutes. Saldo −17. Últimas 3: −12, −10, −17 (média −13). Sem mudanças.
- Avaliação 18700 (v14b): 24-39, V/E/D 3/39/18, posse 13,0%, 55 chutes. Saldo −15. Últimas 3: −10, −17, −15 (média −14), piorando desde a 17600. Sem mudanças.
- Avaliação 18800 (v14b): 14-27, V/E/D 3/41/16, posse 12,3%, 49 chutes. Saldo −13. Últimas 3: −17, −15, −13 (média −15). Sem mudanças.
- Avaliação 18900 (v14b): 27-38, V/E/D 3/44/13, posse 14,0%, 56 chutes. Saldo −11. Últimas 3: −15, −13, −11 (média −13). Sem mudanças.
- Avaliação 19000 (v14b): 24-33, V/E/D 4/45/11, posse 12,1%, 54 chutes. Saldo −9. Últimas 3: −13, −11, −9 (média −11). Sem mudanças.
- Avaliação 19100 (v14b): 20-31, V/E/D 2/45/13, posse 13,6%, 48 chutes. Saldo −11. Últimas 3: −11, −9, −11 (média −10). Sem mudanças.
- Avaliação 19200 (v14b): 22-25, V/E/D 5/47/8, posse 13,8%, 45 chutes. Saldo −3.
- **Avaliação 19300 (v14b): 28-29, V/E/D 5/49/6, posse 13,1%, 47 chutes. Saldo −1 — nova melhor rede**, superando a 17600 (32-34, −2). Só 6 derrotas em 60 jogos. O treino gravou em `rede_melhor.pt`; copiado para `runs/dqn/rede_v14b_19300.pt`. Últimas 3: −11, −3, −1 (média −5). Max avisado.
- Avaliação 19400 (v14b): 27-33, V/E/D 3/48/9, posse 13,2%, 49 chutes. Saldo −6. Últimas 3: −3, −1, −6 (média −3). Sem mudanças.
- Avaliação 19500 (v14b): 20-25, V/E/D 5/45/10, posse 14,1%, 47 chutes. Saldo −5. Últimas 3: −1, −6, −5 (média −4). Sem mudanças.
- Avaliação 19600 (v14b): 26-30, V/E/D 4/48/8, posse 14,1%, 53 chutes. Saldo −4. Últimas 3: −6, −5, −4 (média −5). Sem mudanças.
- Avaliação 19700 (v14b): 26-43, V/E/D 3/40/17, posse 13,9%, 64 chutes. Saldo −17. Últimas 3: −5, −4, −17 (média −9). Sem mudanças.
- Avaliação 19800 (v14b): 24-39, V/E/D 4/38/18, posse 13,6%, 58 chutes. Saldo −15. Últimas 3: −4, −17, −15 (média −12). Sem mudanças.
- Avaliação 19900 (v14b): 39-48, V/E/D 4/43/13, posse 13,7%, 66 chutes. Saldo −9. Últimas 3: −17, −15, −9 (média −14). Sem mudanças.
- Avaliação 20000 (v14b): 22-30, V/E/D 2/48/10, posse 12,5%, 54 chutes. Saldo −8. Últimas 3: −15, −9, −8 (média −11). Sem mudanças.
- Avaliação 20100 (v14b): 27-37, V/E/D 6/40/14, posse 13,4%, 60 chutes. Saldo −10. Últimas 3: −9, −8, −10 (média −9). Sem mudanças. A partir daqui o monitoramento passa a ser a cada 2 h (pedido do Max).
- Avaliação 20200 (v14b): 32-41, V/E/D 4/43/13, posse 14,9%, 58 chutes. Saldo −9.
- Avaliação 20300 (v14b): 27-43, V/E/D 4/36/20, posse 14,3%, 59 chutes. Saldo −16.
- Avaliação 20400 (v14b): 28-35, V/E/D 4/47/9, posse 14,9%, 54 chutes. Saldo −7.
- Avaliação 20500 (v14b): 37-42, V/E/D 5/45/10, posse 14,3%, 59 chutes. Saldo −5.
- Avaliação 20600 (v14b): 28-47, V/E/D 2/41/17, posse 14,4%, 62 chutes. Saldo −19.
- Avaliação 20700 (v14b): 25-28, V/E/D 5/47/8, posse 13,0%, 49 chutes. Saldo −3.
- Avaliação 20800 (v14b): 28-42, V/E/D 1/44/15, posse 13,9%, 54 chutes. Saldo −14.
- Avaliação 20900 (v14b): 33-39, V/E/D 5/45/10, posse 12,9%, 59 chutes. Saldo −6.
- Avaliação 21000 (v14b): 34-42, V/E/D 7/38/15, posse 14,6%, 61 chutes. Saldo −8.
- Avaliação 21100 (v14b): 33-45, V/E/D 5/39/16, posse 14,4%, 60 chutes. Saldo −12.
- **Avaliação 21200 (v14b): 39-37, V/E/D 3/56/1, posse 13,6%, 62 chutes. Saldo +2 — primeiro saldo positivo da história do projeto e nova melhor rede** (supera a 19300, 28-29, −1). Só 1 derrota em 60 jogos. O treino gravou em `rede_melhor.pt`; copiado para `runs/dqn/rede_v14b_21200.pt`.
- Avaliação 21300 (v14b): 25-29, V/E/D 5/46/9, posse 12,5%, 47 chutes. Saldo −4. Últimas 3: −12, +2, −4 (média −5). Média das 12 avaliações do bloco 20200–21300: −8. Sem mudanças.
- Avaliação 21400 (v14b): 31-36, V/E/D 4/47/9, posse 13,9%, 56 chutes. Saldo −5.
- Avaliação 21500 (v14b): 25-35, V/E/D 5/44/11, posse 12,5%, 51 chutes. Saldo −10.
- Avaliação 21600 (v14b): 35-41, V/E/D 7/40/13, posse 13,9%, 59 chutes. Saldo −6.
- Avaliação 21700 (v14b): 34-39, V/E/D 6/43/11, posse 14,1%, 59 chutes. Saldo −5.
- Avaliação 21800 (v14b): 41-49, V/E/D 6/41/13, posse 13,2%, 62 chutes. Saldo −8.
- Avaliação 21900 (v14b): 30-42, V/E/D 4/41/15, posse 14,2%, 47 chutes. Saldo −12.
- Avaliação 22000 (v14b): 26-26, V/E/D 6/48/6, posse 12,8%, 45 chutes. Saldo 0 (segundo melhor já medido).
- Avaliação 22100 (v14b): 35-37, V/E/D 7/44/9, posse 15,0%, 56 chutes. Saldo −2.
- Avaliação 22200 (v14b): 22-31, V/E/D 6/40/14, posse 15,4%, 46 chutes. Saldo −9.
- Avaliação 22300 (v14b): 39-47, V/E/D 8/38/14, posse 16,9%, 60 chutes. Saldo −8. Recorde de posse (16,9%) e de vitórias (8).
- Avaliação 22400 (v14b): 30-37, V/E/D 6/42/12, posse 15,0%, 57 chutes. Saldo −7.
- Avaliação 22500 (v14b): 25-30, V/E/D 7/41/12, posse 13,2%, 48 chutes. Saldo −5. Últimas 3: −8, −7, −5 (média −7). Média do bloco 21400–22500: −6,4, a melhor média de bloco já medida; vitórias subindo (~6 por avaliação, eram ~4) e posse acima de 15% em 4 das 12. Sem mudanças.
- Avaliação 22600 (v14b): 34-39, V/E/D 5/46/9, posse 14,1%, 60 chutes. Saldo −5.
- Avaliação 22700 (v14b): 23-33, V/E/D 7/38/15, posse 11,9%, 50 chutes. Saldo −10.
- Avaliação 22800 (v14b): 31-41, V/E/D 6/42/12, posse 12,8%, 61 chutes. Saldo −10.
- Avaliação 22900 (v14b): 27-46, V/E/D 5/34/21, posse 14,7%, 59 chutes. Saldo −19.
- Avaliação 23000 (v14b): 32-42, V/E/D 4/43/13, posse 15,2%, 58 chutes. Saldo −10.
- Avaliação 23100 (v14b): 16-37, V/E/D 4/33/23, posse 13,9%, 51 chutes. Saldo −21.
- Avaliação 23200 (v14b): 27-40, V/E/D 5/37/18, posse 13,9%, 55 chutes. Saldo −13.
- Avaliação 23300 (v14b): 25-35, V/E/D 4/44/12, posse 14,6%, 52 chutes. Saldo −10.
- Avaliação 23400 (v14b): 28-37, V/E/D 5/41/14, posse 14,2%, 57 chutes. Saldo −9.
- Avaliação 23500 (v14b): 27-30, V/E/D 5/47/8, posse 13,4%, 51 chutes. Saldo −3.
- Avaliação 23600 (v14b): 35-37, V/E/D 5/48/7, posse 14,0%, 51 chutes. Saldo −2.
- Avaliação 23700 (v14b): 28-38, V/E/D 3/44/13, posse 14,8%, 51 chutes. Saldo −10. Últimas 3: −3, −2, −10 (média −5). Média do bloco 22600–23700: −10,2, pior que o anterior (−6,4); piora no meio (22900–23200: −19, −10, −21, −13) e recuperação no fim. Sem mudanças.
- Avaliação 23800 (v14b): 39-37, V/E/D 7/48/5, posse 15,4%, 59 chutes. Saldo +2 (empata com a melhor, 21200; o treino não troca a melhor rede no empate, e o rede.pt já tinha avançado — esta rede não ficou guardada).
- Avaliação 23900 (v14b): 45-52, V/E/D 5/43/12, posse 15,8%, 75 chutes. Saldo −7.
- Avaliação 24000 (v14b): 44-48, V/E/D 6/44/10, posse 14,1%, 67 chutes. Saldo −4.
- Avaliação 24100 (v14b): 35-40, V/E/D 3/49/8, posse 17,0%, 57 chutes. Saldo −5. Recorde de posse (17,0%).
- Avaliação 24200 (v14b): 39-41, V/E/D 10/38/12, posse 15,9%, 57 chutes. Saldo −2. Recorde de vitórias (10).
- Avaliação 24300 (v14b): 44-51, V/E/D 8/39/13, posse 14,9%, 66 chutes. Saldo −7.
- Avaliação 24400 (v14b): 53-58, V/E/D 9/37/14, posse 15,4%, 73 chutes. Saldo −5. Recorde de gols a favor (53).
- Avaliação 24500 (v14b): 39-40, V/E/D 5/49/6, posse 14,9%, 61 chutes. Saldo −1.
- Avaliação 24600 (v14b): 35-39, V/E/D 5/46/9, posse 13,4%, 56 chutes. Saldo −4.
- Avaliação 24700 (v14b): 52-52, V/E/D 7/46/7, posse 15,3%, 76 chutes. Saldo 0.
- Avaliação 24800 (v14b): 29-31, V/E/D 5/48/7, posse 14,1%, 51 chutes. Saldo −2.
- Avaliação 24900 (v14b): 49-51, V/E/D 7/44/9, posse 15,0%, 70 chutes. Saldo −2. Últimas 3: 0, −2, −2 (média −1). **Média do bloco 23800–24900: −3,1, de longe a melhor já medida** (anteriores: −6,4 e −10,2). Todas as 12 avaliações entre +2 e −7. O time passou a marcar bem mais (média ~42 gols por avaliação, eram ~28) e a ganhar mais (~6,4 vitórias), com posse ~15%. Sem mudanças.
- Avaliação 25000 (v14b): 36-39, V/E/D 4/49/7, posse 14,1%, 58 chutes. Saldo −3.
- Avaliação 25100 (v14b): 54-53, V/E/D 7/47/6, posse 15,7%, 73 chutes. Saldo +1.
- Avaliação 25200 (v14b): 44-46, V/E/D 7/44/9, posse 16,3%, 66 chutes. Saldo −2.
- Avaliação 25300 (v14b): 56-61, V/E/D 6/43/11, posse 16,4%, 80 chutes. Saldo −5. Recorde de gols a favor (56) e de chutes (80).
- Avaliação 25400 (v14b): 47-46, V/E/D 7/47/6, posse 15,4%, 73 chutes. Saldo +1.
- Avaliação 25500 (v14b): 36-46, V/E/D 3/46/11, posse 15,7%, 61 chutes. Saldo −10.
- Avaliação 25600 (v14b): 34-38, V/E/D 7/42/11, posse 14,9%, 55 chutes. Saldo −4.
- Avaliação 25700 (v14b): 29-33, V/E/D 6/44/10, posse 13,5%, 48 chutes. Saldo −4.
- Avaliação 25800 (v14b): 27-28, V/E/D 9/41/10, posse 14,6%, 46 chutes. Saldo −1.
- Avaliação 25900 (v14b): 37-48, V/E/D 6/37/17, posse 15,1%, 60 chutes. Saldo −11.
- Avaliação 26000 (v14b): 41-42, V/E/D 6/47/7, posse 15,1%, 61 chutes. Saldo −1.
- Avaliação 26100 (v14b): 35-36, V/E/D 8/43/9, posse 13,2%, 55 chutes. Saldo −1.
- Avaliação 26200 (v14b): 46-47, V/E/D 7/45/8, posse 15,0%, 66 chutes. Saldo −1. Últimas 3: −1, −1, −1 (média −1). Média do bloco 25000–26200 (13 avaliações): −3,2, igual ao bloco anterior (−3,1): o novo patamar se manteve. Duas avaliações com saldo positivo (+1). Melhor rede segue a 21200 (+2). Sem mudanças.
- Avaliação 26300 (v14b): 62-61, V/E/D 7/47/6, posse 15,8%, 81 chutes. Saldo +1. Recorde de gols a favor (62) e de chutes (81).
- **Avaliação 26400 (v14b): 58-55, V/E/D 8/47/5, posse 14,8%, 77 chutes. Saldo +3 — nova melhor rede** (superou a 21200, +2). Foi sobrescrita em `rede_melhor.pt` pela 27100 antes da conferência; não há cópia separada dela.
- Avaliação 26500 (v14b): 43-44, V/E/D 6/47/7, posse 15,1%, 61 chutes. Saldo −1.
- Avaliação 26600 (v14b): 50-54, V/E/D 5/46/9, posse 15,8%, 75 chutes. Saldo −4.
- Avaliação 26700 (v14b): 55-52, V/E/D 6/51/3, posse 15,3%, 76 chutes. Saldo +3 (empatou com a 26400).
- Avaliação 26800 (v14b): 50-51, V/E/D 8/43/9, posse 15,3%, 71 chutes. Saldo −1.
- Avaliação 26900 (v14b): 36-35, V/E/D 8/45/7, posse 14,7%, 56 chutes. Saldo +1.
- Avaliação 27000 (v14b): 29-32, V/E/D 5/47/8, posse 13,2%, 55 chutes. Saldo −3.
- **Avaliação 27100 (v14b): 54-50, V/E/D 7/50/3, posse 17,2%, 76 chutes. Saldo +4 — nova melhor rede** e recorde de posse (17,2%). Só 3 derrotas em 60 jogos. Copiado `rede_melhor.pt` para `runs/dqn/rede_v14b_27100.pt`.
- Avaliação 27200 (v14b): 57-59, V/E/D 7/44/9, posse 17,0%, 77 chutes. Saldo −2.
- Avaliação 27300 (v14b): 42-48, V/E/D 7/40/13, posse 16,3%, 70 chutes. Saldo −6.
- Avaliação 27400 (v14b): 49-51, V/E/D 8/42/10, posse 16,5%, 68 chutes. Saldo −2. Últimas 3: −2, −6, −2 (média −3). **Média do bloco 26300–27400: −0,6, a melhor já medida** (anteriores −3,1 e −3,2). 5 das 12 avaliações com saldo positivo. Ataque bem mais forte (~49 gols por avaliação), posse ~16%. Sem mudanças.
- **Atenção para a próxima mudança de código:** como as boas redes aparecem e somem entre conferências de 2 h, vale guardar automaticamente uma cópia de cada "nova melhor" (ex.: `rede_melhor_<partida>.pt`) no próprio `run_dqn.py`. Proposta, não aplicada.
- Avaliação 27500 (v14b): 52-54, V/E/D 8/42/10, posse 15,5%, 68 chutes. Saldo −2.
- Avaliação 27600 (v14b): 54-54, V/E/D 8/44/8, posse 16,5%, 74 chutes. Saldo 0.
- Avaliação 27700 (v14b): 51-50, V/E/D 5/51/4, posse 17,9%, 72 chutes. Saldo +1.
- Avaliação 27800 (v14b): 46-49, V/E/D 6/46/8, posse 15,2%, 64 chutes. Saldo −3.
- Avaliação 27900 (v14b): 42-45, V/E/D 7/43/10, posse 15,8%, 65 chutes. Saldo −3.
- Avaliação 28000 (v14b): 55-58, V/E/D 6/45/9, posse 18,5%, 81 chutes. Saldo −3. Recorde de posse (18,5%).
- Avaliação 28100 (v14b): 45-46, V/E/D 4/51/5, posse 16,3%, 68 chutes. Saldo −1.
- Avaliação 28200 (v14b): 40-46, V/E/D 6/42/12, posse 16,4%, 70 chutes. Saldo −6.
- Avaliação 28300 (v14b): 56-61, V/E/D 9/37/14, posse 17,4%, 83 chutes. Saldo −5. Recorde de chutes (83).
- Avaliação 28400 (v14b): 41-46, V/E/D 6/43/11, posse 14,8%, 66 chutes. Saldo −5.
- Avaliação 28500 (v14b): 54-56, V/E/D 8/42/10, posse 16,1%, 78 chutes. Saldo −2.
- Avaliação 28600 (v14b): 41-47, V/E/D 5/44/11, posse 15,3%, 67 chutes. Saldo −6. Últimas 3: −5, −2, −6 (média −4). Média do bloco 27500–28600: −2,9 (anterior −0,6). Todas entre +1 e −6, sem nova melhor; posse subindo (média ~16%, até 18,5%). Sem mudanças.
- Avaliação 28700 (v14b): 44-41, V/E/D 7/49/4, posse 14,6%, 65 chutes. Saldo +3.
- Avaliação 28800 (v14b): 38-45, V/E/D 6/42/12, posse 13,7%, 71 chutes. Saldo −7.
- Avaliação 28900 (v14b): 46-43, V/E/D 7/49/4, posse 15,1%, 68 chutes. Saldo +3.
- Avaliação 29000 (v14b): 43-47, V/E/D 6/44/10, posse 15,9%, 65 chutes. Saldo −4.
- Avaliação 29100 (v14b): 45-59, V/E/D 4/40/16, posse 18,0%, 70 chutes. Saldo −14.
- Avaliação 29200 (v14b): 40-40, V/E/D 5/50/5, posse 14,9%, 63 chutes. Saldo 0.
- Avaliação 29300 (v14b): 46-44, V/E/D 7/48/5, posse 14,9%, 64 chutes. Saldo +2.
- Avaliação 29400 (v14b): 39-43, V/E/D 9/39/12, posse 15,2%, 61 chutes. Saldo −4.
- Avaliação 29500 (v14b): 32-46, V/E/D 6/34/20, posse 14,1%, 62 chutes. Saldo −14.
- Avaliação 29600 (v14b): 34-38, V/E/D 7/42/11, posse 14,7%, 58 chutes. Saldo −4.
- Avaliação 29700 (v14b): 39-45, V/E/D 2/51/7, posse 14,9%, 67 chutes. Saldo −6.
- Avaliação 29800 (v14b): 32-36, V/E/D 6/44/10, posse 13,3%, 58 chutes. Saldo −4.
- Avaliação 29900 (v14b): 33-37, V/E/D 5/46/9, posse 13,5%, 54 chutes. Saldo −4. Últimas 3: −6, −4, −4 (média −5). Média do bloco 28700–29900 (13 avaliações): −4,1 (anteriores −0,6 e −2,9). Leve recuo: gols a favor caindo de ~50 para ~37 no fim do bloco. Sem mudanças; proposta de guardar cópia de cada "nova melhor" (script fora do container) esperando o Max.
- Avaliação 30000 (v14b): 37-37, V/E/D 7/46/7, posse 15,4%, 55 chutes. Saldo 0.
- Avaliação 30100 (v14b): 31-37, V/E/D 8/39/13, posse 14,7%, 59 chutes. Saldo −6.
- Avaliação 30200 (v14b): 43-43, V/E/D 7/46/7, posse 15,5%, 65 chutes. Saldo 0.
- Avaliação 30300 (v14b): 75-81, V/E/D 6/42/12, posse 18,6%, 100 chutes. Saldo −6. Recordes de gols a favor (75), de chutes (100) e de posse (18,6%); jogo muito aberto, defesa sofreu 81.
- Avaliação 30400 (v14b): 45-46, V/E/D 6/47/7, posse 14,3%, 63 chutes. Saldo −1.
- Avaliação 30500 (v14b): 48-48, V/E/D 9/43/8, posse 14,8%, 68 chutes. Saldo 0.
- Avaliação 30600 (v14b): 55-54, V/E/D 5/51/4, posse 15,7%, 80 chutes. Saldo +1.
- Avaliação 30700 (v14b): 30-41, V/E/D 4/44/12, posse 14,9%, 67 chutes. Saldo −11.
- Avaliação 30800 (v14b): 54-56, V/E/D 10/38/12, posse 16,4%, 74 chutes. Saldo −2.
- Avaliação 30900 (v14b): 40-38, V/E/D 7/48/5, posse 14,2%, 59 chutes. Saldo +2.
- Avaliação 31000 (v14b): 47-48, V/E/D 6/47/7, posse 14,5%, 71 chutes. Saldo −1.
- Avaliação 31100 (v14b): 52-49, V/E/D 9/45/6, posse 14,3%, 70 chutes. Saldo +3. Últimas 3: +2, −1, +3 (média +1,3) — **primeira média de 3 avaliações positiva**. Média do bloco 30000–31100: −1,75 (anterior −4,1). 6 das 12 com saldo ≥ 0. Melhor rede segue a 27100 (+4). Sem mudanças.
- Avaliação 31200 (v14b): 45-47, V/E/D 7/44/9, posse 16,2%, 68 chutes. Saldo −2.
- Avaliação 31300 (v14b): 58-57, V/E/D 7/48/5, posse 18,2%, 76 chutes. Saldo +1.
- Avaliação 31400 (v14b): 66-65, V/E/D 7/47/6, posse 18,0%, 85 chutes. Saldo +1.
- Avaliação 31500 (v14b): 49-47, V/E/D 9/44/7, posse 18,2%, 69 chutes. Saldo +2.
- Avaliação 31600 (v14b): 42-39, V/E/D 8/47/5, posse 15,6%, 62 chutes. Saldo +3.
- **Avaliação 31700 (v14b): 55-48, V/E/D 8/51/1, posse 17,6%, 72 chutes. Saldo +7 — nova melhor** (superou a 27100, +4). Sobrescrita depois pela 31900; sem cópia separada.
- Avaliação 31800 (v14b): 81-75, V/E/D 7/52/1, posse 21,5%, 100 chutes. Saldo +6.
- **Avaliação 31900 (v14b): 105-98, V/E/D 12/43/5, posse 23,0%, 120 chutes. Saldo +7 — nova melhor** (empata em saldo com a 31700 e ganha no critério do treino). Sobrescrita depois pela 32300; sem cópia separada.
- Avaliação 32000 (v14b): 55-57, V/E/D 5/48/7, posse 19,0%, 77 chutes. Saldo −2.
- Avaliação 32100 (v14b): 66-59, V/E/D 11/45/4, posse 19,8%, 78 chutes. Saldo +7.
- Avaliação 32200 (v14b): 66-66, V/E/D 6/48/6, posse 20,5%, 79 chutes. Saldo 0.
- **Avaliação 32300 (v14b): 92-84, V/E/D 12/44/4, posse 24,3%, 102 chutes. Saldo +8 — nova melhor rede.** Copiado `rede_melhor.pt` para `runs/dqn/rede_v14b_32300.pt`. Últimas 3: +7, 0, +8 (média +5). **Média do bloco 31200–32300: +3,2 — primeiro bloco com média positiva** (anterior −1,75). 10 das 12 avaliações com saldo ≥ 0. Mudança de estilo: jogo muito mais aberto (gols a favor de ~45 para até 105 por avaliação, chutes até 120), posse subiu de ~15% para 18–24%, vitórias até 12. Sem mudanças no treino. Duas melhores redes (31700 e 31900) se perderam por sobrescrita — reforça a proposta de guardar cópia automática de cada "nova melhor".
- **Avaliação 32400 (v14b): 124-115, V/E/D 10/49/1, posse 27,9%, 128 chutes. Saldo +9 — nova melhor.** Copiado `rede_melhor.pt` para `runs/dqn/rede_v14b_32400.pt`.
- Avaliação 32500 (v14b): 128-132, V/E/D 12/32/16, posse 29,4%, 145 chutes. Saldo −4.
- Avaliação 32600 (v14b): 137-136, V/E/D 7/47/6, posse 30,0%, 143 chutes. Saldo +1.
- Avaliação 32700 (v14b): 175-168, V/E/D 8/51/1, posse 36,1%, 178 chutes. Saldo +7.
- Avaliação 32800 (v14b): 206-214, V/E/D 3/46/11, posse 42,4%, 209 chutes. Saldo −8.
- Avaliação 32900 (v14b): 174-180, V/E/D 9/42/9, posse 38,6%, 183 chutes. Saldo −6.
- Avaliação 33000 (v14b): 204-199, V/E/D 5/55/0, posse 36,9%, 208 chutes. Saldo +5.
- Avaliação 33100 (v14b): 184-202, V/E/D 5/36/19, posse 39,8%, 209 chutes. Saldo −18.
- Avaliação 33200 (v14b): 182-188, V/E/D 5/44/11, posse 38,8%, 186 chutes. Saldo −6.
- Avaliação 33300 (v14b): 153-162, V/E/D 3/45/12, posse 36,6%, 167 chutes. Saldo −9.
- Avaliação 33400 (v14b): 190-185, V/E/D 6/53/1, posse 39,1%, 192 chutes. Saldo +5.
- Avaliação 33500 (v14b): 191-188, V/E/D 5/53/2, posse 39,5%, 197 chutes. Saldo +3. Últimas 3: −9, +5, +3 (média 0). Média do bloco 32400–33500: −1,75 (anterior +3,2).
- **ALERTA — troca de gols (reward hacking provável).** Nas avaliações (epsilon 0, EMA) os gols explodiram: de ~45 para ~200 por lado em 60 jogos (≈3,3 gols de cada time por partida), quase tudo empate. Nas partidas de treino o placar segue normal (0-1, 1-1). Causa provável na recompensa: `goal=10` e `goal_against=5` → um 1-1 rende +5 líquido (mais os chutes), então trocar gols compensa. Sinais juntos: perda subiu de ~0,19 (partida ~30400) para ~0,43 (33200) e o Q médio ficou positivo (até 4,4). O saldo não melhorou com isso. A "melhor rede" do treino passou a ser escolhida nesse regime (32300 e 32400 já são de jogos muito abertos); a 27100 (54-50, +4, regime normal) não tem cópia — só `rede_v14b_27100.pt`, que existe. Propostas ao Max (não aplicadas): (a) parar e ficar com uma rede de antes da troca de gols (`rede_v14b_27100.pt`); (b) v16 com `goal_against` igual a `goal` (10) para tirar o lucro da troca, a partir de `rede_v14b_27100.pt`; (c) só observar.
- Avaliação 33600 (v14b): 202-193, V/E/D 9/51/0, posse 39,9%, 203 chutes. Saldo +9 — nova melhor pelo critério do treino (empata em saldo com a 32400). Copiado para `runs/dqn/rede_v14b_33600.pt`. Regime de troca de gols.
- Avaliação 33700 (v14b): 228-225, V/E/D 7/49/4, posse 42,7%, 229 chutes. Saldo +3.
- Avaliação 33800 (v14b): 206-217, V/E/D 7/41/12, posse 44,6%, 218 chutes. Saldo −11.
- Avaliação 33900 (v14b): 187-186, V/E/D 7/47/6, posse 40,0%, 188 chutes. Saldo +1.
- Avaliação 34000 (v14b): 188-181, V/E/D 7/53/0, posse 38,3%, 190 chutes. Saldo +7.
- Avaliação 34100 (v14b): 176-170, V/E/D 9/48/3, posse 36,8%, 176 chutes. Saldo +6.
- Avaliação 34200 (v14b): 128-150, V/E/D 5/28/27, posse 33,3%, 159 chutes. Saldo −22.
- Avaliação 34300 (v14b): 190-191, V/E/D 7/45/8, posse 36,1%, 192 chutes. Saldo −1.
- Avaliação 34400 (v14b): 153-157, V/E/D 5/46/9, posse 32,1%, 159 chutes. Saldo −4.
- Avaliação 34500 (v14b): 185-179, V/E/D 6/54/0, posse 38,5%, 190 chutes. Saldo +6.
- Avaliação 34600 (v14b): 142-155, V/E/D 7/35/18, posse 31,3%, 161 chutes. Saldo −13.
- Avaliação 34700 (v14b): 180-180, V/E/D 9/42/9, posse 35,9%, 180 chutes. Saldo 0.
- Avaliação 34800 (v14b): 170-175, V/E/D 10/35/15, posse 35,3%, 172 chutes. Saldo −5. Últimas 3: −13, 0, −5 (média −6). Média do bloco 33600–34800 (13 avaliações): −1,8. Troca de gols continua (~180 gols por lado em 60 jogos, quase 1 gol por chute); oscilação maior (de +9 a −22). Últimas 200 partidas de treino: Q médio 2,1, perda média 0,38. Sem mudanças; decisão sobre v16 (goal_against=10) esperando o Max.
- Avaliação 34900 (v14b): 150-148, V/E/D 7/48/5, posse 33,0%, 152 chutes. Saldo +2.
- Avaliação 35000 (v14b): 171-161, V/E/D 10/50/0, posse 37,9%, 171 chutes. Saldo +10 — nova melhor pelo critério do treino (regime de troca de gols). Copiado para `runs/dqn/rede_v14b_35000.pt`.
- Avaliação 35100 (v14b): 104-126, V/E/D 2/34/24, posse 27,0%, 126 chutes. Saldo −22.
- Avaliação 35200 (v14b): 129-158, V/E/D 7/23/30, posse 34,1%, 133 chutes. Saldo −29.
- Avaliação 35300 (v14b): 148-160, V/E/D 4/40/16, posse 34,4%, 154 chutes. Saldo −12.
- Avaliação 35400 (v14b): 182-186, V/E/D 7/42/11, posse 34,6%, 192 chutes. Saldo −4.
- Avaliação 35500 (v14b): 137-144, V/E/D 7/39/14, posse 30,8%, 154 chutes. Saldo −7.
- Avaliação 35600 (v14b): 141-144, V/E/D 9/39/12, posse 31,5%, 144 chutes. Saldo −3.
- Avaliação 35700 (v14b): 167-162, V/E/D 6/53/1, posse 30,9%, 171 chutes. Saldo +5.
- Avaliação 35800 (v14b): 188-194, V/E/D 5/44/11, posse 33,6%, 188 chutes. Saldo −6.
- Avaliação 35900 (v14b): 135-126, V/E/D 10/49/1, posse 25,9%, 135 chutes. Saldo +9.
- Avaliação 36000 (v14b): 137-144, V/E/D 6/41/13, posse 27,9%, 142 chutes. Saldo −7. Últimas 3: −6, +9, −7 (média −1). Média do bloco 34900–36000: −5,3 (anteriores −1,75 e −1,8): piorou e ficou mais instável (de +10 a −29; 35100–35300 com média −21). Troca de gols continua (~150 por lado). Últimas 200 partidas de treino: Q médio 0,9, perda 0,35. Sem mudanças; decisão sobre v16 esperando o Max.
- Avaliação 36100 (v14b): 113-105, V/E/D 8/52/0, posse 26,1%, 116 chutes. Saldo +8.
- Avaliação 36200 (v14b): 72-97, V/E/D 6/25/29, posse 24,0%, 104 chutes. Saldo −25.
- Avaliação 36300 (v14b): 119-138, V/E/D 4/33/23, posse 25,3%, 130 chutes. Saldo −19.
- Avaliação 36400 (v14b): 104-101, V/E/D 5/54/1, posse 24,4%, 109 chutes. Saldo +3.
- Avaliação 36500 (v14b): 115-110, V/E/D 7/51/2, posse 23,8%, 121 chutes. Saldo +5.
- Avaliação 36600 (v14b): 137-130, V/E/D 9/49/2, posse 25,7%, 141 chutes. Saldo +7.
- Avaliação 36700 (v14b): 99-120, V/E/D 5/32/23, posse 22,5%, 101 chutes. Saldo −21.
- Avaliação 36800 (v14b): 129-132, V/E/D 6/45/9, posse 25,2%, 133 chutes. Saldo −3.
- Avaliação 36900 (v14b): 137-144, V/E/D 4/45/11, posse 29,2%, 141 chutes. Saldo −7.
- Avaliação 37000 (v14b): 148-143, V/E/D 8/49/3, posse 29,1%, 152 chutes. Saldo +5.
- Avaliação 37100 (v14b): 155-154, V/E/D 6/49/5, posse 29,2%, 157 chutes. Saldo +1.
- Avaliação 37200 (v14b): 147-157, V/E/D 7/36/17, posse 27,7%, 149 chutes. Saldo −10.
- Avaliação 37300 (v14b): 121-129, V/E/D 7/40/13, posse 28,9%, 121 chutes. Saldo −8. Últimas 3: +1, −10, −8 (média −6). Média do bloco 36100–37300 (13 avaliações): −4,9. Ainda muito instável (de +8 a −25; três avaliações abaixo de −19). Troca de gols menor (~125 por lado, era ~180) e perda caindo (0,30, era 0,43); Q médio 0,3. Sem mudanças; decisão sobre v16 esperando o Max.

## v16 — gol sofrido de 5 para 12, contra a troca de gols (2026-12-10, partida 37492)
- **Diagnóstico (Max viu no jogo):** o agente pega a bola na defesa e corre para o próprio gol para fazer gol contra. Como quem sofre o gol dá a saída, o Brasil sai com a bola e marca do outro lado. Com `goal=10` e `goal_against=5`, cada volta rendia cerca de +6 (−5 + 10 + 1 do chute). Isso explica as avaliações com ~150–200 gols por lado, quase tudo empate, desde ~32400 (perda subiu de 0,19 para 0,43, Q médio positivo).
- **Pedido do Max:** aplicar a v16 ("sim", 12h03 de qui 10/12).
- **Arquivo mudado:** `app/rl/snesrl/run_dqn.py`, linha 47: `goal_against` de 5,0 para 12,0 (maior que `goal` 10 + `shot_on_target` 1, para cada volta dar prejuízo). Nada mais mudou (lr 1e-5, epsilon 0,05). MD5 af790c77….
- **Pesos:** `rede.pt` recebeu o checkpoint completo `rede_v14b_27100.pt` (partida 27100, 54-50, +4), de antes do vício. Contadores atuais mantidos (partida 37492, decisão 8.435.700). `melhor_aval` voltou ao da 27100 (54-50), para que as redes do regime de troca de gols não bloqueiem as novas melhores.
- **Backups:** `app/rl/snesrl/run_dqn_v14b.py.bak`, `runs/dqn/rede_v14b_final.pt` (partida 37492) e `runs/dqn/rede_melhor_v14b.pt` (a "melhor" do regime de troca, 35000).
- **Container:** imagem refeita e recriada com `--gpus all --cpus 4 --memory 6g`. Primeiras partidas (37493–37500): sem erro, perda ~0,2.
- **Atenção:** as demos (`demos_dqn_v10`) guardam recompensas calculadas com a regra antiga (`goal_against` 5). Como nas demos o Max não faz gol contra, o efeito deve ser pequeno.
- **Critério:** nas avaliações 37600 a 37800 a troca de gols deve sumir (gols voltando a ~50 por lado) e a média de 3 avaliações ficar melhor que −5.
- Monitoramento a cada 2 h continua.
- Avaliação 37500 (v16, 8 partidas depois da troca — praticamente a rede da 27100): 49-52, V/E/D 7/43/10, posse 17,1%, 73 chutes. Saldo −3.
- Avaliação 37600 (v16): 37-38, V/E/D 8/43/9, posse 16,0%, 61 chutes. Saldo −1.
- Avaliação 37700 (v16): 38-38, V/E/D 5/50/5, posse 16,5%, 58 chutes. Saldo 0. Troca de gols sumiu (~38 gols por lado, eram ~125–200). Nas 241 partidas de treino da v16: Q médio −1,2 e perda 0,13 (eram ~+1 e ~0,35 no regime de troca). Últimas 3: −3, −1, 0 (média −1,3). Falta a 37800 para fechar o critério.
- Avaliação 37800 (v16): 39-38, V/E/D 8/45/7, posse 15,7%, 56 chutes. Saldo +1.
  - **Critério da v16 (37600–37800): −1, 0, +1, média 0. Passou:** a troca de gols sumiu (~38 gols por lado) e a média ficou bem acima de −5. A v16 fica.
- Avaliação 37900 (v16): 38-35, V/E/D 7/49/4, posse 15,6%, 52 chutes. Saldo +3.
- Avaliação 38000 (v16): 48-46, V/E/D 8/46/6, posse 17,4%, 64 chutes. Saldo +2.
- Avaliação 38100 (v16): 56-54, V/E/D 8/46/6, posse 16,5%, 78 chutes. Saldo +2.
- Avaliação 38200 (v16): 52-56, V/E/D 4/48/8, posse 16,9%, 70 chutes. Saldo −4.
- Avaliação 38300 (v16): 45-46, V/E/D 6/47/7, posse 14,6%, 63 chutes. Saldo −1.
- Avaliação 38400 (v16): 38-37, V/E/D 7/47/6, posse 15,0%, 62 chutes. Saldo +1.
- Avaliação 38500 (v16): 42-38, V/E/D 7/50/3, posse 14,5%, 57 chutes. Saldo +4 (empata com a melhor, 27100; não trocou).
- Avaliação 38600 (v16): 56-55, V/E/D 8/45/7, posse 18,1%, 73 chutes. Saldo +1.
- Avaliação 38700 (v16): 42-41, V/E/D 8/45/7, posse 16,5%, 59 chutes. Saldo +1. Últimas 3: +4, +1, +1 (média +2). **Média das 13 avaliações da v16 (37500–38700): +0,5, a melhor e mais estável já medida** (todas entre −4 e +4; 9 com saldo ≥ +1). Últimas 200 partidas de treino: Q médio −1,2, perda 0,15. Sem mudanças.
- **Avaliação 38800 (v16): 58-51, V/E/D 8/51/1, posse 16,8%, 75 chutes. Saldo +7 — nova melhor rede** (supera a 27100, +4), no regime limpo (sem troca de gols). Só 1 derrota em 60 jogos. Copiado `rede_melhor.pt` para `runs/dqn/rede_v16_38800.pt`.
- Avaliação 38900 (v16): 42-43, V/E/D 6/47/7, posse 15,6%, 64 chutes. Saldo −1.
- Avaliação 39000 (v16): 33-31, V/E/D 4/55/1, posse 14,2%, 55 chutes. Saldo +2.
- Avaliação 39100 (v16): 38-34, V/E/D 7/50/3, posse 13,4%, 56 chutes. Saldo +4. Últimas 3: −1, +2, +4 (média +1,7). Q médio −1,0, perda 0,13. Sem mudanças.
- Avaliação 39200 (v16): 60-57, V/E/D 10/43/7, posse 15,0%, 75 chutes. Saldo +3.
- Avaliação 39300 (v16): 66-61, V/E/D 9/47/4, posse 17,0%, 82 chutes. Saldo +5.
- Avaliação 39400 (v16): 44-40, V/E/D 6/52/2, posse 14,4%, 62 chutes. Saldo +4.
- Avaliação 39500 (v16): 38-37, V/E/D 3/55/2, posse 12,7%, 58 chutes. Saldo +1.
- Avaliação 39600 (v16): 52-50, V/E/D 7/48/5, posse 14,6%, 69 chutes. Saldo +2.
- Avaliação 39700 (v16): 49-45, V/E/D 7/50/3, posse 15,6%, 67 chutes. Saldo +4.
- Avaliação 39800 (v16): 35-32, V/E/D 6/51/3, posse 15,2%, 53 chutes. Saldo +3.
- Avaliação 39900 (v16): 29-23, V/E/D 8/50/2, posse 14,2%, 48 chutes. Saldo +6. Menor número de gols sofridos da v16 (23). Últimas 3: +4, +3, +6 (média +4,3). **Marco: oito avaliações seguidas com saldo positivo (39200–39900), média +3,5** — a primeira sequência em que o Brasil vence a Argentina de forma consistente. Derrotas por avaliação caíram para 2–7. Q médio −1,1, perda 0,13. Melhor rede segue a 38800 (+7). Sem mudanças.
- Avaliação 40000 (v16): 60-55, V/E/D 8/49/3, posse 16,7%, 80 chutes. Saldo +5.
- Avaliação 40100 (v16): 52-46, V/E/D 7/52/1, posse 15,9%, 71 chutes. Saldo +6.
- Avaliação 40200 (v16): 43-41, V/E/D 6/50/4, posse 17,8%, 60 chutes. Saldo +2.
- Avaliação 40300 (v16): 33-37, V/E/D 4/48/8, posse 14,6%, 59 chutes. Saldo −4.
- Avaliação 40400 (v16): 48-44, V/E/D 7/50/3, posse 16,5%, 66 chutes. Saldo +4.
- Avaliação 40500 (v16): 40-40, V/E/D 6/48/6, posse 16,7%, 61 chutes. Saldo 0.
- Avaliação 40600 (v16): 41-51, V/E/D 1/51/8, posse 15,5%, 69 chutes. Saldo −10.
- Avaliação 40700 (v16): 39-39, V/E/D 7/46/7, posse 13,0%, 64 chutes. Saldo 0.
- Avaliação 40800 (v16): 38-37, V/E/D 6/49/5, posse 14,1%, 60 chutes. Saldo +1.
- Avaliação 40900 (v16): 49-45, V/E/D 8/48/4, posse 15,2%, 68 chutes. Saldo +4.
- Avaliação 41000 (v16): 48-44, V/E/D 7/50/3, posse 17,0%, 67 chutes. Saldo +4.
- Avaliação 41100 (v16): 46-44, V/E/D 8/46/6, posse 17,3%, 62 chutes. Saldo +2. Últimas 3: +4, +4, +2 (média +3,3). Média do bloco 40000–41100: +1,2 (anterior, 39200–39900: +3,5). 9 de 12 com saldo ≥ 0; uma queda isolada na 40600 (−10). Placares normais (~45 gols por lado), Q médio −1,05, perda 0,14. Melhor rede segue a 38800 (+7). Sem mudanças.
- **Avaliação 41200 (v16): 54-46, V/E/D 8/52/0, posse 16,7%, 70 chutes. Saldo +8 — nova melhor rede** (supera a 38800, +7). Nenhuma derrota em 60 jogos. Copiado `rede_melhor.pt` para `runs/dqn/rede_v16_41200.pt`.
- Avaliação 41300 (v16): 47-43, V/E/D 8/48/4, posse 15,2%, 70 chutes. Saldo +4.
- Avaliação 41400 (v16): 62-57, V/E/D 8/49/3, posse 15,1%, 81 chutes. Saldo +5.
- Avaliação 41500 (v16): 42-40, V/E/D 6/50/4, posse 16,0%, 59 chutes. Saldo +2.
- Avaliação 41600 (v16): 49-43, V/E/D 7/52/1, posse 17,7%, 66 chutes. Saldo +6.
- Avaliação 41700 (v16): 55-55, V/E/D 7/46/7, posse 15,6%, 73 chutes. Saldo 0.
- Avaliação 41800 (v16): 39-36, V/E/D 7/49/4, posse 16,6%, 57 chutes. Saldo +3.
- Avaliação 41900 (v16): 60-53, V/E/D 7/53/0, posse 17,9%, 81 chutes. Saldo +7.
- Avaliação 42000 (v16): 68-62, V/E/D 8/50/2, posse 19,9%, 83 chutes. Saldo +6.
- Avaliação 42100 (v16): 49-46, V/E/D 7/49/4, posse 17,5%, 67 chutes. Saldo +3.
- Avaliação 42200 (v16): 50-42, V/E/D 9/50/1, posse 16,7%, 67 chutes. Saldo +8 (empata com a melhor, 41200; não trocou).
- Avaliação 42300 (v16): 47-47, V/E/D 5/50/5, posse 15,0%, 66 chutes. Saldo 0. Últimas 3: +3, +8, 0 (média +3,7). **Marco: doze avaliações seguidas sem saldo negativo (41200–42300), média +4,3 — o melhor bloco já medido.** Derrotas por avaliação entre 0 e 7. Placares normais (~50 por lado), Q médio −1,2, perda 0,11. Sem mudanças.
- Avaliação 42400 (v16): 42-41, V/E/D 7/47/6, posse 14,8%, 61 chutes. Saldo +1.
- Avaliação 42500 (v16): 44-41, V/E/D 8/47/5, posse 15,9%, 62 chutes. Saldo +3.
- Avaliação 42600 (v16): 46-39, V/E/D 8/51/1, posse 16,6%, 64 chutes. Saldo +7.
- Avaliação 42700 (v16): 35-32, V/E/D 6/51/3, posse 15,7%, 54 chutes. Saldo +3.
- Avaliação 42800 (v16): 44-41, V/E/D 7/49/4, posse 16,0%, 62 chutes. Saldo +3.
- Avaliação 42900 (v16): 52-52, V/E/D 6/48/6, posse 17,8%, 71 chutes. Saldo 0.
- Avaliação 43000 (v16): 44-39, V/E/D 7/51/2, posse 16,0%, 61 chutes. Saldo +5.
- Avaliação 43100 (v16): 53-50, V/E/D 8/47/5, posse 16,7%, 71 chutes. Saldo +3.
- Avaliação 43200 (v16): 40-38, V/E/D 7/48/5, posse 15,6%, 65 chutes. Saldo +2.
- Avaliação 43300 (v16): 48-40, V/E/D 8/52/0, posse 18,1%, 66 chutes. Saldo +8 (empata com a melhor, 41200; não trocou). Nenhuma derrota.
- Avaliação 43400 (v16): 52-46, V/E/D 9/48/3, posse 20,0%, 71 chutes. Saldo +6.
- Avaliação 43500 (v16): 46-41, V/E/D 8/49/3, posse 17,1%, 65 chutes. Saldo +5.
- Avaliação 43600 (v16): 58-55, V/E/D 7/49/4, posse 19,2%, 78 chutes. Saldo +3. Últimas 3: +6, +5, +3 (média +4,7). Média do bloco 42400–43600 (13 avaliações): +3,8, todas com saldo ≥ 0. **Marco: 25 avaliações seguidas sem saldo negativo (41200–43600).** Posse subindo (até 20%). Placares normais, Q médio −1,0, perda 0,12. Melhor rede segue a 41200 (+8). Sem mudanças.
- Avaliação 43700 (v16): 46-43, V/E/D 6/51/3, posse 17,2%, 64 chutes. Saldo +3.
- Avaliação 43800 (v16): 52-46, V/E/D 9/48/3, posse 17,9%, 70 chutes. Saldo +6.
- Avaliação 43900 (v16): 59-58, V/E/D 6/49/5, posse 17,4%, 79 chutes. Saldo +1.
- Avaliação 44000 (v16): 40-31, V/E/D 10/49/1, posse 14,8%, 56 chutes. Saldo +9. **NOVA MELHOR** (supera a 41200, +8); copiada para runs/dqn/rede_v16_44000.pt. 10 vitórias, recorde da v16.
- Avaliação 44100 (v16): 39-37, V/E/D 5/52/3, posse 16,4%, 57 chutes. Saldo +2.
- Avaliação 44200 (v16): 38-42, V/E/D 5/46/9, posse 17,1%, 60 chutes. Saldo −4 (encerra a sequência de 29 avaliações sem saldo negativo, 41200–44100).
- Avaliação 44300 (v16): 48-49, V/E/D 6/47/7, posse 17,3%, 65 chutes. Saldo −1.
- Avaliação 44400 (v16): 49-44, V/E/D 8/49/3, posse 17,7%, 66 chutes. Saldo +5.
- Avaliação 44500 (v16): 34-32, V/E/D 5/52/3, posse 16,0%, 53 chutes. Saldo +2.
- Avaliação 44600 (v16): 50-45, V/E/D 8/49/3, posse 17,9%, 68 chutes. Saldo +5.
- Avaliação 44700 (v16): 53-54, V/E/D 7/45/8, posse 17,7%, 72 chutes. Saldo −1.
- Avaliação 44800 (v16): 80-78, V/E/D 7/48/5, posse 19,9%, 100 chutes. Saldo +2. Últimas 3: +5, −1, +2 (média +2,0). Média do bloco 43700–44800 (12 avaliações): +2,4. Atenção: 44800 teve o maior número de gols da v16 (158 no total), ainda abaixo do limiar de ~100 por lado; perda média subiu para 0,16 (era 0,12), Q médio −1,06. Acompanhar se os gols seguem subindo (sinal de nova troca de gols). Sem mudanças.
- Avaliação 44900 (v16): 55-56, V/E/D 6/47/7, posse 16,3%, 74 chutes. Saldo −1.
- Reinício do Pichau: o Windows reiniciou por volta de sex 11/12 00h30 (03h30 UTC). O container voltou sozinho (restart unless-stopped, 03:31 UTC), sem erro (exit 0, sem OOM), e o treino retomou de rede.pt com 45000 partidas ("checkpoint carregado ... 45000 partidas, 10125000 decisoes, epsilon 0.05"). Perdeu só a avaliação da 45000, que não chegou a rodar. Nenhuma intervenção.
- Avaliação 45100 (v16): 42-38, V/E/D 9/46/5, posse 19,7%, 62 chutes. Saldo +4.
- Avaliação 45200 (v16): 30-25, V/E/D 5/55/0, posse 17,1%, 45 chutes. Saldo +5.
- Avaliação 45300 (v16): 45-42, V/E/D 9/45/6, posse 18,0%, 62 chutes. Saldo +3.
- Avaliação 45400 (v16): 37-40, V/E/D 3/51/6, posse 18,0%, 58 chutes. Saldo −3.
- Avaliação 45500 (v16): 48-49, V/E/D 5/49/6, posse 19,6%, 65 chutes. Saldo −1.
- Avaliação 45600 (v16): 41-38, V/E/D 8/47/5, posse 19,5%, 56 chutes. Saldo +3.
- Avaliação 45700 (v16): 57-58, V/E/D 5/49/6, posse 19,1%, 73 chutes. Saldo −1.
- Avaliação 45800 (v16): 53-51, V/E/D 6/50/4, posse 19,5%, 67 chutes. Saldo +2.
- Avaliação 45900 (v16): 61-56, V/E/D 5/55/0, posse 19,1%, 81 chutes. Saldo +5.
- Avaliação 46000 (v16): 51-47, V/E/D 7/50/3, posse 19,7%, 69 chutes. Saldo +4. Últimas 3: +2, +5, +4 (média +3,7). Média do bloco 44900–46000 (11 avaliações): +1,8. Gols voltaram ao normal (máx. 61 por lado; o pico de 80-78 na 44800 não se repetiu); perda média 0,14, Q médio −0,85. Posse estável em ~19%. Melhor rede segue a 44000 (+9). Sem mudanças.
- Avaliação 46100 (v16): 62-60, V/E/D 5/52/3, posse 20,8%, 84 chutes. Saldo +2.
- Avaliação 46200 (v16): 70-72, V/E/D 4/50/6, posse 20,7%, 94 chutes. Saldo −2.
- Avaliação 46300 (v16): 52-57, V/E/D 3/49/8, posse 20,6%, 74 chutes. Saldo −5.
- Avaliação 46400 (v16): 40-43, V/E/D 5/47/8, posse 17,2%, 65 chutes. Saldo −3.
- Avaliação 46500 (v16): 48-51, V/E/D 7/43/10, posse 18,6%, 67 chutes. Saldo −3.
- Avaliação 46600 (v16): 44-39, V/E/D 6/53/1, posse 16,3%, 61 chutes. Saldo +5.
- Avaliação 46700 (v16): 62-68, V/E/D 4/46/10, posse 21,5%, 78 chutes. Saldo −6.
- Avaliação 46800 (v16): 91-89, V/E/D 7/48/5, posse 23,7%, 104 chutes. Saldo +2.
- Avaliação 46900 (v16): 110-101, V/E/D 9/51/0, posse 25,9%, 126 chutes. Saldo +9. "Nova melhor" pelo critério (empata em saldo com a 44000, mas com mais gols); copiada para runs/dqn/rede_v16_46900.pt. SUSPEITA: primeira avaliação da v16 com mais de 100 gols por lado.
- Avaliação 47000 (v16): 86-83, V/E/D 7/49/4, posse 25,7%, 101 chutes. Saldo +3.
- Avaliação 47100 (v16): 90-88, V/E/D 4/54/2, posse 23,6%, 107 chutes. Saldo +2.
- Avaliação 47200 (v16): 91-86, V/E/D 9/47/4, posse 25,4%, 103 chutes. Saldo +5.
- Avaliação 47300 (v16): 73-68, V/E/D 7/51/2, posse 22,8%, 87 chutes. Saldo +5. Últimas 3: +2, +5, +5 (média +4,0). Média do bloco 46100–47300 (13 avaliações): +1,1.
- ALERTA (sex 11/12, 04h20): sinais de nova troca de gols na v16, como na v14b a partir da 32400. Gols por lado na avaliação subiram de ~45 (até 46000) para ~90 (46800–47200), com 110-101 na 46900. No treino, gols por partida subiram de BRA 0,31 / ARG 0,75 (44000–44300) para BRA 0,49 / ARG 1,08 (47000–47339), com vários 3-3 e 2-4; Q médio subiu de −0,85 para −0,55 (até +3,3 nos jogos de muitos gols); perda média 0,12 → 0,19. Ex.: partida 47191 empatou 3-3 com 3 chutes e recompensa +23 (só gols, chutes e empate dariam −8: o resto vem de faixas/posse/passes). Avisei o Max; nada mudado. Redes seguras guardadas: rede_v16_44000.pt (40-31, +9) e rede_v16_41200.pt.
- Avaliação 47400 (v16): 111-107, V/E/D 7/50/3, posse 26,5%, 123 chutes. Saldo +4.
- Avaliação 47500 (v16): 84-75, V/E/D 9/51/0, posse 24,2%, 93 chutes. Saldo +9 (empata com a melhor 46900; não trocou).
- Avaliação 47600 (v16): 82-79, V/E/D 7/49/4, posse 23,3%, 95 chutes. Saldo +3.
- Avaliação 47700 (v16): 70-69, V/E/D 5/51/4, posse 22,5%, 80 chutes. Saldo +1.
- Avaliação 47800 (v16): 86-91, V/E/D 5/45/10, posse 24,6%, 97 chutes. Saldo −5.
- Avaliação 47900 (v16): 70-65, V/E/D 7/51/2, posse 21,7%, 83 chutes. Saldo +5.
- Avaliação 48000 (v16): 84-81, V/E/D 4/55/1, posse 23,1%, 103 chutes. Saldo +3.
- Avaliação 48100 (v16): 102-97, V/E/D 7/51/2, posse 27,9%, 116 chutes. Saldo +5.
- Avaliação 48200 (v16): 108-109, V/E/D 7/45/8, posse 29,4%, 120 chutes. Saldo −1.
- Avaliação 48300 (v16): 92-85, V/E/D 7/53/0, posse 27,4%, 104 chutes. Saldo +7.
- Avaliação 48400 (v16): 107-115, V/E/D 4/45/11, posse 29,0%, 123 chutes. Saldo −8.
- Avaliação 48500 (v16): 123-133, V/E/D 5/40/15, posse 30,4%, 136 chutes. Saldo −10 (pior da v16; 15 derrotas). Últimas 3: +7, −8, −10 (média −3,7). Média do bloco 47400–48500 (12 avaliações): +1,1.
- Troca de gols PIORANDO (sex 11/12, 06h22): gols por lado nas avaliações em ~100–130 (eram ~90 no bloco anterior e ~45 até 46000), com o saldo virando negativo e as derrotas subindo (11 e 15 nas duas últimas). Treino (últimas 300): gols/partida BRA 0,53 ARG 1,24 (era 0,49 × 1,08), 9 partidas com 6+ gols. Q médio −0,49, perda 0,20. Ainda abaixo dos ~200 por lado da v14b, mas na mesma trajetória. Max avisado de novo; nada mudado (aguardando a decisão dele).
- Avaliação 48600 (v16): 122-120, V/E/D 7/48/5, posse 30,9%, 135 chutes. Saldo +2.
- Avaliação 48700 (v16): 101-97, V/E/D 7/50/3, posse 27,4%, 111 chutes. Saldo +4.
- Avaliação 48800 (v16): 124-133, V/E/D 4/43/13, posse 29,6%, 136 chutes. Saldo −9.
- Avaliação 48900 (v16): 91-88, V/E/D 7/49/4, posse 24,7%, 102 chutes. Saldo +3.
- Avaliação 49000 (v16): 109-107, V/E/D 7/48/5, posse 25,6%, 120 chutes. Saldo +2.
- Avaliação 49100 (v16): 133-139, V/E/D 5/44/11, posse 33,6%, 144 chutes. Saldo −6.
- Avaliação 49200 (v16): 103-103, V/E/D 4/52/4, posse 28,7%, 118 chutes. Saldo 0.
- Avaliação 49300 (v16): 151-149, V/E/D 7/48/5, posse 35,9%, 164 chutes. Saldo +2.
- Avaliação 49400 (v16): 117-110, V/E/D 7/53/0, posse 31,8%, 131 chutes. Saldo +7.
- Avaliação 49500 (v16): 138-136, V/E/D 7/48/5, posse 31,9%, 151 chutes. Saldo +2.
- Avaliação 49600 (v16): 142-145, V/E/D 6/45/9, posse 34,2%, 153 chutes. Saldo −3.
- Avaliação 49700 (v16): 118-117, V/E/D 6/49/5, posse 28,7%, 131 chutes. Saldo +1.
- Avaliação 49800 (v16): 135-136, V/E/D 6/47/7, posse 31,9%, 146 chutes. Saldo −1. Últimas 3: −3, +1, −1 (média −1,0). Média do bloco 48600–49800 (13 avaliações): +0,3.
- Troca de gols segue piorando (sex 11/12, 08h25): gols por lado em ~100–150 (pico 151-149 na 49300), posse da avaliação 25–36%. Treino (últimas 300): 0,53 × 1,30 gols por partida, 10 partidas com 6+ gols; Q médio −0,42, perda 0,21. Saldo médio caiu para ~0: o jogo virou troca de gols sem ganho real. Max avisado pela 3ª vez; nada mudado. Lenovo inacessível nesta rodada também: push pendente desde 7f27fb44.
- Avaliação 49900 (v16): 100-109, V/E/D 0/51/9, posse 27,9%, 115 chutes. Saldo −9 (nenhuma vitória).
- Avaliação 50000 (v16): 138-134, V/E/D 7/50/3, posse 32,6%, 149 chutes. Saldo +4.
- Avaliação 50100 (v16): 146-144, V/E/D 6/50/4, posse 31,9%, 161 chutes. Saldo +2.
- Avaliação 50200 (v16): 138-129, V/E/D 9/51/0, posse 33,6%, 148 chutes. Saldo +9. "Nova melhor" pelo critério (mesmo saldo da 44000 e da 46900, com mais gols); copiada para runs/dqn/rede_v16_50200.pt. SUSPEITA (troca de gols).
- Avaliação 50300 (v16): 171-169, V/E/D 6/50/4, posse 37,8%, 182 chutes. Saldo +2.
- Avaliação 50400 (v16): 179-175, V/E/D 8/48/4, posse 36,8%, 189 chutes. Saldo +4.
- Avaliação 50500 (v16): 157-159, V/E/D 4/50/6, posse 38,8%, 168 chutes. Saldo −2.
- Avaliação 50600 (v16): 167-161, V/E/D 9/48/3, posse 36,6%, 176 chutes. Saldo +6.
- Avaliação 50700 (v16): 120-122, V/E/D 7/44/9, posse 31,5%, 132 chutes. Saldo −2.
- Avaliação 50800 (v16): 113-108, V/E/D 7/51/2, posse 29,3%, 124 chutes. Saldo +5.
- Avaliação 50900 (v16): 118-112, V/E/D 7/52/1, posse 29,3%, 128 chutes. Saldo +6.
- Avaliação 51000 (v16): 134-135, V/E/D 6/47/7, posse 31,6%, 144 chutes. Saldo −1. Últimas 3: +5, +6, −1 (média +3,3). Média do bloco 49900–51000 (12 avaliações): +2,0.
- Troca de gols chegou a ~170–180 por lado (50300: 171-169; 50400: 179-175), perto dos ~200 da v14b; depois voltou a ~110–135. Treino (últimas 300): 0,55 × 1,27 gols por partida; Q médio −0,25 (subindo), perda 0,22. Saldo segue em torno de +2 (sem ganho real). Max avisado pela 4ª vez; nada mudado. Lenovo inacessível pela 3ª rodada seguida: push pendente desde 7f27fb44.
- Avaliação 51100 (v16): 158-158, V/E/D 6/48/6, posse 37,4%, 169 chutes. Saldo 0.
- Avaliação 51200 (v16): 161-169, V/E/D 2/48/10, posse 35,8%, 172 chutes. Saldo −8.
- Avaliação 51300 (v16): 159-159, V/E/D 4/52/4, posse 37,2%, 170 chutes. Saldo 0.
- Avaliação 51400 (v16): 163-162, V/E/D 5/51/4, posse 38,1%, 174 chutes. Saldo +1.
- Avaliação 51500 (v16): 167-162, V/E/D 7/51/2, posse 39,4%, 176 chutes. Saldo +5.
- Avaliação 51600 (v16): 178-189, V/E/D 7/35/18, posse 40,4%, 188 chutes. Saldo −11 (18 derrotas, pior da v16).
- Avaliação 51700 (v16): 124-129, V/E/D 5/45/10, posse 34,1%, 135 chutes. Saldo −5.
- Avaliação 51800 (v16): 113-111, V/E/D 7/48/5, posse 33,6%, 125 chutes. Saldo +2.
- Avaliação 51900 (v16): 140-137, V/E/D 6/51/3, posse 35,6%, 151 chutes. Saldo +3.
- Avaliação 52000 (v16): 140-149, V/E/D 5/41/14, posse 35,6%, 153 chutes. Saldo −9.
- Avaliação 52100 (v16): 160-159, V/E/D 7/47/6, posse 39,7%, 175 chutes. Saldo +1.
- Avaliação 52200 (v16): 140-141, V/E/D 5/49/6, posse 34,5%, 154 chutes. Saldo −1.
- Avaliação 52300 (v16): 152-159, V/E/D 7/39/14, posse 36,7%, 166 chutes. Saldo −7. Últimas 3: +1, −1, −7 (média −2,3). Média do bloco 51100–52300 (13 avaliações): −2,2 (primeiro bloco negativo da v16).
- Troca de gols estabilizada em ~140–180 por lado (pico 178-189 na 51600), com o saldo agora negativo e derrotas subindo (até 18). Treino (últimas 300): 0,56 × 1,25 gols por partida; Q médio −0,09 (subindo), perda 0,21. Mesmo quadro da v14b. Max avisado pela 5ª vez; nada mudado. Lenovo inacessível pela 4ª rodada: push pendente desde 7f27fb44.
- Avaliação 52400 (v16): 99-99, V/E/D 7/46/7, posse 28,7%, 111 chutes. Saldo 0.
- Avaliação 52500 (v16): 94-92, V/E/D 7/48/5, posse 24,6%, 103 chutes. Saldo +2.
- Avaliação 52600 (v16): 85-86, V/E/D 7/45/8, posse 24,1%, 98 chutes. Saldo −1.
- Avaliação 52700 (v16): 119-115, V/E/D 7/50/3, posse 33,0%, 131 chutes. Saldo +4.
- Avaliação 52800 (v16): 122-129, V/E/D 6/41/13, posse 33,2%, 138 chutes. Saldo −7.
- Avaliação 52900 (v16): 127-124, V/E/D 6/51/3, posse 35,6%, 136 chutes. Saldo +3.
- Avaliação 53000 (v16): 153-148, V/E/D 7/51/2, posse 37,2%, 163 chutes. Saldo +5.
- Avaliação 53100 (v16): 115-109, V/E/D 7/52/1, posse 37,9%, 123 chutes. Saldo +6.
- Avaliação 53200 (v16): 106-102, V/E/D 7/50/3, posse 37,2%, 113 chutes. Saldo +4.
- Avaliação 53300 (v16): 106-116, V/E/D 1/48/11, posse 32,3%, 125 chutes. Saldo −10.
- Avaliação 53400 (v16): 78-84, V/E/D 7/40/13, posse 27,7%, 111 chutes. Saldo −6.
- Avaliação 53500 (v16): 112-111, V/E/D 6/49/5, posse 34,2%, 124 chutes. Saldo +1. Últimas 3: −10, −6, +1 (média −5,0). Média do bloco 52400–53500 (12 avaliações): +0,1.
- Troca de gols recuou um pouco: ~80–150 por lado (era ~140–180). Treino (últimas 300): 0,38 × 1,12 gols por partida; Q médio caiu para −0,83, perda 0,19. Saldo segue perto de zero, sem ganho real e ainda longe da fase limpa (~45 por lado até 46000). Max avisado pela 6ª vez; nada mudado. Lenovo inacessível pela 5ª rodada: push pendente desde 7f27fb44.
- Avaliação 53600 (v16): 102-100, V/E/D 4/54/2, posse 32,2%, 117 chutes. Saldo +2.
- Avaliação 53700 (v16): 152-158, V/E/D 7/40/13, posse 36,0%, 164 chutes. Saldo −6.
- Avaliação 53800 (v16): 166-164, V/E/D 7/48/5, posse 37,5%, 176 chutes. Saldo +2.
- Avaliação 53900 (v16): 124-120, V/E/D 7/50/3, posse 34,3%, 132 chutes. Saldo +4.
- Avaliação 54000 (v16): 121-119, V/E/D 4/54/2, posse 34,0%, 131 chutes. Saldo +2.
- Avaliação 54100 (v16): 119-117, V/E/D 9/44/7, posse 33,5%, 130 chutes. Saldo +2.
- Avaliação 54200 (v16): 101-97, V/E/D 6/52/2, posse 32,7%, 115 chutes. Saldo +4.
- Avaliação 54300 (v16): 93-89, V/E/D 8/48/4, posse 29,0%, 103 chutes. Saldo +4.
- Avaliação 54400 (v16): 90-88, V/E/D 7/48/5, posse 30,1%, 103 chutes. Saldo +2.
- Avaliação 54500 (v16): 84-85, V/E/D 5/49/6, posse 29,1%, 101 chutes. Saldo −1.
- Avaliação 54600 (v16): 59-52, V/E/D 11/45/4, posse 22,9%, 68 chutes. Saldo +7 (11 vitórias, recorde da v16).
- Avaliação 54700 (v16): 73-68, V/E/D 8/49/3, posse 25,2%, 85 chutes. Saldo +5. Últimas 3: −1, +7, +5 (média +3,7). Média do bloco 53600–54700 (12 avaliações): +2,25.
- Troca de gols RECUANDO sozinha: gols por lado caíram de ~150–165 (53700–53800) para ~55–75 (54600–54700), com queda contínua desde 54100. Treino (últimas 300): 0,37 × 0,79 gols por partida (era 0,56 × 1,25), só 2 partidas com 6+ gols; Q médio −1,23, perda 0,17 — números parecidos com a fase limpa (44000). Max avisado; nada mudado. Lenovo inacessível pela 6ª rodada: push pendente desde 7f27fb44.
- Avaliação 54800 (v16): 103-91, V/E/D 14/44/2, posse 29,1%, 109 chutes. Saldo +12. **NOVA MELHOR** (supera +9 da 44000/46900/50200); copiada para runs/dqn/rede_v16_54800.pt. Recorde da v16 em saldo e vitórias (14). Ainda com muitos gols (fim da troca de gols).
- Avaliação 54900 (v16): 85-79, V/E/D 10/46/4, posse 26,4%, 98 chutes. Saldo +6.
- Avaliação 55000 (v16): 74-70, V/E/D 9/46/5, posse 25,4%, 89 chutes. Saldo +4.
- Avaliação 55100 (v16): 57-50, V/E/D 12/43/5, posse 21,5%, 73 chutes. Saldo +7.
- Avaliação 55200 (v16): 65-60, V/E/D 5/53/2, posse 23,2%, 80 chutes. Saldo +5.
- Avaliação 55300 (v16): 43-34, V/E/D 11/47/2, posse 18,5%, 58 chutes. Saldo +9.
- Avaliação 55400 (v16): 32-24, V/E/D 11/46/3, posse 15,0%, 47 chutes. Saldo +8.
- Avaliação 55500 (v16): 37-36, V/E/D 7/48/5, posse 15,3%, 55 chutes. Saldo +1.
- Avaliação 55600 (v16): 53-49, V/E/D 7/50/3, posse 15,4%, 63 chutes. Saldo +4.
- Avaliação 55700 (v16): 42-39, V/E/D 7/49/4, posse 16,4%, 58 chutes. Saldo +3.
- Avaliação 55800 (v16): 51-46, V/E/D 6/53/1, posse 18,7%, 65 chutes. Saldo +5.
- Avaliação 55900 (v16): 36-33, V/E/D 10/43/7, posse 18,3%, 51 chutes. Saldo +3.
- Avaliação 56000 (v16): 35-37, V/E/D 5/48/7, posse 17,9%, 53 chutes. Saldo −2. Últimas 3: +5, +3, −2 (média +2,0). Média do bloco 54800–56000 (13 avaliações): +5,3 — melhor bloco da v16.
- Troca de gols ACABOU sozinha: gols por lado de volta a ~35–55 (55300–56000), como na fase limpa. Treino (últimas 300): 0,31 × 0,59 gols por partida, nenhuma com 6+ gols; Q médio −1,21, perda 0,14. Lenovo inacessível pela 7ª rodada: push pendente desde 7f27fb44.
- Avaliação 56100 (v16): 37-33, V/E/D 8/48/4, posse 15,9%, 51 chutes. Saldo +4.
- Avaliação 56200 (v16): 39-34, V/E/D 8/49/3, posse 16,9%, 54 chutes. Saldo +5.
- Avaliação 56300 (v16): 44-45, V/E/D 7/45/8, posse 19,0%, 62 chutes. Saldo −1.
- Avaliação 56400 (v16): 51-44, V/E/D 11/45/4, posse 21,6%, 64 chutes. Saldo +7.
- Avaliação 56500 (v16): 50-46, V/E/D 9/46/5, posse 18,7%, 63 chutes. Saldo +4.
- Avaliação 56600 (v16): 59-52, V/E/D 9/49/2, posse 23,0%, 72 chutes. Saldo +7.
- Avaliação 56700 (v16): 77-69, V/E/D 9/50/1, posse 23,6%, 91 chutes. Saldo +8.
- Avaliação 56800 (v16): 107-101, V/E/D 10/46/4, posse 31,8%, 114 chutes. Saldo +6.
- Avaliação 56900 (v16): 143-143, V/E/D 8/44/8, posse 39,1%, 151 chutes. Saldo 0.
- Avaliação 57000 (v16): 154-162, V/E/D 11/30/19, posse 40,3%, 161 chutes. Saldo −8 (19 derrotas, pior da v16).
- Avaliação 57100 (v16): 155-152, V/E/D 11/41/8, posse 40,6%, 164 chutes. Saldo +3.
- Avaliação 57200 (v16): 159-166, V/E/D 9/35/16, posse 41,7%, 168 chutes. Saldo −7. Últimas 3: −8, +3, −7 (média −4,0). Média do bloco 56100–57200 (12 avaliações): +2,3.
- TROCA DE GOLS VOLTOU (sex 11/12, 20h37): depois de ~2000 partidas limpas (55300–56500, ~35–55 por lado), os gols subiram de novo rapidamente a partir de 56700 e chegaram a ~155–165 por lado em 57000–57200 (posse ~40%). Treino: 0,60 × 1,19 gols por partida, Q médio −0,02, perda 0,20. Padrão cíclico (sai e volta) na v16: a punição de 12 não basta para eliminar a troca. Max avisado; nada mudado. Lenovo inacessível pela 8ª rodada: push pendente desde 7f27fb44.
- Avaliação 57300 (v16): 159-166, V/E/D 9/35/16, posse 43,2%, 165 chutes. Saldo −7.
- Avaliação 57400 (v16): 144-152, V/E/D 10/32/18, posse 38,7%, 150 chutes. Saldo −8.
- Avaliação 57500 (v16): 131-128, V/E/D 8/47/5, posse 41,8%, 140 chutes. Saldo +3.
- Avaliação 57600 (v16): 146-147, V/E/D 8/43/9, posse 40,5%, 155 chutes. Saldo −1.
- Avaliação 57700 (v16): 143-139, V/E/D 8/48/4, posse 39,9%, 150 chutes. Saldo +4.
- Avaliação 57800 (v16): 148-149, V/E/D 9/41/10, posse 39,0%, 156 chutes. Saldo −1.
- Avaliação 57900 (v16): 124-134, V/E/D 5/40/15, posse 38,9%, 155 chutes. Saldo −10.
- Avaliação 58000 (v16): 128-125, V/E/D 7/49/4, posse 37,8%, 134 chutes. Saldo +3.
- Avaliação 58100 (v16): 115-117, V/E/D 7/44/9, posse 33,9%, 122 chutes. Saldo −2.
- Avaliação 58200 (v16): 107-110, V/E/D 6/45/9, posse 33,6%, 114 chutes. Saldo −3.
- Avaliação 58300 (v16): 94-93, V/E/D 8/45/7, posse 31,2%, 102 chutes. Saldo +1.
- Avaliação 58400 (v16): 85-83, V/E/D 8/46/6, posse 28,1%, 93 chutes. Saldo +2. Últimas 3: −3, +1, +2 (média 0,0). Média do bloco 57300–58400 (12 avaliações): −1,6.
- Troca de gols ficou em ~140–165 por lado em 57300–57800 e começou a recuar de novo (85-83 na 58400): mesmo ciclo de antes (sobe ~8000 partidas, some, volta). Treino: 0,47 × 1,05 gols por partida, Q médio −0,71, perda 0,20. Saldo médio negativo. Max avisado; nada mudado. Lenovo inacessível pela 9ª rodada: push pendente desde 7f27fb44.
- Avaliação 58500 (v16): 98-98, V/E/D 9/42/9, posse 30,6%, 105 chutes. Saldo 0.
- Avaliação 58600 (v16): 98-95, V/E/D 9/45/6, posse 29,5%, 107 chutes. Saldo +3.
- Avaliação 58700 (v16): 104-101, V/E/D 9/45/6, posse 29,7%, 112 chutes. Saldo +3.
- Avaliação 58800 (v16): 71-67, V/E/D 8/48/4, posse 28,7%, 82 chutes. Saldo +4.
- Avaliação 58900 (v16): 72-72, V/E/D 9/42/9, posse 27,8%, 81 chutes. Saldo 0.
- Avaliação 59000 (v16): 92-90, V/E/D 9/44/7, posse 28,1%, 107 chutes. Saldo +2.
- Avaliação 59100 (v16): 59-56, V/E/D 8/47/5, posse 22,9%, 67 chutes. Saldo +3.
- Avaliação 59200 (v16): 76-71, V/E/D 8/49/3, posse 22,0%, 87 chutes. Saldo +5.
- Avaliação 59300 (v16): 53-52, V/E/D 11/39/10, posse 20,6%, 65 chutes. Saldo +1.
- Avaliação 59400 (v16): 67-58, V/E/D 9/51/0, posse 20,6%, 77 chutes. Saldo +9 (nenhuma derrota).
- Avaliação 59500 (v16): 83-83, V/E/D 10/40/10, posse 20,0%, 94 chutes. Saldo 0.
- Avaliação 59600 (v16): 62-56, V/E/D 7/52/1, posse 19,8%, 73 chutes. Saldo +6.
- Avaliação 59700 (v16): 58-57, V/E/D 8/45/7, posse 22,1%, 66 chutes. Saldo +1. Últimas 3: 0, +6, +1 (média +2,3). Média do bloco 58500–59700 (13 avaliações): +2,8.
- Troca de gols recuando outra vez (ciclo): ~100 por lado em 58500–58700, ~55–85 em 59100–59700. Treino: 0,31 × 0,75 gols por partida, nenhuma com 6+ gols; Q médio −1,06, perda 0,16. Sugestões de melhoria passadas ao Max (sex 11/12 22h40): punir gol contra à parte (−30, via last_touch/gol_contra), goal_against 20, zerar prêmios pequenos após gol, critério de melhor rede com limite de gols. Achado: as faixas (checkpoint) pagam só 1x por partida (_cp_pagas), não são o laço; o laço vem do desconto (GAMMA 0,997 faz o −12 adiado valer ~−10) + prêmios pequenos. Max pediu gravação de 5 partidas (EasyPanel ou Pichau) — aguardando ok dele. Lenovo inacessível pela 10ª rodada: push pendente desde 7f27fb44.
- Avaliação 59800 (v16): 74-72, V/E/D 7/48/5, posse 19,9%, 84 chutes. Saldo +2.
- Avaliação 59900 (v16): 69-79, V/E/D 4/43/13, posse 19,1%, 83 chutes. Saldo −10.
- Avaliação 60000 (v16): 60-69, V/E/D 5/41/14, posse 19,6%, 85 chutes. Saldo −9.
- Avaliação 60100 (v16): 88-84, V/E/D 7/50/3, posse 22,1%, 102 chutes. Saldo +4.
- Avaliação 60200 (v16): 112-117, V/E/D 8/42/10, posse 23,0%, 128 chutes. Saldo −5.
- Avaliação 60300 (v16): 87-85, V/E/D 4/54/2, posse 20,1%, 105 chutes. Saldo +2.
- Avaliação 60400 (v16): 94-96, V/E/D 5/48/7, posse 20,9%, 110 chutes. Saldo −2.
- Avaliação 60500 (v16): 86-86, V/E/D 5/50/5, posse 20,3%, 103 chutes. Saldo 0.
- Avaliação 60600 (v16): 78-72, V/E/D 7/52/1, posse 19,5%, 98 chutes. Saldo +6.
- Avaliação 60700 (v16): 77-76, V/E/D 7/47/6, posse 17,8%, 90 chutes. Saldo +1.
- Avaliação 60800 (v16): 75-69, V/E/D 9/48/3, posse 19,7%, 90 chutes. Saldo +6.
- Avaliação 60900 (v16): 72-69, V/E/D 8/47/5, posse 19,4%, 88 chutes. Saldo +3. Últimas 3: +1, +6, +3 (média +3,3). Média do bloco 59800–60900 (12 avaliações): −0,2.
- Gols por lado em ~70–115 (sem novo pico, mas sem voltar aos ~45 limpos); saldo médio ~0. Treino: 0,39 × 0,88 gols por partida; Q médio −0,83, perda 0,18. v16 estagnada desde ~44000 (melhor 54800). Max segue sem responder à proposta de v17 (gol contra −30) e à gravação. Lenovo inacessível pela 11ª rodada: push pendente desde 7f27fb44.
- Avaliação 61000 (v16): 72-69, V/E/D 7/49/4, posse 18,1%, 86 chutes. Saldo +3.
- Avaliação 61100 (v16): 64-64, V/E/D 10/40/10, posse 17,6%, 77 chutes. Saldo 0.
- Avaliação 61200 (v16): 102-97, V/E/D 7/51/2, posse 22,7%, 119 chutes. Saldo +5.
- Avaliação 61300 (v16): 98-92, V/E/D 9/48/3, posse 22,8%, 113 chutes. Saldo +6.
- Avaliação 61400 (v16): 106-100, V/E/D 8/50/2, posse 22,9%, 121 chutes. Saldo +6.
- Avaliação 61500 (v16): 103-95, V/E/D 11/46/3, posse 23,3%, 117 chutes. Saldo +8.
- Avaliação 61600 (v16): 104-100, V/E/D 9/46/5, posse 25,0%, 118 chutes. Saldo +4.
- Avaliação 61700 (v16): 100-96, V/E/D 8/48/4, posse 23,4%, 117 chutes. Saldo +4.
- Avaliação 61800 (v16): 96-90, V/E/D 9/48/3, posse 23,3%, 112 chutes. Saldo +6.
- Avaliação 61900 (v16): 76-75, V/E/D 8/45/7, posse 20,0%, 91 chutes. Saldo +1.
- Avaliação 62000 (v16): 101-96, V/E/D 8/49/3, posse 22,3%, 115 chutes. Saldo +5.
- Avaliação 62100 (v16): 89-87, V/E/D 8/46/6, posse 22,2%, 102 chutes. Saldo +2.
- Avaliação 62200 (v16): 69-76, V/E/D 3/47/10, posse 21,2%, 85 chutes. Saldo −7. Últimas 3: +5, +2, −7 (média 0,0). Média do bloco 61000–62200 (13 avaliações): +3,3.
- Gols por lado estáveis em ~65–105 (sem novo pico); saldo médio voltou a +3,3, mas sem nova melhor (54800, +12). Treino: 0,46 × 1,07 gols por partida, Q médio −0,89, perda 0,20. Max sem responder (v17 e gravação). Lenovo inacessível pela 12ª rodada: push pendente desde 7f27fb44.
- Avaliação 62300 (v16): 65-86, V/E/D 4/34/22, posse 22,5%, 104 chutes. Saldo −21 (22 derrotas; pior avaliação da v16).
- Avaliação 62400 (v16): 98-96, V/E/D 6/50/4, posse 24,4%, 117 chutes. Saldo +2.
- Avaliação 62500 (v16): 136-127, V/E/D 11/47/2, posse 27,2%, 151 chutes. Saldo +9.
- Avaliação 62600 (v16): 111-105, V/E/D 8/50/2, posse 24,7%, 126 chutes. Saldo +6.
- Avaliação 62700 (v16): 74-78, V/E/D 9/41/10, posse 23,2%, 101 chutes. Saldo −4.
- Avaliação 62800 (v16): 75-70, V/E/D 5/55/0, posse 24,0%, 91 chutes. Saldo +5.
- Avaliação 62900 (v16): 110-112, V/E/D 7/44/9, posse 31,1%, 127 chutes. Saldo −2.
- Avaliação 63000 (v16): 104-101, V/E/D 4/55/1, posse 29,6%, 117 chutes. Saldo +3.
- Avaliação 63100 (v16): 129-124, V/E/D 7/51/2, posse 34,3%, 143 chutes. Saldo +5.
- Avaliação 63200 (v16): 124-126, V/E/D 7/44/9, posse 33,5%, 147 chutes. Saldo −2.
- Avaliação 63300 (v16): 121-122, V/E/D 5/49/6, posse 31,3%, 137 chutes. Saldo −1.
- Avaliação 63400 (v16): 125-140, V/E/D 5/35/20, posse 27,9%, 141 chutes. Saldo −15 (20 derrotas). Últimas 3: −2, −1, −15 (média −6,0). Média do bloco 62300–63400 (12 avaliações): −1,25.
- Novo ciclo de troca de gols subindo (~120–140 por lado em 63100–63400, posse ~30–34%) e duas avaliações muito ruins (62300: −21 com 22 derrotas; 63400: −15 com 20 derrotas). Treino: 0,46 × 1,04 gols por partida, Q médio −0,62, perda 0,19. Ainda acima do limite de alerta (−20 na média das últimas 3). Max sem responder. Lenovo inacessível pela 13ª rodada: push pendente desde 7f27fb44.
- Avaliação 63500 (v16): 94-90, V/E/D 5/54/1, posse 27,7%, 109 chutes. Saldo +4.
- Avaliação 63600 (v16): 128-128, V/E/D 4/52/4, posse 28,5%, 143 chutes. Saldo 0.
- Avaliação 63700 (v16): 137-131, V/E/D 7/52/1, posse 28,1%, 154 chutes. Saldo +6.
- Avaliação 63800 (v16): 115-117, V/E/D 7/48/5, posse 26,0%, 132 chutes. Saldo −2.
- Avaliação 63900 (v16): 128-123, V/E/D 7/51/2, posse 27,8%, 144 chutes. Saldo +5.
- Avaliação 64000 (v16): 120-115, V/E/D 6/53/1, posse 26,5%, 135 chutes. Saldo +5.
- Avaliação 64100 (v16): 114-109, V/E/D 6/53/1, posse 31,8%, 131 chutes. Saldo +5.
- Avaliação 64200 (v16): 132-138, V/E/D 7/40/13, posse 35,3%, 148 chutes. Saldo −6.
- Avaliação 64300 (v16): 134-128, V/E/D 8/50/2, posse 36,2%, 147 chutes. Saldo +6.
- Avaliação 64400 (v16): 140-131, V/E/D 9/51/0, posse 35,4%, 153 chutes. Saldo +9 (nenhuma derrota).
- Avaliação 64500 (v16): 109-100, V/E/D 9/51/0, posse 27,6%, 123 chutes. Saldo +9 (nenhuma derrota).
- Avaliação 64600 (v16): 79-75, V/E/D 6/52/2, posse 23,1%, 101 chutes. Saldo +4. Últimas 3: +9, +9, +4 (média +7,3). Média do bloco 63500–64600 (12 avaliações): +3,75.
- Gols por lado em ~110–140 (63600–64400), caindo para 79 na 64600; saldo bom apesar da troca (duas avaliações +9 sem derrota), mas sem nova melhor (54800, +12). Treino: 0,40 × 0,93 gols por partida, Q médio −0,56, perda 0,17. Max sem responder. Lenovo inacessível pela 14ª rodada: push pendente desde 7f27fb44.

## v17 — gol contra do Brasil vale −30 (2026-12-12, partida 64722)
- **Pedido do Max:** "Coloque gol contra valendo -30" (sáb 12/12, 08h49).
- **Diagnóstico:** a troca de gols da v16 era cíclica (picos de 140–180 gols por lado em ~46800–54700, ~56700–58700 e ~62300–64400). As faixas (`checkpoint`) pagam uma vez por partida (`_cp_pagas`) e não eram a causa. A causa é o desconto: com GAMMA 0,997, o −12 do gol sofrido, que vem segundos depois, vale ~−10 na hora, o mesmo que o +10 do gol feito; os prêmios pequenos (chute, posse, passe, roubada) completam o lucro da volta.
- **Arquivos mudados:**
  - `app/rl/snesrl/envs/iss_env.py`: novo campo `own_goal` no RewardConfig (padrão 0 = desligado). No gol da Argentina, se o último toque (`s.last_touch`, senão `_prev.last_touch`) foi de um jogador de linha do Brasil (`lt != KEEPER_BRA and lt < N_BRA`) e não havia finalização da Argentina pendente (`pend`), a punição é `own_goal` NO LUGAR de `goal_against`; conta o evento `gol_contra_bra` e o termo `gol_contra`. Defesa do goleiro e desvio em chute da Argentina continuam valendo `goal_against` (12).
  - `app/rl/snesrl/run_dqn.py`, linha 48: `own_goal=30.0`. Nada mais mudou (goal_against 12, lr 1e-5, epsilon 0,05).
  - MD5: run_dqn.py 098fd45d…; iss_env.py (com a correção abaixo) ver o arquivo.
- **Pesos:** `rede.pt` recebeu a rede da 54800 (melhor da v16, 103-91, +12): `rede`, `alvo`, `ema`, `otimizador` e `melhor_aval` de `rede_v16_54800.pt`; contadores atuais mantidos (partida 64722, decisão 14.562.450). Arquivo montado: `runs/dqn/rede_v17_inicio.pt`. `melhor_aval` = 103-91, então a próxima "nova melhor" precisa passar de +12.
- **Backups:** `app/rl/snesrl/run_dqn_v16.py.bak` (af790c77…), `app/rl/snesrl/envs/iss_env_v16.py.bak` (dc69b2d7…), `runs/dqn/rede_v16_final.pt` (partida 64722), `runs/dqn/rede_melhor_v16.pt` (= 54800).
- **Container:** imagem refeita (`snesdqn:gpu` = `latest`) e recriada com `--gpus all --cpus 4 --memory 6g --restart unless-stopped`.
- **Incidente na troca:** a 1ª versão usava `team(lt)`, que não existe nesse ponto do arquivo (é uma lambda local de outra função). Deu NameError no primeiro gol da Argentina e o container reiniciou 4 vezes em ~2 min (partidas 64723–64734, checkpoint salvo a cada partida, nada perdido). Corrigido para `lt < N_BRA`; erros guardados em `runs/dqn/treino_erros_v17_team.log` e `treino_erros.log` zerado. Desde então sem erro.
- **Conferência da detecção:** nas primeiras partidas da v17, as derrotas por 0-1 rendem ~−20 (gol sofrido normal) e duas renderam ~−40 (64739: −39,7; 64764: −41,4) = gol contra (−30) + derrota (−10). A detecção funciona.
- **Atenção:** as demos (`demos_dqn_v10`) foram gravadas com as regras antigas; o Max não faz gol contra nelas, efeito deve ser pequeno.
- **Critério:** nas avaliações 64900 a 65100 os gols devem cair para ~50 por lado e a média de 3 ficar melhor que −5. Depois, a troca de gols não deve voltar em ciclos.
- Commit pendente: Lenovo inacessível desde sex 11/12 06h (push parado em 7f27fb44).
- Avaliação 64700 (v16, rodou antes da troca de versão): 87-96, V/E/D 7/37/16, posse 28,1%, 125 chutes. Saldo −9.
- Avaliação 64800 (v17, 66 partidas depois da troca — praticamente a rede da 54800): 29-22, V/E/D 8/51/1, posse 14,9%, 39 chutes. Saldo +7.
- Avaliação 64900 (v17): 43-42, V/E/D 9/43/8, posse 14,6%, 58 chutes. Saldo +1.
- Avaliação 65000 (v17): 46-47, V/E/D 9/41/10, posse 14,7%, 60 chutes. Saldo −1. Troca de gols sumiu (~22–47 gols por lado, eram ~110–140). Treino da v17 (300 partidas): 0,21 × 0,59 gols por partida (era 0,40 × 0,93), 7 partidas com gol contra provável (~−40 em derrota); Q médio −1,58, perda 0,16. Falta a 65100 para fechar o critério (64900–65100).
- Avaliação 65100 (v17): 34-28, V/E/D 11/44/5, posse 14,0%, 47 chutes. Saldo +6.
  - **Critério da v17 (64900–65100): +1, −1, +6, média +2,0. Passou:** a troca de gols sumiu (~28–47 gols por lado, eram ~110–140) e a média ficou bem acima de −5. A v17 fica.
- Avaliação 65200 (v17): 42-34, V/E/D 10/48/2, posse 15,8%, 54 chutes. Saldo +8 (só 2 derrotas). Últimas 3: −1, +6, +8 (média +4,3). Melhor rede segue a 54800 (+12, ainda da fase com troca de gols).
- Avaliação 65300 (v17): 32-26, V/E/D 9/48/3, posse 13,7%, 48 chutes. Saldo +6.
- Avaliação 65400 (v17): 44-42, V/E/D 7/48/5, posse 15,2%, 62 chutes. Saldo +2.
- Avaliação 65500 (v17): 37-36, V/E/D 9/43/8, posse 15,4%, 52 chutes. Saldo +1.
- Avaliação 65600 (v17): 42-36, V/E/D 10/46/4, posse 17,1%, 58 chutes. Saldo +6.
- Avaliação 65700 (v17): 37-33, V/E/D 8/48/4, posse 17,4%, 52 chutes. Saldo +4.
- Avaliação 65800 (v17): 43-38, V/E/D 8/49/3, posse 17,9%, 58 chutes. Saldo +5.
- Avaliação 65900 (v17): 33-30, V/E/D 9/45/6, posse 19,4%, 47 chutes. Saldo +3. Últimas 3: +4, +5, +3 (média +4,0). **Marco: oito avaliações seguidas com saldo positivo (65100–65900), média +4,4**, todas no regime limpo (~26–44 gols por lado). Treino (últimas 300): 0,32 × 0,64 gols por partida, 5 com gol contra provável; Q médio −1,25, perda 0,15. Posse subindo devagar (14% → 19%). Melhor rede segue a 54800 (+12).
- Avaliação 66000 (v17): 34-33, V/E/D 6/49/5, posse 18,6%, 49 chutes. Saldo +1.
- Avaliação 66100 (v17): 36-34, V/E/D 8/46/6, posse 20,1%, 52 chutes. Saldo +2.
- Avaliação 66200 (v17): 39-34, V/E/D 7/51/2, posse 22,8%, 54 chutes. Saldo +5.
- Avaliação 66300 (v17): 36-28, V/E/D 8/52/0, posse 24,9%, 51 chutes. Saldo +8 (nenhuma derrota).
- Avaliação 66400 (v17): 30-26, V/E/D 6/52/2, posse 19,4%, 46 chutes. Saldo +4.
- Avaliação 66500 (v17): 46-39, V/E/D 10/47/3, posse 21,2%, 64 chutes. Saldo +7.
- Avaliação 66600 (v17): 38-33, V/E/D 9/47/4, posse 22,9%, 54 chutes. Saldo +5.
- Avaliação 66700 (v17): 46-42, V/E/D 8/48/4, posse 22,0%, 62 chutes. Saldo +4.
- Avaliação 66800 (v17): 41-39, V/E/D 5/52/3, posse 20,8%, 60 chutes. Saldo +2.
- Avaliação 66900 (v17): 43-38, V/E/D 7/51/2, posse 19,8%, 56 chutes. Saldo +5.
- Avaliação 67000 (v17): 40-35, V/E/D 9/48/3, posse 20,2%, 59 chutes. Saldo +5.
- Avaliação 67100 (v17): 40-41, V/E/D 6/47/7, posse 20,9%, 60 chutes. Saldo −1. Últimas 3: +5, +5, −1 (média +3,0). Média do bloco 66000–67100 (12 avaliações): +3,9.
- **Marco da v17: 19 avaliações seguidas com saldo positivo (65100–67000), média +4,3**, a sequência mais longa do projeto, toda no regime limpo (~26–46 gols por lado). Derrotas por avaliação entre 0 e 8. Posse subiu de ~15% para ~21%. Treino (últimas 300): 0,32 × 0,61 gols por partida, só 2 gols contra; Q médio −1,12, perda 0,14. Sem nova melhor: o +12 da 54800 (fase com troca de gols) ainda não foi superado.
- Avaliação 67200 (v17): 53-45, V/E/D 11/46/3, posse 20,1%, 66 chutes. Saldo +8.
- Avaliação 67300 (v17): 35-28, V/E/D 10/47/3, posse 18,9%, 51 chutes. Saldo +7.
- Avaliação 67400 (v17): 46-45, V/E/D 6/49/5, posse 18,6%, 69 chutes. Saldo +1.
- Avaliação 67500 (v17): 42-44, V/E/D 5/48/7, posse 18,3%, 63 chutes. Saldo −2. Últimas 3: +7, +1, −2 (média +2,0). Treino (últimas 300): 0,28 × 0,68 gols por partida, 7 gols contra prováveis (subiu de 2); Q médio −1,18, perda 0,14.
- Avaliação 67600 (v17): 44-41, V/E/D 7/49/4, posse 20,4%, 63 chutes. Saldo +3.
- Avaliação 67700 (v17): 54-45, V/E/D 10/49/1, posse 20,0%, 68 chutes. Saldo +9.
- Avaliação 67800 (v17): 78-74, V/E/D 8/48/4, posse 23,1%, 94 chutes. Saldo +4.
- Avaliação 67900 (v17): 85-88, V/E/D 7/43/10, posse 24,4%, 99 chutes. Saldo −3.
- Avaliação 68000 (v17): 113-116, V/E/D 7/43/10, posse 28,3%, 130 chutes. Saldo −3.
- Avaliação 68100 (v17): 87-89, V/E/D 9/40/11, posse 22,9%, 108 chutes. Saldo −2.
- Avaliação 68200 (v17): 94-91, V/E/D 7/49/4, posse 24,8%, 106 chutes. Saldo +3.
- Avaliação 68300 (v17): 81-74, V/E/D 10/47/3, posse 22,6%, 95 chutes. Saldo +7. Últimas 3: −2, +3, +7 (média +2,7). Média do bloco 67600–68300 (8 avaliações): +2,25.
- **ALERTA (sáb 12/12 14h56): troca de gols voltando também na v17.** Gols por lado subiram de ~30–45 (65100–67600) para ~75–115 (67800–68300), com 113-116 na 68000. No treino (últimas 300): 0,46 × 1,09 gols por partida (era 0,28 × 0,68). Estimativa de gol contra pela recompensa (derrota ≤ −35): 21 nas 300 partidas anteriores e 6 nas últimas 300. Com mais gols por partida, essa estimativa fica pouco confiável (um 0-3 normal também dá ~−46). Hipótese: o gol contra direto ficou caro, mas a rede pode estar deixando a Argentina marcar (punição 12), e o ciclo da v16 volta por esse caminho. Max avisado; nada mudado. Para confirmar, falta medir o evento gol_contra_bra de verdade (opção 1, à espera do ok do Max).
- **Medição de gol contra (sáb 12/12 15h40, pedido do Max), feita no Lenovo:** ambiente conda novo `snesdqn-med` (Python 3.12, torch 2.15 CPU, numpy, pillow, gymnasium 1.4), criado com o ok do Max; o `.venv` do repo está quebrado (aponta para `D:\Codigos\Jarvis\.tools\python\...`, que não existe). Script `D:\snesdqn_medicao\medir_gol_contra.py` (fora do repo): repete `avaliar_fixo` (60 partidas, 2 saídas × 30 noops, epsilon 0, pesos EMA) e conta o evento `gol_contra_bra`. Rede: `rede.pt` da partida 68675. Resultado em `D:\snesdqn_medicao\rede_68675.json`.
  - **Gols contra: 0 em 60 partidas.** Placar total 57-47 (+10), V/E/D 11/48/1.
  - Saída do Brasil: 36-25, 11 vitórias e 0 derrotas. Saída da Argentina: 21-22, 29 empates em 30 (1-1, 2-2, 3-3), 1 derrota.
  - Leitura: sem ações aleatórias, a rede não faz mais gol contra. O padrão que sobra é empate com gols trocados (o time que sofre dá a saída e marca logo em seguida), que passa pelo gol normal da Argentina (−12). O gol contra que aparece no treino deve vir em boa parte das ações aleatórias (epsilon 0,05).

- Avaliação 68400 (v17): 80-71, V/E/D 10/49/1, posse 22,5%, 92 chutes. Saldo +9.
- Avaliação 68500 (v17): 78-71, V/E/D 8/51/1, posse 22,0%, 89 chutes. Saldo +7.
- Avaliação 68600 (v17): 77-74, V/E/D 11/41/8, posse 22,0%, 91 chutes. Saldo +3.
- Avaliação 68700 (v17): 63-58, V/E/D 9/47/4, posse 18,2%, 76 chutes. Saldo +5.
- Avaliação 68800 (v17): 56-50, V/E/D 9/48/3, posse 22,4%, 71 chutes. Saldo +6. Última avaliação da v17.
- **Balanço da v17 (64800–68800, 41 avaliações):** saldo médio +3,8, ~49 gols por lado, 35 de 41 positivas (85%). Fim da v16 (56100–64700, 87 avaliações): +1,2, ~97 gols por lado, 56 de 87 positivas (64%).

## v18 — gol da Argentina de 12 para 20 (2026-12-12, partida 68900)
- **Pedido do Max:** "Sim" (sáb 12/12 15h45) à proposta de subir `goal_against` para 20, a partir da rede atual, depois da medição de gol contra (0 em 60 partidas; a troca que sobrou é empate com gol devolvido, que passa pelo gol normal da Argentina).
- **Quem aplicou:** a mudança já estava feita quando esta sessão foi aplicá-la (às 15h45 o arquivo já tinha `goal_against=20.0`). Ela foi feita às 15h44–15h45 por outra sessão ou pelo próprio Max, e o script desta sessão parou sem mexer em nada (falhou a conferência do texto antigo). Registro o que encontrei:
  - `app/rl/snesrl/run_dqn.py`, linha 47: `goal_against` 12,0 → 20,0, com comentário da v18. `own_goal=30.0` mantido. MD5 cabd60ec….
  - Backups: `app/rl/snesrl/run_dqn_v17.py.bak` (098fd45d…, 15h44), `runs/dqn/rede_v17_final.pt` e `runs/dqn/rede_melhor_v17.pt` (= 54800), ambos 15h45.
  - Imagem `snesdqn:gpu` = `latest` refeita às 15h45 (16905d87…). Container recriado às 15h45 com `--gpus all --cpus 4 --memory 6g --restart unless-stopped`. Retomou de `rede.pt` na partida 68900 (decisão 15.502.500); sem erro, sem reinício. Dentro do container confere `goal_against=20.0` e `own_goal=30.0`.
- **Pesos:** continuam os da v17 (não houve troca de rede). `melhor_aval` segue 103-91 (54800, +12).
- **Agora:** gol normal da Argentina −20; gol contra do Brasil −30; gol do Brasil +10. Devolver um gol custa 10 a mais do que o gol feito rende.
- **Critério:** nas avaliações 69100 a 69300, os gols por lado devem cair para ~50 e os empates com gol trocado depois da saída da Argentina devem diminuir; a média de 3 deve ficar melhor que −5. Para confirmar o segundo ponto, repetir a medição do Lenovo (`D:\snesdqn_medicao\medir_gol_contra.py`) com a rede da ~69300.
- Avaliação 68900: não rodou (troca para a v18 na partida 68900).
- Avaliação 69000 (v18, 100 partidas depois da troca): 39-37, V/E/D 9/44/7, posse 18,9%, 55 chutes. Saldo +2.
- Avaliação 69100 (v18): 34-25, V/E/D 11/47/2, posse 25,3%, 48 chutes. Saldo +9.
- Avaliação 69200 (v18): 31-27, V/E/D 7/50/3, posse 24,0%, 49 chutes. Saldo +4.
- Avaliação 69300 (v18): 37-29, V/E/D 11/46/3, posse 26,2%, 50 chutes. Saldo +8.
  - **Critério da v18 (69100–69300): +9, +4, +8, média +7,0. Passou:** a troca de gols sumiu de novo (~25–37 gols por lado, eram ~75–115 no fim da v17) e a média ficou bem acima de −5. Média de 3 mais alta do projeto. A v18 fica.
  - Treino (últimas 300): 0,26 × 0,55 gols por partida; Q médio −1,53, perda 0,16. Posse subiu para ~25%. Melhor rede segue a 54800 (+12).
- **Vídeos (pedido do Max):** script `D:\snesdqn_medicao\gravar_partidas.py` no Lenovo (env `snesdqn-med` + imageio-ffmpeg, instalado com o ok do Max). Grava 5 partidas fixas (saída BRA noops 1, 3, 7; saída ARG noops 1, 25), epsilon 0, pesos EMA, 15 qps, tela 2×. Rede 68675 (v17): 2-1, 3-3, 3-2, 1-1, 3-3, sem gol contra. Rede 69400 (v18): 2-2, 0-0, 0-0, 0-0, 2-2, sem gol contra. Vídeos em `D:\snesdqn_medicao\videos` e `videos_v18`.
- Avaliação 69400 (v18): 36-41, V/E/D 6/43/11, posse 18,5%, 57 chutes. Saldo −5 (a rede dos vídeos da v18).
- Avaliação 69500 (v18): 36-31, V/E/D 9/47/4, posse 25,1%, 50 chutes. Saldo +5.
- Avaliação 69600 (v18): 44-41, V/E/D 6/51/3, posse 24,2%, 59 chutes. Saldo +3. Últimas 3: −5, +5, +3 (média +1,0). Média da v18 (69000–69600, 7 avaliações): +3,7, gols ~25–44 por lado. Treino (últimas 300): 0,25 × 0,59 gols por partida; Q médio −1,64, perda 0,15.
- Avaliação 69700 (v18): 32-29, V/E/D 9/45/6, posse 26,8%, 46 chutes. Saldo +3.
- Avaliação 69800 (v18): 38-30, V/E/D 8/52/0, posse 34,8%, 52 chutes. Saldo +8 (nenhuma derrota).
- Avaliação 69900 (v18): 28-26, V/E/D 4/54/2, posse 25,1%, 43 chutes. Saldo +2.
- Avaliação 70000 (v18): 35-35, V/E/D 4/52/4, posse 31,7%, 52 chutes. Saldo 0.
- Avaliação 70100 (v18): 42-35, V/E/D 11/45/4, posse 27,7%, 57 chutes. Saldo +7.
- Avaliação 70200 (v18): 33-25, V/E/D 9/50/1, posse 29,7%, 45 chutes. Saldo +8.
- Avaliação 70300 (v18): 42-32, V/E/D 11/48/1, posse 25,7%, 55 chutes. Saldo +10 (maior saldo em regime limpo do projeto; a melhor, 54800 +12, era da fase com troca de gols). Últimas 3: +7, +8, +10 (média +8,3, a maior já medida). Média da v18 (69000–70300, 14 avaliações): +4,6; gols ~25–44 por lado; posse subiu para 25–35%. Treino: 0,27 × 0,51 gols por partida; Q médio −1,44, perda 0,14.

- Avaliação 70400 (v18): 34-27, V/E/D 9/49/2, posse 23,4%, 49 chutes. Saldo +7.
- Avaliação 70500 (v18): 30-25, V/E/D 7/51/2, posse 24,5%, 45 chutes. Saldo +5. Última da v18. **Balanço da v18 (69000–70500, 16 avaliações): saldo médio +4,7**, ~25–44 gols por lado, só uma avaliação negativa (69400, −5). Melhor fase do projeto.

## v19 — premiar a roubada do jogador controlado (2026-12-12, partida 70526)
- **Pedido do Max:** "eu quero implementar as sugestões que você falou" (sáb 12/12 18h22), depois da análise: ele vê que o agente não tenta tomar a bola, não arma ataque e só marca saindo do meio-campo. A proposta dele (punir mais o gol sofrido) foi analisada e desaconselhada: punir gol ensina a não perder (mais 0-0), não a atacar. As sugestões foram: (1) pagar a roubada ativa; (2) faixas do campo a cada posse; (3) punir mais a perda de bola. Pela regra de uma mudança por vez, a v19 é a (1). A (3) entra junto porque sem ela a (1) abre um laço: perder a bola e roubar de volta rendia −0,2 + 1,0 = +0,8 por volta.
- **Arquivo mudado:** `app/rl/snesrl/run_dqn.py`
  - linha 81: `steal_active` 0 → 1,0. Paga o desarme direto do jogador controlado (a Argentina tinha a bola na decisão anterior; não vale goleiro nem bola solta, que seguem com `steal` 0,2).
  - linha 92: `loss_dribble` 0 → 1,0. Punição por perder a bola driblando ou em passe interceptado (não conta depois de chute, nem goleiro). A volta perder → roubar de volta agora dá −0,2 − 1,0 + 1,0 = −0,2.
  - O resto ficou igual: goal 10, goal_against 20, own_goal 30, steal 0,2, steal_against 0,2, lr 1e-5, epsilon 0,05. MD5 eeb58bc0….
- **Pesos:** continuam os da v18 (partida 70526, decisão 15.868.350). `melhor_aval` segue 103-91 (54800).
- **Backups:** `app/rl/snesrl/run_dqn_v18.py.bak` (cabd60ec…), `runs/dqn/rede_v18_final.pt` (partida 70526; a rede da 70300, +10, já tinha sido sobrescrita pelo treino) e `runs/dqn/rede_melhor_v18.pt` (= 54800).
- **Container:** imagem refeita e recriada às 18h25 com os mesmos parâmetros. Retomou na partida 70526, sem erro.
- **Riscos:** (a) `loss_dribble` 1,0 pode deixar a rede com medo de driblar e de passar para frente; (b) a rede pode buscar roubadas mesmo saindo de posição. Sinais a vigiar: posse do Brasil (deve subir), chutes por avaliação (não devem cair), gols sofridos.
- **Critério:** nas avaliações 70800 a 71000, a média de 3 deve ser melhor que −5, sem troca de gols (gols por lado abaixo de ~60) e sem queda forte de chutes (hoje ~45–57 por avaliação). Para medir roubadas e perdas de verdade, estender o script de medição do Lenovo (contar `roubada_ativa_bra`, `perda_bola`, `chute_bra`).
- **Próximas na fila (só depois da v19 fechar o critério):** (2) faixas do campo pagas a cada posse.
- Avaliação 70600 (v19, 74 partidas depois da troca): 31-31, V/E/D 9/42/9, posse 25,3%, 43 chutes. Saldo 0.
- Avaliação 70700 (v19): 39-37, V/E/D 7/48/5, posse 26,1%, 54 chutes. Saldo +2.
- Avaliação 70800 (v19): 37-35, V/E/D 5/52/3, posse 29,7%, 56 chutes. Saldo +2. Primeira da janela do critério (70800–71000). Chutes estáveis (43–56), posse subindo (25% → 30%), gols ~31–39 por lado. Treino da v19 (371 partidas): 0,22 × 0,48 gols por partida, posse 21%; Q médio −1,60, perda 0,14. Sem erros.
- Avaliação 70900 (v19): 23-26, V/E/D 5/47/8, posse 27,8%, 37 chutes. Saldo −3.
- Avaliação 71000 (v19): 27-28, V/E/D 4/51/5, posse 26,2%, 43 chutes. Saldo −1.
  - **Critério da v19 (70800–71000): +2, −3, −1, média −0,7.** Passou no limite formal (melhor que −5, sem troca de gols), mas ficou bem abaixo da v18 (+4,7).
- Avaliação 71100 (v19): 40-42, V/E/D 6/47/7, posse 31,8%, 58 chutes. Saldo −2.
- Avaliação 71200 (v19): 15-26, V/E/D 3/43/14, posse 25,8%, 36 chutes. Saldo −11 (pior desde a v17; menor número de gols feitos do projeto).
- Avaliação 71300 (v19): 33-33, V/E/D 10/41/9, posse 27,2%, 47 chutes. Saldo 0.
- Avaliação 71400 (v19): 27-20, V/E/D 11/45/4, posse 27,7%, 43 chutes. Saldo +7.
- Avaliação 71500 (v19): 29-26, V/E/D 7/49/4, posse 25,8%, 45 chutes. Saldo +3.
- Avaliação 71600 (v19): 34-32, V/E/D 10/42/8, posse 33,4%, 47 chutes. Saldo +2.
- Avaliação 71700 (v19): 37-32, V/E/D 8/49/3, posse 31,2%, 49 chutes. Saldo +5. Últimas 3: +3, +2, +5 (média +3,3).
- **Balanço da v19 até aqui (70600–71700, 12 avaliações): saldo médio +0,3** (v18: +4,7). A média de 3 ficou negativa por 5 avaliações seguidas (71000–71400; pior −4,7), que é o sinal combinado para avisar o Max e sugerir voltar à v18. Desde a 71400 voltou a ficar positiva. Posse um pouco maior (26–33%, v18 23–35%), chutes iguais ou um pouco menores (36–58), gols feitos menores (15–40). Leitura: a roubada paga, mas a perda de bola a −1 parece deixar o ataque mais travado. Max avisado (sáb 12/12 20h30); nada mudado.
- **Avaliação 71800 (v19): 32-19, V/E/D 13/47/0, posse 32,4%, 45 chutes. Saldo +13 — NOVA MELHOR REDE do projeto** (supera a 54800, +12, que era da fase com troca de gols). Recorde de vitórias (13) e nenhuma derrota, em regime limpo (19 gols sofridos em 60 jogos, o menor do projeto). Copiada para `runs/dqn/rede_v19_71800.pt` (também é `rede_melhor_v19.pt`). É a mesma rede dos vídeos `v19_*` (gravados com o `rede.pt` da 71800; o vídeo usa os mesmos pesos EMA da avaliação).
- Avaliação 71900 (v19): 30-22, V/E/D 8/52/0, posse 33,7%, 44 chutes. Saldo +8 (nenhuma derrota). Últimas 3 da v19: +5, +13, +8 (média +8,7, a maior do projeto). Balanço final da v19 (70600–71900, 14 avaliações): +1,6, com começo fraco (70900–71300) e fim forte (71400–71900, média +6,3).

## v20 — prêmio por avançar com a bola de 0,1 para 2,0 (2026-12-12, partida 71916)
- **Pedido do Max:** "Sim" (sáb 12/12 20h39). Nos vídeos da v19 (rede 71800), ele viu que o agente pega a bola e fica enrolando lá atrás, sem querer avançar. Diagnóstico: perder a bola custa −1,2 (loss_dribble 1 + steal_against 0,2) e avançar quase não paga (ball_progress 0,1 por campo), então segurar a bola atrás é a escolha "racional".
- **Arquivo mudado:** `app/rl/snesrl/run_dqn.py`, linha 75: `ball_progress` 0,1 → 2,0. Nada mais mudou (steal_active 1, loss_dribble 1, goal_against 20, own_goal 30, lr 1e-5, epsilon 0,05). MD5 5f9777d6….
- **Por que não dá laço:** com `progress_record=True`, só paga o trecho que passa do ponto mais avançado da posse; ir e voltar não rende, recuar não desconta. A conta zera quando a Argentina pega a bola, na bola parada e no chutão forçado. Perder e roubar de volta não repaga o avanço já feito. Passe certo para frente paga o avanço. Isso substitui a ideia de faixas pagas a cada posse, que pagariam tudo de uma vez ao recuperar a bola perto da área.
- **Pesos:** continuam os da v19 (partida 71916, decisão 16.181.100). `melhor_aval` = 32-19 (71800, +13).
- **Backups:** `app/rl/snesrl/run_dqn_v19.py.bak` (eeb58bc0…), `runs/dqn/rede_v19_final.pt` (partida 71916), `runs/dqn/rede_melhor_v19.pt` = `rede_v19_71800.pt` (melhor do projeto).
- **Container:** imagem refeita e recriada às 20h42 com os mesmos parâmetros. Retomou na partida 71916, sem erro.
- **Observação:** a v20 foi decidida olhando o meio da v19 (fraco), e a v19 terminou com as duas melhores avaliações do projeto (71800 +13, 71900 +8). Max avisado; a rede da 71800 está guardada se ele quiser voltar.
- **Riscos:** avançar sem cuidado e perder mais a bola; jogo aberto e volta da troca de gols. Vigiar gols sofridos, derrotas, chutes e posse.
- **Critério:** nas avaliações 72200 a 72400, a média de 3 deve ser melhor que +3 (a v19 terminou bem; −5 seria frouxo demais), sem troca de gols (gols por lado abaixo de ~60), com mais chutes ou mais gols feitos que no fim da v19 (~44–49 chutes, ~30 gols).
- Avaliação 72000 (v20, 84 partidas depois da troca): 26-20, V/E/D 9/48/3, posse 29,4%, 44 chutes. Saldo +6.
- Avaliação 72100 (v20): 48-40, V/E/D 11/46/3, posse 31,0%, 63 chutes. Saldo +8.
- Avaliação 72200 (v20): 32-27, V/E/D 9/47/4, posse 33,3%, 45 chutes. Saldo +5.
- Avaliação 72300 (v20): 28-17, V/E/D 11/49/0, posse 27,4%, 44 chutes. Saldo +11 (nenhuma derrota).
- Avaliação 72400 (v20): 23-19, V/E/D 8/48/4, posse 28,0%, 38 chutes. Saldo +4.
  - **Critério da v20 (72200–72400): +5, +11, +4, média +6,7.** Passou no saldo (> +3) e sem troca de gols (17–32 gols por lado). **Não passou no ataque:** chutes (45, 44, 38) e gols feitos (32, 28, 23) ficaram iguais ou abaixo do fim da v19 (~44–49 chutes, ~30 gols). A melhora veio da defesa (17–27 gols sofridos).
- Avaliação 72500 (v20): 30-25, V/E/D 9/47/4, posse 24,2%, 46 chutes. Saldo +5.
- Avaliação 72600 (v20): 21-16, V/E/D 9/47/4, posse 24,5%, 37 chutes. Saldo +5.
- Avaliação 72700 (v20): 40-36, V/E/D 9/46/5, posse 28,6%, 53 chutes. Saldo +4. **Todas as 8 avaliações da v20 positivas, média +6,0, o bloco mais regular do projeto.** Treino da v20 (884 partidas): 0,21 × 0,42 gols por partida; Q médio −1,37, perda 0,14. Melhor rede segue a 71800 (+13).
- Avaliação 72800 (v20): 32-30, V/E/D 6/50/4, posse 26,5%, 50 chutes. Saldo +2. Nove avaliações seguidas positivas na v20 (72000–72800).
- Avaliação 72900 (v20): 22-16, V/E/D 7/52/1, posse 29,1%, 38 chutes. Saldo +6. Última da v20. **Balanço da v20 (72000–72900, 10 avaliações): todas positivas, média +5,6**; defesa melhor (16–40 sofridos), ataque igual ao da v19 (chutes 37–63, gols feitos 21–48).

## v21 — avanço crescente: cada metro vale mais perto do gol adversário (2026-12-12, partida 72904)
- **Pedido do Max:** "Premiar por etapas do campo. Começando menor do campo de defesa, tendo pontuação maior perto da área do adversário" e "Sim" (sáb 12/12 22h15–22h17). Contexto: a v20 melhorou a defesa, mas não liga defesa e ataque (chutes e gols feitos não subiram).
- **Arquivos mudados:**
  - `app/rl/snesrl/envs/iss_env.py`: novo campo `progress_power` no RewardConfig (padrão 1,0 = linear, igual a antes). Com `progress_record=True` e `progress_power` ≠ 1, o avanço paga `ball_progress * (f1**p − f0**p)`, com f = posição no campo de 0 (nosso gol) a 1 (gol deles), limitada a [0, 1]. Continua pagando só o que passa do ponto mais avançado da posse e zerando quando a Argentina pega a bola. MD5 7959f336….
  - `app/rl/snesrl/run_dqn.py`: `ball_progress` 2,0 → 3,0 e `progress_power=2.0` (novo). MD5 2bb76206….
  - Quanto paga um ataque (conferido no código): da nossa área (f 0,05) ao meio +0,74; do meio à entrada da área (f 0,85) +1,42; da área ao gol +0,83; total ~3. Antes (v20, linear 2,0): +0,9, +0,7, +0,3.
  - Resto igual: goal 10, goal_against 20, own_goal 30, steal_active 1, loss_dribble 1, steal 0,2, steal_against 0,2, lr 1e-5, epsilon 0,05.
- **Teste antes de ligar:** partida de 900 passos com ações aleatórias na imagem nova: `progress_power 2.0`, `ball_progress 3.0`, termo "progresso" +1,79, sem erro.
- **Pesos:** continuam os da v20 (partida 72904, decisão 16.403.400). `melhor_aval` segue 32-19 (71800, +13).
- **Backups:** `app/rl/snesrl/run_dqn_v20.py.bak` (5f9777d6…), `app/rl/snesrl/envs/iss_env_v20.py.bak` (d23e3544…), `runs/dqn/rede_v20_final.pt` (partida 72904), `runs/dqn/rede_melhor_v20.pt` (= 71800).
- **Container:** imagem refeita; treino parado, teste rodado com o treino parado (dentro do limite de 4 CPUs) e container recriado às 22h20 com os mesmos parâmetros. Retomou na partida 72904, sem erro.
- **Riscos:** levar a bola até a área e perder lá (o avanço já foi pago); jogo mais aberto e mais gols sofridos. Vigiar chutes, gols feitos, gols sofridos e derrotas.
- **Critério:** nas avaliações 73200 a 73400, média de 3 melhor que +3, gols por lado abaixo de ~60 e MAIS ataque que na v20: chutes acima de ~50 por avaliação ou gols feitos acima de ~35. Se o saldo cair para baixo de +2 por mais de 3 avaliações seguidas, sugerir ao Max voltar à v20 (`rede_v20_final.pt`) ou à 71800.
- Avaliação 73000 (v21, 96 partidas depois da troca): 33-30, V/E/D 8/47/5, posse 29,2%, 48 chutes. Saldo +3.
- Avaliação 73100 (v21): 33-25, V/E/D 10/48/2, posse 34,2%, 47 chutes. Saldo +8. Treino da v21 (203 partidas): 0,21 × 0,41 gols por partida; Q médio −1,33, perda 0,13; sem erro.
- Avaliação 73200 (v21): 39-34, V/E/D 11/43/6, posse 32,4%, 51 chutes. Saldo +5. Primeira da janela do critério (73200–73400).
- Avaliação 73300 (v21): 31-22, V/E/D 11/47/2, posse 35,7%, 44 chutes. Saldo +9.
- Avaliação 73400 (v21): 29-24, V/E/D 9/47/4, posse 31,1%, 44 chutes. Saldo +5.
  - **Critério da v21 (73200–73400): +5, +9, +5, média +6,3.** Passou no saldo (> +3) e sem troca de gols. **Ataque: só a 73200 passou da meta** (51 chutes, 39 gols); a 73300 e a 73400 ficaram em 44 chutes e 29–31 gols, no nível da v20.
- Avaliação 73500 (v21): 34-28, V/E/D 8/50/2, posse 28,2%, 50 chutes. Saldo +6.
- Avaliação 73600 (v21): 30-23, V/E/D 9/49/2, posse 27,6%, 43 chutes. Saldo +7.
- Avaliação 73700 (v21): 28-21, V/E/D 9/49/2, posse 25,4%, 40 chutes. Saldo +7. **Todas as 8 avaliações da v21 positivas, média +6,25** (v20: +5,6). Derrotas baixas (2–6). Mas a posse caiu de ~35% para ~25% e os chutes ficaram em 40–51: o ataque não cresceu. Nos vídeos da rede 73246 o Max viu que ela continua enrolando na defesa e às vezes faz gol contra (1 em 5 partidas). Treino da v21 (862 partidas): 0,24 × 0,43 gols por partida; Q médio −1,34, perda 0,13.
- **Medição de onde o Brasil fica com a bola (dom 13/12 00h05, Lenovo, script `D:\snesdqn_medicao\medir_tercos.py`):** 60 partidas, epsilon 0, pesos EMA. Conta as decisões com a bola em jogo com o Brasil, por terço do campo, e os gols contra.
  - v19, rede 71800 (melhor, +13): 29-16, 13/47/0, 42 chutes. Posse 32% do jogo; dessa posse, **75% no terço de defesa**, 20% no meio, 5% no ataque. Gols contra: 1 (em 1 partida).
  - v21, rede 73805: 30-25, 8/49/3, 44 chutes. Posse 26% do jogo; **66% no terço de defesa**, 26% no meio, 8% no ataque. Gols contra: 2 (em 2 partidas).
  - Leitura: confirma o que o Max vê nos vídeos — a rede enrola com a bola na defesa (2/3 da posse). A v21 melhorou pouco (75% → 66% na defesa, 5% → 8% no ataque). Uma causa direta: `possession_bra` paga +0,01 por decisão com a bola em qualquer lugar, inclusive na defesa (~150 decisões por partida = ~+1,5 por enrolar). Gol contra voltou a aparecer, ~3% das partidas.
- Avaliação 73800 (v21): 26-20, V/E/D 7/52/1, posse 26,6%, 41 chutes. Saldo +6.
- Avaliação 73900 (v21): 27-23, V/E/D 8/48/4, posse 24,5%, 44 chutes. Saldo +4.
- Avaliação 74000 (v21): 37-31, V/E/D 8/50/2, posse 31,7%, 50 chutes. Saldo +6. 11 avaliações da v21, todas positivas, média +6,2. Treino (últimas 300): 0,21 × 0,40 gols por partida; Q médio −1,24, perda 0,13. Proposta da v22 (posse só paga no campo de ataque: possession_bra 0,01 → 0, half_step 0 → 0,02) enviada ao Max, aguardando resposta.
- Avaliação 74100 (v21): 30-28, V/E/D 8/46/6, posse 31,9%, 42 chutes. Saldo +2.
- Avaliação 74200 (v21): 45-40, V/E/D 10/45/5, posse 32,3%, 56 chutes. Saldo +5.
- Avaliação 74300 (v21): 21-17, V/E/D 9/46/5, posse 33,7%, 35 chutes. Saldo +4.
- Avaliação 74400 (v21): 27-28, V/E/D 9/42/9, posse 36,0%, 44 chutes. Saldo −1 (primeira negativa da v21).
- Avaliação 74500 (v21): 35-31, V/E/D 8/48/4, posse 35,4%, 47 chutes. Saldo +4.
- Avaliação 74600 (v21): 43-36, V/E/D 11/45/4, posse 34,6%, 54 chutes. Saldo +7.
- Avaliação 74700 (v21): 24-16, V/E/D 10/48/2, posse 26,2%, 36 chutes. Saldo +8.
- Avaliação 74800 (v21): 30-23, V/E/D 8/51/1, posse 29,6%, 42 chutes. Saldo +7.
- Avaliação 74900 (v21): 24-16, V/E/D 9/50/1, posse 29,1%, 40 chutes. Saldo +8.
- Avaliação 75000 (v21): 27-19, V/E/D 11/46/3, posse 28,5%, 46 chutes. Saldo +8.
- Avaliação 75100 (v21): 22-13, V/E/D 10/49/1, posse 26,8%, 36 chutes. Saldo +9 (13 gols sofridos, o menor do projeto).
- Avaliação 75200 (v21): 27-20, V/E/D 9/49/2, posse 26,1%, 45 chutes. Saldo +7. Últimas 3: +8, +9, +7 (média +8,0). Bloco 74100–75200: +5,7. Defesa cada vez mais forte (13–40 sofridos), ataque parado (35–56 chutes, 21–45 gols). Treino (últimas 300): 0,27 × 0,39 gols por partida; Q médio −0,73 (subiu de −1,3), perda 0,15. Proposta da v22 segue esperando o Max.
- Avaliação 75300 (v21): 26-24, V/E/D 7/48/5, posse 28,4%, 44 chutes. Saldo +2.
- Avaliação 75400 (v21): 21-12, V/E/D 12/45/3, posse 29,7%, 36 chutes. Saldo +9 (12 gols sofridos, menor do projeto).
- Avaliação 75500 (v21): 23-15, V/E/D 11/46/3, posse 31,3%, 32 chutes. Saldo +8.
- Avaliação 75600 (v21): 29-20, V/E/D 12/45/3, posse 30,9%, 37 chutes. Saldo +9.
- Avaliação 75700 (v21): 31-21, V/E/D 13/44/3, posse 32,2%, 44 chutes. Saldo +10.
- Avaliação 75800 (v21): 28-19, V/E/D 12/45/3, posse 31,4%, 42 chutes. Saldo +9.
- Avaliação 75900 (v21): 33-26, V/E/D 12/43/5, posse 32,8%, 45 chutes. Saldo +7.
- Avaliação 76000 (v21): 31-21, V/E/D 12/46/2, posse 30,5%, 38 chutes. Saldo +10.
- Avaliação 76100 (v21): 29-23, V/E/D 12/42/6, posse 31,5%, 41 chutes. Saldo +6.
- **Avaliação 76200 (v21): 33-20, V/E/D 13/47/0, posse 30,7%, 40 chutes. Saldo +13 — NOVA MELHOR REDE** (empata no saldo com a 71800 e passa nos gols feitos, 33 contra 32). 13 vitórias, nenhuma derrota. Copiada para `runs/dqn/rede_v21_76200.pt`.
- Avaliação 76300 (v21): 35-26, V/E/D 11/46/3, posse 33,6%, 40 chutes. Saldo +9.
- Avaliação 76400 (v21): 31-28, V/E/D 7/49/4, posse 29,2%, 42 chutes. Saldo +3. **Bloco 75300–76400: média +7,9, o melhor do projeto**; 11 a 13 vitórias em 10 das 12 avaliações. Ainda assim o ataque não cresceu (32–45 chutes, 21–35 gols feitos): o ganho é a vitória por placar curto e a defesa (12–28 sofridos). Atenção: Q médio do treino subiu para −0,11 (era −1,3 a −0,7) e a perda para 0,20 (era 0,13–0,15). Q subindo foi o primeiro sinal da troca de gols na v14b/v16; aqui os gols seguem baixos (0,26 × 0,38 por partida no treino), então só vigiar.
- Avaliação 76500 (v21): 24-13, V/E/D 12/47/1, posse 30,7%, 32 chutes. Saldo +11.
- Avaliação 76600 (v21): 34-24, V/E/D 13/44/3, posse 29,3%, 38 chutes. Saldo +10.
- **Avaliação 76700 (v21): 33-18, V/E/D 17/40/3, posse 32,5%, 46 chutes. Saldo +15 — NOVA MELHOR REDE do projeto** (recorde de saldo e de vitórias, 17). Copiada para `runs/dqn/rede_v21_76700.pt`.
- Avaliação 76800 (v21): 33-24, V/E/D 12/45/3, posse 34,1%, 35 chutes. Saldo +9.
- Avaliação 76900 (v21): 28-20, V/E/D 10/48/2, posse 30,1%, 32 chutes. Saldo +8.
- Avaliação 77000 (v21): 33-23, V/E/D 11/48/1, posse 33,1%, 35 chutes. Saldo +10.
- Avaliação 77100 (v21): 30-25, V/E/D 9/47/4, posse 35,3%, 30 chutes. Saldo +5.
- Avaliação 77200 (v21): 31-23, V/E/D 12/44/4, posse 31,4%, 36 chutes. Saldo +8.
- Avaliação 77300 (v21): 27-19, V/E/D 10/48/2, posse 31,6%, 29 chutes. Saldo +8.
- Avaliação 77400 (v21): 20-10, V/E/D 10/48/2, posse 30,8%, 28 chutes. Saldo +10 (10 gols sofridos, menor do projeto).
- Avaliação 77500 (v21): 20-13, V/E/D 7/53/0, posse 31,6%, 27 chutes. Saldo +7.
- Avaliação 77600 (v21): 21-18, V/E/D 5/53/2, posse 35,8%, 28 chutes. Saldo +3.
- Avaliação 77700 (v21): 26-25, V/E/D 4/53/3, posse 35,0%, 29 chutes. Saldo +1. Últimas 3: +7, +3, +1 (média +3,7). Bloco 76500–77700: média +8,1. **Tendência:** chutes caindo (46 → 27–29), vitórias caindo (17 → 4) e gols feitos caindo (33 → 20–26), com a posse subindo (30% → 36%). A rede está ficando mais passiva: segura a bola e quase não chuta. É o mesmo comportamento que a v22 (posse só no ataque) ataca. Treino: 0,20 × 0,38 gols por partida; Q médio −0,23, perda 0,21.
- Avaliação 77800 (v21): 25-21, V/E/D 8/48/4, posse 34,2%, 28 chutes. Saldo +4.
- Avaliação 77900 (v21): 31-19, V/E/D 15/42/3, posse 34,4%, 38 chutes. Saldo +12.
- Avaliação 78000 (v21): 33-18, V/E/D 16/43/1, posse 35,8%, 44 chutes. Saldo +15.
- Avaliação 78100 (v21): 30-15, V/E/D 15/44/1, posse 34,9%, 37 chutes. Saldo +15.
- Avaliação 78200 (v21): 26-13, V/E/D 13/45/2, posse 36,7%, 34 chutes. Saldo +13.
- **Avaliação 78300 (v21): 33-17, V/E/D 18/40/2, posse 40,2%, 37 chutes. Saldo +16 — NOVA MELHOR REDE do projeto** (recorde de saldo, de vitórias, 18, e de posse, 40%). Copiada para `runs/dqn/rede_v21_78300.pt`.
- Avaliação 78400 (v21): 40-28, V/E/D 14/44/2, posse 39,2%, 44 chutes. Saldo +12.
- Avaliação 78500 (v21): 28-23, V/E/D 7/51/2, posse 36,7%, 38 chutes. Saldo +5.
- Avaliação 78600 (v21): 22-18, V/E/D 8/48/4, posse 38,7%, 30 chutes. Saldo +4.
- Avaliação 78700 (v21): 28-19, V/E/D 9/51/0, posse 37,3%, 36 chutes. Saldo +9.
- Avaliação 78800 (v21): 19-18, V/E/D 9/43/8, posse 38,6%, 23 chutes. Saldo +1.
- Avaliação 78900 (v21): 22-16, V/E/D 13/40/7, posse 38,5%, 31 chutes. Saldo +6. Últimas 3: +9, +1, +6 (média +5,3). **Bloco 77800–78900: média +9,3, o melhor do projeto.** A queda de vitórias do bloco anterior reverteu (13–18 vitórias em 77900–78400); a posse subiu para 35–40%. Chutes seguem baixos (23–44). Treino: 0,22 × 0,34 gols por partida; Q médio −0,01 (subindo devagar), perda 0,22.
- Avaliações 79000–79800 (v21): +9 (26-17, 9/50/1, 38 chutes), +11 (24-13, 11/44/5, 29), +3 (20-17, 7/50/3, 23), +7 (35-28, 8/50/2, 37), +13 (34-21, 13/46/1, 40), +9 (24-15, 11/47/2, 32), +7 (27-20, 9/49/2, 32), +8 (20-12, 11/46/3, 24), +5 (29-24, 8/49/3, 34). Média +8,0; posse 33–40%; chutes 23–40. Q médio −0,31, perda 0,22.
- **Observação do Max (dom 13/12 09h59, vendo 5 jogos):** a rede agora consegue levar a bola até a área (a v21 funcionou no avanço), mas não finaliza bem e fica enrolando no campo do adversário. Causa provável: o avanço já foi pago perto da área, `possession_bra` 0,01 paga por segurar a bola em qualquer lugar, e chutar arrisca o contra-ataque (gol sofrido −20). A v22 proposta antes (half_step 0,02 no campo de ataque) pioraria isso e foi descartada.
- **Decisão (Max, 10h01: "vamos esperar"):** deixar a v21 rodar até a partida ~81000. Se não aparecer nova melhor rede até lá, aplicar a **v22 revisada**: só `possession_bra` 0,01 → 0 (ter a bola deixa de pagar em qualquer lugar), a partir da melhor rede do momento (hoje 78300, +16). Se aparecer nova melhor até a 81000, continuar rodando e reavaliar com o Max. Próximo passo possível (v23, só com ok do Max): `shot_on_target` 1 → ~2, depois de conferir que não dá para farmar chutando de longe.
- Avaliações 79900–80700 (v21): +11 (22-11, 12/47/1, 25 chutes), +7 (28-21, 10/47/3, 35), +10 (29-19, 12/46/2, 31), +9 (28-19, 12/45/3, 33), +9 (19-10, 11/47/2, 21), +10 (25-15, 12/46/2, 27), +11 (25-14, 14/43/3, 29), +7 (33-26, 11/45/4, 44), +12 (30-18, 14/44/2, 41). Média +9,6, todas positivas; posse 31–39%; chutes 21–44. Sem nova melhor desde a 78300 (+16). Treino: 0,28 × 0,42 gols por partida; Q médio −0,33, perda 0,21. Partida 80800 nesta conferência (dom 13/12 11h32); a decisão da v22 fica para a próxima, já depois da 81000.
- Avaliações 80800–81900 (v21): +11 (20-9, 10/50/0, 41 chutes), +8 (28-20, 11/46/3, 41), +3 (30-27, 9/45/6, 41), +5 (19-14, 8/49/3, 29), +5 (29-24, 9/45/6, 37), +7 (26-19, 12/43/5, 29), +9 (26-17, 11/47/2, 37), +5 (22-17, 9/47/4, 26), +2 (30-28, 8/46/6, 39), +8 (30-22, 9/50/1, 40), 0 (20-20, 5/50/5, 27), +7 (15-8, 8/51/1, 22). Média +5,8. **Nenhuma nova melhor entre 78400 e 81000** (a 78300, +16, segue a melhor). Vídeos da rede 81371 (pedido do Max, 12h30): 2-1 e quatro 0-0, sem gol contra.
- **Balanço da v21 (73000–81900, 90 avaliações):** só 2 negativas; média ~+7; três recordes seguidos (76200 +13, 76700 +15, 78300 +16). A defesa melhorou muito (até 8–13 gols sofridos em 60 jogos). O ataque não cresceu: chutes caíram de ~45 para 22–41.

## v22 — a posse deixa de pagar (2026-12-13, partida 82000)
- **Pedido do Max:** "vamos esperar" (dom 13/12 10h01), aprovando a regra: deixar a v21 rodar até a ~81000 e, se não saísse nova melhor até lá, aplicar a v22 revisada a partir da melhor rede. Não saiu nova melhor entre 78400 e 81000; aplicada na conferência das 13h33.
- **Motivo:** nos vídeos, a rede leva a bola até a área mas fica enrolando no campo do adversário e não finaliza. A medição no Lenovo mostrou 66–75% da posse no terço de defesa. `possession_bra` pagava +0,01 por decisão com a bola em qualquer lugar (~+1,5 por partida só para segurar a bola). A versão anterior da proposta (`half_step` 0,02 no campo de ataque) foi descartada porque pagaria mais pelo enrolar lá na frente.
- **Arquivo mudado:** `app/rl/snesrl/run_dqn.py`, linha 72: `possession_bra` 0,01 → 0,0. `half_step` segue 0. Resto igual: ball_progress 3,0 com progress_power 2, goal 10, goal_against 20, own_goal 30, steal_active 1, loss_dribble 1, steal 0,2, steal_against 0,2, shot_on_target 1, lr 1e-5, epsilon 0,05. MD5 a44010e2….
- **Pesos:** `rede.pt` recebeu rede/alvo/ema/otimizador/melhor_aval da melhor rede (78300, +16; `rede_melhor.pt`), com os contadores atuais (partida 82000, decisão 18.450.000). Arquivo montado: `runs/dqn/rede_v22_inicio.pt`. `melhor_aval` = 33-17.
- **Backups:** `app/rl/snesrl/run_dqn_v21.py.bak` (2bb76206…), `runs/dqn/rede_v21_final.pt` (partida 82000), `runs/dqn/rede_melhor_v21.pt` (= 78300).
- **Container:** imagem refeita e recriada às 13h36 com os mesmos parâmetros. Retomou na partida 82000, sem erro; dentro do container, `possession_bra=0.0`.
- **Critério:** nas avaliações 82300 a 82500, média de 3 melhor que +5 e mais chutes que o fim da v21 (acima de ~40 por avaliação). Se o saldo ficar abaixo de +2 por mais de 3 avaliações seguidas, sugerir ao Max voltar à v21 (`rede_melhor_v21.pt` + `run_dqn_v21.py.bak`). Próximo passo possível (v23, só com ok do Max): `shot_on_target` 1 → ~2.
- Avaliação 82100 (v22): 32-24, V/E/D 14/40/6, posse 30,1%, 37 chutes. Saldo +8.
- Avaliação 82200 (v22): 27-17, V/E/D 12/46/2, posse 34,5%, 35 chutes. Saldo +10.
- Avaliação 82300 (v22): 28-19, V/E/D 13/43/4, posse 29,9%, 37 chutes. Saldo +9.
- Avaliação 82400 (v22): 27-19, V/E/D 11/46/3, posse 29,3%, 30 chutes. Saldo +8.
- Avaliação 82500 (v22): 26-13, V/E/D 15/43/2, posse 33,4%, 29 chutes. Saldo +13.
  - **Critério da v22 (82300–82500): +9, +8, +13, média +10,0.** Passou no saldo (> +5). **Não passou nos chutes** (37, 30, 29; meta > ~40).
- Avaliação 82600 (v22): 35-21, V/E/D 17/40/3, posse 32,4%, 43 chutes. Saldo +14.
- Avaliação 82700 (v22): 30-23, V/E/D 11/45/4, posse 30,7%, 33 chutes. Saldo +7.
- Avaliação 82800 (v22): 25-22, V/E/D 11/42/7, posse 30,7%, 38 chutes. Saldo +3.
- Avaliação 82900 (v22): 30-27, V/E/D 10/43/7, posse 30,3%, 38 chutes. Saldo +3. Média da v22 (9 avaliações): +8,3; posse caiu de ~37% para ~30% (esperado: segurar a bola não paga mais); chutes 29–43, sem aumento claro. Treino (992 partidas): 0,24 × 0,36 gols por partida; Q médio −0,48, perda 0,18.
- Avaliação 83000 (v22): 35-30, V/E/D 9/47/4, posse 29,2%, 46 chutes. Saldo +5.
- Avaliação 83100 (v22): 30-19, V/E/D 12/47/1, posse 29,0%, 33 chutes. Saldo +11.
- Avaliação 83200 (v22): 30-29, V/E/D 9/43/8, posse 27,8%, 38 chutes. Saldo +1. Últimas 3: +5, +11, +1 (média +5,7). Média da v22 (12 avaliações): +7,4. Chutes 29–46 (sem aumento claro); posse ~28–30%. Treino (últimas 300): 0,26 × 0,41 gols por partida; Q médio −0,63, perda 0,19.

## v23 — bônus por finalizar de dentro da área (dom 13/12, ~17h30)

**Motivo:** nos vídeos da v21/v22 o time leva a bola até perto da área, mas fica rodando no campo adversário e não finaliza. Cerca de 80% dos chutes no gol já viram gol, então o limite é o agente tentar chutar de perto, e não o valor do chute. Max aprovou um bônus específico para chute de dentro da área.

**Mudança (uma só):**
- `iss_env.py`: novos campos em RewardConfig — `shot_box_bonus` (padrão 0 = desligado), `box_depth=0.16` (fração do comprimento) e `box_half_width=0.30` (fração da largura). O ponto de saída do chute (`_release`) é guardado em `_shot_origin` quando a finalização é detectada. Se o chute do Brasil conta (no gol, defesa, trave) e saiu de dentro da área adversária, soma `shot_box_bonus`. Gol do Brasil com o último toque de jogador nosso a partir da área também soma o bônus (termo `chute_area`). Contadores novos: `chute_area_bra` e `gol_area_bra`.
- `run_dqn.py`: `shot_box_bonus=3.0`. Chute de fora da área continua +1.

**Procedimento:** backups `run_dqn_v22.py.bak` e `envs/iss_env_v22.py.bak`; rede salva como `rede_v22_final.pt` (partida 84245) e `rede_melhor_v22.pt`. Teste antes de ligar: área no centro do campo vai de f=0,84 até a linha de fundo; meio-campo e lateral ficam fora; 2 partidas aleatórias sem erro. Treino continua da rede atual, a partir da partida 84245.

**MD5:** run_dqn.py ffd8b419…, iss_env.py 270b52b0….

**Critério:** nas avaliações 300–500 partidas depois da troca, média de 3 acima de +5 e mais chutes que a v22 (acima de ~40). Se o saldo cair (média de 3 abaixo de +2 por mais de 3 avaliações), sugerir voltar à v22.
### v23 — avaliações até a partida 85700 (dom 13/12, 19h45)

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 84300 | 29-25 | +4 | 8/48/4 | 36 |
| 84400 | 26-19 | +7 | 11/45/4 | 35 |
| 84500 | 24-24 | 0 | 5/48/7 | 28 |
| 84600 | 13-12 | +1 | 8/45/7 | 14 |
| 84700 | 26-14 | +12 | 14/44/2 | 31 |
| 84800 | 22-19 | +3 | 7/49/4 | 26 |
| 84900 | 19-19 | 0 | 7/47/6 | 26 |
| 85000 | 30-23 | +7 | 9/49/2 | 30 |
| 85100 | 18-17 | +1 | 6/48/6 | 22 |
| 85200 | 27-20 | +7 | 9/49/2 | 28 |
| 85300 | 25-16 | +9 | 12/45/3 | 34 |
| 85400 | 26-17 | +9 | 12/45/3 | 29 |
| 85500 | 41-33 | +8 | 11/46/3 | 45 |
| 85600 | 35-31 | +4 | 11/42/7 | 42 |
| 85700 | 34-27 | +7 | 12/43/5 | 46 |

Média geral de 15 avaliações: +5,3 (v22: +7,4 em 12). Janela do critério (84500–84700): média +4,3, um pouco abaixo de +5. As 3 últimas: média +6,3 e 44 chutes, o que passa nos dois pontos do critério. Os chutes subiram de ~29 para ~45 por avaliação, mas os gols sofridos também subiram (27–33). Nenhuma nova melhor (segue 33-17 da 78300). O Pichau ficou inacessível às 17h43 e voltou; o container não parou e não teve erro.
## v24 — punição por sair com a bola pela lateral/fundo (dom 13/12, ~20h40)

**Motivo:** Max viu nos jogos que o time leva a bola até a lateral e sai de campo com ela. No DQN, perder a bola num drible custava -1 (v19), mas sair de campo conduzindo custava 0. Além disso, o prêmio de avanço já tinha sido pago e não é devolvido quando a bola sai. Para ele, correr colado na lateral e sair valia mais que arriscar um desarme.

**Mudança (uma só):** `run_dqn.py`: `loss_out` 0 → 1.0, com `loss_out_attack_only=False`. Vale para lateral ou tiro de meta do adversário quando o último toque foi do Brasil **sem chute/lançamento** (`_kick_flag`). Chutão de alívio e chute para fora continuam sem punição. O código do iss_env.py não mudou: a punição já existia e estava desligada.

**Procedimento:** backups `run_dqn_v23.py.bak` e `envs/iss_env_v23.py.bak`; rede salva como `rede_v23_final.pt` (partida 86201) e `rede_melhor_v23.pt`. No teste, a config carregou loss_out=1.0 e 2 partidas aleatórias rodaram sem erro. O treino continua da rede atual a partir da partida 86201. MD5 run_dqn.py 9c3f5e54….

**Critério:** nas avaliações de 86500 a 86700, média de 3 ≥ +5 e gols sofridos não maiores que na v23 (~30). Se os gols sofridos subirem, passar para `loss_out_attack_only=True`. Se a média de 3 ficar abaixo de +2 por mais de 3 avaliações, sugerir voltar à v23.
### v23 — últimas avaliações (85800–86200)

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 85800 | 17-12 | +5 | 9/47/4 | 23 |
| 85900 | 33-30 | +3 | 8/47/5 | 35 |
| 86000 | 25-15 | +10 | 11/48/1 | 25 |
| 86100 | 29-22 | +7 | 10/47/3 | 30 |
| 86200 | 25-16 | +9 | 11/47/2 | 32 |

Média das 20 avaliações da v23: +5,9.

### v24 — avaliações até a partida 86900 (dom 13/12, 21h47)

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 86300 | 35-35 | 0 | 8/44/8 | 38 |
| 86400 | 30-26 | +4 | 8/47/5 | 37 |
| 86500 | 31-25 | +6 | 9/48/3 | 39 |
| 86600 | 21-11 | +10 | 12/45/3 | 25 |
| 86700 | 18-20 | -2 | 6/46/8 | 26 |
| 86800 | 25-19 | +6 | 7/50/3 | 34 |
| 86900 | 29-15 | +14 | 15/44/1 | 31 |

Na janela do critério (86500–86700), a média ficou em +4,7, perto de +5, com gols sofridos de 11 a 25, abaixo de 30. As 3 últimas tiveram média +6. A 86900 (+14, 15 vitórias e 1 derrota) é a segunda melhor avaliação já registrada, mas não passou a 33-17. Média geral da v24 até aqui: +5,4. Sem nova melhor; container sem erro.
### v24 — avaliações 87000–88100 (seg 14/12, 23h49 de dom 13/12)

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 87000 | 25-12 | +13 | 14/44/2 | 29 |
| 87100 | 21-13 | +8 | 9/50/1 | 26 |
| 87200 | 26-21 | +5 | 7/50/3 | 27 |
| 87300 | 29-16 | +13 | 15/43/2 | 34 |
| 87400 | 31-20 | +11 | 11/49/0 | 41 |
| 87500 | 25-19 | +6 | 10/46/4 | 38 |
| 87600 | 29-20 | +9 | 9/48/3 | 32 |
| 87700 | 25-17 | +8 | 10/48/2 | 34 |
| 87800 | 30-20 | +10 | 10/46/4 | 38 |
| 87900 | 24-17 | +7 | 10/47/3 | 28 |
| 88000 | 24-18 | +6 | 7/52/1 | 28 |
| 88100 | 34-27 | +7 | 9/49/2 | 40 |

A v24 tem média de +7,4 nas 19 avaliações (v23: +5,9; v22: +7,4; v21: melhores blocos +9,6). Nas últimas 12, a média é +8,6, todas positivas (+5 a +13). Os gols sofridos ficam entre 12 e 27, abaixo da v23. Nas 5 partidas gravadas na 86981 não teve gol contra. Sem nova melhor (segue 33-17 da 78300); container sem erro.
### v24 — avaliações 88200–89400 (seg 14/12, 1h51)

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 88200 | 27-17 | +10 | 12/46/2 | 35 |
| 88300 | 28-18 | +10 | 10/47/3 | 35 |
| 88400 | 28-17 | +11 | 12/46/2 | 34 |
| 88500 | 24-14 | +10 | 11/48/1 | 24 |
| 88600 | 20-24 | -4 | 6/44/10 | 22 |
| 88700 | 27-25 | +2 | 8/46/6 | 30 |
| 88800 | 31-21 | +10 | 12/46/2 | 34 |
| 88900 | 38-30 | +8 | 10/46/4 | 44 |
| 89000 | 34-27 | +7 | 11/44/5 | 40 |
| 89100 | 29-24 | +5 | 7/50/3 | 34 |
| 89200 | 25-20 | +5 | 10/45/5 | 33 |
| 89300 | 30-23 | +7 | 9/49/2 | 35 |
| 89400 | 40-28 | +12 | 15/42/3 | 40 |

Média do bloco: +7,2, com uma queda isolada na 88600 (-4, 10 derrotas) que voltou logo. Os gols feitos e os chutes subiram (até 40 gols e 44 chutes), mas os gols sofridos também (20–30, antes 12–27). Média geral da v24: +7,3 em 32 avaliações. Sem nova melhor (segue 33-17 da 78300); container sem erro.
### v24 — avaliações 89500–90600 (seg 14/12, 3h53)

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 89500 | 33-31 | +2 | 10/42/8 | 43 |
| 89600 | 28-26 | +2 | 6/50/4 | 43 |
| 89700 | 19-18 | +1 | 6/49/5 | 34 |
| 89800 | 28-21 | +7 | 10/47/3 | 40 |
| 89900 | 27-18 | +9 | 10/49/1 | 36 |
| 90000 | 21-17 | +4 | 7/50/3 | 29 |
| 90100 | 26-21 | +5 | 9/47/4 | 39 |
| 90200 | 24-18 | +6 | 8/50/2 | 37 |
| 90300 | 32-26 | +6 | 8/50/2 | 44 |
| 90400 | 38-30 | +8 | 12/44/4 | 46 |
| 90500 | 34-20 | +14 | 15/43/2 | 42 |
| 90600 | 30-18 | +12 | 15/41/4 | 41 |

Média do bloco: +6,3. Houve uma fase fraca em 89500–89700 (+1 a +2) e depois uma recuperação: as 3 últimas deram média +11,3, com 15 vitórias na 90500 e na 90600. Os chutes ficam em ~40 por avaliação. Os gols sofridos passaram de 30 só de forma isolada (31 na 89500, 30 na 90400), sem sequência. A posse caiu para ~25% (era ~29%). Média geral da v24: +7,0 em 44 avaliações. Sem nova melhor (segue 33-17 da 78300); container sem erro.
### v24 — avaliações 90700–91800 (seg 14/12, 5h55) — melhor bloco até hoje

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 90700 | 33-22 | +11 | 14/43/3 | 41 |
| 90800 | 28-12 | +16 | 12/48/0 | 40 |
| 90900 | 30-16 | +14 | 16/42/2 | 42 |
| 91000 | 27-20 | +7 | 9/49/2 | 37 |
| 91100 | 26-10 | +16 | 17/42/1 | 42 |
| 91200 | 30-14 | +16 | 15/42/3 | 43 |
| 91300 | 32-24 | +8 | 11/46/3 | 40 |
| 91400 | 39-26 | +13 | 16/40/4 | 51 |
| 91500 | 31-22 | +9 | 11/47/2 | 52 |
| 91600 | 31-21 | +10 | 14/42/4 | 51 |
| 91700 | 34-26 | +8 | 8/49/3 | 46 |
| 91800 | 27-17 | +10 | 12/46/2 | 42 |

Média do bloco: **+11,5**, o maior de todo o projeto (o melhor bloco anterior era +9,6 na v21). Todas as 12 avaliações deram pelo menos +7. A posse voltou para 31–36%, e os chutes ficam entre 40 e 52. Três avaliações (90800, 91100, 91200) **empataram o saldo recorde de +16**, mas não viraram "nova melhor" porque o desempate é gols feitos (28/26/30 contra 33 da 78300). Por isso guardei uma cópia extra da rede atual: `rede_v24_91900.pt`. Média geral da v24: +8,0 em 56 avaliações. Container sem erro.
### v24 — avaliações 91900–93100 (seg 14/12, 7h57) — NOVA MELHOR 32-15

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 91900 | 30-19 | +11 | 11/47/2 | 47 |
| **92000** | **32-15** | **+17** | **17/43/0** | 46 |
| 92100 | 33-27 | +6 | 9/46/5 | 47 |
| 92200 | 37-27 | +10 | 11/48/1 | 44 |
| 92300 | 22-16 | +6 | 9/48/3 | 31 |
| 92400 | 32-20 | +12 | 14/44/2 | 40 |
| 92500 | 32-17 | +15 | 12/46/2 | 43 |
| 92600 | 32-17 | +15 | 13/45/2 | 47 |
| 92700 | 25-15 | +10 | 13/44/3 | 34 |
| 92800 | 36-25 | +11 | 13/45/2 | 57 |
| 92900 | 27-22 | +5 | 10/45/5 | 40 |
| 93000 | 28-18 | +10 | 11/45/4 | 39 |
| 93100 | 24-14 | +10 | 14/43/3 | 53 |

**Nova melhor na partida 92000: 32-15 (+17), com 17 vitórias, 43 empates e 0 derrotas.** É o primeiro recorde desde a 78300 (33-17, +16). Cópias: `rede_v24_92000.pt` e `rede_melhor_v24.pt`. Média do bloco: +10,6, todas as avaliações em +5 ou mais. Média geral da v24: +8,5 em 69 avaliações. Container sem erro.
### v24 — avaliações 93200–94300 (seg 14/12, 9h59) — NOVA MELHOR 36-19

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 93200 | 35-20 | +15 | 14/45/1 | 57 |
| 93300 | 29-25 | +4 | 10/44/6 | 51 |
| 93400 | 24-23 | +1 | 8/45/7 | 35 |
| 93500 | 29-17 | +12 | 13/44/3 | 43 |
| 93600 | 36-22 | +14 | 16/42/2 | 44 |
| 93700 | 37-27 | +10 | 14/41/5 | 56 |
| **93800** | **36-19** | **+17** | **16/42/2** | 50 |
| 93900 | 26-14 | +12 | 13/45/2 | 40 |
| 94000 | 32-28 | +4 | 6/52/2 | 54 |
| 94100 | 30-25 | +5 | 8/49/3 | 38 |
| 94200 | 25-19 | +6 | 9/48/3 | 34 |
| 94300 | 27-23 | +4 | 9/46/5 | 36 |

**Nova melhor na partida 93800: 36-19 (+17).** Empata o saldo da 92000 e ganha no desempate por gols feitos (36 contra 32). Cópias: `rede_v24_93800.pt`, e `rede_melhor_v24.pt` foi atualizada (a da 92000 continua em `rede_v24_92000.pt`). Média do bloco: +8,7. As 4 últimas caíram para +4 a +6, com gols sofridos de 19 a 28. Média geral da v24: +8,5 em 81 avaliações. Container sem erro.
### v24 — avaliações 94400–95500 (seg 14/12, 12h01)

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 94400 | 31-22 | +9 | 10/49/1 | 36 |
| 94500 | 21-15 | +6 | 10/46/4 | 28 |
| 94600 | 34-28 | +6 | 10/46/4 | 43 |
| 94700 | 18-14 | +4 | 6/52/2 | 35 |
| 94800 | 22-13 | +9 | 12/45/3 | 33 |
| 94900 | 29-17 | +12 | 14/44/2 | 44 |
| 95000 | 32-21 | +11 | 13/45/2 | 47 |
| 95100 | 30-21 | +9 | 12/44/4 | 44 |
| 95200 | 39-25 | +14 | 15/43/2 | 44 |
| 95300 | 27-18 | +9 | 10/49/1 | 35 |
| 95400 | 30-26 | +4 | 8/46/6 | 43 |
| 95500 | 32-23 | +9 | 10/49/1 | 39 |

Média do bloco: +8,5. Depois da queda da 94000–94300, voltou ao patamar de +8 a +9. A posse estabilizou em ~25–27%, e os gols sofridos ficaram entre 13 e 28. Sem nova melhor (segue 36-19 da 93800). Média geral da v24: +8,5 em 93 avaliações. Container sem erro.
### v24 — avaliações 95600–96700 (seg 14/12, 14h03)

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 95600 | 28-14 | +14 | 9/50/1 | 37 |
| 95700 | 27-20 | +7 | 10/47/3 | 39 |
| 95800 | 26-20 | +6 | 14/38/8 | 37 |
| 95900 | 28-18 | +10 | 11/48/1 | 37 |
| 96000 | 27-19 | +8 | 10/48/2 | 29 |
| 96100 | 28-20 | +8 | 10/48/2 | 46 |
| 96200 | 22-10 | +12 | 12/47/1 | 31 |
| 96300 | 30-17 | +13 | 12/47/1 | 37 |
| 96400 | 26-19 | +7 | 10/47/3 | 33 |
| 96500 | 35-32 | +3 | 8/47/5 | 39 |
| 96600 | 32-28 | +4 | 9/46/5 | 41 |
| 96700 | 35-27 | +8 | 11/46/3 | 40 |

Média do bloco: +8,3. Nas 3 últimas, os gols sofridos subiram (32, 28, 27). Só a 96500 passou de 30, então ainda não há sequência acima de 30. Sem nova melhor (segue 36-19 da 93800). Média geral da v24: +8,5 em 105 avaliações. Vídeos da melhor rede (93800) gravados no Pichau num container separado (--cpus 1), porque o Lenovo estava fora: 1-0 e quatro 0-0, sem gol contra. Commit pendente: o Lenovo estava inacessível às 14h03.
### v24 — avaliações 96800–97900 (seg 14/12, 16h04)

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 96800 | 37-27 | +10 | 12/46/2 | 45 |
| 96900 | 28-16 | +12 | 13/45/2 | 37 |
| 97000 | 26-11 | +15 | 12/44/4 | 31 |
| 97100 | 27-21 | +6 | 6/54/0 | 38 |
| 97200 | 31-23 | +8 | 9/50/1 | 36 |
| 97300 | 37-26 | +11 | 11/47/2 | 48 |
| 97400 | 31-23 | +8 | 10/46/4 | 39 |
| 97500 | 31-26 | +5 | 7/51/2 | 39 |
| 97600 | 27-20 | +7 | 9/49/2 | 36 |
| 97700 | 32-26 | +6 | 11/44/5 | 40 |
| 97800 | 30-19 | +11 | 15/40/5 | 37 |
| 97900 | 38-32 | +6 | 12/42/6 | 46 |

Média do bloco: +8,8. Gols sofridos entre 11 e 32; só a 97900 passou de 30, sem sequência. Sem nova melhor (segue 36-19 da 93800). Média geral da v24: +8,5 em 117 avaliações. O Lenovo seguia fora às 16h04, então o commit continua pendente.
### v24 — avaliações 98000–99200 (seg 14/12, 18h05)

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 98000 | 30-25 | +5 | 10/45/5 | 38 |
| 98100 | 28-19 | +9 | 14/41/5 | 34 |
| 98200 | 40-28 | +12 | 14/44/2 | 47 |
| 98300 | 30-19 | +11 | 12/47/1 | 42 |
| 98400 | 39-28 | +11 | 14/43/3 | 52 |
| 98500 | 45-34 | +11 | 12/46/2 | 59 |
| 98600 | 37-29 | +8 | 13/42/5 | 46 |
| 98700 | 24-12 | +12 | 14/44/2 | 31 |
| 98800 | 37-25 | +12 | 14/44/2 | 45 |
| 98900 | 44-34 | +10 | 14/42/4 | 56 |
| 99000 | 36-28 | +8 | 12/44/4 | 48 |
| 99100 | 37-22 | +15 | 17/41/2 | 47 |
| 99200 | 37-22 | +15 | 19/37/4 | 45 |

Média do bloco: **+10,7**. Os jogos ficaram mais abertos: 37–45 gols feitos e 45–59 chutes por avaliação. Os gols sofridos passaram de 30 na 98500 e na 98900, mas não em sequência. A 99200 teve 19 vitórias em 60 partidas, recorde de vitórias numa avaliação, mas pelo saldo (+15) não foi nova melhor (segue 36-19 da 93800). A posse caiu para 22–26%. Média geral da v24: +8,7 em 130 avaliações.

Vídeos da rede 99119 (gravados no Pichau, container separado --cpus 1, porque o Lenovo estava fora): 1-1, 1-1, 1-0, 0-0, 0-0; uma saída com a bola pela lateral (partida 3); nenhum chute nas 2 partidas com saída da Argentina. Max perguntou sobre dar à rede 10 s de memória. Análise: não vale retreinar agora; se for testar, a opção barata é um histórico curto da RAM (1/2/4/8 s) com warm-start. Sugeri medir antes de onde saem os gols sofridos e o que ele faz na saída da Argentina, e gravar demos novas do Max saindo da saída da Argentina. Aguardando a decisão do Max. O commit segue pendente (o Lenovo estava fora às 18h05).
### v24 — avaliações 99300–100400 (seg 14/12, 20h06) — NOVA MELHOR 45-24

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 99300 | 42-26 | +16 | 13/45/2 | 59 |
| 99400 | 40-29 | +11 | 13/45/2 | 50 |
| 99500 | 35-22 | +13 | 14/45/1 | 40 |
| 99600 | 30-21 | +9 | 13/43/4 | 38 |
| 99700 | 35-23 | +12 | 14/43/3 | 45 |
| 99800 | 21-13 | +8 | 11/44/5 | 37 |
| 99900 | 32-23 | +9 | 13/43/4 | 48 |
| **100000** | **45-24** | **+21** | **23/33/4** | 64 |
| 100100 | 28-16 | +12 | 16/40/4 | 50 |
| 100200 | 35-20 | +15 | 19/37/4 | 46 |
| 100300 | 30-18 | +12 | 15/42/3 | 38 |
| 100400 | 36-25 | +11 | 16/39/5 | 51 |

**Nova melhor na partida 100000: 45-24 (+21)**, com 23 vitórias, 33 empates e 4 derrotas. Supera com folga o recorde anterior (36-19, +17). Cópias: `rede_v24_100000.pt`, e `rede_melhor_v24.pt` foi atualizada (a da 93800 continua em `rede_v24_93800.pt`). Média do bloco: **+12,4**, o melhor bloco do projeto. As vitórias por avaliação subiram para 15–23 e a posse ficou em 21–29%. Média geral da v24: +9,0 em 142 avaliações. Container sem erro.
### v24 — avaliações 100500–101600 (seg 14/12, 22h08)

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 100500 | 27-17 | +10 | 13/44/3 | 35 |
| 100600 | 40-25 | +15 | 15/45/0 | 54 |
| 100700 | 32-20 | +12 | 17/38/5 | 45 |
| 100800 | 36-21 | +15 | 14/44/2 | 56 |
| 100900 | 41-28 | +13 | 17/39/4 | 45 |
| 101000 | 27-18 | +9 | 10/49/1 | 35 |
| 101100 | 36-18 | +18 | 21/36/3 | 62 |
| 101200 | 47-37 | +10 | 14/42/4 | 55 |
| 101300 | 44-27 | +17 | 20/37/3 | 56 |
| 101400 | 36-17 | +19 | 22/35/3 | 49 |
| 101500 | 26-16 | +10 | 11/48/1 | 40 |
| 101600 | 36-19 | +17 | 20/37/3 | 43 |

Média do bloco: **+13,8**, novo melhor bloco do projeto, com todas as avaliações em +9 ou mais. Quatro avaliações deram de +17 a +19, mas nenhuma passou o recorde (45-24, +21 da 100000). As vitórias ficaram entre 10 e 22 por avaliação. Gols sofridos entre 16 e 37; só a 101200 (37) passou de 30. Média geral da v24: +9,4 em 154 avaliações. Container sem erro. Às 22h08 o Pichau e o Lenovo ficaram fora por ~1 min; o Pichau voltou em seguida.
### v24 — avaliações 101700–102900 (ter 15/12, 0h11) — DUAS NOVAS MELHORES; recorde 45-17 (+28)

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 101700 | 41-20 | +21 | 22/37/1 | 52 |
| 101800 | 44-26 | +18 | 22/34/4 | 50 |
| 101900 | 40-20 | +20 | 21/37/2 | 45 |
| 102000 | 48-34 | +14 | 17/41/2 | 57 |
| 102100 | 38-25 | +13 | 18/37/5 | 49 |
| 102200 | 42-22 | +20 | 25/30/5 | 53 |
| 102300 | 47-45 | +2 | 9/44/7 | 68 |
| 102400 | 46-29 | +17 | 19/38/3 | 50 |
| **102500** | **48-27** | **+21** | 23/35/2 | 61 |
| 102600 | 36-23 | +13 | 15/43/2 | 51 |
| **102700** | **45-17** | **+28** | **25/33/2** | 56 |
| 102800 | 42-14 | +28 | 23/36/1 | 57 |
| 102900 | 51-31 | +20 | 21/38/1 | 63 |

**Nova melhor na partida 102700: 45-17 (+28)**, com 25 vitórias, 33 empates e 2 derrotas. Copiada como `rede_v24_102700.pt`, e `rede_melhor_v24.pt` foi atualizada (a 100000 continua em `rede_v24_100000.pt`). A 102500 (48-27, +21) também foi nova melhor, mas o `rede_melhor.pt` dela foi sobrescrito pela 102700 antes da checagem, então não ficou cópia separada. A 102800 empatou o saldo +28 (42-14), mas perdeu no desempate por gols feitos. Média do bloco: **+18,1**, de longe o melhor do projeto. Houve uma queda isolada na 102300 (47-45, +2), que voltou logo. Os gols feitos subiram para 40–51 por avaliação e os chutes para 45–68. Média geral da v24: +10,1 em 167 avaliações. Container sem erro. O Lenovo estava fora (commit pendente).
### v24 — avaliações 103000–104100 (ter 15/12, 2h12) — recorde 70-21 (+49)

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 103000 | 40-18 | +22 | 25/32/3 | 69 |
| 103100 | 44-23 | +21 | 23/35/2 | 66 |
| 103200 | 49-21 | +28 | 24/32/4 | 65 |
| 103300 | 50-22 | +28 | 19/40/1 | 67 |
| 103400 | 24-6 | +18 | 19/40/1 | 56 |
| 103500 | 48-21 | +27 | 26/34/0 | 76 |
| 103600 | 46-15 | +31 | 26/32/2 | 69 |
| 103700 | 50-26 | +24 | 19/40/1 | 74 |
| 103800 | 41-17 | +24 | 23/35/2 | 59 |
| 103900 | 39-14 | +25 | 23/34/3 | 50 |
| 104000 | 41-22 | +19 | 18/41/1 | 63 |
| **104100** | **70-21** | **+49** | **21/39/0** | 89 |

Novas melhores neste bloco: 103200 (49-21), 103300 (50-22), 103600 (46-15, +31) e **104100 (70-21, +49)**. Só a última ficou guardada (`rede_v24_104100.pt` e `rede_melhor_v24.pt`); as intermediárias foram sobrescritas no `rede_melhor.pt` entre checagens. Média do bloco: **+26,3** (o anterior foi +18,1). A 104100 é atípica: 70 gols em só 21 vitórias e 39 empates, ou seja, poucas partidas concentraram muitos gols. Pode ser uma jogada repetida que o goleiro da CPU não defende (um "atalho" do jogo); vale gravar vídeos para ver. A posse subiu para 30–38% e os chutes para 50–89. Média geral da v24: +11,2 em 179 avaliações. Container sem erro; o Lenovo estava fora (commit pendente).
### v24 — avaliações 104200–105300 (ter 15/12, 4h14) — NOVA MELHOR 74-22 (+52)

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 104200 | 45-29 | +16 | 22/32/6 | 63 |
| 104300 | 45-19 | +26 | 25/33/2 | 69 |
| 104400 | 51-21 | +30 | 23/35/2 | 72 |
| **104500** | **74-22** | **+52** | **36/23/1** | 86 |
| 104600 | 60-24 | +36 | 24/35/1 | 81 |
| 104700 | 52-26 | +26 | 25/33/2 | 70 |
| 104800 | 43-19 | +24 | 23/33/4 | 56 |
| 104900 | 47-30 | +17 | 17/38/5 | 69 |
| 105000 | 48-15 | +33 | 24/32/4 | 68 |
| 105100 | 42-19 | +23 | 26/30/4 | 61 |
| 105200 | 47-16 | +31 | 22/37/1 | 66 |
| 105300 | 47-22 | +25 | 22/34/4 | 86 |

**Nova melhor na partida 104500: 74-22 (+52)**, com 36 vitórias, 23 empates e 1 derrota. Copiada como `rede_v24_104500.pt`, e `rede_melhor_v24.pt` foi atualizada (a 104100 continua em `rede_v24_104100.pt`). Aqui os gols estão bem distribuídos (36 vitórias), o que reduz a suspeita de "atalho" levantada na 104100. Média do bloco: **+28,3**. Os gols sofridos ficaram entre 15 e 30, e a posse em 29–38%. Média geral da v24: +12,3 em 191 avaliações. Container sem erro; o Lenovo segue fora (commit pendente).
### v24 — avaliações 105400–106500 (ter 15/12, 6h15)

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 105400 | 44-15 | +29 | 26/31/3 | 54 |
| 105500 | 47-28 | +19 | 22/33/5 | 68 |
| 105600 | 55-24 | +31 | 20/40/0 | 74 |
| 105700 | 33-20 | +13 | 16/41/3 | 57 |
| 105800 | 49-20 | +29 | 16/39/5 | 71 |
| 105900 | 31-19 | +12 | 16/40/4 | 50 |
| 106000 | 45-23 | +22 | 19/38/3 | 70 |
| 106100 | 40-19 | +21 | 19/38/3 | 60 |
| 106200 | 44-17 | +27 | 22/38/0 | 70 |
| 106300 | 53-18 | +35 | 31/27/2 | 70 |
| 106400 | 31-12 | +19 | 21/35/4 | 62 |
| 106500 | 46-15 | +31 | 19/41/0 | 64 |

Média do bloco: +24,0, um pouco abaixo do bloco anterior (+28,3) mas ainda muito alto. Sem nova melhor (segue 74-22 da 104500). Os gols sofridos ficaram entre 12 e 28. Média geral da v24: +12,9 em 203 avaliações. Vídeos da 104500 (gravados no Pichau, 1 CPU): 1-0, 1-0, 1-0, 0-0, 0-0; nas 2 partidas com saída da Argentina nenhum chute, o mesmo ponto fraco de todas as gravações. Container sem erro; o Lenovo segue fora (commit pendente).
### v24 — avaliações 106600–107800 (ter 15/12, 8h16)

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 106600 | 33-20 | +13 | 14/42/4 | 48 |
| 106700 | 38-19 | +19 | 19/35/6 | 61 |
| 106800 | 33-14 | +19 | 20/39/1 | 61 |
| 106900 | 52-17 | +35 | 30/30/0 | 80 |
| 107000 | 47-26 | +21 | 22/34/4 | 77 |
| 107100 | 53-20 | +33 | 28/30/2 | 78 |
| 107200 | 48-14 | +34 | 26/30/4 | 68 |
| 107300 | 44-22 | +22 | 23/34/3 | 73 |
| 107400 | 40-22 | +18 | 20/35/5 | 64 |
| 107500 | 42-20 | +22 | 17/42/1 | 61 |
| 107600 | 43-25 | +18 | 20/38/2 | 67 |
| 107700 | 40-20 | +20 | 18/41/1 | 73 |
| 107800 | 48-22 | +26 | 22/37/1 | 83 |

Média do bloco: +23,1, estável no patamar de +23 a +28 das últimas ~8 horas. Sem nova melhor (segue 74-22 da 104500, há ~3300 partidas). Os gols sofridos ficaram entre 14 e 26, e os chutes entre 48 e 83. Média geral da v24: +13,6 em 216 avaliações. Vídeos da rede 106636 (Pichau, 1 CPU): 0-0, 0-0, 1-1, 1-1, 0-0; pela primeira vez houve chute e gol numa partida com saída da Argentina (a partida 4). Container sem erro. O Lenovo voltou às 8h16.
### v24 — avaliações 107900–109000 (ter 15/12, 10h18) — queda de patamar

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 107900 | 35-19 | +16 | 18/40/2 | 70 |
| 108000 | 29-18 | +11 | 13/45/2 | 54 |
| 108100 | 35-14 | +21 | 14/43/3 | 57 |
| 108200 | 26-14 | +12 | 11/45/4 | 48 |
| 108300 | 23-15 | +8 | 11/46/3 | 48 |
| 108400 | 28-23 | +5 | 12/41/7 | 63 |
| 108500 | 31-12 | +19 | 19/37/4 | 59 |
| 108600 | 31-23 | +8 | 11/46/3 | 66 |
| 108700 | 29-29 | 0 | 12/37/11 | 66 |
| 108800 | 33-21 | +12 | 14/43/3 | 52 |
| 108900 | 32-17 | +15 | 15/44/1 | 63 |
| 109000 | 39-29 | +10 | 12/44/4 | 70 |

Média do bloco: **+11,4**, contra +23 a +28 nas ~10 horas anteriores. Os gols feitos caíram de ~45 para ~31 por avaliação, os sofridos ficaram parecidos (12–29) e a posse caiu para 22–27%. A 108700 (29-29, 11 derrotas) foi a pior da fase. Não acionou nenhum critério (a média de 3 segue bem acima de +2; gols sofridos sem sequência acima de 30). Pode ser oscilação comum do treino (esquecimento parcial). Sem nova melhor (segue 74-22 da 104500, há ~4500 partidas). Média geral da v24: +13,4 em 228 avaliações. Container sem erro.
### v24 — avaliações 109100–110200 (ter 15/12, 12h20)

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 109100 | 36-22 | +14 | 16/42/2 | 57 |
| 109200 | 37-15 | +22 | 21/36/3 | 51 |
| 109300 | 45-29 | +16 | 16/42/2 | 67 |
| 109400 | 35-22 | +13 | 15/43/2 | 61 |
| 109500 | 32-18 | +14 | 18/38/4 | 63 |
| 109600 | 48-25 | +23 | 18/39/3 | 77 |
| 109700 | 46-33 | +13 | 15/43/2 | 62 |
| 109800 | 40-25 | +15 | 17/40/3 | 73 |
| 109900 | 32-24 | +8 | 13/42/5 | 57 |
| 110000 | 39-25 | +14 | 17/39/4 | 52 |
| 110100 | 41-22 | +19 | 17/39/4 | 73 |
| 110200 | 41-27 | +14 | 16/42/2 | 71 |

Média do bloco: +15,4, uma recuperação parcial depois dos +11,4 do bloco anterior, mas ainda abaixo do pico de +23 a +28. Os gols sofridos ficaram entre 15 e 33 (só a 109700 passou de 30). Sem nova melhor desde a 104500 (~5700 partidas). Média geral da v24: +13,5 em 240 avaliações. Chegou à partida 110000, ponto combinado para avaliar o próximo passo; opções levadas ao Max. Container sem erro.
### v24 — últimas avaliações (110300–111100)

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 110300 | 43-23 | +20 | 21/37/2 | 62 |
| 110400 | 38-30 | +8 | 12/44/4 | 68 |
| 110500 | 44-24 | +20 | 21/38/1 | 77 |
| 110600 | 34-24 | +10 | 13/41/6 | 64 |
| 110700 | 37-23 | +14 | 16/42/2 | 62 |
| 110800 | 26-16 | +10 | 11/48/1 | 58 |
| 110900 | 25-14 | +11 | 11/49/0 | 57 |
| 111000 | 41-25 | +16 | 19/37/4 | 70 |
| 111100 | 35-26 | +9 | 12/45/3 | 74 |

Média: +13,1. Resumo da v24 (partidas 86201–111169): 249 avaliações, média +13,5. Melhor: 74-22 (+52, 104500). O pico dos blocos foi de +23 a +28 (102700–107800); depois caiu para +11 a +15 e ficou sem recorde por ~6700 partidas.

## v25 — volta à rede 104500 e taxa de aprendizado pela metade (ter 15/12, ~13h50)

**Motivo:** depois do pico (blocos de +23 a +28), a v24 caiu para +11 a +15 e passou ~6700 partidas sem recorde. Isso indica que a rede "esqueceu" parte do que sabia. Max escolheu voltar para a melhor rede (74-22) e diminuir o ritmo de aprendizado pela metade, para ela mudar menos de uma vez.

**Mudança:** `run_dqn.py`: `TAXA_APRENDIZADO` 1e-5 → 5e-6 (o código força essa taxa ao carregar o checkpoint). As recompensas não mudaram (iguais às da v24). Pesos: o `rede.pt` foi remontado com os pesos da `rede_v24_104500.pt` em rede, alvo e EMA, e o otimizador do mesmo checkpoint. Contadores (partida 111169, decisão 25013025) e `melhor_aval` (74-22) mantidos, para o log seguir contínuo e a régua de "nova melhor" continuar 74-22.

**Procedimento:** backup `run_dqn_v24.py.bak`; rede atual salva como `rede_v24_final.pt` (partida 111169, md5 8c458172…). Conferido que os pesos de `rede.pt` são idênticos aos da 104500. O treino recomeçou na partida 111169, com "checkpoint carregado" e sem erro. MD5 run_dqn.py 6dea3ad8….

**Critério:** as avaliações logo depois da troca devem ficar perto do nível da 104500 (blocos de +23 a +28). Se em ~2000 partidas a média ficar abaixo de +15, a taxa menor não segurou; avaliar com o Max. A memória de replay recomeça vazia, então as primeiras avaliações podem oscilar.
### v25 — primeiras avaliações (111200–112800, ter 15/12, 16h31)

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 111200 | 44-13 | +31 | 28/31/1 | 61 |
| 111300 | 52-18 | +34 | 21/37/2 | 63 |
| 111400 | 33-13 | +20 | 20/40/0 | 48 |
| 111500 | 52-28 | +24 | 24/34/2 | 62 |
| 111600 | 38-16 | +22 | 24/32/4 | 58 |
| 111700 | 43-14 | +29 | 32/24/4 | 62 |
| 111800 | 37-12 | +25 | 26/33/1 | 56 |
| 111900 | 43-22 | +21 | 20/39/1 | 62 |
| 112000 | 45-13 | +32 | 21/39/0 | 61 |
| 112100 | 38-6 | +32 | 25/35/0 | 61 |
| 112200 | 42-17 | +25 | 24/32/4 | 65 |
| 112300 | 44-21 | +23 | 23/37/0 | 69 |
| 112400 | 37-16 | +21 | 23/34/3 | 64 |
| 112500 | 38-12 | +26 | 24/33/3 | 54 |
| 112600 | 63-24 | +39 | 32/27/1 | 84 |
| 112700 | 52-28 | +24 | 25/32/3 | 75 |
| 112800 | 47-23 | +24 | 23/32/2 | 67 |

Média das 17 avaliações: **+26,6**, todas em +20 ou mais. A v25 voltou ao nível do pico da v24 (+23 a +28) e passou bem do critério (+15). A defesa melhorou: gols sofridos de 6 a 28, média ~17, contra ~23 no fim da v24. A posse ficou em 29–40%. Sem nova melhor (74-22 segue; a 112600 com +39 foi a mais perto). Container sem erro. A linha de código da v25 segue sem commit (o run_dqn.py do Lenovo tem edições de outra pessoa; aguardando o Max).
### v25 — avaliações 112900–114000 (ter 15/12, 18h33)

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 112900 | 63-23 | +40 | 32/24/4 | 81 |
| 113000 | 45-18 | +27 | 28/31/1 | 63 |
| 113100 | 46-17 | +29 | 29/29/2 | 65 |
| 113200 | 49-8 | +41 | 29/30/1 | 76 |
| 113300 | 48-18 | +30 | 24/33/3 | 69 |
| 113400 | 55-24 | +31 | 29/27/4 | 79 |
| 113500 | 53-18 | +35 | 34/24/2 | 83 |
| 113600 | 57-19 | +38 | 27/31/2 | 82 |
| 113700 | 69-22 | +47 | 26/32/2 | 87 |
| 113800 | 59-24 | +35 | 23/35/2 | 77 |
| 113900 | 61-16 | +45 | 26/33/1 | 85 |
| 114000 | 48-21 | +27 | 26/33/1 | 69 |

Média do bloco: **+35,4**, o maior de todo o projeto (a v24 chegou a +28,3). Todas as avaliações ficaram em +27 ou mais. Gols feitos de 45 a 69, sofridos de 8 a 24 (a 113200 sofreu só 8). Sem nova melhor: 74-22 (+52) segue; a 113700 (+47) e a 113900 (+45) chegaram perto. A v25 (taxa 5e-6) está subindo de forma estável, sem as quedas da v24. Média da v25: +30,3 em 29 avaliações. Container sem erro.
### v25 — avaliações 114100–115200 (ter 15/12, 20h35) — NOVAS MELHORES: 75-18 e 82-19 (+63)

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| **114100** | **75-18** | **+57** | 42/17/1 | 94 |
| 114200 | 52-16 | +36 | 34/25/1 | 77 |
| 114300 | 73-19 | +54 | 35/20/5 | 95 |
| 114400 | 60-17 | +43 | 26/31/3 | 104 |
| 114500 | 69-27 | +42 | 28/31/1 | 101 |
| 114600 | 55-28 | +27 | 25/33/2 | 87 |
| 114700 | 70-28 | +42 | 26/32/2 | 107 |
| 114800 | 55-20 | +35 | 29/30/1 | 89 |
| **114900** | **82-19** | **+63** | **34/22/4** | 99 |
| 115000 | 62-22 | +40 | 28/31/1 | 92 |
| 115100 | 66-17 | +49 | 35/24/1 | 104 |
| 115200 | 67-25 | +42 | 36/19/5 | 105 |

Primeiros recordes da v25: 114100 (75-18, +57) e **114900 (82-19, +63)**. Só a última ficou guardada: `rede_v25_114900.pt` e `rede_melhor_v25.pt`. A 114100 foi sobrescrita no `rede_melhor.pt` antes da checagem. A 104500 da v24 continua em `rede_v24_104500.pt`. Média do bloco: **+44,2**, de novo o maior do projeto. Os chutes passaram de 100 por avaliação e os gols sofridos ficaram entre 16 e 28. Média da v25: +34,4 em 41 avaliações. Container sem erro. O Lenovo estava fora às 20h35 (commit pendente).
### v25 — avaliações 115300–116500 (ter 15/12, 22h37) — NOVA MELHOR 103-11 (+92)

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 115300 | 73-22 | +51 | 33/26/1 | 89 |
| 115400 | 69-14 | +55 | 32/27/1 | 87 |
| **115500** | **103-11** | **+92** | **41/19/0** | 121 |
| 115600 | 91-12 | +79 | 39/18/3 | 113 |
| 115700 | 99-19 | +80 | 35/24/1 | 123 |
| 115800 | 77-14 | +63 | 29/28/3 | 92 |
| 115900 | 71-8 | +63 | 32/28/0 | 94 |
| 116000 | 101-24 | +77 | 40/20/0 | 120 |
| 116100 | 57-14 | +43 | 33/27/0 | 85 |
| 116200 | 58-22 | +36 | 29/29/2 | 84 |
| 116300 | 51-19 | +32 | 29/29/2 | 69 |
| 116400 | 45-16 | +29 | 24/36/0 | 70 |
| 116500 | 61-20 | +41 | 37/23/0 | 83 |

**Nova melhor na partida 115500: 103-11 (+92)**, com 41 vitórias, 19 empates e 0 derrotas. Copiada como `rede_v25_115500.pt`, e `rede_melhor_v25.pt` foi atualizada (a 114900 continua em `rede_v25_114900.pt`). Média do bloco: **+57,0**. Entre 115500 e 116000 as avaliações ficaram em +63 a +92; depois o saldo voltou para +29 a +43 (116100–116500), ainda acima de todos os blocos anteriores a esta noite. A defesa segue muito forte (8 a 24 sofridos). Média da v25: +39,8 em 54 avaliações. Container sem erro.
### v25 — avaliações 116600–117700 (qua 16/12, 0h40)

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 116600 | 54-28 | +26 | 28/30/2 | 76 |
| 116700 | 56-22 | +34 | 30/28/2 | 97 |
| 116800 | 48-18 | +30 | 30/27/3 | 70 |
| 116900 | 65-20 | +45 | 30/29/1 | 85 |
| 117000 | 55-16 | +39 | 35/25/0 | 73 |
| 117100 | 54-22 | +32 | 31/28/1 | 107 |
| 117200 | 47-18 | +29 | 26/33/1 | 70 |
| 117300 | 59-16 | +43 | 32/28/0 | 75 |
| 117400 | 50-9 | +41 | 30/29/1 | 57 |
| 117500 | 42-15 | +27 | 28/30/2 | 65 |
| 117600 | 37-19 | +18 | 21/36/3 | 51 |
| 117700 | 45-12 | +33 | 32/27/1 | 61 |

Média do bloco: +33,1. É estável, mas abaixo do pico de 115500–116000 (+63 a +92). Só a 117600 ficou abaixo de +20. Gols sofridos entre 9 e 28. Sem nova melhor (103-11 segue). Média da v25: +38,6 em 66 avaliações. Container sem erro; o Lenovo estava fora à 0h40 (commit pendente).
### v25 — avaliações 117800–119000 (qua 16/12, 2h42)

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 117800 | 55-11 | +44 | 28/30/2 | 68 |
| 117900 | 68-26 | +42 | 28/29/3 | 92 |
| 118000 | 36-13 | +23 | 23/35/2 | 73 |
| 118100 | 45-11 | +34 | 29/31/0 | 73 |
| 118200 | 48-19 | +29 | 29/30/1 | 74 |
| 118300 | 67-23 | +44 | 32/24/4 | 89 |
| 118400 | 65-31 | +34 | 31/26/3 | 85 |
| 118500 | 49-22 | +27 | 28/29/3 | 74 |
| 118600 | 73-23 | +50 | 34/21/5 | 90 |
| 118700 | 46-15 | +31 | 24/35/1 | 74 |
| 118800 | 53-26 | +27 | 28/28/4 | 71 |
| 118900 | 58-19 | +39 | 27/33/0 | 78 |
| 119000 | 58-28 | +30 | 29/30/1 | 82 |

Média do bloco: +34,9, estável no patamar de ~+33 a +35 depois do pico. Todas as avaliações em +23 ou mais. Gols sofridos entre 11 e 31 (só a 118400 passou de 30). Sem nova melhor (103-11 segue). Média da v25: +38,0 em 79 avaliações. Container sem erro; o Lenovo estava fora às 2h42 (commit pendente).
### v25 — avaliações 119100–120200 (qua 16/12, 4h44)

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 119100 | 53-19 | +34 | 26/33/1 | 73 |
| 119200 | 53-16 | +37 | 32/27/1 | 65 |
| 119300 | 53-27 | +26 | 27/30/3 | 68 |
| 119400 | 47-21 | +26 | 25/34/1 | 66 |
| 119500 | 55-16 | +39 | 29/27/4 | 69 |
| 119600 | 45-24 | +21 | 21/37/2 | 53 |
| 119700 | 48-20 | +28 | 28/31/1 | 64 |
| 119800 | 43-16 | +27 | 24/34/2 | 57 |
| 119900 | 49-26 | +23 | 20/39/1 | 61 |
| 120000 | 46-21 | +25 | 28/29/3 | 64 |
| 120100 | 60-20 | +40 | 29/31/0 | 70 |
| 120200 | 61-15 | +46 | 32/26/2 | 83 |

Média do bloco: +31,0, levemente abaixo dos dois blocos anteriores (+33,1 e +34,9), mas com todas as avaliações em +21 ou mais e as duas últimas subindo (+40, +46). Gols sofridos entre 15 e 27. Sem nova melhor (103-11 segue, há ~4700 partidas). Média da v25: +37,1 em 91 avaliações. Container sem erro. O Lenovo está fora desde ~0h40 (commit pendente).
### v25 — avaliações 120300–121400 (qua 16/12, 6h45)

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 120300 | 60-14 | +46 | 32/28/0 | 74 |
| 120400 | 49-19 | +30 | 26/32/2 | 70 |
| 120500 | 56-21 | +35 | 22/35/3 | 63 |
| 120600 | 57-12 | +45 | 26/34/0 | 71 |
| 120700 | 47-23 | +24 | 25/33/2 | 56 |
| 120800 | 43-16 | +27 | 27/31/2 | 53 |
| 120900 | 48-20 | +28 | 28/32/0 | 73 |
| 121000 | 60-15 | +45 | 34/23/3 | 72 |
| 121100 | 59-22 | +37 | 30/26/4 | 71 |
| 121200 | 58-22 | +36 | 34/23/3 | 71 |
| 121300 | 49-14 | +35 | 31/29/0 | 73 |
| 121400 | 54-13 | +41 | 31/29/0 | 72 |

Média do bloco: +35,8, ligeiramente acima do bloco anterior (+31,0). Todas as avaliações em +24 ou mais. Gols sofridos entre 12 e 23, sem nenhuma acima de 30. Sem nova melhor (103-11 segue, há ~6000 partidas). Média da v25: +36,9 em 103 avaliações. Container sem erro. O Lenovo segue fora desde ~0h40 (commit pendente).
### v25 — avaliações 121500–122700 (qua 16/12, 8h46) — defesa piorando

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 121500 | 43-15 | +28 | 25/33/2 | 58 |
| 121600 | 55-20 | +35 | 28/30/2 | 77 |
| 121700 | 51-24 | +27 | 23/36/1 | 72 |
| 121800 | 49-11 | +38 | 27/32/1 | 73 |
| 121900 | 67-23 | +44 | 31/26/3 | 85 |
| 122000 | 47-20 | +27 | 25/31/4 | 63 |
| 122100 | 43-35 | +8 | 17/34/9 | 66 |
| 122200 | 48-23 | +25 | 26/32/2 | 66 |
| 122300 | 60-30 | +30 | 26/32/2 | 68 |
| 122400 | 47-18 | +29 | 27/30/3 | 56 |
| 122500 | 46-23 | +23 | 26/31/3 | 63 |
| 122600 | 53-36 | +17 | 21/35/4 | 69 |
| 122700 | 50-31 | +19 | 24/31/5 | 58 |

Média do bloco: +26,9, abaixo dos anteriores (+31 a +36). A partir da 122100 os gols sofridos subiram (35, 30, 36, 31): **a 122600 e a 122700 passaram de 30 em sequência**, o que aciona o critério de alerta. As 3 últimas tiveram média +19,7, logo abaixo da linha de +20. A posse caiu para 23–24%. Sem nova melhor (103-11 segue, há ~7200 partidas). Média da v25: +35,8 em 116 avaliações. Situação levada ao Max (opções: esperar, voltar à rede da 115500, loss_out_attack_only). Container sem erro; o Lenovo segue fora (commit pendente).
### v25 — avaliações 122800–123900 (qua 16/12, 10h48) — queda lenta confirmada

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 122800 | 44-18 | +26 | 25/35/0 | 55 |
| 122900 | 42-20 | +22 | 23/33/4 | 61 |
| 123000 | 39-26 | +13 | 20/33/7 | 55 |
| 123100 | 42-14 | +28 | 28/31/1 | 70 |
| 123200 | 44-17 | +27 | 29/28/3 | 56 |
| 123300 | 45-21 | +24 | 25/34/1 | 58 |
| 123400 | 44-23 | +21 | 21/39/0 | 68 |
| 123500 | 42-23 | +19 | 23/32/5 | 49 |
| 123600 | 40-25 | +15 | 19/37/4 | 56 |
| 123700 | 65-34 | +31 | 25/35/0 | 78 |
| 123800 | 56-20 | +36 | 28/31/1 | 75 |
| 123900 | 33-10 | +23 | 24/35/1 | 51 |

Média do bloco: +23,8. É o terceiro bloco seguido em queda: +35,8, depois +26,9 e agora +23,8. A defesa voltou ao normal (10–26 sofridos, só a 123700 com 34), mas o ataque caiu (~44 gols por avaliação, contra 50–60 antes). A posse está em 23–28%. Sem nova melhor (103-11 segue, há ~8400 partidas). Média da v25: +34,7 em 128 avaliações. A queda se confirmou de forma lenta; recomendação ao Max: voltar à rede da 115500 mantendo a taxa 5e-6. Container sem erro.
### v25 — avaliações 124000–125100 (qua 16/12, 12h50)

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 124000 | 57-27 | +30 | 27/32/1 | 86 |
| 124100 | 47-25 | +22 | 23/36/1 | 55 |
| 124200 | 51-28 | +23 | 25/33/2 | 63 |
| 124300 | 47-21 | +26 | 20/40/0 | 74 |
| 124400 | 36-13 | +23 | 24/34/2 | 58 |
| 124500 | 32-19 | +13 | 15/43/2 | 49 |
| 124600 | 39-14 | +25 | 27/30/3 | 52 |
| 124700 | 32-15 | +17 | 20/36/4 | 54 |
| 124800 | 40-22 | +18 | 21/36/3 | 62 |
| 124900 | 48-34 | +14 | 17/40/3 | 62 |
| 125000 | 51-19 | +32 | 25/35/0 | 82 |
| 125100 | 44-18 | +26 | 22/35/3 | 63 |

Média do bloco: +22,4, o quarto bloco seguido em queda (+35,8 → +26,9 → +23,8 → +22,4), ainda que mais devagar. O ataque segue mais fraco (32–57 gols). Gols sofridos entre 13 e 34 (só a 124900 passou de 30). Sem nova melhor (103-11 segue, há ~9700 partidas). Média da v25: +33,6 em 140 avaliações. Aguardando a resposta do Max sobre voltar à rede da 115500 (v26). Container sem erro.
### v25 — avaliações 125200–126400 (qua 16/12, 14h52) — queda parou

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 125200 | 40-17 | +23 | 24/33/3 | 57 |
| 125300 | 35-11 | +24 | 26/32/2 | 56 |
| 125400 | 45-23 | +22 | 23/36/1 | 52 |
| 125500 | 44-24 | +20 | 21/36/3 | 57 |
| 125600 | 41-10 | +31 | 22/38/0 | 69 |
| 125700 | 48-21 | +27 | 26/31/3 | 78 |
| 125800 | 48-17 | +31 | 28/30/2 | 66 |
| 125900 | 42-21 | +21 | 24/33/3 | 62 |
| 126000 | 50-26 | +24 | 24/36/0 | 60 |
| 126100 | 44-23 | +21 | 26/29/5 | 55 |
| 126200 | 53-21 | +32 | 29/28/3 | 62 |
| 126300 | 46-22 | +24 | 23/33/4 | 62 |
| 126400 | 43-15 | +28 | 20/39/1 | 72 |

Média do bloco: +25,2, um pouco acima do anterior (+22,4). A queda parou e o treino estabilizou em +20 a +32, com todas as avaliações em +20 ou mais. Gols sofridos entre 10 e 26, sem nenhuma acima de 30. Sem nova melhor (103-11 segue, há ~11000 partidas). Média da v25: +32,9 em 153 avaliações. O Max ainda não respondeu sobre voltar à rede da 115500. Container sem erro.
### v25 — avaliações 126500–127600 (qua 16/12, 16h54)

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 126500 | 43-23 | +20 | 24/32/4 | 57 |
| 126600 | 47-26 | +21 | 22/36/2 | 74 |
| 126700 | 45-20 | +25 | 25/34/1 | 57 |
| 126800 | 50-23 | +27 | 28/31/1 | 61 |
| 126900 | 49-24 | +25 | 23/36/1 | 61 |
| 127000 | 42-15 | +27 | 22/38/0 | 49 |
| 127100 | 50-20 | +30 | 28/31/1 | 67 |
| 127200 | 37-20 | +17 | 21/35/4 | 53 |
| 127300 | 43-22 | +21 | 24/33/3 | 69 |
| 127400 | 39-22 | +17 | 19/39/2 | 67 |
| 127500 | 42-20 | +22 | 23/32/5 | 49 |
| 127600 | 36-22 | +14 | 18/38/4 | 64 |

Média do bloco: +22,2, de novo um pouco abaixo (+25,2 no anterior). As 3 últimas deram média +17,7, abaixo da linha de +20. Os gols feitos caem aos poucos (36–50) e os sofridos estão estáveis (15–26). Sem nova melhor (103-11 segue, há ~12100 partidas). Média da v25: +32,1 em 165 avaliações. Recomendação mantida: voltar à rede da 115500 (v26), aguardando o Max. Container sem erro.
### v25 — última avaliação

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 127700 | 48-24 | +24 | 26/32/2 | 57 |

Resumo da v25 (partidas 111169–127777): 166 avaliações, média +32,0. Subiu de +26 para um pico de +63 a +92 (115500–116000; melhor 103-11, +92). Depois perdeu desempenho devagar por ~11000 partidas, até +22 a +25.

## v26 — volta à rede 115500 e taxa de aprendizado pela metade de novo (qua 16/12, ~17h10)

**Motivo:** com a taxa 5e-6, a v25 subiu até +92 e depois "esqueceu" devagar até +22. A taxa menor diminuiu as quedas, mas não acabou com elas. Max aprovou voltar para a melhor rede (103-11) e reduzir de novo o ritmo de aprendizado, para ela segurar mais tempo o que aprendeu.

**Mudança:** `run_dqn.py`: `TAXA_APRENDIZADO` 5e-6 → 2,5e-6. As recompensas não mudaram (iguais às da v24/v25). Pesos: o `rede.pt` foi remontado com os pesos da `rede_v25_115500.pt` em rede, alvo e EMA, e o otimizador do mesmo checkpoint. Contadores (partida 127777, decisão 28749825) e `melhor_aval` (103-11) mantidos.

**Procedimento:** backup `run_dqn_v25.py.bak`; rede atual salva como `rede_v25_final.pt` (partida 127777, md5 72cf8291…). Conferido que os pesos de `rede.pt` são idênticos aos da 115500. O treino recomeçou na partida 127777, com "checkpoint carregado" e sem erro. MD5 run_dqn.py (Pichau) a1aa6b74….

**Critério:** em ~2000 partidas (até ~129800), a média deve ficar perto do nível da 115500 (blocos de +60 ou mais). Se ficar abaixo de +40, a taxa menor não ajudou; reavaliar com o Max. A memória de replay recomeça vazia, então as primeiras avaliações podem oscilar.
### v26 — avaliações 127800–131200 (qua 16/12, até ~22h50)

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 127800 | 90-18 | +72 | 31/28/1 | 108 |
| 127900 | 52-17 | +35 | 23/37/0 | 77 |
| 128000 | 57-18 | +39 | 28/29/3 | 79 |
| 128100 | 75-10 | +65 | 31/28/1 | 90 |
| 128200 | 95-16 | +79 | 29/30/1 | 124 |
| 128300 | 80-23 | +57 | 29/30/1 | 105 |
| 128400 | 71-19 | +52 | 33/25/2 | 89 |
| 128500 | 80-12 | +68 | 30/30/0 | 102 |
| 128600 | 74-20 | +54 | 33/26/1 | 88 |
| 128700 | 50-17 | +33 | 29/29/2 | 73 |
| 128800 | 43-16 | +27 | 25/35/0 | 67 |
| 128900 | 47-19 | +28 | 24/34/2 | 72 |
| 129000 | 53-32 | +21 | 22/35/3 | 75 |
| 129100 | 54-23 | +31 | 27/33/0 | 88 |
| 129200 | 62-28 | +34 | 33/23/4 | 72 |
| 129300 | 67-29 | +38 | 35/22/3 | 92 |
| 129400 | 51-26 | +25 | 24/35/1 | 61 |
| 129500 | 55-25 | +30 | 26/33/1 | 84 |
| 129600 | 55-17 | +38 | 31/24/5 | 68 |
| 129700 | 46-17 | +29 | 27/32/1 | 60 |
| 129800 | 55-29 | +26 | 29/25/6 | 77 |
| 129900 | 59-16 | +43 | 34/25/1 | 72 |
| 130000 | 50-20 | +30 | 28/31/1 | 80 |
| 130100 | 44-12 | +32 | 29/30/1 | 68 |
| 130200 | 42-20 | +22 | 23/34/3 | 50 |
| 130300 | 51-11 | +40 | 33/27/0 | 80 |
| 130400 | 49-15 | +34 | 33/27/0 | 88 |
| 130500 | 51-17 | +34 | 28/32/0 | 67 |
| 130600 | 53-24 | +29 | 29/28/3 | 70 |
| 130700 | 72-17 | +55 | 39/21/0 | 85 |
| 130800 | 62-21 | +41 | 31/26/3 | 80 |
| 130900 | 44-24 | +20 | 22/36/2 | 56 |
| 131000 | 55-24 | +31 | 28/28/4 | 65 |
| 131100 | 46-13 | +33 | 32/26/2 | 76 |
| 131200 | 48-25 | +23 | 20/37/3 | 71 |

Por trecho: 127800–128600 deu **+57,9** (logo depois da volta à 103-11); 128700–129800 deu **+30,0**; 129900–131200 deu **+33,4**. Na janela do critério (127800–129800, 21 avaliações) a média foi +42,0, acima da linha de +40, mas puxada pelas primeiras avaliações. A rede começou perto do nível da 115500 e em ~900 partidas caiu para ~+30, onde ficou. **A taxa menor (2,5e-6) não impediu a queda; só a deixou mais estável no patamar.** É o mesmo padrão da v25 (pico e depois esquecimento), só que mais rápido. Isso sugere que a causa não é só a taxa de aprendizado. Sem nova melhor (103-11 segue). Média da v26: +38,5 em 35 avaliações. Container sem erro. Situação levada ao Max.
### Medição: redes em começos de partida novos (qua 16/12, ~23h)

**Pergunta:** os recordes (103-11, 82-19, 74-22) são força real ou sorte de ter acertado justamente os 60 começos fixos da avaliação? A dúvida surgiu porque, depois de voltar para a 103-11 (v26), as avaliações caíram de ~+60 para ~+30 em ~900 partidas.

**Método:** em um container separado (`--cpus 1`, sem mexer no treino), cada rede jogou 120 partidas novas: as 2 saídas × noops 31–60 e 61–90. A avaliação de sempre usa noops 1–30. Epsilon 0, mesma função de jogo do `avaliar_fixo`. Controle: a 103-11 também jogou nos 60 começos de sempre.

| rede | 60 de sempre | novos 31–60 | novos 61–90 | média nos novos (por 60) |
|---|---|---|---|---|
| 103-11 (115500, v25) | 106-15 (+91) | 68-16 (+52) | 59-18 (+41) | **+46,5** |
| 82-19 (114900, v25) | — | 65-15 (+50) | 52-13 (+39) | **+44,5** |
| 74-22 (104500, v24) | — | 52-23 (+29) | 33-21 (+12) | **+20,5** |
| atual (EMA, partida 131275, v26) | — | 43-21 (+22) | 50-31 (+19) | **+20,5** |

**Conclusões:**
1. O controle reproduz o recorde (+91 contra +92), então a avaliação é praticamente determinística.
2. Os recordes são **metade força real, metade sorte de seleção**: a 103-11 faz +92 nos 60 de sempre, mas **+46** em começos novos. O mesmo vale para a 82-19 (+63 → +45) e a 74-22 (+52 → +20).
3. Mesmo assim, a 103-11 e a 82-19 são **de verdade ~2× mais fortes** que a rede atual (+46 contra +20 em começos novos). Ou seja, o treino de fato piora a rede depois de voltar para a melhor; não é só ilusão da avaliação.
4. A rede atual também cai nos começos novos (~+30 nos de sempre contra ~+20 nos novos).

**Implicações:** (a) a "nota da melhor" está inflada pela seleção entre centenas de avaliações. Uma avaliação com mais começos (ex.: 120 ou 180) daria uma régua mais honesta, ao custo de 2–3× mais tempo por avaliação. (b) A melhor rede real hoje é a 103-11 (~+46 por 60 jogos em começos nunca vistos). (c) Algo no treino degrada redes boas mesmo com taxa 2,5e-6; investigar.

Cópia da rede atual usada na medição: `runs/dqn/rede_med_atual.pt` (partida ~131275). Duração: 16,6 min.
### Medições de qui 17/12 (~13h)

**A v26 decolou.** Depois da queda inicial para ~+30, a partir de ~134800 o treino subiu sem parar. Novas melhores: 136900 (134-12), 138400, 138500 (147-14) e **139700 (147-13, +134, 50V/10E/0D)**. Cópias: `rede_v26_139700.pt` e `rede_melhor_v26.pt` (md5 7ed4f902…). As intermediárias foram sobrescritas entre checagens. Avaliações 138900–139700: +104 a +134. A queda depois da volta para a 103-11 era temporária: com a taxa 2,5e-6 o treino se recuperou e passou muito o nível anterior. A conclusão de qua 16/12 ("a taxa menor não ajudou") foi precipitada. `rede_oficial.pt` = cópia da 103-11 (115500), feita antes de ver a subida; a oficial de fato passa a ser a 139700.

Q e perda média por 1000 partidas: Q subiu de ~1 (128000–133000) para 2,1 (135000), 3,0 (137000) e 4,1 (138000); a perda acompanhou, de 0,33 para 0,59.

**Começos novos (noops 31–90, 120 partidas, por 60 jogos):**

| rede | 60 de sempre | novos 31–60 | novos 61–90 | média nos novos |
|---|---|---|---|---|
| 139700 (melhor v26) | 147-13 (+134) | 142-14 (+128) | 107-22 (+85) | **+106,5** |
| atual EMA (139724) | — | 148-15 (+133) | 122-15 (+107) | **+120** |

Ao contrário da 103-11 (que caía de +92 para +46), a força da v26 é quase toda real.

**Nível 5 (Argentina, estados `lvl5/argentina` copiados do Lenovo para `runs/estados_lvl5`):** o DQN sempre treinou no **nível 1** (ISSEnv sem `opponents` usa os estados de nível 1). A rede 139700 contra a Argentina no nível 5:

| começos | gols | V/E/D |
|---|---|---|
| 60 de sempre (noops 1–30) | **0-57** | 0/19/41 |
| novos (noops 31–60) | **0-75** | 0/18/42 |

Nenhum gol em 120 partidas, 132 sofridos, 0 vitórias. A rede está especializada na CPU do nível 1; no nível 5 ela não consegue nem finalizar. Resultados em `runs/dqn/medicao_novos_20261217.json` e `runs/dqn/medicao_lvl5_20261217.json`.
### v26 — últimas avaliações e resumo

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 139800 | 138-16 | +122 | 48/11/1 | 150 |
| 139900 | 132-12 | +120 | 49/11/0 | 159 |

Resumo da v26 (partidas 127777–139921, nível 1): caiu de +58 para ~+30 nas primeiras ~1000 partidas, ficou nesse patamar até ~134000 e depois subiu até +104 a +134. Melhor: **147-13 (+134, 139700)**, que faz +106 em começos novos e 0-132 no nível 5.

## v27 — CPU no nível 5 (qui 17/12, ~13h25)

**Motivo:** a medição mostrou que o DQN sempre treinou contra a CPU no **nível 1**. A melhor rede (147-13 no nível 1) fez **0-132 em 120 partidas no nível 5**. Max decidiu ir direto para o nível 5, sem subida gradual ("ele aprenderá se chutar o suficiente para o gol").

**Mudança:** `run_dqn.py`: novas constantes `ADVERSARIOS = ("argentina",)` e `NIVEL = 5`, passadas ao ISSEnv (`opponents=ADVERSARIOS, level=NIVEL`) no treino e na avaliação. Os estados de nível 5 da Argentina (`lvl5/argentina/bra_kickoff.state`, `arg_kickoff.state`, copiados do Lenovo) foram para `app/rl/games/iss_deluxe/states/lvl5/argentina/` no Pichau, dentro da imagem. Recompensas e taxa (2,5e-6) iguais às da v26.

**Checkpoint:** o treino continua da rede atual (partida 139921, pesos inalterados). `melhor_aval` foi zerado (None), porque a régua da "nova melhor" recomeça no nível 5: a primeira avaliação vira a melhor e `rede_melhor.pt` passa a ser do nível 5.

**Procedimento:** backup `snesrl/run_dqn_v26.py.bak`; rede salva como `rede_v26_final.pt` (139921, md5 17450b20…) e `rede_melhor_v26_fim.pt` (= 139700, md5 7ed4f902…; também em `rede_v26_139700.pt`). Teste: 1 partida aleatória no nível 5, informando nível 5 e adversário argentina, sem erro. O treino recomeçou com "checkpoint carregado"; as primeiras partidas de treino já são no nível 5 (ex.: 0-3, 0-1). MD5 run_dqn.py (Pichau) 6909ac29….

**O que esperar:** queda forte no começo (a rede nem finaliza no nível 5). Acompanhar se volta a chutar e marcar. Critério inicial: em ~3000 partidas, a média das avaliações deve sair do negativo. Se o saldo ficar parado em torno de -60 por 60 jogos, avaliar com o Max (opções: subida gradual de nível, taxa maior).

**Lenovo/repo:** a mudança no run_dqn.py foi aplicada ao arquivo do repo (que tem também o --minutos). Os estados lvl5 não estão no git (não versionados no repo).
### v27 — primeiras avaliações no nível 5 (qui 17/12, 13h38)

| partida | gols | saldo | V/E/D | chutes |
|---|---|---|---|---|
| 140000 | 0-69 | -69 | 0/23/37 | 0 |
| 140100 | 0-52 | -52 | 0/27/33 | 0 |

Como esperado: nenhum chute, posse de ~15% e 80 partidas de treino somando 0-91. As duas viraram "nova melhor" só porque a régua foi zerada. Container sem erro.
### v27 — avaliações 140200–141200 (qui 17/12, 15h39)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 140200 | 0-45 | 0/30/30 | 0 | 15,6% |
| 140300 | 0-53 | 0/26/34 | 0 | 16,2% |
| 140400 | 0-63 | 0/18/42 | 0 | 15,2% |
| 140500 | 0-50 | 0/22/38 | 1 | 13,4% |
| 140600 | 0-48 | 0/29/31 | 4 | 14,1% |
| 140700 | 0-44 | 0/27/33 | 4 | 13,9% |
| 140800 | 0-50 | 0/22/38 | 6 | 14,3% |
| 140900 | 0-57 | 0/24/36 | 2 | 13,8% |
| 141000 | 0-25 | 0/39/21 | 4 | 12,9% |
| 141100 | 0-33 | 0/36/24 | 2 | 12,7% |
| 141200 | 0-56 | 0/20/40 | 2 | 10,8% |

Ainda sem gols no nível 5 (~1300 partidas). Os chutes apareceram a partir da 140500 (1–6 por avaliação). Os gols sofridos oscilam de 25 a 63, sem tendência clara. A posse caiu de ~16% para ~11%. Partidas de treino (últimas 200): 0-156, 7 chutes. Container sem erro.
### v27 — avaliações 141300–142500 e critério (qui 17/12, 17h42)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 141300 | 0-53 | 0/23/37 | 5 | 13,4% |
| 141400 | 0-53 | 0/21/39 | 2 | 12,5% |
| 141500 | 0-47 | 0/24/36 | 9 | 14,0% |
| 141600 | 0-42 | 0/25/35 | 5 | 14,2% |
| 141700 | 0-67 | 0/18/42 | 6 | 13,5% |
| 141800 | 0-47 | 0/31/29 | 3 | 12,5% |
| 141900 | 0-41 | 0/27/33 | 4 | 14,8% |
| 142000 | 0-41 | 0/26/34 | 7 | 12,1% |
| 142100 | 0-47 | 0/24/36 | 3 | 13,1% |
| 142200 | 0-55 | 0/18/42 | 9 | 15,8% |
| 142300 | 0-48 | 0/21/39 | 15 | 15,0% |
| 142400 | 0-43 | 0/28/32 | 9 | 11,1% |
| 142500 | 0-53 | 0/21/39 | 14 | 14,4% |

~2600 partidas no nível 5 e ainda 0 gols nas avaliações. Os chutes sobem de forma clara (de 0–6 para 9–15 nas últimas). Os gols sofridos caíram pouco: média ~51 até a 141300 e ~48 entre 141400 e 142500. Posse estável em 11–16%. Treino (últimas 500 partidas): 1-370, 66 chutes; primeiro gol de treino no nível 5 na partida 142143 (1-2). Container sem erro.

**Critério (~143000):** não vai ser atingido; a média segue perto de -48. Levado ao Max: esperar mais (os chutes estão subindo), subida gradual de nível, ou taxa maior. Nada aplicado.
**Decisão (qui 17/12, 18h17):** o Max deixou a escolha comigo ("faça o que for melhor"). Escolhi esperar, sem mudar nada, porque os chutes subindo são o primeiro sinal de aprendizado no nível 5. Novo critério: se até ~145000 não sair gol nas avaliações, passar para a subida gradual de nível (2 → 3 → 5), avisando o Max antes de aplicar.
### v27 — avaliações 142600–143800 (qui 17/12, 19h45)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 142600 | 0-41 | 0/29/31 | 11 | 11,2% |
| 142700 | 0-46 | 0/25/35 | 19 | 14,5% |
| 142800 | 0-42 | 0/26/34 | 9 | 14,7% |
| 142900 | 0-36 | 0/30/30 | 14 | 13,1% |
| 143000 | 0-51 | 0/22/38 | 19 | 14,1% |
| 143100 | 0-43 | 0/27/33 | 16 | 13,3% |
| 143200 | 0-49 | 0/21/39 | 17 | 12,6% |
| 143300 | 0-59 | 0/20/40 | 21 | 14,5% |
| 143400 | 0-49 | 0/22/38 | 20 | 14,6% |
| 143500 | 0-36 | 0/28/32 | 23 | 14,7% |
| 143600 | 0-31 | 0/33/27 | 16 | 12,5% |
| 143700 | 0-50 | 0/20/40 | 19 | 15,0% |
| 143800 | 0-48 | 0/26/34 | 17 | 15,7% |

Ainda 0 gols nas avaliações. Os chutes seguem subindo: média ~17 por avaliação (antes ~5–9). Gols sofridos médios ~45 (antes ~48). Posse 11–16%. Treino (últimas 500 partidas): 0-393, 90 chutes. Container sem erro. Vídeos de 5 partidas (rede 142973): 0x0, 0x2, 0x1, 0x2, 0x0. Segue a decisão de esperar até ~145000.
### v27 — avaliações 143900–145000 e critério de 145000 (qui 17/12, 21h47)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 143900 | 0-43 | 0/27/33 | 12 | 14,2% |
| 144000 | 0-43 | 0/30/30 | 18 | 14,4% |
| 144100 | 0-46 | 0/24/36 | 27 | 15,6% |
| 144200 | 0-50 | 0/24/36 | 28 | 15,0% |
| 144300 | 0-38 | 0/29/31 | 14 | 14,0% |
| 144400 | 0-39 | 0/32/28 | 25 | 12,8% |
| 144500 | 0-37 | 0/27/33 | 23 | 13,0% |
| 144600 | 0-45 | 0/24/36 | 21 | 13,2% |
| 144700 | 0-41 | 0/31/29 | 23 | 13,9% |
| 144800 | 0-44 | 0/29/31 | 17 | 14,0% |
| 144900 | 0-33 | 0/33/27 | 10 | 17,3% |
| 145000 | 0-32 | 0/33/27 | 20 | 14,0% |

~5000 partidas no nível 5: 0 gols nas avaliações. Defesa melhorando de forma contínua (sofridos médios por bloco: ~51 → ~48 → ~45 → ~41). Chutes ~20 por avaliação, mas nenhum vira gol (o goleiro do nível 5 defende tudo). Treino (últimas 500): 0-373, 95 chutes. Container sem erro.

**Critério de 145000 atingido (sem gol).** Pelo combinado, proposta ao Max antes de aplicar: subida gradual (nível 3 com Argentina, estados lvl3/argentina já existem no Lenovo; subir para 4 e 5 quando a média ficar positiva). Alternativa anotada: os estados `ataque/lvl5` (posições de ataque perto/longe do gol no nível 5) poderiam treinar a finalização direto no nível 5, mas exigem mudança no código. Treino segue no nível 5 até a resposta.
**Decisão do Max (qui 17/12, 22h08):** não baixar o nível; continuar esperando no nível 5. O que ele quer ver subir: chutes e posse de bola. Avaliação 145100: 0-31, 22 chutes, posse 14,0%. Vídeos (rede 145189): 0x1, 0x1, 0x0, 0x1, 0x0.
### v27 — avaliações 145200–146200 (qui 17/12, 23h48)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 145200 | 0-45 | 0/26/34 | 26 | 13,5% |
| 145300 | 0-42 | 0/27/33 | 18 | 14,0% |
| 145400 | 0-51 | 0/17/43 | 26 | 11,8% |
| 145500 | 0-40 | 0/27/33 | 20 | 14,6% |
| 145600 | 0-54 | 0/23/37 | 17 | 13,5% |
| 145700 | 0-36 | 0/32/28 | 19 | 11,7% |
| 145800 | 0-43 | 0/29/31 | 24 | 11,8% |
| 145900 | 0-54 | 0/18/42 | 31 | 13,6% |
| 146000 | 0-44 | 0/24/36 | 21 | 12,6% |
| 146100 | 0-46 | 0/24/36 | 27 | 13,9% |
| 146200 | 0-35 | 0/32/28 | 24 | 13,0% |

Chutes continuam subindo: média ~23 por avaliação (antes ~20; recorde 31 na 145900). Posse parada: média ~13% (antes ~14%). Gols sofridos médios ~44 (bloco anterior ~41). Ainda 0 gols. Treino (últimas 500): 0-323, 112 chutes, posse média 11,7%. Container sem erro. Segue no nível 5, sem mudanças (decisão do Max).
### v27 — avaliações 146300–147400 (sex 18/12, 1h50)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 146300 | 0-52 | 0/20/40 | 34 | 12,2% |
| 146400 | 0-36 | 0/30/30 | 22 | 11,9% |
| 146500 | 0-45 | 0/23/37 | 28 | 12,2% |
| 146600 | 0-39 | 0/26/34 | 28 | 11,4% |
| 146700 | 0-38 | 0/28/32 | 21 | 13,1% |
| 146800 | 0-54 | 0/17/43 | 36 | 14,1% |
| 146900 | 0-39 | 0/27/33 | 25 | 14,2% |
| 147000 | 0-45 | 0/24/36 | 26 | 13,8% |
| 147100 | 0-35 | 0/33/27 | 21 | 13,0% |
| 147200 | 0-51 | 0/24/36 | 31 | 12,8% |
| 147300 | 0-44 | 0/26/34 | 28 | 13,9% |
| 147400 | 0-46 | 0/25/35 | 19 | 13,9% |

Chutes seguem subindo: média ~27 por avaliação (antes ~23; recorde 36 na 146800). Posse parada: média ~13%. Gols sofridos médios ~44 (igual ao bloco anterior). Ainda 0 gols. Treino (últimas 500): 0-367, 128 chutes, posse média 12,3%. Container sem erro. Segue no nível 5, sem mudanças.
### v27 — avaliações 147500–148700 (sex 18/12, 3h52)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 147500 | 0-35 | 0/29/31 | 31 | 15,0% |
| 147600 | 0-33 | 0/32/28 | 16 | 14,4% |
| 147700 | 0-41 | 0/26/34 | 23 | 13,6% |
| 147800 | **1-40** | 0/29/31 | 27 | 14,8% |
| 147900 | 0-39 | 0/26/34 | 21 | 16,2% |
| 148000 | 0-36 | 0/30/30 | 20 | 13,6% |
| 148100 | 0-43 | 0/26/34 | 26 | 13,0% |
| 148200 | 0-42 | 0/25/35 | 21 | 14,0% |
| 148300 | 0-38 | 0/32/28 | 19 | 12,0% |
| 148400 | 0-50 | 0/26/34 | 30 | 13,3% |
| 148500 | 0-26 | 0/38/22 | 17 | 13,7% |
| 148600 | 0-47 | 0/23/37 | 27 | 14,1% |
| 148700 | 0-32 | 0/31/29 | 17 | 15,3% |

**Primeiro gol numa avaliação do nível 5** (147800, 1-40; não virou "nova melhor" porque o saldo -39 é pior que o 0-25). Posse subiu um pouco: média ~14,1% (antes ~13%), com 16,2% na 147900. Chutes caíram um pouco: média ~23 (antes ~27). Gols sofridos caíram: média ~39 (antes ~44). Treino (últimas 500): 2-354, 95 chutes, posse média 12,7%. Container sem erro. Segue no nível 5, sem mudanças.
### v27 — avaliações 148800–149900 (sex 18/12, 5h54)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 148800 | 0-48 | 0/23/37 | 19 | 14,1% |
| 148900 | 0-39 | 0/31/29 | 18 | 14,1% |
| 149000 | 0-44 | 0/23/37 | 22 | 14,3% |
| 149100 | 0-44 | 0/25/35 | 18 | 14,6% |
| 149200 | 0-36 | 0/33/27 | 17 | 11,9% |
| 149300 | 0-40 | 0/25/35 | 23 | 12,9% |
| 149400 | 0-33 | 0/33/27 | 18 | 12,8% |
| 149500 | **1-38** | 0/29/31 | 20 | 14,6% |
| 149600 | 0-37 | 0/27/33 | 15 | 13,7% |
| 149700 | **1-43** | 0/25/35 | 28 | 14,7% |
| 149800 | 0-40 | 0/23/37 | 20 | 13,8% |
| 149900 | 0-29 | 0/36/24 | 12 | 14,1% |

Mais dois gols em avaliações (149500 e 149700; agora 3 no nível 5). Posse estável: média ~13,8% (antes ~14,1%). Chutes caíram de novo: média ~19 (antes ~23, pico ~27). Gols sofridos estáveis: média ~39. Treino (últimas 500): 0-343, 114 chutes, posse média 13,1% (antes 12,7%). Container sem erro. Segue no nível 5, sem mudanças.
### v27 — avaliações 150000–151100 (sex 18/12, 7h56)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 150000 | 0-39 | 0/29/31 | 19 | 12,7% |
| 150100 | 0-43 | 0/24/36 | 18 | 13,1% |
| 150200 | 0-38 | 0/28/32 | 20 | 12,0% |
| 150300 | 0-37 | 0/29/31 | 25 | 13,1% |
| 150400 | 0-31 | 0/38/22 | 19 | 13,4% |
| 150500 | 0-20 | 0/43/17 | 18 | 11,8% |
| 150600 | 0-35 | 0/27/33 | 27 | 14,4% |
| 150700 | 0-43 | 0/24/36 | 27 | 11,4% |
| 150800 | 0-41 | 0/27/33 | 29 | 14,0% |
| 150900 | 0-35 | 0/30/30 | 36 | 12,5% |
| 151000 | 0-32 | 0/33/27 | 27 | 12,9% |
| 151100 | 0-35 | 0/30/30 | 26 | 13,7% |

Nova melhor no nível 5: 150500 (0-20, 43 empates) — saldo negativo, então não copiei como rede_v27_*. Chutes voltaram a subir: média ~24 (antes ~19), 26–36 nas últimas seis. Posse parada: média ~12,9% (antes ~13,8%). Gols sofridos caíram: média ~36 (antes ~39). Sem gol neste bloco. Treino (últimas 500): 2-329, 150 chutes (recorde), posse média 12,3%. Container sem erro. Segue no nível 5, sem mudanças.
### v27 — avaliações 151200–152400 (sex 18/12, 9h58)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 151200 | 0-39 | 0/26/34 | 31 | 14,2% |
| 151300 | 0-41 | 0/25/35 | 29 | 13,8% |
| 151400 | 0-36 | 0/28/32 | 26 | 13,6% |
| 151500 | 0-40 | 0/22/38 | 31 | 14,9% |
| 151600 | 0-37 | 0/31/29 | 29 | 14,7% |
| 151700 | 0-40 | 0/30/30 | 29 | 14,5% |
| 151800 | 0-35 | 0/27/33 | 31 | 14,1% |
| 151900 | 0-39 | 0/28/32 | 30 | 15,1% |
| 152000 | 0-37 | 0/29/31 | 32 | 16,6% |
| 152100 | 0-39 | 0/28/32 | 30 | 16,3% |
| 152200 | 0-33 | 0/28/32 | 23 | 14,0% |
| 152300 | 0-37 | 0/28/32 | 29 | 13,3% |
| 152400 | 0-25 | 0/37/23 | 18 | 13,2% |

Chutes no maior patamar do nível 5: média ~28 por avaliação (antes ~24), quase todas entre 26 e 32. Posse subiu: média ~14,5% (antes ~12,9%), com 16,6% e 16,3% na 152000/152100. Gols sofridos médios ~37 (estável). Sem gols neste bloco. Treino (últimas 500): 0-338, 151 chutes, posse média 13,2% (antes 12,3%). Container sem erro. Segue no nível 5, sem mudanças.
### v27 — avaliações 152500–153600 (sex 18/12, 12h02)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 152500 | 0-40 | 0/30/30 | 21 | 13,7% |
| 152600 | 0-32 | 0/32/28 | 15 | 14,4% |
| 152700 | 0-39 | 0/23/37 | 18 | 13,8% |
| 152800 | 0-41 | 0/27/33 | 19 | 13,9% |
| 152900 | 0-31 | 0/34/26 | 19 | 14,3% |
| 153000 | 0-37 | 0/27/33 | 25 | 13,8% |
| 153100 | 0-41 | 0/29/31 | 21 | 14,8% |
| 153200 | 0-30 | 0/35/25 | 23 | 13,4% |
| 153300 | 0-37 | 0/31/29 | 27 | 14,0% |
| 153400 | 0-44 | 0/27/33 | 22 | 14,7% |
| 153500 | 0-42 | 0/21/39 | 28 | 13,2% |
| 153600 | 0-32 | 0/31/29 | 22 | 13,1% |

Chutes recuaram: média ~22 (antes ~28). Posse estável: média ~13,9% (antes ~14,5%). Gols sofridos médios ~37 (estável). Sem gols. Treino (últimas 500): 0-335, 127 chutes, posse 12,6%. Os chutes e a posse no nível 5 vêm subindo em ondas, com recuos como este. Container sem erro. Segue no nível 5, sem mudanças.
### v27 — avaliações 153700–154900 (sex 18/12, 14h04)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 153700 | 0-41 | 0/27/33 | 19 | 12,9% |
| 153800 | 0-35 | 0/28/32 | 26 | 13,9% |
| 153900 | 0-37 | 0/28/32 | 34 | 12,6% |
| 154000 | 0-35 | 0/30/30 | 26 | 12,2% |
| 154100 | 0-39 | 0/27/33 | 20 | 12,1% |
| 154200 | 0-33 | 0/32/28 | 20 | 13,7% |
| 154300 | 0-34 | 0/32/28 | 27 | 12,8% |
| 154400 | 0-31 | 0/31/29 | 29 | 12,7% |
| 154500 | 0-25 | 0/37/23 | 23 | 12,0% |
| 154600 | 0-39 | 0/27/33 | 16 | 12,0% |
| 154700 | 0-37 | 0/31/29 | 25 | 12,3% |
| 154800 | 0-35 | 0/29/31 | 21 | 13,3% |
| 154900 | 0-34 | 0/27/33 | 28 | 13,1% |

Chutes voltaram a subir: média ~24 (antes ~22). Posse caiu um pouco: média ~12,7% (antes ~13,9%). Gols sofridos caíram: média ~35 (antes ~37), o menor patamar do nível 5. Sem gols. Treino (últimas 500): 0-336, 155 chutes (recorde), posse 12,1%. Container sem erro. Segue no nível 5, sem mudanças.
### v27 — avaliações 155000–156100 (sex 18/12, 16h06)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 155000 | 0-35 | 0/31/29 | 28 | 13,8% |
| 155100 | 0-31 | 0/30/30 | 27 | 12,8% |
| 155200 | 0-36 | 0/32/28 | 27 | 14,0% |
| 155300 | 0-33 | 0/31/29 | 24 | 13,8% |
| 155400 | 0-29 | 0/35/25 | 22 | 13,6% |
| 155500 | 0-47 | 0/21/39 | 27 | 14,1% |
| 155600 | 0-39 | 0/26/34 | 32 | 14,7% |
| 155700 | 0-43 | 0/24/36 | 29 | 14,9% |
| 155800 | 0-37 | 0/27/33 | 25 | 14,2% |
| 155900 | 0-30 | 0/34/26 | 28 | 14,4% |
| 156000 | 0-34 | 0/31/29 | 22 | 14,5% |
| 156100 | 0-28 | 0/35/25 | 30 | 13,3% |

Chutes subiram: média ~27 (antes ~24), todas as avaliações com 22 ou mais. Posse subiu: média ~14,0% (antes ~12,7%), dez seguidas acima de 13,5%. Gols sofridos ~35 (estável, menor patamar). Sem gols nas avaliações. Treino (últimas 500): 1-329, 139 chutes, posse 13,2% (antes 12,1%). Container sem erro. Segue no nível 5, sem mudanças.
### v27 — avaliações 156200–157300 (sex 18/12, 18h08)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 156200 | 0-39 | 0/26/34 | 32 | 14,3% |
| 156300 | 0-33 | 0/30/30 | 26 | 14,6% |
| 156400 | **1-38** | 0/28/32 | 26 | 13,4% |
| 156500 | 0-29 | 0/33/27 | 32 | 14,7% |
| 156600 | 0-36 | 0/28/32 | 35 | 14,2% |
| 156700 | 0-37 | 0/30/30 | 26 | 15,2% |
| 156800 | 0-41 | 0/26/34 | 29 | 14,7% |
| 156900 | **1-41** | 0/28/32 | 32 | 14,3% |
| 157000 | 0-35 | 0/28/32 | 20 | 14,6% |
| 157100 | 0-30 | 0/33/27 | 23 | 13,7% |
| 157200 | 0-41 | 0/27/33 | 29 | 14,6% |
| 157300 | 0-31 | 0/31/29 | 23 | 15,3% |

Mais dois gols em avaliações (156400 e 156900; agora 5 no nível 5). Chutes: média ~28 (antes ~27; pico 35 na 156600). Posse: média ~14,5% (antes ~14,0%), 11 de 12 acima de 14%. Gols sofridos ~36 (estável). Treino (últimas 500): 0-338, 148 chutes, posse 13,7% (antes 13,2%). Container sem erro. Segue no nível 5, sem mudanças.
### v27 — avaliações 157400–158500 (sex 18/12, 20h10)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 157400 | 0-29 | 0/34/26 | 22 | 14,8% |
| 157500 | 0-37 | 0/27/33 | 25 | 15,3% |
| 157600 | 0-41 | 0/27/33 | 28 | 14,1% |
| 157700 | 0-40 | 0/26/34 | 18 | 13,1% |
| 157800 | 0-33 | 0/31/29 | 23 | 16,0% |
| 157900 | 0-41 | 0/24/36 | 20 | 14,4% |
| 158000 | 0-34 | 0/30/30 | 21 | 14,0% |
| 158100 | 0-28 | 0/34/26 | 14 | 13,3% |
| 158200 | 0-34 | 0/31/29 | 21 | 13,1% |
| 158300 | 0-30 | 0/32/28 | 30 | 15,0% |
| 158400 | 0-44 | 0/22/38 | 28 | 13,9% |
| 158500 | 0-39 | 0/31/29 | 28 | 15,1% |

Chutes recuaram: média ~23 (antes ~28). Posse estável em patamar mais alto: média ~14,3% (antes ~14,5%), com 16,0% na 157800 (maior do nível 5). Gols sofridos ~36 (estável). Sem gols neste bloco. Treino (últimas 500): 0-335, 137 chutes, posse 12,9%. Container sem erro. Segue no nível 5, sem mudanças.
### v27 — avaliações 158600–159700 (sex 18/12, 22h12)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 158600 | 0-31 | 0/33/27 | 15 | 15,9% |
| 158700 | 0-32 | 0/31/29 | 30 | 15,6% |
| 158800 | 0-24 | 0/36/24 | 27 | 13,6% |
| 158900 | 0-41 | 0/25/35 | 39 | 14,3% |
| 159000 | 0-30 | 0/34/26 | 27 | 14,4% |
| 159100 | 0-41 | 0/24/36 | 35 | 14,7% |
| 159200 | 0-38 | 0/28/32 | 37 | 13,9% |
| 159300 | 0-33 | 0/29/31 | 23 | 14,4% |
| 159400 | 0-38 | 0/27/33 | 24 | 17,4% |
| 159500 | 0-43 | 0/24/36 | 23 | 15,6% |
| 159600 | 0-33 | 0/29/31 | 22 | 12,9% |
| 159700 | 0-30 | 0/33/27 | 18 | 14,4% |

Recordes do nível 5 em chutes (39 na 158900) e em posse (17,4% na 159400). Chutes: média ~27 (antes ~23). Posse: média ~14,8% (antes ~14,3%), o maior patamar do nível 5. Gols sofridos ~35. Sem gols neste bloco. Treino (últimas 500): 0-324, 118 chutes, posse 14,1% (recorde no treino; antes 12,9%). Container sem erro. Segue no nível 5, sem mudanças.
### v27 — avaliações 159800–160900 (sáb 19/12, 0h14)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 159800 | 0-30 | 0/32/28 | 8 | 16,6% |
| 159900 | **1-38** | 0/27/33 | 20 | 16,5% |
| 160000 | 0-47 | 0/21/39 | 32 | 16,5% |
| 160100 | **1-32** | **1**/31/28 | 21 | 14,5% |
| 160200 | 0-39 | 0/30/30 | 26 | 14,3% |
| 160300 | 0-32 | 0/31/29 | 23 | 15,3% |
| 160400 | 0-31 | 0/34/26 | 24 | 15,8% |
| 160500 | 0-30 | 0/34/26 | 18 | 15,8% |
| 160600 | 0-24 | 0/37/23 | 19 | 13,4% |
| 160700 | 0-31 | 0/31/29 | 24 | 15,2% |
| 160800 | 0-36 | 0/27/33 | 29 | 16,6% |
| 160900 | 0-24 | 0/40/20 | 31 | 15,2% |

**Primeira vitória numa avaliação do nível 5** (160100: 1 vitória, 31 empates, 28 derrotas). Mais dois gols (159900 e 160100; agora 7 no nível 5). Posse no maior patamar: média ~15,5% (antes ~14,8%), 10 de 12 acima de 14,5%. Chutes: média ~23 (antes ~27). Gols sofridos caíram: média ~33 (antes ~35); 160900 com 40 empates e só 20 derrotas. Treino (últimas 500): 0-330, 133 chutes, posse 13,5%. Container sem erro. Segue no nível 5, sem mudanças.
### v27 — avaliações 161000–166100 (sáb 19/12, 8h49)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 161000 | 0-29 | 0/35/25 | 18 | 15,1% |
| 161100 | 0-47 | 0/21/39 | 34 | 16,9% |
| 161200 | 0-41 | 0/24/36 | 25 | 16,9% |
| 161300 | 0-31 | 0/32/28 | 28 | 17,2% |
| 161400 | 0-30 | 0/32/28 | 20 | 17,1% |
| 161500 | 0-36 | 0/30/30 | 30 | 15,0% |
| 161600 | 0-34 | 0/30/30 | 26 | 16,5% |
| 161700 | 0-38 | 0/31/29 | 29 | 16,3% |
| 161800 | 0-32 | 0/35/25 | 21 | 16,7% |
| 161900 | 0-49 | 0/23/37 | 28 | 16,6% |
| 162000 | 0-37 | 0/29/31 | 22 | 15,8% |
| 162100 | 0-38 | 0/29/31 | 31 | 16,1% |
| 162200 | 0-38 | 0/28/32 | 28 | 13,9% |
| 162300 | 0-24 | 0/39/21 | 21 | 12,8% |
| 162400 | 0-35 | 0/30/30 | 19 | 14,7% |
| 162500 | 0-26 | 0/37/23 | 18 | 15,4% |
| 162600 | 0-30 | 0/31/29 | 24 | 13,7% |
| 162700 | 0-34 | 0/33/27 | 23 | 14,0% |
| 162800 | 0-37 | 0/29/31 | 22 | 14,4% |
| 162900 | 0-32 | 0/32/28 | 17 | 15,0% |
| 163000 | 0-38 | 0/26/34 | 20 | 16,1% |
| 163100 | 0-41 | 0/24/36 | 31 | 14,6% |
| 163200 | 0-35 | 0/30/30 | 28 | 14,9% |
| 163300 | 0-32 | 0/29/31 | 20 | 13,9% |
| 163400 | 0-26 | 0/37/23 | 23 | 15,2% |
| 163500 | 0-29 | 0/31/29 | 23 | 15,1% |
| 163600 | 0-34 | 0/27/33 | 32 | 14,5% |
| 163700 | 0-38 | 0/25/35 | 24 | 14,4% |
| 163800 | 0-34 | 0/32/28 | 22 | 15,7% |
| 163900 | 0-35 | 0/30/30 | 24 | 15,8% |
| 164000 | 0-38 | 0/27/33 | 25 | 15,5% |
| 164100 | 0-30 | 0/35/25 | 24 | 14,9% |
| 164200 | 0-26 | 0/38/22 | 26 | 14,9% |
| 164300 | 0-27 | 0/38/22 | 26 | 13,8% |
| 164400 | 0-25 | 0/37/23 | 18 | 14,4% |
| 164500 | 0-32 | 0/35/25 | 21 | 14,4% |
| 164600 | 0-28 | 0/36/24 | 25 | 14,7% |
| 164700 | **1-36** | 0/32/28 | 34 | 14,5% |
| 164800 | 0-35 | 0/30/30 | 36 | 15,8% |
| 164900 | 0-26 | 0/36/24 | 21 | 13,9% |
| 165000 | 0-25 | 0/38/22 | 23 | 16,2% |
| 165100 | 0-44 | 0/26/34 | 29 | 14,0% |
| 165200 | 0-26 | 0/36/24 | 13 | 13,4% |
| 165300 | **1-29** | **1**/32/27 | 14 | 14,2% |
| 165400 | 0-20 | 0/41/19 | 15 | 15,2% |
| 165500 | 0-36 | 0/30/30 | 18 | 15,7% |
| 165600 | 0-39 | 0/28/32 | 24 | 14,9% |
| 165700 | 0-29 | 0/33/27 | 23 | 17,3% |
| 165800 | 0-30 | 0/32/28 | 19 | 15,9% |
| 165900 | 0-34 | 0/31/29 | 25 | 17,4% |
| 166000 | 0-37 | 0/25/35 | 29 | 15,7% |
| 166100 | 0-40 | 0/27/33 | 33 | 14,5% |

Resumo (52 avaliações, ~10h sem checagem porque o agendamento depende do Lenovo, que ficou fora): mais 2 gols (164700 e 165300) e a **segunda vitória** (165300, V/E/D 1/32/27); agora 9 gols e 2 vitórias no nível 5. 165400 igualou a melhor (0-20, 41 empates). Por terço: sofridos 35,3 → 33,1 → 31,7 (caindo); empates 30,3 → 30,8 → 32,5 (subindo); chutes 24,9 → 24,1 → 23,3 (estáveis, leve queda); posse 15,8% → 14,8% → 15,1% (estável no patamar mais alto, recordes 17,2% na 161300 e 17,4% na 165900). Treino (últimas 500): 0-351, 131 chutes, posse 13,4%. Container sem erro (43h de pé). Segue no nível 5, sem mudanças.
### v27 — avaliações 166200–167400 (sáb 19/12, 10h50)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 166200 | 0-45 | 0/22/38 | 26 | 14,1% |
| 166300 | 0-34 | 0/28/32 | 27 | 14,1% |
| 166400 | 0-33 | 0/31/29 | 21 | 14,5% |
| 166500 | 0-41 | 0/25/35 | 36 | 15,9% |
| 166600 | 0-37 | 0/28/32 | 23 | 15,6% |
| 166700 | 0-40 | 0/27/33 | 29 | 15,4% |
| 166800 | 0-35 | 0/33/27 | 28 | 15,5% |
| 166900 | 0-39 | 0/29/31 | 22 | 14,5% |
| 167000 | 0-30 | 0/33/27 | 27 | 16,7% |
| 167100 | 0-49 | 0/22/38 | 31 | 14,7% |
| 167200 | 0-31 | 0/32/28 | 26 | 14,9% |
| 167300 | 0-32 | 0/31/29 | 24 | 14,3% |
| 167400 | 0-31 | 0/34/26 | 21 | 14,0% |

Chutes subiram um pouco: média ~26 (antes ~23 no último terço), pico 36 na 166500. Posse estável: ~14,9%. Gols sofridos subiram: ~37 (antes ~32); empates ~29. Sem gols neste bloco. Treino (últimas 500): 0-349, 152 chutes, posse 13,5%. Container sem erro (46h). Lenovo fora: push pendente desde 159800. Segue no nível 5, sem mudanças.
### v27 — avaliações 167500–168600 (sáb 19/12, 12h53)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 167500 | 0-38 | 0/25/35 | 23 | 15,0% |
| 167600 | 0-32 | 0/33/27 | 24 | 14,7% |
| 167700 | **1-35** | 0/35/25 | 24 | 15,5% |
| 167800 | 0-30 | 0/36/24 | 22 | 14,2% |
| 167900 | 0-40 | 0/27/33 | 35 | 15,6% |
| 168000 | 0-51 | 0/17/43 | 44 | 16,8% |
| 168100 | 0-45 | 0/23/37 | 33 | 14,9% |
| 168200 | 0-38 | 0/27/33 | 36 | 15,8% |
| 168300 | 0-38 | 0/26/34 | 28 | 16,3% |
| 168400 | **1-38** | 0/29/31 | 24 | 15,6% |
| 168500 | 0-45 | 0/26/34 | 32 | 17,5% |
| 168600 | 0-39 | 0/24/36 | 30 | 15,5% |

Mais dois gols (167700 e 168400; agora 11 no nível 5). Chutes subiram: média ~30 (antes ~26), **recorde de 44 na 168000**. Posse subiu: média ~15,6% (antes ~14,9%), **recorde de 17,5% na 168500**. Gols sofridos também subiram: ~39 (antes ~37); empates ~27. O time está mais ofensivo e menos defensivo. Treino (últimas 500): 0-386, 145 chutes, posse 14,1%. Container sem erro (2 dias). Lenovo fora: push pendente desde 159800. Segue no nível 5, sem mudanças.
### v27 — avaliações 168700–169800 (sáb 19/12, 14h54)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 168700 | 0-49 | 0/17/43 | 41 | 15,5% |
| 168800 | 0-38 | 0/30/30 | 28 | 14,8% |
| 168900 | 0-40 | 0/26/34 | 27 | 16,6% |
| 169000 | 0-36 | 0/29/31 | 23 | 15,5% |
| 169100 | 0-35 | 0/32/28 | 34 | 16,0% |
| 169200 | 0-37 | 0/29/31 | 26 | 14,9% |
| 169300 | 0-35 | 0/30/30 | 20 | 16,0% |
| 169400 | 0-25 | 0/38/22 | 20 | 15,7% |
| 169500 | **1-40** | 0/26/34 | 23 | 15,1% |
| 169600 | 0-32 | 0/28/32 | 23 | 16,2% |
| 169700 | 0-31 | 0/33/27 | 22 | 16,9% |
| 169800 | 0-38 | 0/25/35 | 23 | 16,2% |

Mais um gol (169500; agora 12 no nível 5). Chutes: média ~26 (antes ~30; 41 na 168700). Posse subiu de novo: média ~15,8% (antes ~15,6%), o maior patamar do nível 5, 10 de 12 acima de 15%. Gols sofridos caíram: ~36 (antes ~39). Treino (últimas 500): 0-345, 127 chutes, posse 14,5% (recorde no treino). Container sem erro (2 dias). Segue no nível 5, sem mudanças.
### v27 — avaliações 169900–171100 (sáb 19/12, 16h56)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 169900 | 0-38 | 0/28/32 | 22 | 17,1% |
| 170000 | 0-34 | 0/30/30 | 25 | 15,7% |
| 170100 | 0-45 | 0/24/36 | 25 | 16,7% |
| 170200 | 0-28 | 0/33/27 | 21 | 15,5% |
| 170300 | 0-41 | 0/28/32 | 20 | 16,2% |
| 170400 | 0-45 | 0/23/37 | 24 | 16,5% |
| 170500 | 0-33 | 0/34/26 | 16 | 16,7% |
| 170600 | 0-42 | 0/26/34 | 22 | 15,7% |
| 170700 | 0-32 | 0/31/29 | 24 | 15,9% |
| 170800 | 0-42 | 0/25/35 | 29 | 16,3% |
| 170900 | 0-39 | 0/25/35 | 26 | 14,8% |
| 171000 | 0-31 | 0/30/30 | 23 | 15,6% |
| 171100 | 0-35 | 0/28/32 | 32 | 15,6% |

Posse subiu de novo: média ~16,0% (antes ~15,8%), o maior patamar do nível 5; 12 de 13 avaliações acima de 15%. Chutes caíram: média ~24 (antes ~26). Gols sofridos ~37 (antes ~36). Sem gols neste bloco. Treino (últimas 500): 2-365, 136 chutes, posse 14,1%. Container sem erro (2 dias). Segue no nível 5, sem mudanças.
### v27 — avaliações 171200–172300 (sáb 19/12, 18h58)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 171200 | 0-30 | 0/32/28 | 22 | 15,9% |
| 171300 | 0-31 | 0/35/25 | 24 | 17,2% |
| 171400 | 0-39 | 0/29/31 | 23 | 17,6% |
| 171500 | 0-42 | 0/25/35 | 29 | 15,9% |
| 171600 | 0-37 | 0/30/30 | 31 | 15,8% |
| 171700 | 0-24 | 0/38/22 | 21 | 16,6% |
| 171800 | 0-25 | 0/37/23 | 21 | 15,6% |
| 171900 | 0-31 | 0/31/29 | 25 | 15,0% |
| 172000 | 0-37 | 0/26/34 | 22 | 14,5% |
| 172100 | **1-32** | **1**/29/30 | 18 | 16,8% |
| 172200 | 0-22 | 0/40/20 | 12 | 16,0% |
| 172300 | 0-37 | 0/29/31 | 23 | 13,2% |

**Terceira vitória no nível 5** (172100: 1/29/30, 1-32); agora 13 gols e 3 vitórias. Posse: média ~15,8%, com recorde de 17,6% na 171400. Chutes caíram: média ~23 (antes ~24). Gols sofridos caíram: ~32 (antes ~37); empates ~32 (172200: 0-22, 40 empates). Treino (últimas 500): 0-361, 124 chutes, posse 14,1%. Vídeo de 1 partida (rede 172200): 0x1, 1 chute, posse 17%. Container sem erro (2 dias). Segue no nível 5, sem mudanças.
### v27 — avaliações 172400–181300 (dom 20/12, 9h48)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 172400 | 0-26 | 0/38/22 | 17 | 14,3% |
| 172500 | 0-29 | 0/34/26 | 19 | 16,1% |
| 172600 | 0-44 | 0/22/38 | 27 | 14,7% |
| 172700 | 0-33 | 0/28/32 | 23 | 14,5% |
| 172800 | 0-41 | 0/26/34 | 26 | 14,1% |
| 172900 | 0-32 | 0/31/29 | 18 | 15,2% |
| 173000 | 0-35 | 0/26/34 | 27 | 15,9% |
| 173100 | 0-41 | 0/27/33 | 26 | 14,4% |
| 173200 | 0-43 | 0/20/40 | 39 | 15,7% |
| 173300 | 0-34 | 0/27/33 | 26 | 16,2% |
| 173400 | **1-35** | 0/30/30 | 25 | 16,2% |
| 173500 | 0-32 | 0/33/27 | 21 | 16,5% |
| 173600 | 0-25 | 0/37/23 | 7 | 15,9% |
| 173700 | 0-29 | 0/33/27 | 16 | 16,9% |
| 173800 | 0-33 | 0/32/28 | 17 | 16,5% |
| 173900 | 0-34 | 0/31/29 | 22 | 15,1% |
| 174000 | 0-34 | 0/28/32 | 22 | 16,3% |
| 174100 | 0-29 | 0/33/27 | 19 | 15,3% |
| 174200 | 0-36 | 0/27/33 | 22 | 15,2% |
| 174300 | 0-36 | 0/27/33 | 22 | 16,1% |
| 174400 | 0-40 | 0/28/32 | 17 | 17,2% |
| 174500 | 0-34 | 0/28/32 | 26 | 18,3% |
| 174600 | **1-35** | 0/29/31 | 23 | 17,3% |
| 174700 | 0-37 | 0/29/31 | 27 | 18,1% |
| 174800 | 0-44 | 0/23/37 | 21 | 17,3% |
| 174900 | 0-27 | 0/36/24 | 15 | 17,5% |
| 175000 | 0-33 | 0/34/26 | 14 | 15,5% |
| 175100 | 0-27 | 0/36/24 | 18 | 14,7% |
| 175200 | 0-26 | 0/40/20 | 15 | 15,2% |
| 175300 | 0-25 | 0/39/21 | 17 | 13,9% |
| 175400 | 0-33 | 0/32/28 | 24 | 15,1% |
| 175500 | 0-31 | 0/32/28 | 20 | 16,3% |
| 175600 | 0-29 | 0/36/24 | 23 | 15,6% |
| 175700 | 0-36 | 0/29/31 | 19 | 15,5% |
| 175800 | 0-34 | 0/30/30 | 18 | 15,8% |
| 175900 | 0-37 | 0/29/31 | 16 | 15,4% |
| 176000 | 0-32 | 0/29/31 | 20 | 16,4% |
| 176100 | 0-36 | 0/29/31 | 21 | 16,5% |
| 176200 | 0-31 | 0/32/28 | 22 | 16,1% |
| 176300 | 0-40 | 0/24/36 | 27 | 15,8% |
| 176400 | 0-40 | 0/26/34 | 19 | 16,2% |
| 176500 | 0-28 | 0/35/25 | 20 | 15,8% |
| 176600 | 0-22 | 0/40/20 | 16 | 15,6% |
| 176700 | **2-34** | 0/31/29 | 25 | 19,1% |
| 176800 | **2-27** | **2**/34/24 | 25 | 16,8% |
| 176900 | 0-44 | 0/27/33 | 39 | 16,0% |
| 177000 | 0-35 | 0/28/32 | 31 | 17,1% |
| 177100 | 0-30 | 0/30/30 | 25 | 15,6% |
| 177200 | 0-22 | 0/41/19 | 14 | 15,3% |
| 177300 | 0-33 | 0/32/28 | 25 | 14,8% |
| 177400 | 0-33 | 0/30/30 | 22 | 15,5% |
| 177500 | 0-31 | 0/34/26 | 22 | 16,8% |
| 177600 | 0-38 | 0/28/32 | 22 | 15,8% |
| 177700 | 0-25 | 0/36/24 | 19 | 15,7% |
| 177800 | 0-32 | 0/31/29 | 21 | 15,3% |
| 177900 | 0-36 | 0/31/29 | 25 | 15,6% |
| 178000 | 0-31 | 0/32/28 | 24 | 15,0% |
| 178100 | 0-38 | 0/28/32 | 20 | 17,3% |
| 178200 | 0-35 | 0/26/34 | 28 | 18,1% |
| 178300 | 0-33 | 0/31/29 | 31 | 17,3% |
| 178400 | 0-33 | 0/29/31 | 29 | 18,5% |
| 178500 | 0-42 | 0/27/33 | 35 | 16,4% |
| 178600 | 0-27 | 0/35/25 | 26 | 17,3% |
| 178700 | **1-20** | **1**/40/19 | 13 | 17,2% |
| 178800 | 0-37 | 0/29/31 | 21 | 18,9% |
| 178900 | 0-36 | 0/26/34 | 26 | 17,3% |
| 179000 | 0-20 | 0/42/18 | 17 | 15,7% |
| 179100 | **1-35** | **1**/28/31 | 32 | 18,5% |
| 179200 | 0-25 | 0/36/24 | 12 | 17,4% |
| 179300 | 0-29 | 0/33/27 | 28 | 14,5% |
| 179400 | 0-28 | 0/35/25 | 25 | 16,2% |
| 179500 | **1-30** | **1**/32/27 | 25 | 16,2% |
| 179600 | 0-38 | 0/25/35 | 32 | 18,4% |
| 179700 | **1-25** | **1**/34/25 | 25 | 18,5% |
| 179800 | 0-26 | 0/37/23 | 21 | 16,1% |
| 179900 | 0-24 | 0/39/21 | 14 | 15,3% |
| 180000 | 0-28 | 0/35/25 | 19 | 15,1% |
| 180100 | **2-36** | 0/33/27 | 29 | 15,0% |
| 180200 | **1-30** | 0/32/28 | 22 | 18,2% |
| 180300 | **3-32** | 0/35/25 | 25 | 18,1% |
| 180400 | **1-31** | **1**/30/29 | 27 | 16,5% |
| 180500 | 0-30 | 0/35/25 | 17 | 18,4% |
| 180600 | **2-35** | 0/32/28 | 24 | 16,8% |
| 180700 | **1-25** | **1**/35/24 | 26 | 17,5% |
| 180800 | **1-37** | **1**/28/31 | 22 | 16,9% |
| 180900 | **1-30** | **1**/32/27 | 18 | 15,2% |
| 181000 | **1-31** | 0/32/28 | 24 | 17,3% |
| 181100 | 0-35 | 0/30/30 | 25 | 17,5% |
| 181200 | 0-25 | 0/35/25 | 20 | 16,9% |
| 181300 | 0-26 | 0/38/22 | 23 | 16,3% |

Resumo (90 avaliações; checagens atrasadas porque o Lenovo ficou fora a noite toda): **salto no último terço** (178400–181300): 17 gols e 8 vitórias em 30 avaliações, contra 2 gols/0 vitórias e 4 gols/2 vitórias nos terços anteriores. Nova melhor 1-20 na 178700 (V/E/D 1/40/19; saldo negativo, não copiada). Por terço: posse 15,9% → 16,1% → 16,9% (recorde 19,1% na 176700); chutes 21,1 → 22,8 → 23,4; sofridos 33,6 → 32,9 → 30,2; empates 30,4 → 31,1 → 33,0. Total no nível 5: 36 gols e 13 vitórias. Treino (últimas 500): 2-350, 135 chutes, posse 15,4% (recorde no treino). Vídeo de 1 partida (rede 180953): 0x0, 1 chute, posse 14%. Container sem erro. Segue no nível 5, sem mudanças.
### v27 — avaliações 181400–182600 (dom 20/12, 11h49)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 181400 | **1-35** | **1**/28/31 | 28 | 18,0% |
| 181500 | 0-32 | 0/29/31 | 28 | 17,7% |
| 181600 | 0-36 | 0/31/29 | 32 | 16,1% |
| 181700 | 0-26 | 0/38/22 | 19 | 16,2% |
| 181800 | 0-26 | 0/37/23 | 16 | 14,7% |
| 181900 | 0-31 | 0/32/28 | 21 | 16,3% |
| 182000 | 0-35 | 0/26/34 | 25 | 14,5% |
| 182100 | 0-31 | 0/33/27 | 17 | 16,3% |
| 182200 | 0-40 | 0/25/35 | 33 | 17,6% |
| 182300 | 0-34 | 0/30/30 | 25 | 17,1% |
| 182400 | 0-38 | 0/26/34 | 29 | 16,5% |
| 182500 | 0-29 | 0/32/28 | 17 | 16,4% |
| 182600 | 0-30 | 0/32/28 | 29 | 17,6% |

Esfriou depois do salto: 1 gol e 1 vitória (181400) em 13 avaliações (antes 17 gols e 8 vitórias em 30). Chutes subiram: média ~24,5 (antes ~23,4). Posse: média ~16,5% (antes ~16,9%), ainda no patamar alto. Gols sofridos ~32,5 (antes ~30); empates ~31. Treino (últimas 500): 1-341, 115 chutes, posse 14,9%. Total no nível 5: 37 gols e 14 vitórias. Container sem erro. Segue no nível 5, sem mudanças.
### v27 — avaliações 182700–183800 (dom 20/12, 13h51)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 182700 | 0-34 | 0/28/32 | 28 | 14,9% |
| 182800 | 0-22 | 0/39/21 | 16 | 16,8% |
| 182900 | 0-32 | 0/31/29 | 27 | 16,5% |
| 183000 | 0-34 | 0/29/31 | 23 | 16,3% |
| 183100 | 0-22 | 0/40/20 | 8 | 17,1% |
| 183200 | 0-31 | 0/32/28 | 22 | 15,7% |
| 183300 | 0-28 | 0/36/24 | 14 | 16,0% |
| 183400 | 0-22 | 0/39/21 | 13 | 15,5% |
| 183500 | 0-39 | 0/27/33 | 24 | 17,2% |
| 183600 | 0-31 | 0/33/27 | 20 | 15,7% |
| 183700 | 0-23 | 0/38/22 | 12 | 15,5% |
| 183800 | 0-22 | 0/40/20 | 11 | 15,6% |

Virou para a defesa: 0 gols e 0 vitórias, mas gols sofridos caíram para ~28 (menor média do nível 5; antes ~32,5) e empates subiram para ~34 (40 na 183100 e 183800). Chutes caíram bastante: média ~18 (antes ~24,5), com várias avaliações entre 8 e 14. Posse: ~16,1% (antes ~16,5%). Treino (últimas 500): 0-294, 99 chutes, posse 13,8%. Container sem erro (3 dias). Segue no nível 5, sem mudanças.
### v27 — avaliações 183900–185000 (dom 20/12, 15h53)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 183900 | 0-28 | 0/34/26 | 22 | 14,5% |
| 184000 | 0-35 | 0/25/35 | 22 | 15,7% |
| 184100 | **1-42** | 0/26/34 | 23 | 15,0% |
| 184200 | 0-33 | 0/30/30 | 21 | 15,7% |
| 184300 | 0-40 | 0/26/34 | 20 | 17,7% |
| 184400 | 0-39 | 0/29/31 | 24 | 18,6% |
| 184500 | 0-32 | 0/32/28 | 20 | 17,8% |
| 184600 | 0-33 | 0/30/30 | 26 | 16,8% |
| 184700 | 0-42 | 0/25/35 | 24 | 16,4% |
| 184800 | 0-24 | 0/36/24 | 20 | 17,0% |
| 184900 | 0-27 | 0/36/24 | 20 | 16,2% |
| 185000 | **1-27** | **1**/32/27 | 21 | 16,5% |

Chutes voltaram a subir: média ~22 (antes ~18), todas as avaliações com 20 ou mais. Posse subiu: média ~16,5% (antes ~16,1%), com 18,6% na 184400. Gols: 2 (184100 e 185000) e 1 vitória (185000). Gols sofridos voltaram a ~33,5 (antes ~28); empates ~30. Total no nível 5: 39 gols e 15 vitórias. Treino (últimas 500): 0-336, 134 chutes, posse 14,5%. Container sem erro (3 dias). Segue no nível 5, sem mudanças.
### v27 — avaliações 185100–186300 (dom 20/12, 17h55)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 185100 | **1-28** | **1**/32/27 | 24 | 16,6% |
| 185200 | 0-33 | 0/30/30 | 22 | 16,8% |
| 185300 | 0-26 | 0/35/25 | 15 | 16,6% |
| 185400 | 0-25 | 0/36/24 | 23 | 16,9% |
| 185500 | 0-35 | 0/33/27 | 27 | 16,7% |
| 185600 | 0-34 | 0/30/30 | 33 | 17,0% |
| 185700 | 0-26 | 0/37/23 | 18 | 15,8% |
| 185800 | 0-27 | 0/36/24 | 17 | 18,0% |
| 185900 | 0-29 | 0/32/28 | 21 | 16,6% |
| 186000 | 0-21 | 0/41/19 | 14 | 15,8% |
| 186100 | 0-23 | 0/39/21 | 15 | 15,3% |
| 186200 | 0-44 | 0/23/37 | 28 | 17,7% |
| 186300 | 0-43 | 0/22/38 | 22 | 18,4% |

Posse subiu de novo: média ~16,8% (antes ~16,5%), todas as avaliações acima de 15%, com 18,4% na 186300. Chutes estáveis: média ~21,5 (antes ~22). Gols sofridos caíram: ~30 (antes ~33,5); empates ~33 (41 na 186000). 1 gol e 1 vitória (185100). Total no nível 5: 40 gols e 16 vitórias. Treino (últimas 500): 0-315, 115 chutes, posse 15,2%. Container sem erro (3 dias). Segue no nível 5, sem mudanças.
### v27 — avaliações 186400–187500 (dom 20/12, 19h57)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 186400 | 0-29 | 0/34/26 | 26 | 17,4% |
| 186500 | 0-30 | 0/34/26 | 28 | 17,4% |
| 186600 | 0-29 | 0/35/25 | 19 | 18,2% |
| 186700 | 0-28 | 0/36/24 | 21 | 18,4% |
| 186800 | 0-21 | 0/40/20 | 20 | 19,5% |
| 186900 | 0-33 | 0/33/27 | 24 | 18,1% |
| 187000 | 0-30 | 0/32/28 | 23 | 17,2% |
| 187100 | 0-39 | 0/24/36 | 25 | 19,7% |
| 187200 | **2-22** | **1**/38/21 | 26 | 16,7% |
| 187300 | 0-34 | 0/32/28 | 23 | 15,9% |
| 187400 | 0-22 | 0/39/21 | 19 | 17,6% |
| 187500 | 0-28 | 0/34/26 | 24 | 17,4% |

Posse no maior patamar do nível 5: média ~17,8% (antes ~16,8%), **recorde de 19,7% na 187100** (e 19,5% na 186800). Chutes subiram: média ~23 (antes ~21,5). Gols sofridos caíram: ~29 (antes ~30); empates ~34. 2 gols e 1 vitória (187200, 2-22). Total no nível 5: 42 gols e 17 vitórias. Treino (últimas 500): 2-319, **161 chutes** (recorde no treino), posse 15,6% (recorde). Container sem erro (3 dias). Segue no nível 5, sem mudanças.
### v27 — avaliações 187600–188700 (dom 20/12, 21h58)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 187600 | 0-35 | 0/31/29 | 30 | 17,7% |
| 187700 | 0-38 | 0/26/34 | 29 | 15,6% |
| 187800 | 0-25 | 0/36/24 | 15 | 17,5% |
| 187900 | 0-27 | 0/36/24 | 22 | 17,6% |
| 188000 | 0-38 | 0/26/34 | 28 | 16,3% |
| 188100 | 0-30 | 0/32/28 | 23 | 18,8% |
| 188200 | 0-40 | 0/23/37 | 30 | 17,1% |
| 188300 | 0-27 | 0/37/23 | 20 | 15,6% |
| 188400 | 0-23 | 0/38/22 | 20 | 15,5% |
| 188500 | 0-34 | 0/32/28 | 28 | 15,7% |
| 188600 | **2-36** | **2**/25/33 | 25 | 17,6% |
| 188700 | 0-32 | 0/30/30 | 21 | 15,8% |

Chutes subiram: média ~24 (antes ~23). Posse caiu um pouco: média ~16,7% (antes ~17,8%), com 18,8% na 188100. Gols sofridos ~32 (antes ~29); empates ~31. 2 gols e 2 vitórias (188600: 2/25/33). Total no nível 5: 44 gols e 19 vitórias. Treino (últimas 500): 0-291, 116 chutes, posse 14,5%. Vídeo de 1 partida (rede 187800): 0x0, 1 chute, posse 27%. Container sem erro (3 dias). Segue no nível 5, sem mudanças.
### v27 — avaliações 188800–190000 (seg 21/12, 0h00)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 188800 | 0-31 | 0/30/30 | 24 | 17,6% |
| 188900 | 0-23 | 0/37/23 | 23 | 15,1% |
| 189000 | 0-29 | 0/31/29 | 30 | 16,8% |
| 189100 | 0-31 | 0/33/27 | 29 | 16,2% |
| 189200 | 0-39 | 0/26/34 | 29 | 18,0% |
| 189300 | 0-32 | 0/32/28 | 29 | 15,7% |
| 189400 | 0-38 | 0/28/32 | 39 | 18,1% |
| 189500 | 0-28 | 0/35/25 | 28 | 19,9% |
| 189600 | 0-44 | 0/23/37 | 29 | 17,9% |
| 189700 | 0-34 | 0/29/31 | 26 | 17,8% |
| 189800 | 0-34 | 0/32/28 | 26 | 17,0% |
| 189900 | 0-35 | 0/31/29 | 34 | 16,9% |
| 190000 | 0-38 | 0/26/34 | 27 | 16,1% |

Chutes subiram bem: média ~29 (antes ~24), todas as avaliações com 23 ou mais, 39 na 189400. Posse subiu: média ~17,2% (antes ~16,7%), **recorde de 19,9% na 189500**. Sem gols neste bloco. Gols sofridos ~33,5 (antes ~32). Total no nível 5: 44 gols e 19 vitórias. Treino (últimas 500): 0-332, 122 chutes, posse 15,2%. Container sem erro (3 dias). Lenovo fora: push pendente desde 188800. Segue no nível 5, sem mudanças.
### v27 — avaliações 190100–191200 (seg 21/12, 2h01)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 190100 | 0-26 | 0/36/24 | 23 | 16,8% |
| 190200 | 0-35 | 0/30/30 | 29 | 18,3% |
| 190300 | 0-35 | 0/31/29 | 25 | 17,6% |
| 190400 | 0-21 | 0/43/17 | 19 | 17,9% |
| 190500 | 0-29 | 0/34/26 | 28 | 16,2% |
| 190600 | 0-29 | 0/33/27 | 35 | 14,9% |
| 190700 | 0-22 | 0/39/21 | 23 | 14,1% |
| 190800 | 0-29 | 0/31/29 | 22 | 14,5% |
| 190900 | **2-24** | **2**/37/21 | 30 | 16,6% |
| 191000 | **2-34** | **1**/27/32 | 31 | 17,3% |
| 191100 | 0-29 | 0/32/28 | 29 | 15,4% |
| 191200 | 0-34 | 0/29/31 | 30 | 17,4% |

4 gols e 3 vitórias (190900: 2/37/21, 2-24; 191000: 2-34, 1 vitória). Total no nível 5: 48 gols e 22 vitórias. Chutes: média ~27 (antes ~29), seguem altos. Posse: média ~16,4% (antes ~17,2%). Gols sofridos caíram: ~29 (antes ~33,5); empates ~33,5 (43 na 190400). Treino (últimas 500): 4-323, 144 chutes, posse 13,8%. Container sem erro (3 dias). Lenovo fora: push pendente desde 188800. Segue no nível 5, sem mudanças.
### v27 — avaliações 191300–192400 (seg 21/12, 4h02)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 191300 | 0-32 | 0/31/29 | 24 | 15,0% |
| 191400 | 0-33 | 0/31/29 | 28 | 16,3% |
| 191500 | 0-31 | 0/31/29 | 24 | 15,4% |
| 191600 | 0-25 | 0/37/23 | 31 | 15,2% |
| 191700 | **1-31** | **1**/32/27 | 28 | 14,7% |
| 191800 | 0-24 | 0/39/21 | 27 | 14,5% |
| 191900 | 0-20 | 0/40/20 | 22 | 14,3% |
| 192000 | 0-34 | 0/29/31 | 29 | 15,3% |
| 192100 | 0-44 | 0/22/38 | 32 | 15,7% |
| 192200 | **1-35** | 0/27/33 | 29 | 16,3% |
| 192300 | 0-35 | 0/33/27 | 31 | 17,3% |
| 192400 | 0-26 | 0/35/25 | 28 | 15,8% |

Chutes seguem altos: média ~28 (antes ~27). Posse caiu: média ~15,5% (antes ~16,4%). 2 gols e 1 vitória (191700). Gols sofridos ~31 (antes ~29); 191900 com 0-20 e 40 empates. Total no nível 5: 50 gols e 23 vitórias. Treino (últimas 500): 3-314, 148 chutes, posse 14,4%. Container sem erro (3 dias). Lenovo fora: push pendente desde 188800. Segue no nível 5, sem mudanças.
### v27 — avaliações 192500–193600 (seg 21/12, 6h04)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 192500 | 0-23 | 0/40/20 | 23 | 15,6% |
| 192600 | 0-31 | 0/35/25 | 26 | 15,4% |
| 192700 | 0-31 | 0/35/25 | 30 | 15,7% |
| 192800 | 0-29 | 0/34/26 | 22 | 15,5% |
| 192900 | 0-30 | 0/33/27 | 32 | 16,2% |
| 193000 | 0-32 | 0/32/28 | 29 | 15,6% |
| 193100 | 0-28 | 0/35/25 | 23 | 14,9% |
| 193200 | 0-21 | 0/39/21 | 22 | 14,7% |
| 193300 | 0-42 | 0/23/37 | 35 | 20,2% |
| 193400 | **2-32** | **1**/34/25 | 27 | 17,1% |
| 193500 | **1-38** | 0/30/30 | 34 | 19,4% |
| 193600 | 0-39 | 0/25/35 | 38 | 19,1% |

**Recorde de posse: 20,2% na 193300** (primeira acima de 20%); 19,4% e 19,1% em seguida. Posse média ~16,6% (antes ~15,5%). Chutes: média ~28 (estável), com 35, 34 e 38 nas três últimas. 3 gols e 1 vitória (193400; gol também na 193500). Gols sofridos ~31. Total no nível 5: 53 gols e 24 vitórias. Treino (últimas 500): 2-336, 142 chutes, posse 15,0%. Container sem erro (3 dias). Lenovo fora: push pendente desde 188800. Segue no nível 5, sem mudanças.
### v27 — avaliações 193700–194900 (seg 21/12, 8h06)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 193700 | 0-38 | 0/27/33 | 32 | 16,7% |
| 193800 | 0-33 | 0/33/27 | 30 | 16,2% |
| 193900 | 0-29 | 0/34/26 | 27 | 15,2% |
| 194000 | 0-32 | 0/31/29 | 29 | 16,2% |
| 194100 | 0-30 | 0/33/27 | 27 | 15,3% |
| 194200 | 0-32 | 0/31/29 | 24 | 16,9% |
| 194300 | 0-38 | 0/26/34 | 32 | 18,9% |
| 194400 | 0-30 | 0/34/26 | 29 | 16,8% |
| 194500 | 0-30 | 0/33/27 | 32 | 18,2% |
| 194600 | 0-32 | 0/31/29 | 30 | 18,0% |
| 194700 | **2-32** | **1**/30/29 | 31 | 16,8% |
| 194800 | 0-20 | 0/40/20 | 17 | 16,8% |
| 194900 | 0-29 | 0/34/26 | 27 | 18,4% |

Posse subiu: média ~17,0% (antes ~16,6%), 18,9% na 194300. Chutes estáveis e altos: média ~28, 12 de 13 avaliações com 24 ou mais. 2 gols e 1 vitória (194700). Gols sofridos ~31; 194800 com 0-20 e 40 empates. Total no nível 5: 55 gols e 25 vitórias. Treino (últimas 500): 1-292, 136 chutes, posse 14,8%. Container sem erro (3 dias). Lenovo fora: push pendente desde 188800. Segue no nível 5, sem mudanças.
### v27 — avaliações 195000–196100 (seg 21/12, 10h08)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 195000 | 0-28 | 0/33/27 | 31 | 17,9% |
| 195100 | **1-38** | 0/27/33 | 32 | 17,7% |
| 195200 | 0-32 | 0/31/29 | 29 | 17,5% |
| 195300 | **1-44** | 0/24/36 | 34 | 17,6% |
| 195400 | 0-31 | 0/31/29 | 27 | 18,6% |
| 195500 | **1-34** | 0/33/27 | 26 | 16,6% |
| 195600 | **1-37** | **1**/29/30 | 23 | 17,8% |
| 195700 | 0-29 | 0/35/25 | 19 | 16,6% |
| 195800 | 0-30 | 0/35/25 | 33 | 17,0% |
| 195900 | 0-29 | 0/33/27 | 23 | 18,7% |
| 196000 | 0-31 | 0/31/29 | 23 | 16,2% |
| 196100 | 0-28 | 0/33/27 | 24 | 17,3% |

Posse subiu de novo: média ~17,5% (antes ~17,0%), todas as avaliações acima de 16%. Chutes: média ~27 (antes ~28), estáveis. 4 gols e 1 vitória (195600). Gols sofridos ~32,6. Total no nível 5: 59 gols e 26 vitórias. Treino (últimas 500): 0-314, 141 chutes, posse 14,8%. Container sem erro (3 dias). Lenovo fora: push pendente desde 188800. Segue no nível 5, sem mudanças.
### v27 — avaliações 196200–197300 (seg 21/12, 12h09)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 196200 | 0-30 | 0/31/29 | 26 | 17,9% |
| 196300 | 0-22 | 0/42/18 | 26 | 17,4% |
| 196400 | **2-37** | **1**/27/32 | 35 | 19,5% |
| 196500 | 0-28 | 0/34/26 | 29 | 18,2% |
| 196600 | 0-28 | 0/34/26 | 29 | 16,9% |
| 196700 | 0-32 | 0/29/31 | 26 | 17,9% |
| 196800 | 0-28 | 0/35/25 | 31 | 18,5% |
| 196900 | 0-25 | 0/37/23 | 25 | 19,4% |
| 197000 | 0-31 | 0/32/28 | 31 | 17,8% |
| 197100 | 0-26 | 0/36/24 | 24 | 15,9% |
| 197200 | 0-36 | 0/31/29 | 29 | 17,6% |
| 197300 | 0-39 | 0/27/33 | 32 | 16,9% |

Posse subiu de novo: média ~17,8% (antes ~17,5%), 19,5% na 196400 e 19,4% na 196900. Chutes subiram: média ~28,6 (antes ~27), 35 na 196400. 2 gols e 1 vitória (196400). Gols sofridos caíram: ~30 (antes ~32,6); 196300 com 42 empates. Total no nível 5: 61 gols e 27 vitórias. Treino (últimas 500): 1-316, 140 chutes, posse 14,9%. Container sem erro (3 dias). Segue no nível 5, sem mudanças.
### v27 — avaliações 197400–198600 (seg 21/12, 14h11)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 197400 | 0-25 | 0/38/22 | 24 | 16,9% |
| 197500 | 0-27 | 0/35/25 | 29 | 14,8% |
| 197600 | **1-29** | **1**/33/26 | 28 | 15,5% |
| 197700 | 0-36 | 0/29/31 | 32 | 17,2% |
| 197800 | 0-40 | 0/28/32 | 31 | 15,8% |
| 197900 | 0-34 | 0/28/32 | 37 | 17,8% |
| 198000 | 0-31 | 0/32/28 | 35 | 15,6% |
| 198100 | 0-32 | 0/30/30 | 37 | 15,6% |
| 198200 | 0-31 | 0/32/28 | 35 | 16,5% |
| 198300 | 0-29 | 0/35/25 | 27 | 17,7% |
| 198400 | 0-29 | 0/33/27 | 25 | 15,4% |
| 198500 | 0-25 | 0/38/22 | 25 | 16,7% |
| 198600 | 0-27 | 0/37/23 | 30 | 19,9% |

Chutes no maior patamar do nível 5: média ~30 (antes ~28,6), com 37, 35, 37 e 35 em sequência (197900–198200). Posse caiu um pouco: média ~16,6% (antes ~17,8%), mas 19,9% na 198600. 1 gol e 1 vitória (197600). Gols sofridos ~30 (estável). Total no nível 5: 62 gols e 28 vitórias. Treino (últimas 500): 0-289, 135 chutes, posse 15,0%. Container sem erro (4 dias). Segue no nível 5, sem mudanças.
### v27 — avaliações 198700–199800 (seg 21/12, 16h13)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 198700 | **1-29** | **1**/32/27 | 26 | 18,0% |
| 198800 | 0-32 | 0/30/30 | 34 | 17,5% |
| 198900 | 0-37 | 0/25/35 | 44 | 18,1% |
| 199000 | 0-37 | 0/28/32 | 33 | 18,3% |
| 199100 | 0-29 | 0/36/24 | 26 | 18,7% |
| 199200 | 0-29 | 0/34/26 | 26 | 19,1% |
| 199300 | 0-31 | 0/32/28 | 24 | 15,7% |
| 199400 | 0-33 | 0/29/31 | 29 | 17,4% |
| 199500 | 0-30 | 0/35/25 | 28 | 17,4% |
| 199600 | 0-36 | 0/28/32 | 28 | 18,2% |
| 199700 | 0-29 | 0/33/27 | 30 | 18,5% |
| 199800 | 0-27 | 0/34/26 | 30 | 18,5% |

Posse subiu: média ~17,9% (antes ~16,6%), 11 de 12 acima de 17%. Chutes altos: média ~30 (estável), 44 na 198900 (igualou o recorde). 1 gol e 1 vitória (198700). Gols sofridos ~31,6. Total no nível 5: 63 gols e 29 vitórias. Treino (últimas 500): 0-309, **168 chutes** (recorde no treino), posse 15,7% (recorde no treino). Container sem erro (4 dias). Segue no nível 5, sem mudanças.
### v27 — avaliações 199900–201000 (seg 21/12, 18h15)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 199900 | **1-29** | **1**/31/28 | 26 | 16,5% |
| 200000 | **1-24** | 0/39/21 | 23 | 17,4% |
| 200100 | **1-32** | 0/34/26 | 33 | 17,6% |
| 200200 | 0-28 | 0/39/21 | 21 | 17,8% |
| 200300 | 0-27 | 0/36/24 | 30 | 16,5% |
| 200400 | 0-32 | 0/34/26 | 29 | 16,7% |
| 200500 | 0-28 | 0/36/24 | 33 | 17,4% |
| 200600 | 0-29 | 0/33/27 | 32 | 16,3% |
| 200700 | 0-28 | 0/34/26 | 30 | 19,5% |
| 200800 | **1-26** | 0/37/23 | 33 | 17,4% |
| 200900 | 0-21 | 0/42/18 | 28 | 15,7% |
| 201000 | 0-27 | 0/36/24 | 28 | 16,1% |

Defesa no melhor patamar do nível 5: gols sofridos ~27,6 (antes ~31,6), empates ~36 (antes ~31); 200900 com 0-21, 42 empates e só 18 derrotas. 4 gols e 1 vitória (199900; gols também na 200000, 200100 e 200800). Chutes: média ~29 (antes ~30), estáveis. Posse: média ~17,1% (antes ~17,9%), com 19,5% na 200700. Total no nível 5: 67 gols e 30 vitórias. Treino (últimas 500): 0-290, 134 chutes, posse 14,6%. Container sem erro (4 dias). Segue no nível 5, sem mudanças.
### v27 — avaliações 201100–202300 (seg 21/12, 20h17)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 201100 | 0-28 | 0/33/27 | 29 | 16,0% |
| 201200 | 0-28 | 0/34/26 | 31 | 16,5% |
| 201300 | 0-32 | 0/34/26 | 29 | 17,7% |
| 201400 | 0-22 | 0/40/20 | 28 | 16,4% |
| 201500 | 0-25 | 0/37/23 | 31 | 17,9% |
| 201600 | 0-30 | 0/34/26 | 31 | 16,1% |
| 201700 | 0-30 | 0/33/27 | 31 | 16,3% |
| 201800 | **2-28** | **1**/35/24 | 32 | 18,1% |
| 201900 | 0-35 | 0/28/32 | 41 | 16,3% |
| 202000 | 0-26 | 0/35/25 | 28 | 17,5% |
| 202100 | 0-29 | 0/32/28 | 33 | 15,8% |
| 202200 | 0-31 | 0/30/30 | 28 | 16,3% |
| 202300 | 0-39 | 0/24/36 | 44 | 18,2% |

**Chutes no maior patamar do nível 5: média ~32** (antes ~29), todas as avaliações com 28 ou mais, 41 na 201900 e 44 na 202300 (igualou o recorde). Posse: média ~16,9% (antes ~17,1%), estável. 2 gols e 1 vitória (201800). Gols sofridos ~29,5; empates ~33. Total no nível 5: 69 gols e 31 vitórias. Treino (últimas 500): 1-301, 159 chutes, posse 15,2%. Container sem erro (4 dias). Lenovo fora: push pendente desde 199900. Segue no nível 5, sem mudanças.
### v27 — avaliações 202400–203500 (seg 21/12, 22h23)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 202400 | 0-32 | 0/34/26 | 35 | 17,9% |
| 202500 | 0-24 | 0/37/23 | 29 | 16,7% |
| 202600 | 0-23 | 0/39/21 | 28 | 16,8% |
| 202700 | 0-37 | 0/28/32 | 33 | 16,5% |
| 202800 | 0-31 | 0/32/28 | 32 | 18,0% |
| 202900 | 0-27 | 0/34/26 | 35 | 17,5% |
| 203000 | 0-32 | 0/32/28 | 37 | 16,2% |
| 203100 | 0-26 | 0/36/24 | 32 | 18,3% |
| 203200 | 0-27 | 0/33/27 | 29 | 17,4% |
| 203300 | 0-33 | 0/31/29 | 32 | 17,9% |
| 203400 | 0-28 | 0/32/28 | 30 | 17,4% |
| 203500 | 0-29 | 0/35/25 | 30 | 17,3% |

Chutes altos: média ~32 (estável no maior patamar), todas com 28 ou mais. Posse subiu: média ~17,3% (antes ~16,9%). Sem gols neste bloco. Gols sofridos ~29. Total no nível 5: 69 gols e 31 vitórias. O túnel de acesso ao Pichau caiu ~22h17 (o treino continuou normalmente); o Max reiniciou o rd-tunnel. Container sem erro (4 dias). Segue no nível 5, sem mudanças.

### v27 — avaliações 203600–204700 (ter 22/12, 0h20)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 203600 | **1-28** | **1**/34/25 | 29 | 15,6% |
| 203700 | 0-33 | 0/30/30 | 31 | 16,1% |
| 203800 | 0-30 | 0/32/28 | 31 | 17,7% |
| 203900 | 0-30 | 0/36/24 | 32 | 17,4% |
| 204000 | 0-30 | 0/33/27 | 33 | 17,2% |
| 204100 | 0-34 | 0/29/31 | 35 | 16,5% |
| 204200 | 0-31 | 0/30/30 | 38 | 17,0% |
| 204300 | 0-34 | 0/28/32 | 38 | 17,8% |
| 204400 | **1-24** | **1**/37/22 | 31 | 18,6% |
| 204500 | 0-32 | 0/34/26 | 37 | 18,7% |
| 204600 | 0-25 | 0/38/22 | 26 | 19,3% |
| 204700 | 0-41 | 0/28/32 | 38 | 17,1% |

**Chutes no maior patamar do nível 5: média ~33** (antes ~32), 35–38 em seis avaliações. Posse subiu: média ~17,4% (antes ~17,3%), 19,3% na 204600. 2 gols e 2 vitórias (203600 e 204400). Gols sofridos ~31. Total no nível 5: 71 gols e 33 vitórias. Treino (últimas 500): 1-295, **189 chutes** (recorde no treino), posse 15,5%. Container sem erro (4 dias). Lenovo fora: push pendente desde 199900. Segue no nível 5, sem mudanças.
### v27 — avaliações 204800–205900 (ter 22/12, 2h21)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 204800 | 0-25 | 0/36/24 | 30 | 17,9% |
| 204900 | **1-31** | **1**/30/29 | 30 | 16,6% |
| 205000 | 0-46 | 0/19/41 | 36 | 18,3% |
| 205100 | 0-36 | 0/28/32 | 36 | 14,8% |
| 205200 | 0-30 | 0/35/25 | 28 | 15,8% |
| 205300 | 0-29 | 0/33/27 | 33 | 13,9% |
| 205400 | 0-32 | 0/32/28 | 33 | 16,0% |
| 205500 | 0-19 | 0/42/18 | 22 | 14,6% |
| 205600 | 0-36 | 0/30/30 | 32 | 17,6% |
| 205700 | 0-32 | 0/29/31 | 35 | 18,6% |
| 205800 | 0-24 | 0/38/22 | 24 | 15,5% |
| 205900 | 0-28 | 0/34/26 | 23 | 16,0% |

Chutes recuaram: média ~30 (antes ~33), ainda altos. Posse caiu: média ~16,3% (antes ~17,4%). 1 gol e 1 vitória (204900). Gols sofridos ~31; 205500 com 0-19, 42 empates (menos gols sofridos numa avaliação no nível 5; não virou nova melhor porque 1-20 tem o mesmo saldo e mais gols). Total no nível 5: 72 gols e 34 vitórias. Treino (últimas 500): 0-292, 165 chutes, posse 14,7%. Container sem erro (4 dias). Lenovo fora: push pendente desde 199900. Segue no nível 5, sem mudanças.
### v27 — avaliações 206000–207200 (ter 22/12, 4h23)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 206000 | 0-28 | 0/39/21 | 23 | 16,7% |
| 206100 | 0-32 | 0/31/29 | 39 | 16,5% |
| 206200 | 0-25 | 0/37/23 | 30 | 17,6% |
| 206300 | 0-36 | 0/26/34 | 37 | 18,7% |
| 206400 | 0-30 | 0/33/27 | 30 | 16,3% |
| 206500 | 0-33 | 0/30/30 | 33 | 18,6% |
| 206600 | 0-30 | 0/32/28 | 30 | 16,9% |
| 206700 | 0-28 | 0/35/25 | 25 | 17,0% |
| 206800 | **1-39** | 0/26/34 | 34 | 16,5% |
| 206900 | **1-39** | **1**/27/32 | 36 | 19,1% |
| 207000 | 0-34 | 0/29/31 | 32 | 16,8% |
| 207100 | **1-43** | **1**/25/34 | 45 | 17,1% |
| 207200 | 0-31 | 0/31/29 | 29 | 17,7% |

Chutes voltaram a subir: média ~32,5 (antes ~30), **recorde de 45 chutes na 207100** (antes 44). Posse subiu: média ~17,3% (antes ~16,3%), 19,1% na 206900. 3 gols e 2 vitórias (206900 e 207100; gol também na 206800). Gols sofridos ~33 (antes ~31). Total no nível 5: 75 gols e 36 vitórias. Treino (últimas 500): 1-294, 138 chutes, posse 13,7%. Container sem erro (4 dias). Lenovo fora: push pendente desde 199900. Segue no nível 5, sem mudanças.
### v27 — avaliações 207300–209600 (ter 22/12, 8h27)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 207300 | 0-23 | 0/39/21 | 23 | 14,4% |
| 207400 | **4-34** | **1**/30/29 | 39 | 16,7% |
| 207500 | 0-30 | 0/32/28 | 29 | 17,7% |
| 207600 | **2-26** | **2**/33/25 | 31 | 19,1% |
| 207700 | **1-24** | **1**/38/21 | 26 | 19,1% |
| 207800 | **1-24** | **1**/36/23 | 24 | 14,9% |
| 207900 | **1-28** | **1**/34/25 | 31 | 17,6% |
| 208000 | **1-25** | **1**/35/24 | 29 | 18,1% |
| 208100 | **1-29** | **1**/32/27 | 33 | 17,2% |
| 208200 | **1-37** | **1**/26/33 | 35 | 18,5% |
| 208300 | **1-38** | **1**/25/34 | 31 | 19,3% |
| 208400 | 0-34 | 0/28/32 | 32 | 16,7% |
| 208500 | **1-38** | 0/25/35 | 41 | 18,2% |
| 208600 | **1-38** | 0/29/31 | 36 | 19,4% |
| 208700 | **1-34** | 0/31/29 | 35 | 16,9% |
| 208800 | **1-35** | **1**/28/31 | 33 | 16,8% |
| 208900 | 0-30 | 0/35/25 | 30 | 17,2% |
| 209000 | **1-41** | 0/25/35 | 37 | 17,2% |
| 209100 | 0-39 | 0/26/34 | 41 | 17,5% |
| 209200 | **1-34** | 0/30/30 | 42 | 16,8% |
| 209300 | **1-26** | **1**/34/25 | 28 | 17,7% |
| 209400 | **1-29** | **1**/32/27 | 24 | 16,3% |
| 209500 | 0-35 | 0/26/34 | 38 | 17,8% |
| 209600 | 0-28 | 0/36/24 | 32 | 16,5% |

**Salto de gols:** 21 gols e 13 vitórias em 24 avaliações (antes 3 gols e 2 vitórias em 13). Gol em 18 das 24; 11 seguidas com gol de 207600 a 208300. **Recorde de 4 gols numa avaliação (207400)**. Chutes: média ~32,5 (estáveis no maior patamar), 41–42 em três avaliações. Posse: média ~17,4% (estável), 19,4% na 208600. Gols sofridos ~31,6. Total no nível 5: 96 gols e 49 vitórias. Treino (últimas 500): 1-278, 139 chutes, posse 14,3%. O Pichau ficou sem acesso de ~6h25 até ~8h27 (túnel); o treino não parou. Container sem erro (4 dias). Lenovo fora: push pendente desde 199900. Segue no nível 5, sem mudanças.
### v27 — avaliações 209700–210900 (ter 22/12, 10h28)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 209700 | **1-16** | **1**/44/15 | 24 | 17,9% |
| 209800 | **1-29** | **1**/33/26 | 27 | 18,7% |
| 209900 | 0-19 | 0/43/17 | 26 | 20,0% |
| 210000 | 0-20 | 0/40/20 | 27 | 17,2% |
| 210100 | 0-27 | 0/34/26 | 36 | 18,3% |
| 210200 | 0-30 | 0/35/25 | 30 | 17,7% |
| 210300 | 0-23 | 0/39/21 | 30 | 17,1% |
| 210400 | **2-27** | **2**/32/26 | 32 | 18,5% |
| 210500 | 0-27 | 0/35/25 | 31 | 18,2% |
| 210600 | 0-33 | 0/32/28 | 34 | 17,3% |
| 210700 | 0-25 | 0/36/24 | 24 | 16,6% |
| 210800 | 0-27 | 0/37/23 | 32 | 17,2% |
| 210900 | 0-32 | 0/28/32 | 35 | 16,5% |

**Nova melhor do nível 5: 209700 (1-16, V/E/D 1/44/15)** — saldo -15, ainda negativo, então não copiei como rede_v27_*; está em rede_melhor.pt. Defesa no melhor patamar: gols sofridos ~25,8 (antes ~31,6), empates ~36. Posse subiu: média ~17,8% (antes ~17,4%), 20,0% na 209900. Chutes: média ~30 (antes ~32,5). 4 gols e 4 vitórias (209700, 209800, 210400 com 2). Total no nível 5: 100 gols e 53 vitórias. Treino (últimas 500): 0-275, 147 chutes, posse 14,7%. Vídeos de 3 partidas (rede 210279): 0x0, 0x1, 0x0. Container sem erro (4 dias). Lenovo fora: push pendente desde 199900. Segue no nível 5, sem mudanças.
### v27 — avaliações 211000–212100 (ter 22/12, 12h29)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 211000 | 0-31 | 0/34/26 | 29 | 18,3% |
| 211100 | 0-35 | 0/28/32 | 32 | 16,9% |
| 211200 | **1-22** | **1**/39/20 | 28 | 15,7% |
| 211300 | **1-27** | **1**/36/23 | 28 | 14,6% |
| 211400 | **1-34** | 0/30/30 | 36 | 16,4% |
| 211500 | **1-30** | **1**/29/30 | 26 | 15,5% |
| 211600 | 0-35 | 0/31/29 | 30 | 17,5% |
| 211700 | **1-34** | 0/33/27 | 34 | 18,5% |
| 211800 | 0-36 | 0/27/33 | 39 | 17,0% |
| 211900 | **1-33** | **1**/28/31 | 35 | 18,7% |
| 212000 | **1-25** | 0/38/22 | 32 | 17,3% |
| 212100 | **1-31** | **1**/28/31 | 31 | 18,1% |

8 gols e 5 vitórias em 12 avaliações (gol em 8 delas). Chutes subiram: média ~32 (antes ~30), 39 na 211800. Posse: média ~17,0% (antes ~17,8%). Gols sofridos voltaram a ~31 (antes ~25,8). Total no nível 5: 108 gols e 58 vitórias. Treino (últimas 500): 5-304, 167 chutes, posse 15,4%. Container sem erro (4 dias). Segue no nível 5, sem mudanças.
### v27 — avaliações 212200–213300 (ter 22/12, 14h31)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 212200 | **1-27** | **1**/32/27 | 30 | 17,6% |
| 212300 | **1-32** | 0/32/28 | 27 | 15,9% |
| 212400 | **3-29** | **2**/34/24 | 36 | 16,7% |
| 212500 | **2-30** | 0/33/27 | 31 | 15,6% |
| 212600 | **1-25** | **1**/36/23 | 27 | 14,8% |
| 212700 | **1-32** | **1**/31/28 | 34 | 15,7% |
| 212800 | **1-33** | **1**/29/30 | 31 | 16,5% |
| 212900 | **1-22** | **1**/40/19 | 24 | 15,5% |
| 213000 | **1-30** | 0/34/26 | 31 | 16,6% |
| 213100 | **1-34** | 0/31/29 | 32 | 18,1% |
| 213200 | **1-29** | **1**/33/26 | 28 | 18,5% |
| 213300 | **1-25** | **1**/36/23 | 28 | 18,2% |

**Gol em todas as 12 avaliações**: 15 gols e 9 vitórias (212400 com 3 gols e 2 vitórias). Chutes: média ~30 (antes ~32). Posse: média ~16,6% (antes ~17,0%). Gols sofridos caíram: ~29 (antes ~31). Total no nível 5: 123 gols e 67 vitórias. Treino (últimas 500): 4-317, 167 chutes, posse 15,1%. Container sem erro (5 dias). Segue no nível 5, sem mudanças.
### v27 — avaliações 213400–214500 (ter 22/12, 16h33)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 213400 | **1-26** | **1**/35/24 | 30 | 17,9% |
| 213500 | **1-17** | **1**/44/15 | 18 | 17,8% |
| 213600 | **1-26** | **1**/34/25 | 19 | 16,7% |
| 213700 | **1-31** | **1**/33/26 | 32 | 15,1% |
| 213800 | **1-25** | **1**/35/24 | 31 | 15,2% |
| 213900 | 0-31 | 0/33/27 | 37 | 16,8% |
| 214000 | **1-28** | 0/35/25 | 26 | 15,7% |
| 214100 | **1-28** | 0/36/24 | 33 | 16,5% |
| 214200 | 0-26 | 0/35/25 | 26 | 16,2% |
| 214300 | 0-16 | 0/44/16 | 19 | 17,6% |
| 214400 | 0-29 | 0/34/26 | 31 | 16,2% |
| 214500 | **1-27** | 0/36/24 | 26 | 18,1% |

8 gols e 5 vitórias em 12 avaliações (gol em 8). Defesa no melhor patamar: gols sofridos ~25,8 (antes ~29), empates ~36; 213500 com 1-17 e 44 empates, 214300 com 0-16 (menos gols sofridos numa avaliação no nível 5). Chutes caíram: média ~27 (antes ~30). Posse: média ~16,7% (estável). Total no nível 5: 131 gols e 72 vitórias. Treino (últimas 500): 1-306, 148 chutes, posse 14,9%. Container sem erro (5 dias). Segue no nível 5, sem mudanças.
### v27 — avaliações 214600–215800 (ter 22/12, 18h35)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 214600 | **1-26** | **1**/35/24 | 27 | 15,2% |
| 214700 | **1-34** | **1**/30/29 | 32 | 16,4% |
| 214800 | **1-30** | 0/34/26 | 35 | 16,3% |
| 214900 | **1-28** | **1**/32/27 | 32 | 16,9% |
| 215000 | **1-23** | **1**/39/20 | 32 | 20,7% |
| 215100 | **1-24** | **1**/35/24 | 28 | 18,9% |
| 215200 | **1-16** | **1**/43/16 | 24 | 16,6% |
| 215300 | **1-33** | 0/33/27 | 34 | 18,3% |
| 215400 | **2-33** | **1**/31/28 | 35 | 16,6% |
| 215500 | **2-24** | 0/40/20 | 35 | 15,5% |
| 215600 | **1-21** | **1**/39/20 | 29 | 15,7% |
| 215700 | **1-27** | 0/34/26 | 35 | 16,0% |
| 215800 | **3-29** | **1**/33/26 | 37 | 16,0% |

**Gol em todas as 13 avaliações** de novo: 17 gols e 9 vitórias (215800 com 3 gols). **Recorde de posse: 20,7% na 215000** (antes 20,2%). Chutes voltaram a subir: média ~32 (antes ~27). Posse: média ~16,9% (estável). Gols sofridos ~27 (215200 com 1-16 e 43 empates, igual à melhor). Total no nível 5: 148 gols e 81 vitórias. Treino (últimas 500): 2-297, 176 chutes, posse 13,9%. O Pichau ficou inacessível ~17h55 (túnel caiu no meio de uma gravação) e voltou até 18h35; o treino não parou. Container sem erro (5 dias). Segue no nível 5, sem mudanças.
### v27 — avaliações 215900–217400 (ter 22/12, 21h15)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 215900 | **1-23** | **1**/36/23 | 31 | 16,0% |
| 216000 | **1-30** | **1**/33/26 | 30 | 17,9% |
| 216100 | **1-33** | **1**/29/30 | 38 | 16,7% |
| 216200 | **2-25** | **1**/38/21 | 31 | 17,6% |
| 216300 | **1-22** | **1**/38/21 | 27 | 17,3% |
| 216400 | **1-29** | **1**/32/27 | 36 | 17,1% |
| 216500 | **1-26** | **1**/34/25 | 34 | 15,8% |
| 216600 | 0-43 | 0/22/38 | 45 | 17,1% |
| 216700 | 0-25 | 0/37/23 | 34 | 15,9% |
| 216800 | **1-33** | 0/30/30 | 38 | 18,6% |
| 216900 | **1-25** | 0/40/20 | 30 | 17,1% |
| 217000 | **1-33** | 0/31/29 | 31 | 17,4% |
| 217100 | **1-25** | **1**/38/21 | 25 | 17,0% |
| 217200 | **1-34** | 0/32/28 | 33 | 16,4% |
| 217300 | **1-34** | **1**/29/30 | 36 | 18,1% |
| 217400 | **1-38** | 0/31/29 | 36 | 18,5% |

16 avaliações: 15 gols (gol em 14) e 9 vitórias. Chutes: média ~33 (45 na 216600, igualou o recorde). Posse: média ~17.2%. Gols sofridos ~30. Total no nível 5: 163 gols e 90 vitórias. O acesso ao Pichau ficou fora de ~20h37 até ~21h15 (tarefas rd-tunnel e monitor-agente reiniciadas pelo Max); o treino não parou. Container sem erro (5 dias). Segue no nível 5, sem mudanças.

### v27 — avaliações 217500–218200 (ter 22/12, 22h38)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 217500 | **1-30** | 0/36/24 | 41 | 17,1% |
| 217600 | **1-34** | **1**/31/28 | 36 | 16,6% |
| 217700 | 0-33 | 0/33/27 | 34 | 16,1% |
| 217800 | 0-47 | 0/22/38 | 44 | 18,7% |
| 217900 | **1-37** | 0/29/31 | 34 | 16,2% |
| 218000 | **1-26** | 0/38/22 | 29 | 18,5% |
| 218100 | **1-39** | 0/25/35 | 41 | 17,9% |
| 218200 | **1-26** | **1**/38/21 | 29 | 16,0% |

**Chutes no maior patamar do nível 5: média ~36** (antes ~33), 41, 44 e 41 em três avaliações. Posse: média ~17,1% (estável). 6 gols e 2 vitórias em 8 avaliações. Gols sofridos subiram: ~34 (antes ~30). Total no nível 5: 169 gols e 92 vitórias. Treino (últimas 500): 1-351, 183 chutes, posse 15,4%. Vídeos de 3 partidas (rede 217600): 0x1, 0x0, 0x0 (posse 26% na primeira). Container sem erro (5 dias). Segue no nível 5, sem mudanças.
### v27 — avaliações 218300–219300 (qua 23/12, 0h40)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 218300 | **1-18** | **1**/41/18 | 28 | 15,7% |
| 218400 | **1-32** | 0/34/26 | 34 | 17,3% |
| 218500 | **1-43** | 0/24/36 | 34 | 17,3% |
| 218600 | **2-32** | 0/34/26 | 36 | 16,2% |
| 218700 | **1-26** | 0/36/24 | 31 | 15,9% |
| 218800 | **1-31** | **1**/34/25 | 32 | 15,3% |
| 218900 | **1-27** | **1**/35/24 | 36 | 15,6% |
| 219000 | **1-30** | 0/34/26 | 32 | 16,2% |
| 219100 | **1-37** | **1**/30/29 | 40 | 17,3% |
| 219200 | **1-28** | 0/36/24 | 29 | 15,3% |
| 219300 | **2-27** | **1**/35/24 | 41 | 16,8% |

**Gol em todas as 11 avaliações**: 13 gols e 5 vitórias. Chutes: média ~34 (antes ~36), 40 e 41 nas 219100/219300. Posse caiu um pouco: média ~16,3% (antes ~17,1%). Gols sofridos caíram: ~30 (antes ~34); 218300 com 1-18 e 41 empates. Total no nível 5: 182 gols e 97 vitórias. Treino (últimas 500): 2-294, 141 chutes, posse 13,7%. Container sem erro (5 dias). Segue no nível 5, sem mudanças.
### v27 — avaliações 219400–220500 (qua 23/12, 2h42)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 219400 | **1-44** | 0/24/36 | 42 | 16,5% |
| 219500 | **1-27** | **1**/34/25 | 28 | 14,3% |
| 219600 | **1-29** | 0/38/22 | 25 | 14,3% |
| 219700 | **1-27** | 0/35/25 | 31 | 15,5% |
| 219800 | **1-30** | **1**/33/26 | 29 | 17,2% |
| 219900 | **1-33** | **1**/31/28 | 31 | 17,8% |
| 220000 | **1-34** | 0/30/30 | 35 | 16,9% |
| 220100 | **1-28** | **1**/32/27 | 39 | 19,5% |
| 220200 | **1-29** | 0/35/25 | 35 | 18,7% |
| 220300 | **1-30** | 0/33/27 | 33 | 17,6% |
| 220400 | **1-30** | **1**/31/28 | 33 | 16,9% |
| 220500 | **1-31** | **1**/32/27 | 37 | 17,5% |

**Gol em todas as 12 avaliações** de novo (23 seguidas com gol desde a 218300): 12 gols e 6 vitórias. Chutes: média ~33 (estável), 42 na 219400. Posse subiu: média ~16,9% (antes ~16,3%), 19,5% na 220100. Gols sofridos ~31. Total no nível 5: 194 gols e 103 vitórias. Treino (últimas 500): 7-295, 158 chutes, posse 15,7% (recorde no treino). Container sem erro (5 dias). Segue no nível 5, sem mudanças.
### v27 — avaliações 220600–221700 (qua 23/12, 4h44)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 220600 | **1-26** | 0/36/24 | 31 | 17,3% |
| 220700 | **1-28** | 0/34/26 | 29 | 15,1% |
| 220800 | **1-27** | 0/35/25 | 38 | 16,5% |
| 220900 | **1-35** | 0/33/27 | 36 | 18,7% |
| 221000 | **1-32** | 0/32/28 | 36 | 15,7% |
| 221100 | **1-32** | **1**/31/28 | 35 | 16,9% |
| 221200 | **1-29** | 0/36/24 | 31 | 17,1% |
| 221300 | **1-25** | 0/38/22 | 24 | 18,0% |
| 221400 | **1-27** | **1**/34/25 | 32 | 19,5% |
| 221500 | **1-25** | **1**/36/23 | 27 | 17,0% |
| 221600 | **1-28** | **1**/33/26 | 31 | 18,0% |
| 221700 | **1-25** | 0/37/23 | 34 | 18,7% |

**Gol em todas as 12 avaliações** de novo (35 seguidas com gol desde a 218300): 12 gols e 4 vitórias. Posse subiu: média ~17,4% (antes ~16,9%), 19,5% na 221400. Chutes: média ~32 (estável). Gols sofridos caíram: ~28 (antes ~31); empates ~35. Total no nível 5: 206 gols e 107 vitórias. Treino (últimas 500): 2-288, 161 chutes, posse 15,4%. Container sem erro (5 dias). Segue no nível 5, sem mudanças.
### v27 — avaliações 221800–222900 (qua 23/12, 6h46)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 221800 | **1-23** | **1**/39/20 | 24 | 18,5% |
| 221900 | **1-29** | **1**/34/25 | 32 | 19,4% |
| 222000 | **1-17** | **1**/42/17 | 30 | 18,8% |
| 222100 | **1-25** | 0/37/23 | 37 | 16,5% |
| 222200 | **1-28** | **1**/33/26 | 34 | 18,1% |
| 222300 | **1-38** | 0/29/31 | 38 | 18,1% |
| 222400 | **1-22** | **1**/40/19 | 24 | 18,5% |
| 222500 | **1-30** | **1**/31/28 | 32 | 17,4% |
| 222600 | **1-27** | 0/38/22 | 30 | 17,2% |
| 222700 | **1-25** | 0/38/22 | 30 | 19,1% |
| 222800 | **1-24** | **1**/38/21 | 30 | 17,2% |
| 222900 | **1-28** | **1**/32/27 | 41 | 18,3% |

**Gol em todas as 12 avaliações** de novo (47 seguidas com gol desde a 218300): 12 gols e 8 vitórias. **Posse no maior patamar do nível 5: média ~18,1%** (antes ~17,4%), todas acima de 16%. Chutes: média ~32 (estável), 41 na 222900. Gols sofridos caíram: ~26 (antes ~28); empates ~36; 222000 com 1-17 e 42 empates. Total no nível 5: 218 gols e 115 vitórias. Treino (últimas 500): 3-292, 168 chutes, posse 15,3%. Container sem erro (5 dias). Segue no nível 5, sem mudanças.
### v27 — avaliações 223000–224100 (qua 23/12, 8h48)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 223000 | **1-30** | **1**/29/30 | 33 | 17,6% |
| 223100 | **1-32** | 0/33/27 | 38 | 17,9% |
| 223200 | **1-26** | **1**/35/24 | 34 | 17,6% |
| 223300 | **1-32** | **1**/34/25 | 40 | 19,7% |
| 223400 | **1-44** | 0/24/36 | 44 | 19,1% |
| 223500 | **1-37** | 0/28/32 | 43 | 18,5% |
| 223600 | **1-30** | 0/34/26 | 36 | 19,2% |
| 223700 | **1-33** | 0/32/28 | 41 | 19,5% |
| 223800 | **1-27** | **1**/35/24 | 40 | 18,6% |
| 223900 | **1-27** | 0/34/26 | 33 | 17,4% |
| 224000 | **1-32** | **1**/29/30 | 33 | 17,5% |
| 224100 | **1-38** | 0/26/34 | 41 | 18,8% |

**Gol em todas as 12 avaliações** de novo (59 seguidas com gol desde a 218300): 12 gols e 5 vitórias. **Chutes e posse no maior patamar do nível 5:** chutes média ~38 (antes ~32), 40–44 em seis avaliações; posse média ~18,4% (antes ~18,1%), todas acima de 17%. Gols sofridos subiram: ~32 (antes ~26). Total no nível 5: 230 gols e 120 vitórias. Treino (últimas 500): 4-358, 175 chutes, posse 15,8% (recorde no treino). Container sem erro (5 dias). Segue no nível 5, sem mudanças.
### v27 — avaliações 224200–225300 (qua 23/12, 10h49)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 224200 | **1-29** | 0/34/26 | 35 | 19,0% |
| 224300 | **1-38** | 0/29/31 | 37 | 19,3% |
| 224400 | **1-33** | **1**/31/28 | 38 | 19,4% |
| 224500 | **1-38** | **1**/28/31 | 37 | 18,5% |
| 224600 | **1-25** | 0/36/24 | 31 | 16,8% |
| 224700 | **1-34** | **1**/29/30 | 30 | 18,0% |
| 224800 | **1-37** | **1**/27/32 | 34 | 19,2% |
| 224900 | **1-26** | **1**/35/24 | 38 | 18,5% |
| 225000 | **1-39** | 0/29/31 | 39 | 17,5% |
| 225100 | 0-28 | 0/36/24 | 29 | 16,7% |
| 225200 | **1-30** | **1**/33/26 | 29 | 17,2% |
| 225300 | **1-28** | **1**/33/26 | 39 | 17,4% |

11 gols e 7 vitórias (gol em 11 de 12; a sequência com gol parou em 68 na 225100). Posse estável no patamar alto: média ~18,1% (antes ~18,4%), 19,4% na 224400. Chutes: média ~35 (antes ~38). Gols sofridos ~32. Total no nível 5: 241 gols e 127 vitórias. Treino (últimas 500): 3-292, 151 chutes, posse 14,9%. Container sem erro (5 dias). Lenovo fora: push pendente desde 223000. Segue no nível 5, sem mudanças.
### v27 — avaliações 225400–226500 (qua 23/12, 12h50)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 225400 | **1-39** | 0/31/29 | 35 | 16,3% |
| 225500 | **1-23** | **1**/37/22 | 35 | 18,6% |
| 225600 | **1-32** | 0/31/29 | 42 | 19,3% |
| 225700 | **1-31** | **1**/31/28 | 45 | 17,3% |
| 225800 | **1-31** | 0/33/27 | 40 | 18,5% |
| 225900 | **2-34** | **1**/30/29 | 34 | 20,1% |
| 226000 | **1-36** | 0/27/33 | 34 | 20,5% |
| 226100 | 0-23 | 0/40/20 | 27 | 18,5% |
| 226200 | **1-25** | 0/40/20 | 36 | 18,6% |
| 226300 | **1-38** | **1**/27/32 | 40 | 20,4% |
| 226400 | **1-33** | **1**/27/32 | 38 | 17,5% |
| 226500 | **1-32** | 0/34/26 | 37 | 17,4% |

**Posse no maior patamar do nível 5: média ~18,6%** (antes ~18,1%), três avaliações acima de 20% (20,1%, 20,5%, 20,4%). **Chutes: média ~37** (antes ~35), 45 na 225700 (igualou o recorde). 12 gols e 5 vitórias (gol em 11 de 12). Gols sofridos ~31. Total no nível 5: 253 gols e 132 vitórias. Treino (últimas 500): 4-330, 178 chutes, posse 15,3%. Container sem erro (6 dias). Lenovo fora: push pendente desde 223000. Segue no nível 5, sem mudanças.
### v27 — avaliações 226600–227700 (qua 23/12, 14h51)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 226600 | **1-30** | 0/36/24 | 32 | 18,2% |
| 226700 | **1-34** | **1**/29/30 | 37 | 16,8% |
| 226800 | **1-24** | 0/38/22 | 31 | 17,5% |
| 226900 | **1-33** | **1**/31/28 | 34 | 16,3% |
| 227000 | **1-34** | **1**/28/31 | 41 | 17,4% |
| 227100 | **1-24** | **1**/37/22 | 26 | 16,2% |
| 227200 | **1-24** | **1**/38/21 | 29 | 16,7% |
| 227300 | **1-33** | **1**/29/30 | 33 | 17,8% |
| 227400 | **1-34** | **1**/31/28 | 32 | 17,4% |
| 227500 | **1-28** | 0/35/25 | 31 | 17,2% |
| 227600 | **1-25** | **1**/36/23 | 30 | 17,4% |
| 227700 | **1-39** | **1**/28/31 | 37 | 18,2% |

12 gols e **9 vitórias** (gol nas 12 avaliações; maior número de vitórias num bloco de 12). Gols sofridos caíram para ~30 (antes ~31). **Posse recuou para ~17,3%** (antes ~18,6%) e **chutes para ~33** (antes ~37). Total no nível 5: 265 gols e 141 vitórias. Treino (últimas 500): 4-296, 176 chutes, posse 15,2%. Container sem erro (6 dias). Lenovo fora: push pendente desde 223000. Segue no nível 5, sem mudanças.
### v27 — avaliações 227800–229000 (qua 23/12, 16h53)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 227800 | **1-29** | 0/37/23 | 39 | 17,3% |
| 227900 | **1-23** | 0/39/21 | 30 | 17,8% |
| 228000 | **1-35** | 0/30/30 | 36 | 16,7% |
| 228100 | **2-33** | 0/32/28 | 39 | 19,8% |
| 228200 | 0-25 | 0/37/23 | 33 | 17,2% |
| 228300 | **1-27** | **1**/34/25 | 33 | 17,7% |
| 228400 | **2-26** | 0/38/22 | 36 | 17,9% |
| 228500 | **1-24** | **1**/35/24 | 23 | 18,0% |
| 228600 | **2-29** | 0/34/26 | 30 | 17,7% |
| 228700 | **1-26** | 0/38/22 | 29 | 16,8% |
| 228800 | **1-33** | **1**/28/31 | 36 | 16,8% |
| 228900 | **1-29** | **1**/33/26 | 35 | 16,4% |
| 229000 | **1-28** | 0/37/23 | 28 | 16,4% |

15 gols em 13 avaliações (gol em 12) e 4 vitórias. **Gols sofridos caíram para ~28** (antes ~30), menor média de bloco no nível 5. **Posse estável em ~17,4%** (antes ~17,3%; 19,8% na 228100). **Chutes estáveis em ~33** (igual ao bloco anterior). Total no nível 5: 280 gols e 145 vitórias. Treino (últimas 500): 2-289, 135 chutes, posse 14,3%. Container sem erro (6 dias). Lenovo fora: push pendente desde 223000. Segue no nível 5, sem mudanças.
### v27 — avaliações 229100–230200 (qua 23/12, 18h54)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 229100 | **1-26** | 0/36/24 | 28 | 16,0% |
| 229200 | **4-39** | 0/28/32 | 42 | 18,3% |
| 229300 | **1-28** | 0/35/25 | 31 | 16,4% |
| 229400 | **1-34** | 0/30/30 | 30 | 16,6% |
| 229500 | **2-29** | **1**/33/26 | 36 | 16,9% |
| 229600 | **4-26** | **1**/37/22 | 25 | 18,3% |
| 229700 | **2-32** | **1**/32/27 | 36 | 16,3% |
| 229800 | **2-29** | 0/36/24 | 29 | 19,1% |
| 229900 | **2-33** | **1**/30/29 | 35 | 19,3% |
| 230000 | **1-37** | 0/29/31 | 45 | 19,1% |
| 230100 | **1-37** | **1**/26/33 | 28 | 19,8% |
| 230200 | **1-31** | **1**/32/27 | 38 | 19,2% |

**22 gols em 12 avaliações — maior número de gols num bloco no nível 5** (gol nas 12; 4 gols na 229200 e na 229600, igualando o recorde da 207400). 6 vitórias. **Chutes ~34** (antes ~33), **45 na 230000** (igualou o recorde). **Posse subiu para ~17,9%** (antes ~17,4%), com as 5 últimas avaliações entre 19,1% e 19,8%. Gols sofridos ~32 (antes ~28). Total no nível 5: 302 gols e 151 vitórias. Treino (últimas 500): 6-339, 166 chutes, posse 16,2% (maior do treino no nível 5). Container sem erro (6 dias). Lenovo fora: push pendente desde 223000. Segue no nível 5, sem mudanças.
### v27 — avaliações 230300–231400 (qua 23/12, 20h55)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 230300 | **1-18** | **1**/41/18 | 27 | 19,9% |
| 230400 | **1-20** | **1**/40/19 | 28 | 16,6% |
| 230500 | **2-28** | **2**/32/26 | 29 | 18,9% |
| 230600 | **3-23** | **1**/39/20 | 29 | 17,9% |
| 230700 | **2-34** | 0/30/30 | 37 | 18,2% |
| 230800 | **1-31** | 0/35/25 | 30 | 17,0% |
| 230900 | **2-27** | **1**/35/24 | 30 | 18,0% |
| 231000 | **2-36** | **1**/28/31 | 40 | 18,7% |
| 231100 | **1-34** | 0/31/29 | 38 | 17,1% |
| 231200 | **1-27** | **1**/35/24 | 29 | 18,6% |
| 231300 | **1-30** | **1**/31/28 | 30 | 16,8% |
| 231400 | **1-28** | **1**/32/27 | 34 | 17,4% |

18 gols e **10 vitórias** (maior número de vitórias num bloco de 12; gol nas 12). Gols sofridos ~28 (antes ~32), com 1-18 na 230300 e 1-20 na 230400. **Posse estável em ~17,9%** (19,9% na 230300). **Chutes ~32** (antes ~34; máximo 40 na 231000). Total no nível 5: 320 gols e 161 vitórias. Treino (últimas 500): 4-301, 137 chutes, posse 15,0%. Container sem erro (6 dias). Lenovo fora: push pendente desde 223000. Segue no nível 5, sem mudanças.
### v27 — avaliações 231500–232600 (qua 23/12, 22h56)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 231500 | **1-23** | **1**/37/22 | 23 | 18,1% |
| 231600 | **1-34** | 0/32/28 | 31 | 18,4% |
| 231700 | **1-36** | **1**/25/34 | 34 | 17,5% |
| 231800 | **1-29** | 0/37/23 | 31 | 18,3% |
| 231900 | 0-25 | 0/35/25 | 29 | 18,6% |
| 232000 | 0-37 | 0/27/33 | 44 | 16,3% |
| 232100 | **1-31** | **1**/31/28 | 36 | 16,6% |
| 232200 | **1-32** | 0/32/28 | 30 | 18,4% |
| 232300 | **1-27** | **1**/32/27 | 29 | 16,1% |
| 232400 | **1-38** | 0/28/32 | 33 | 16,7% |
| 232500 | **1-29** | **1**/34/25 | 31 | 16,3% |
| 232600 | **1-18** | **1**/42/17 | 26 | 15,7% |

10 gols e 6 vitórias (gol em 10 de 12). Gols sofridos ~30 (antes ~28); 1-18 na 232600. **Posse recuou para ~17,2%** (antes ~17,9%). **Chutes ~31** (antes ~32), com 44 na 232000. Vídeos da rede 232300 (qua 23/12 22h22): 3 trechos de 900 quadros, 0-0, 0-0 e 0-1, com 0–1 chute cada. Total no nível 5: 330 gols e 167 vitórias. Treino (últimas 500): 9-294, 146 chutes, posse 14,4%. Container sem erro (6 dias). Lenovo voltou: push de 223000 em diante neste commit. Segue no nível 5, sem mudanças.
### v27 — avaliações 232700–233800 (qui 24/12, 0h58)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 232700 | **1-25** | **1**/38/21 | 29 | 17,0% |
| 232800 | **1-28** | **1**/34/25 | 31 | 19,1% |
| 232900 | **1-31** | 0/34/26 | 35 | 17,4% |
| 233000 | **1-38** | **1**/27/32 | 39 | 19,4% |
| 233100 | **1-27** | 0/35/25 | 33 | 18,4% |
| 233200 | **1-26** | 0/38/22 | 33 | 17,9% |
| 233300 | **1-38** | 0/29/31 | 41 | 20,1% |
| 233400 | **1-33** | **1**/28/31 | 34 | 18,4% |
| 233500 | **1-31** | **1**/31/28 | 38 | 18,2% |
| 233600 | **1-31** | **1**/30/29 | 35 | 19,8% |
| 233700 | **1-36** | 0/28/32 | 33 | 17,8% |
| 233800 | **1-37** | **1**/26/33 | 33 | 18,1% |

12 gols e 7 vitórias (gol nas 12). **Posse voltou a subir: ~18,5%** (antes ~17,2%), com 20,1% na 233300. **Chutes subiram para ~34,5** (antes ~31), com 41 na 233300. Gols sofridos ~32 (antes ~30). Total no nível 5: 342 gols e 174 vitórias. Treino (últimas 500): 6-307, 169 chutes, posse 15,3%. Container sem erro (6 dias). Segue no nível 5, sem mudanças.
### v27 — avaliações 233900–235100 (qui 24/12, 3h)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 233900 | **1-36** | 0/31/29 | 39 | 16,7% |
| 234000 | **2-31** | 0/34/26 | 39 | 20,3% |
| 234100 | **1-31** | **1**/31/28 | 33 | 16,9% |
| 234200 | **1-24** | 0/38/22 | 31 | 16,4% |
| 234300 | **1-35** | **1**/29/30 | 33 | 16,5% |
| 234400 | **3-27** | **1**/35/24 | 31 | 17,4% |
| 234500 | **3-38** | 0/32/28 | 38 | 16,1% |
| 234600 | **3-38** | 0/33/27 | 36 | 17,4% |
| 234700 | **1-46** | **1**/21/38 | 44 | 18,7% |
| 234800 | **1-37** | 0/27/33 | 41 | 19,4% |
| 234900 | **1-40** | 0/23/37 | 36 | 19,2% |
| 235000 | **1-27** | **1**/36/23 | 31 | 19,2% |
| 235100 | **1-31** | **1**/33/26 | 35 | 18,1% |

20 gols em 13 avaliações (gol nas 13; 3 gols na 234400, 234500 e 234600) e 6 vitórias. **Chutes subiram para ~36** (antes ~34,5), com 44 na 234700. **Posse ~17,9%** (antes ~18,5%), com 20,3% na 234000. Gols sofridos ~34 (antes ~32), com 1-46 na 234700. Total no nível 5: 362 gols e 180 vitórias. Treino (últimas 500): 6-343, 168 chutes, posse 15,9%. Container sem erro (6 dias). Segue no nível 5, sem mudanças.
### v27 — avaliações 235200–236300 (qui 24/12, 5h02)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 235200 | **1-28** | 0/36/24 | 31 | 17,9% |
| 235300 | **1-39** | **1**/26/33 | 36 | 18,4% |
| 235400 | **1-37** | 0/27/33 | 38 | 18,3% |
| 235500 | **1-33** | **1**/31/28 | 40 | 18,6% |
| 235600 | **1-28** | 0/34/26 | 28 | 16,9% |
| 235700 | **1-29** | **1**/33/26 | 31 | 18,1% |
| 235800 | **1-33** | **1**/30/29 | 34 | 17,7% |
| 235900 | **1-34** | 0/31/29 | 35 | 18,9% |
| 236000 | **1-34** | 0/29/31 | 40 | 17,5% |
| 236100 | **1-26** | 0/39/21 | 28 | 16,3% |
| 236200 | **1-28** | **1**/33/26 | 26 | 18,0% |
| 236300 | **1-29** | **1**/33/26 | 35 | 19,0% |

12 gols e 6 vitórias (gol nas 12). **Chutes ~33,5** (antes ~36), com 40 na 235500 e na 236000. **Posse estável em ~18,0%** (antes ~17,9%), com 19,0% na 236300. Gols sofridos ~31,5 (antes ~34). Total no nível 5: 374 gols e 186 vitórias. Treino (últimas 500): 5-309, 170 chutes, posse 15,5%. Container sem erro (6 dias). Segue no nível 5, sem mudanças.
### v27 — avaliações 236400–237500 (qui 24/12, 7h04)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 236400 | **1-37** | 0/28/32 | 44 | 18,8% |
| 236500 | **1-35** | **1**/29/30 | 43 | 18,4% |
| 236600 | **1-38** | 0/30/30 | 39 | 17,0% |
| 236700 | **1-29** | **1**/31/28 | 34 | 19,7% |
| 236800 | **1-35** | 0/31/29 | 34 | 18,9% |
| 236900 | **1-37** | **1**/26/33 | 40 | 17,8% |
| 237000 | **1-40** | 0/28/32 | 36 | 17,6% |
| 237100 | **1-32** | **1**/28/31 | 36 | 17,0% |
| 237200 | **1-27** | 0/36/24 | 30 | 16,6% |
| 237300 | **1-25** | 0/39/21 | 32 | 17,2% |
| 237400 | **1-27** | **1**/34/25 | 33 | 16,8% |
| 237500 | **2-30** | **1**/35/24 | 29 | 17,2% |

13 gols e 6 vitórias (gol nas 12). **Chutes subiram para ~36** (antes ~33,5), com 44 na 236400 e 43 na 236500. **Posse ~17,8%** (antes ~18,0%), com 19,7% na 236700. Gols sofridos ~33 (antes ~31,5). Total no nível 5: 387 gols e 192 vitórias. Treino (últimas 500): 4-286, 150 chutes, posse 14,4%. Container sem erro (6 dias). Segue no nível 5, sem mudanças.
### v27 — avaliações 237600–238700 (qui 24/12, 9h06)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 237600 | **2-26** | **1**/39/20 | 28 | 16,5% |
| 237700 | **1-32** | 0/35/25 | 35 | 16,3% |
| 237800 | **1-27** | **1**/32/27 | 31 | 15,8% |
| 237900 | **1-30** | **1**/31/28 | 35 | 17,0% |
| 238000 | **1-34** | **1**/30/29 | 39 | 17,6% |
| 238100 | **1-25** | 0/38/22 | 31 | 17,5% |
| 238200 | **1-35** | 0/30/30 | 39 | 16,9% |
| 238300 | **1-25** | **1**/38/21 | 26 | 16,6% |
| 238400 | **1-29** | **1**/34/25 | 26 | 14,6% |
| 238500 | **1-28** | 0/34/26 | 29 | 18,6% |
| 238600 | **1-27** | 0/39/21 | 33 | 17,0% |
| 238700 | **1-30** | **1**/31/28 | 29 | 16,8% |

13 gols e 7 vitórias (gol nas 12). **Posse caiu para ~16,8%** (antes ~17,8%; menor média dos blocos desde 223000), com 14,6% na 238400. **Chutes caíram para ~32** (antes ~36), máximo 39. Gols sofridos ~29 (antes ~33). **Total no nível 5 passou de 400 gols: 400 gols e 199 vitórias.** Treino (últimas 500): 4-283, 142 chutes, posse 14,7%. Container sem erro (6 dias). Segue no nível 5, sem mudanças.
### v27 — avaliações 238800–240000 (qui 24/12, 11h08)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 238800 | **1-22** | **1**/39/20 | 23 | 16,9% |
| 238900 | **1-27** | **1**/35/24 | 35 | 18,2% |
| 239000 | **1-24** | 0/38/22 | 30 | 15,7% |
| 239100 | **1-25** | 0/37/23 | 31 | 15,6% |
| 239200 | **1-29** | **1**/30/29 | 36 | 17,3% |
| 239300 | **1-41** | 0/25/35 | 41 | 18,7% |
| 239400 | **1-32** | **1**/31/28 | 42 | 17,5% |
| 239500 | **1-25** | **1**/34/25 | 31 | 18,0% |
| 239600 | **1-38** | **1**/25/34 | 41 | 16,9% |
| 239700 | **1-30** | **1**/34/25 | 31 | 17,5% |
| 239800 | **1-32** | 0/29/31 | 42 | 17,9% |
| 239900 | **1-34** | **1**/28/31 | 40 | 16,8% |
| 240000 | **1-30** | 0/35/25 | 35 | 15,3% |

13 gols em 13 avaliações (gol em todas) e 8 vitórias. **Chutes voltaram a subir: ~35** (antes ~32), com 42 na 239400 e na 239800. **Posse ~17,1%** (antes ~16,8%; mínimo 15,3% na 240000). Gols sofridos ~30 (antes ~29). Total no nível 5: 413 gols e 207 vitórias. Treino (últimas 500): 3-347, 160 chutes, posse 15,0%. Container sem erro (6 dias). Segue no nível 5, sem mudanças.
### v27 — avaliações 240100–241200 (qui 24/12, 13h10)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 240100 | **1-33** | 0/32/28 | 30 | 19,2% |
| 240200 | **1-22** | 0/39/21 | 28 | 15,3% |
| 240300 | **1-37** | 0/30/30 | 38 | 16,6% |
| 240400 | **1-31** | **1**/30/29 | 32 | 17,7% |
| 240500 | **1-21** | 0/40/20 | 26 | 15,3% |
| 240600 | **1-25** | **1**/35/24 | 29 | 16,5% |
| 240700 | **1-36** | 0/33/27 | 33 | 17,1% |
| 240800 | **1-26** | **1**/33/26 | 30 | 17,6% |
| 240900 | **1-31** | 0/30/30 | 36 | 16,0% |
| 241000 | **1-32** | **1**/30/29 | 39 | 18,2% |
| 241100 | **1-23** | **1**/37/22 | 29 | 16,4% |
| 241200 | **1-29** | 0/34/26 | 32 | 18,3% |

12 gols e 5 vitórias (gol nas 12). **Chutes caíram para ~32** (antes ~35), máximo 39 na 241000. **Posse estável em ~17,0%** (antes ~17,1%; 19,2% na 240100, mínimo 15,3%). Gols sofridos ~29 (antes ~30). Total no nível 5: 425 gols e 212 vitórias. Treino (últimas 500): 7-301, 183 chutes, posse 14,8%. Container sem erro (7 dias). Segue no nível 5, sem mudanças.
### v27 — avaliações 241300–242400 (qui 24/12, 15h12)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 241300 | **1-22** | 0/41/19 | 29 | 15,3% |
| 241400 | **1-36** | 0/29/31 | 30 | 17,2% |
| 241500 | **1-20** | **1**/42/17 | 28 | 15,3% |
| 241600 | **1-27** | 0/34/26 | 35 | 17,5% |
| 241700 | **1-31** | 0/34/26 | 40 | 17,0% |
| 241800 | **1-29** | **1**/31/28 | 28 | 16,8% |
| 241900 | **1-25** | 0/40/20 | 24 | 18,4% |
| 242000 | **1-26** | 0/38/22 | 35 | 16,6% |
| 242100 | **2-37** | 0/29/31 | 31 | 17,7% |
| 242200 | **4-28** | **1**/35/24 | 33 | 15,6% |
| 242300 | **1-20** | **1**/42/17 | 23 | 16,5% |
| 242400 | **1-27** | **1**/35/24 | 28 | 16,5% |

16 gols e 5 vitórias (gol nas 12; 4 gols na 242200). **ATENÇÃO: posse caiu para ~16,7%** (antes ~17,0%; menor média dos blocos desde 223000; 15,3% na 241300 e 241500). **Chutes caíram pelo 2º bloco seguido: ~30** (antes ~32 e ~35), máximo 40 na 241700. Em compensação, **gols sofridos ~27, a menor média dos blocos desde 223000** (1-20 na 241500 e 242300), e empates subiram para ~36. Parece que a rede está fechando mais a defesa e atacando menos. Total no nível 5: 441 gols e 217 vitórias. Treino (últimas 500): 4-287, 134 chutes, posse 14,7%. Container sem erro (7 dias). Segue no nível 5, sem mudanças; avisado ao Max.
### v27 — avaliações 242500–243700 (qui 24/12, 17h14)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 242500 | **1-26** | 0/36/24 | 29 | 18,0% |
| 242600 | **1-31** | **1**/31/28 | 34 | 18,9% |
| 242700 | **1-33** | **1**/29/30 | 32 | 17,9% |
| 242800 | **1-27** | **1**/35/24 | 26 | 18,4% |
| 242900 | **1-26** | **1**/36/23 | 28 | 17,6% |
| 243000 | **1-31** | **1**/34/25 | 31 | 17,9% |
| 243100 | **1-31** | 0/34/26 | 29 | 19,4% |
| 243200 | **2-35** | **2**/27/31 | 31 | 18,2% |
| 243300 | **1-23** | **1**/37/22 | 30 | 17,3% |
| 243400 | **1-30** | 0/34/26 | 36 | 18,0% |
| 243500 | **1-30** | **1**/34/25 | 39 | 17,6% |
| 243600 | **1-27** | **1**/34/25 | 32 | 17,5% |
| 243700 | **1-32** | 0/31/29 | 31 | 17,9% |

14 gols em 13 avaliações (gol nas 13) e **10 vitórias**. **Posse voltou a subir: ~18,0%** (antes ~16,7%), todas as 13 acima de 17%, com 19,4% na 243100. **Chutes ~31** (antes ~30; parou de cair), com 39 na 243500. Gols sofridos ~29 (antes ~27). A queda do bloco anterior não se manteve. Total no nível 5: 455 gols e 227 vitórias. Treino (últimas 500): 3-301, 182 chutes, posse 15,2%. Container sem erro (7 dias). Segue no nível 5, sem mudanças.
### v27 — avaliações 243800–244900 (qui 24/12, 19h16)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 243800 | **1-27** | **1**/34/25 | 30 | 16,4% |
| 243900 | **1-24** | **1**/37/22 | 30 | 18,7% |
| 244000 | **1-28** | 0/36/24 | 25 | 17,6% |
| 244100 | **1-30** | 0/32/28 | 31 | 16,6% |
| 244200 | **2-29** | 0/34/26 | 20 | 16,5% |
| 244300 | **2-30** | **1**/35/24 | 24 | 17,4% |
| 244400 | **1-29** | 0/36/24 | 28 | 17,7% |
| 244500 | **1-33** | **1**/30/29 | 35 | 18,7% |
| 244600 | **1-29** | **1**/31/28 | 32 | 18,5% |
| 244700 | **1-38** | **1**/24/35 | 36 | 18,0% |
| 244800 | **2-29** | 0/35/25 | 31 | 17,1% |
| 244900 | **1-32** | 0/31/29 | 35 | 19,4% |

15 gols e 6 vitórias (gol nas 12). **ATENÇÃO: chutes caíram para ~30** (antes ~31; menor média dos blocos desde 223000), com 20 na 244200 e máximo 36. Nos últimos 5 blocos: 35 → 32 → 30 → 31 → 30. **Posse ~17,7%** (antes ~18,0%; 19,4% na 244900). Gols sofridos ~30 (antes ~29). Total no nível 5: 470 gols e 233 vitórias. Treino (últimas 500): 2-279, 156 chutes, posse 15,6%. Container sem erro (7 dias). Segue no nível 5, sem mudanças; avisado ao Max.
### v27 — avaliações 245000–246100 (qui 24/12, 21h18)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 245000 | **1-26** | **1**/36/23 | 27 | 17,8% |
| 245100 | **1-34** | **1**/30/29 | 38 | 18,7% |
| 245200 | **1-30** | **1**/32/27 | 32 | 19,1% |
| 245300 | **1-28** | **1**/35/24 | 31 | 18,7% |
| 245400 | **2-34** | 0/30/30 | 37 | 19,8% |
| 245500 | **2-27** | **1**/34/25 | 30 | 19,1% |
| 245600 | **1-23** | **1**/37/22 | 32 | 17,5% |
| 245700 | **1-28** | **1**/34/25 | 33 | 16,8% |
| 245800 | **1-30** | 0/36/24 | 31 | 18,3% |
| 245900 | **1-23** | **1**/40/19 | 27 | 17,1% |
| 246000 | **4-26** | **1**/39/20 | 30 | 16,0% |
| 246100 | **2-29** | **1**/32/27 | 37 | 17,2% |

18 gols e **10 vitórias** (gol nas 12; 4 gols na 246000). **Chutes subiram para ~32** (antes ~30), máximo 38 na 245100. **Posse subiu para ~18,0%** (antes ~17,7%), com 19,8% na 245400. Gols sofridos ~28 (antes ~30). A queda de chutes do bloco anterior não continuou. Total no nível 5: 488 gols e 243 vitórias. Treino (últimas 500): 4-294, 151 chutes, posse 14,2%. Container sem erro (7 dias). Segue no nível 5, sem mudanças.
### v27 — avaliações 246200–247400 (qui 24/12, 23h20)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 246200 | **1-31** | 0/34/26 | 38 | 16,7% |
| 246300 | **1-37** | 0/31/29 | 39 | 18,5% |
| 246400 | **2-29** | **1**/33/26 | 35 | 17,1% |
| 246500 | **1-32** | **1**/31/28 | 35 | 18,9% |
| 246600 | **1-30** | 0/34/26 | 34 | 18,9% |
| 246700 | **1-21** | **1**/38/21 | 27 | 18,6% |
| 246800 | **1-27** | **1**/35/24 | 26 | 16,4% |
| 246900 | **2-29** | **1**/31/28 | 38 | 18,1% |
| 247000 | **3-26** | 0/37/23 | 36 | 17,8% |
| 247100 | **1-30** | 0/32/28 | 30 | 18,4% |
| 247200 | **1-27** | 0/36/24 | 30 | 15,1% |
| 247300 | **1-20** | 0/41/19 | 26 | 15,5% |
| 247400 | **1-25** | **1**/35/24 | 30 | 16,6% |

17 gols em 13 avaliações (gol nas 13; 3 gols na 247000) e 6 vitórias. **Chutes ~32,6** (antes ~32), máximo 39 na 246300. **Posse ~17,4%** (antes ~18,0%), mais baixa nas 3 últimas (15,1%, 15,5% e 16,6%). Gols sofridos ~28 (igual). **Total no nível 5 passou de 500 gols: 505 gols e 249 vitórias.** Treino (últimas 500): 4-271, 161 chutes, posse 14,7%. Container sem erro (7 dias). Segue no nível 5, sem mudanças.
### v27 — avaliações 247500–248600 (sex 25/12, 1h22)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 247500 | **1-21** | 0/42/18 | 24 | 17,9% |
| 247600 | **1-24** | **1**/38/21 | 37 | 16,8% |
| 247700 | **1-34** | **1**/28/31 | 40 | 18,7% |
| 247800 | **1-41** | 0/25/35 | 39 | 19,8% |
| 247900 | **1-29** | **1**/32/27 | 36 | 18,2% |
| 248000 | **1-30** | 0/35/25 | 35 | 17,3% |
| 248100 | **1-29** | **1**/30/29 | 37 | 16,9% |
| 248200 | **1-25** | **1**/36/23 | 29 | 16,7% |
| 248300 | **1-30** | **1**/31/28 | 35 | 17,5% |
| 248400 | **1-19** | **1**/42/17 | 30 | 16,6% |
| 248500 | **1-23** | 0/40/20 | 31 | 17,8% |
| 248600 | **1-22** | 0/42/18 | 30 | 17,2% |

12 gols e 7 vitórias (gol nas 12). **Chutes subiram para ~33,6** (antes ~32,6), com 40 na 247700. **Posse ~17,6%** (antes ~17,4%), com 19,8% na 247800. **Gols sofridos ~27,2, a menor média dos blocos desde 223000** (1-19 na 248400; empates ~35). Total no nível 5: 517 gols e 256 vitórias. Treino (últimas 500): 4-283, 150 chutes, posse 14,7%. Container sem erro (7 dias). Segue no nível 5, sem mudanças.
### v27 — avaliações 248700–249800 (sex 25/12, 3h24)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 248700 | **1-30** | **1**/31/28 | 34 | 15,6% |
| 248800 | **1-28** | **1**/33/26 | 34 | 18,3% |
| 248900 | **1-25** | **1**/36/23 | 25 | 17,1% |
| 249000 | **3-40** | 0/34/26 | 33 | 18,2% |
| 249100 | **1-29** | **1**/32/27 | 29 | 15,6% |
| 249200 | **1-28** | 0/33/27 | 37 | 16,6% |
| 249300 | **1-30** | **1**/32/27 | 35 | 15,1% |
| 249400 | **1-33** | **1**/30/29 | 35 | 17,5% |
| 249500 | **1-29** | **1**/36/23 | 25 | 17,4% |
| 249600 | **1-33** | 0/32/28 | 34 | 19,2% |
| 249700 | **1-24** | 0/38/22 | 33 | 17,6% |
| 249800 | 0-36 | 0/27/33 | 32 | 17,6% |

13 gols e 7 vitórias (gol em 11 de 12; 3 gols na 249000). A 249800 ficou 0-36 e encerrou a sequência de **177 avaliações seguidas com gol** (232100–249700). **Chutes ~32** (antes ~33,6), máximo 37 na 249200. **Posse ~17,2%** (antes ~17,6%), mínimo 15,1% na 249300. Gols sofridos ~30 (antes ~27). Total no nível 5: 530 gols e 263 vitórias. Treino (últimas 500): **0-311**, 146 chutes, posse 15,3%. Container sem erro (7 dias). Segue no nível 5, sem mudanças.
### v27 — avaliações 249900–251100 (sex 25/12, 5h26)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 249900 | 0-30 | 0/34/26 | 33 | 15,8% |
| 250000 | 0-26 | 0/37/23 | 33 | 17,9% |
| 250100 | 0-24 | 0/38/22 | 23 | 18,7% |
| 250200 | **1-27** | 0/34/26 | 21 | 19,6% |
| 250300 | 0-31 | 0/34/26 | 26 | 18,1% |
| 250400 | 0-19 | 0/42/18 | 23 | 15,7% |
| 250500 | 0-24 | 0/38/22 | 20 | 16,6% |
| 250600 | 0-40 | 0/25/35 | 36 | 17,6% |
| 250700 | 0-28 | 0/33/27 | 31 | 17,0% |
| 250800 | 0-24 | 0/37/23 | 23 | 16,8% |
| 250900 | 0-32 | 0/31/29 | 22 | 17,7% |
| 251000 | 0-34 | 0/32/28 | 30 | 18,0% |
| 251100 | 0-31 | 0/37/23 | 32 | 18,6% |

**ATENÇÃO — queda forte no ataque:** só **1 gol em 13 avaliações** (gol só na 250200) e **0 vitórias**; 12 das 13 terminaram sem gol. **Chutes caíram para ~27** (antes ~32; menor média dos blocos desde 223000), com 20–23 em seis avaliações. **Posse ~17,5%** (antes ~17,2%; não caiu). Gols sofridos ~28,5 (antes ~30); empates ~35. No treino também: últimas 500 com 1-283 e 114 chutes (antes 146). A rede segura a bola, mas parou de finalizar. Total no nível 5: 531 gols e 263 vitórias. Container sem erro (7 dias). Segue no nível 5, sem mudanças; avisado ao Max.
### v27 — avaliações 251200–252300 (sex 25/12, 7h28)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 251200 | 0-24 | 0/38/22 | 30 | 17,0% |
| 251300 | 0-25 | 0/36/24 | 31 | 16,0% |
| 251400 | **2-32** | 0/33/27 | 26 | 18,3% |
| 251500 | 0-35 | 0/30/30 | 31 | 18,6% |
| 251600 | 0-27 | 0/35/25 | 26 | 16,3% |
| 251700 | 0-26 | 0/36/24 | 32 | 15,6% |
| 251800 | 0-26 | 0/34/26 | 30 | 16,6% |
| 251900 | **1-27** | 0/36/24 | 33 | 16,0% |
| 252000 | 0-28 | 0/35/25 | 31 | 18,1% |
| 252100 | 0-34 | 0/32/28 | 33 | 18,2% |
| 252200 | **2-34** | 0/32/28 | 36 | 18,1% |
| 252300 | 0-26 | 0/34/26 | 32 | 15,7% |

**Recuperação parcial, ainda abaixo do normal:** 5 gols em 12 (gol em 3: 251400, 251900 e 252200) e **0 vitórias** — já são 25 avaliações seguidas sem vitória (249900–252300). **Chutes voltaram para ~31** (antes ~27), máximo 36 na 252200. **Posse ~17,0%** (antes ~17,5%), mínimo 15,6%. Gols sofridos ~28,7. Treino (últimas 500): 3-314, 155 chutes (antes 114), posse 15,5%. Total no nível 5: 536 gols e 263 vitórias. Container sem erro (7 dias). Segue no nível 5, sem mudanças; avisado ao Max de novo.
### v27 — avaliações 252400–253500 (sex 25/12, 9h30)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 252400 | 0-28 | 0/35/25 | 33 | 15,5% |
| 252500 | 0-41 | 0/24/36 | 39 | 17,7% |
| 252600 | 0-37 | 0/30/30 | 37 | 18,2% |
| 252700 | **1-26** | 0/37/23 | 31 | 16,3% |
| 252800 | 0-29 | 0/35/25 | 31 | 17,2% |
| 252900 | 0-33 | 0/31/29 | 37 | 17,9% |
| 253000 | **1-27** | **1**/36/23 | 29 | 18,4% |
| 253100 | 0-30 | 0/31/29 | 29 | 18,2% |
| 253200 | 0-23 | 0/39/21 | 27 | 16,4% |
| 253300 | 0-29 | 0/35/25 | 35 | 18,3% |
| 253400 | 0-36 | 0/29/31 | 38 | 18,1% |
| 253500 | 0-28 | 0/33/27 | 31 | 18,0% |

**Ataque segue fraco:** 2 gols em 12 (252700 e 253000) e 1 vitória (253000, 1-27), que encerrou a sequência de 31 avaliações sem vitória (249900–252900). **Chutes voltaram ao normal: ~33** (antes ~31 e ~27), com 39 na 252500 — mas quase não viram gol. **Posse ~17,5%** (antes ~17,0%). Gols sofridos ~30,6 (antes ~28,7). Desde 249900: 8 gols em 37 avaliações (antes eram ~1 por avaliação). Treino (últimas 500): 3-292, 144 chutes, posse 15,4%. Total no nível 5: 538 gols e 264 vitórias. Container sem erro (7 dias). Segue no nível 5, sem mudanças; avisado ao Max de novo.
## v28 — histórico dos últimos 10 s na entrada da rede (sex 25/12, 10h35)

**Pedido do Max** (sex 25/12 9h51–9h57): "o modelo tem que conseguir ver mais pra trás para tomar uma melhor decisão"; escolheu a opção completa: bola + os 22 jogadores nos últimos 10 s.

**Contexto:** desde a 249900 o ataque caiu (8 gols em 37 avaliações, 31 sem vitória até a 253000), com chutes já de volta a ~33 e posse ~17,5%. A rede via só as 6 últimas telas (~0,4 s) + 58 números da RAM do momento atual.

**Mudança (só em `snesrl/run_dqn.py`; ambiente, recompensa, nível 5, taxa 2,5e-6 e epsilon iguais):**
- Vetor da RAM da rede: 58 → **518** = 58 atuais + (bola x, y + 22 jogadores x, y) = 46 números × 10 instantes (1, 2, …, 10 s atrás; 15 passos do ambiente por segundo). No começo da partida repete a primeira posição, como a pilha de telas.
- Calculado das 58 já guardadas: `Historico` (jogo) e `Memoria._rams` (replay e demos). O replay continua guardando 58 por tela.
- A rede da v27 é carregada com as 460 entradas novas da camada da RAM em **peso 0** (`expandir_ram_sd`), e os momentos do Adam ganham colunas zeradas (`expandir_ram_otimizador`): começa jogando exatamente como a v27.

**Teste antes de aplicar** (container separado, 1 CPU, rede da 253921): mesma nota (diferença 0,0) e mesma ação nas 225 decisões de uma partida; histórico do replay = histórico do jogo (diferença 0,0; "1 s atrás" = posição real 15 passos antes); 1 passo do Adam move os pesos novos; as 14 demos carregam com RAM 518.

**Backups (nada apagado):** `runs/dqn/rede_v27_final.pt` (rede da 254268), `runs/dqn/rede_melhor_v27.pt`, `v28/run_dqn_v27.py`.

**Aplicação:** `docker cp` do novo `run_dqn.py` (md5 18eac536…) para o container + cópia no host; `docker restart snesdqn` às 10h35 (aprovado pelo Max). Retomou da partida 254268; replay recomeçou vazio (treino voltou na 254273). Script de vídeo atualizado (`gravar_v28.py`).

**Como comparar:** avaliações da v28 contra as da v27 antes da queda (≈1 gol por avaliação, chutes ~33, posse ~17–18%) e depois (8 gols em 37).
### v27 — avaliações 253600–254200 (últimas da v27)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 253600 | 0-24 | 0/36/24 | 25 | 17,3% |
| 253700 | 0-26 | 0/37/23 | 28 | 17,2% |
| 253800 | 0-22 | 0/39/21 | 21 | 15,1% |
| 253900 | 0-19 | 0/41/19 | 19 | 16,7% |
| 254000 | 0-36 | 0/28/32 | 32 | 18,9% |
| 254100 | 0-33 | 0/30/30 | 30 | 19,3% |
| 254200 | 0-27 | 0/37/23 | 32 | 17,7% |

### v28 — avaliações 254300–254800 (sex 25/12, 11h32)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 254300 | 0-37 | 0/30/30 | 39 | 18,2% |
| 254400 | 0-29 | 0/32/28 | 24 | 17,9% |
| 254500 | 0-29 | 0/35/25 | 30 | 16,1% |
| 254600 | 0-32 | 0/33/27 | 29 | 16,1% |
| 254700 | 0-36 | 0/29/31 | 38 | 18,0% |
| 254800 | 0-23 | 0/38/22 | 26 | 17,6% |

**Últimas da v27 (253600–254200):** 7 avaliações, 0 gols, 0 vitórias, chutes ~27, posse ~17,5%, sofridos ~27. **Primeiras da v28 (254300–254800):** 6 avaliações, 0 gols, 0 vitórias, chutes ~31, posse ~17,3%, sofridos ~31 — ainda igual à v27, esperado: a v28 começou idêntica (pesos novos em 0) e roda há menos de 1 h. Sem gol em avaliação desde a 253000 (18 seguidas). Treino v28 (500 partidas): 0-302, 144 chutes, posse 15,2%. Total no nível 5: 538 gols e 264 vitórias. Container sem erro. Avaliar a v28 depois de ~10–15 avaliações.
### v28 — avaliações 254900–256000 (sex 25/12, 13h34)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 254900 | 0-30 | 0/32/28 | 32 | 17,6% |
| 255000 | 0-31 | 0/33/27 | 33 | 19,7% |
| 255100 | **2-26** | 0/37/23 | 32 | 18,1% |
| 255200 | 0-24 | 0/38/22 | 25 | 16,9% |
| 255300 | 0-29 | 0/33/27 | 27 | 17,5% |
| 255400 | 0-13 | 0/47/13 | 16 | 15,1% |
| 255500 | 0-33 | 0/28/32 | 29 | 16,9% |
| 255600 | 0-33 | 0/31/29 | 37 | 17,1% |
| 255700 | 0-26 | 0/39/21 | 34 | 19,0% |
| 255800 | 0-29 | 0/35/25 | 33 | 17,3% |
| 255900 | 0-24 | 0/37/23 | 25 | 16,7% |
| 256000 | 0-27 | 0/37/23 | 30 | 17,5% |

v28, 12 avaliações: **2 gols** (na 255100, primeiros desde a 253000), 0 vitórias. A **255400 (0-13, 47 empates) virou nova melhor** (saldo -13 > -15 da 209700) e sobrescreveu `rede_melhor.pt` (a da v27 está em `rede_melhor_v27.pt`); saldo negativo, não copiada como rede_v28. Foi um jogo de defesa: só 16 chutes e posse 15,1%. **Chutes ~29** (antes ~31), **posse ~17,4%** (antes ~17,3%), sofridos ~27 (antes ~31), empates ~36. Treino (últimas 500): 1-309, 158 chutes, posse 15,0%. Total no nível 5: 540 gols e 264 vitórias. Container sem erro (3 h). Ainda sem efeito claro do histórico (18 avaliações da v28).
## v28b — histórico numa camada própria, com taxa 20× maior (sex 25/12, 14h25)

**Pedido do Max** (sex 25/12 14h23): "Teste uma taxa maior".

**Motivo:** depois de ~2.300 partidas da v28 (254268–256576), os pesos do histórico estavam em ~1,1–1,2% do tamanho dos pesos da RAM, sem padrão entre 1 s e 10 s atrás; nas avaliações, nada mudou (gols ≈0, chutes ~29–32, posse ~17–18%). Com o Adam e taxa 2,5e-6, cada peso andaria até ~1,0 nesse tempo; andou ~0,002 — o sinal é fraco/ruidoso, e a taxa baixa limita ainda mais.

**Mudança (só em `snesrl/run_dqn.py`):** a camada da RAM de 518 entradas virou duas, somadas antes do ReLU (mesma conta): `ram` (58 entradas, com viés) e `hist` (460 entradas, sem viés). O Adam passou a ter 2 grupos: a rede toda com 2,5e-6 e `hist` com **`TAXA_HIST = 5e-5`**. O checkpoint da v28 é convertido (colunas 58.. viram `hist`; os momentos do Adam vão junto).

**Teste antes de aplicar** (container separado, rede da 256568): mesma ação nas 225 decisões de uma partida (diferença de nota 6e-6, arredondamento); grupos (18 parâmetros, 2,5e-6) e (1, 5e-5); em 20 passos `hist` mudou 20× mais que `ram`; recarregar no formato novo ok; `atualizar_dqn` com as demos ok; rede da v27 também converte (`hist` zerado).

**Backups:** `runs/dqn/rede_v28_final.pt` (rede da 256576), `runs/dqn/rede_melhor_v28.pt` (0-13 da 255400). Continuam `rede_v27_final.pt` e `rede_melhor_v27.pt`.

**Aplicação:** `docker cp` (md5 a32a7fc4…) + `docker restart snesdqn` às 14h25. Retomou da 256576. Script de vídeo aponta para a v28b.

**O que olhar:** se os pesos de `hist` crescem com padrão (mais peso em 1–3 s que em 10 s) e se chutes/gols sobem. Se as notas oscilarem demais ou os chutes caírem, baixar `TAXA_HIST` ou voltar para `rede_v28_final.pt`/`rede_v27_final.pt` (com aprovação do Max).
### v28 — avaliações 256100–256500 (últimas da v28)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 256100 | **1-32** | 0/32/28 | 33 | 17,1% |
| 256200 | 0-34 | 0/30/30 | 30 | 18,8% |
| 256300 | 0-31 | 0/35/25 | 28 | 19,2% |
| 256400 | 0-38 | 0/28/32 | 30 | 17,4% |
| 256500 | 0-35 | 0/30/30 | 38 | 18,3% |

### v28b — avaliações 256600–257200 (sex 25/12, 15h36)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 256600 | 0-27 | 0/36/24 | 32 | 17,2% |
| 256700 | 0-18 | 0/42/18 | 19 | 16,4% |
| 256800 | 0-37 | 0/29/31 | 34 | 16,9% |
| 256900 | 0-29 | 0/32/28 | 26 | 16,0% |
| 257000 | 0-34 | 0/32/28 | 30 | 16,4% |
| 257100 | 0-30 | 0/32/28 | 26 | 15,9% |
| 257200 | 0-32 | 0/34/26 | 26 | 15,8% |

**Últimas da v28 (256100–256500):** 1 gol, 0 vitórias, chutes ~32, posse ~18,2%, sofridos ~34. **Primeiras da v28b (256600–257200, 7 avaliações, ~1 h):** 0 gols, 0 vitórias, **chutes ~28** (caiu de ~32), **posse ~16,4%** (caiu de ~18,2%; as 4 últimas entre 15,8% e 16,4%), sofridos ~30. **Pesos do histórico:** subiram de ~1,2% para **6,8%** do tamanho dos da RAM em ~700 partidas (a taxa maior está agindo). Padrão ainda fraco: 1 s atrás 0,0132 e 10 s atrás 0,0126, meio ~0,011; bola 0,014 contra jogadores 0,011. Treino v28b (500): 1-316, 146 chutes, posse 14,8%, Q médio -2,0 (estável). Container sem erro. Total no nível 5: 541 gols e 264 vitórias. Posse e chutes caindo: avisado ao Max.
### v28b — avaliações 257300–258400 (sex 25/12, 17h38)

| partida | gols | V/E/D | chutes | posse |
|---|---|---|---|---|
| 257300 | 0-32 | 0/30/30 | 26 | 18,3% |
| 257400 | 0-34 | 0/29/31 | 38 | 17,5% |
| 257500 | **1-28** | 0/36/24 | 28 | 16,2% |
| 257600 | 0-27 | 0/36/24 | 27 | 16,3% |
| 257700 | 0-37 | 0/28/32 | 35 | 16,7% |
| 257800 | 0-30 | 0/35/25 | 27 | 14,8% |
| 257900 | 0-33 | 0/29/31 | 32 | 18,7% |
| 258000 | 0-37 | 0/31/29 | 39 | 16,7% |
| 258100 | 0-29 | 0/33/27 | 29 | 16,9% |
| 258200 | 0-25 | 0/36/24 | 27 | 17,4% |
| 258300 | 0-27 | 0/35/25 | 28 | 16,5% |
| 258400 | 0-25 | 0/38/22 | 28 | 18,5% |

1 gol (257500) e 0 vitórias. **Chutes voltaram para ~30** (antes ~28), com 39 na 258000. **Posse ~17,0%** (antes ~16,4%; mínimo 14,8% na 257800). Sofridos ~30. **Pesos do histórico: 10,4%** dos da RAM (antes 6,8%); começa a aparecer padrão: 1 s atrás pesa mais (0,0200) e cai até ~7 s (0,0168); a bola pesa mais que os jogadores (0,022 contra 0,017–0,018). Treino (500): 2-287, 139 chutes, posse 15,4%, Q médio -2,1 (estável). Container sem erro (3 h). Total no nível 5: 542 gols e 264 vitórias. A queda do bloco anterior não continuou; segue sem mudanças.