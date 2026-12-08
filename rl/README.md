# snesrl: snes9x como plataforma de Reinforcement Learning

O emulador roda sem janela pelo core libretro (`snes9x_libretro.dll`), controlado por Python.
Primeiro jogo: International Superstar Soccer Deluxe (Brasil x Argentina).

## Compilar o core (Windows, VS 2022 Build Tools)

O projeto pede o toolset v141_xp, o SDK 8.1 e o DirectX SDK (June 2010). Aqui usamos v143, o SDK 10 e
os headers do DirectX SDK extraídos em `_deps/dxsdk` (só o programa com janela precisa deles):

```powershell
$env:DXSDK_DIR = "D:\snesAgent\_deps\dxsdk\DXSDK\"
$msb = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\MSBuild\Current\Bin\MSBuild.exe"
& $msb libretro\libretro-win32.vcxproj /t:build "/p:Configuration=libretro Release;Platform=x64;PlatformToolset=v143;WindowsTargetPlatformVersion=10.0" /m
```

Saída: `libretro\x64\libretro Release\snes9x_libretro.dll` (ou defina `SNESRL_CORE` com outro caminho).

### Linux (para o RunPod)

A versão Linux já compilada fica em `bin/linux-x64/snes9x_libretro.so` e o `snesrl` a escolhe sozinho no
Linux. Foi compilada no WSL Ubuntu 22.04 (gcc 11.4) e exige glibc ≥ 2.29 (Ubuntu 20.04 ou mais novo).
Com o mesmo estado e as mesmas entradas, ela dá hashes de RAM e tela idênticos aos da DLL do Windows,
então os estados de `games/iss_deluxe/states/` servem nas duas plataformas (`scripts/crossplat_hash.py`).

Para recompilar: `git clone` do repositório dentro do Linux e `make -C libretro`.

Pacote para o RunPod (código, estados e a `.so`; a ROM só com `--with-rom`):

```powershell
.venv\Scripts\python.exe scripts\make_runpod_package.py          # gera ..\dist\snesrl-runpod.tar.gz
```

No pod (imagem `runpod/pytorch`), dentro de `/workspace`:

```bash
tar -xzf snesrl-runpod.tar.gz            # cria snesAgent/rl
mkdir -p snesAgent/roms                  # coloque a ROM aqui
cd snesAgent/rl && bash setup_runpod.sh  # instala dependências e testa
nohup python -u scripts/train.py --name ppo_runpod --envs $(nproc) --rounds 500 > runs_ppo_runpod.log 2>&1 &
```

#### Pod sem IP público (o caso comum na Community Cloud)

Sem IP público não há SCP/SSH direto. `scripts/runpod_create.ps1` cria o pod com um agente HTTP
(`scripts/pod_agent.py`, porta 7001, protegido por uma senha aleatória) e grava id e senha em
`%USERPROFILE%\.snesrl_runpod.json`. Com isso:

```powershell
pwsh scripts\runpod_pod.ps1 status                          # estado do pod (vCPUs, GPU, custo)
pwsh scripts\runpod_pod.ps1 upload ..\dist\snesrl-runpod.tar.gz
pwsh scripts\runpod_pod.ps1 run meu_script.sh               # roda um script bash no pod
pwsh -File scripts\sync_runpod.ps1 -Name ppo_runpod         # copia os resultados a cada 10 min
```

`run_runpod.sh` sobe o TensorBoard (porta 7006) e a página de status (porta 7000), treina com limite de
tempo e para o pod no fim. Links: `https://<id-do-pod>-7000.proxy.runpod.net/` (status) e
`https://<id-do-pod>-7006.proxy.runpod.net/` (TensorBoard). As portas 6006/8000/8001 já são usadas
pelo nginx da imagem `runpod/pytorch`.

### Treino como serviço no EasyPanel (só CPU)

Serviço `botai/snesrl` no painel `easypanel-max` (imagem `python:3.11-slim`, volume `/workspace`, limite de
3 CPUs e 4 GB). O `/start.sh` do container sobe o agente HTTP (`pod_agent.py`, porta 7001) e chama
`run_service.sh`, que instala as dependências no volume na primeira vez, sobe a página de status (porta 7000)
e treina sem parar com `--resume` (variáveis `NAME` e `ENVS` no env do serviço).

- Acompanhar: https://botai-snesrl.uuclvw.easypanel.host/
- Agente (envio de arquivos e comandos): https://botai-snesrl-agent.uuclvw.easypanel.host/ com o cabeçalho
  `X-Token` guardado em `%USERPROFILE%\.snesrl_easypanel.json`.
- Atualizar o código: `scripts\make_runpod_package.py --with-rom`, enviar com `PUT /upload/`, extrair em
  `/workspace` com `POST /run` e reiniciar o serviço no painel.
- Trazer o modelo de volta: `GET /tar?path=snesAgent/rl/runs/ppo3`.

### Treino no Pichau (Docker dentro do WSL)

Desde 2026-11-19 o treino `ppo3` roda no Pichau, no Docker do WSL `Ubuntu-24.04` (usuário `max`), e o
serviço `botai/snesrl` do EasyPanel está parado. Container `snesrl` (imagem `python:3.11-slim`,
`--restart unless-stopped`, 10 CPUs, 10 GB, `ENVS=8`), com `~/snesrl` montado em `/workspace` e o mesmo
`run_service.sh`. Página de status: http://localhost:7010/ no próprio Pichau.

```powershell
ssh pichau "wsl -d Ubuntu-24.04 -- tail -n 5 /home/max/snesrl/snesAgent/rl/runs/ppo3/train.log"
ssh pichau "wsl -d Ubuntu-24.04 -- docker stop snesrl"      # parar (docker start snesrl retoma)
```

Desde 2026-11-20 o `ppo3` está parado (rodada 3609) e o treino `ppo4` (tela 128×112 + vetor da RAM, nova
recompensa) roda no container `snesrl-ppo4`: mesma imagem e volume, 10 CPUs, 12 GB, `ENVS=8`,
`TRAIN_ARGS="--obs pixels+ram --obs-size 128x112"`, página de status em http://localhost:7011/ no Pichau.
Log em `runs/ppo4/train.log`; parar com `docker stop snesrl-ppo4`.

Desde 2026-11-20 (noite) o `ppo4` está parado (com `--restart no`) e o treino `ppo7` (pontuação só pelo
placar e regra do goleiro, ver Recompensa) roda no container `snesrl-ppo7`: 10 CPUs, 12 GB, `ENVS=8`,
`TRAIN_ARGS="--obs pixels+ram --obs-size 128x112 --action single"`. O contêiner publica a página de status
(porta 7000) como 7011 e o TensorBoard (`TB_PORT`, 7006) como 7016 no Pichau. Para acompanhar do Lenovo
como no RunPod:

```powershell
pwsh -File scripts\pichau_view.ps1 -Name ppo7      # túnel SSH: status em http://localhost:7011/, TensorBoard em http://localhost:7016/
```

O script também copia `runs/ppo7` (sem os `round_*.zip`) para este PC a cada 10 minutos; fecha com Ctrl+C.

Desde 2026-11-21 o `ppo7` está parado (`--restart no`) e roda o `ppo8` no container `snesrl-ppo8`, nas mesmas
portas, com a pontuação nova e imitação das partidas de humano:
`TRAIN_ARGS="--obs pixels+ram --obs-size 128x112 --action single --demos demos"`. Acompanhar com
`pwsh -File scripts\pichau_view.ps1`.

O `ppo8` chegou a 0,9 gol por partida (rodadas 330–390), mas quando o peso da imitação zerou (rodada 400) parou
de chutar e passou a farmar a posse (46%, 0,01 gol por partida); o approx_kl estava em 0,4–0,5 com lr 2,5e-4.
Desde 2026-11-21 roda o `ppo9` (container `snesrl-ppo9`, mesmas portas; `ppo8` parado com `--restart no`),
que começa do `runs/ppo8/ckpt/round_00340.zip` com posse 0,002, imitação fixa em 0,15 e passos menores:
`TRAIN_ARGS="... --demos demos --init runs/ppo8/ckpt/round_00340.zip --lr 1e-4 --target-kl 0.03 --bc-coef 0.15 --bc-min 0.15"`.
`--lr` e `--target-kl` também valem com `--resume`.

Em 2026-11-22, na rodada ~2400, o `ppo9` fazia 2,65 x 0,07 contra a Argentina (82% de vitórias, 40 partidas), mas
só 0,65 x 0,20 contra o México e 0,82 x 0,15 contra a Colômbia: tinha aprendido a vencer aquela Argentina, não a
jogar. Desde então roda o `ppo10` (container `snesrl-ppo10`, mesmas portas; `ppo9` parado com `--restart no`), que
começa do `runs/ppo9/ckpt/round_02595.zip` e sorteia a cada partida um dos 35 adversários no nível 5 (o mais
difícil), com o resto igual ao `ppo9`:
`TRAIN_ARGS="... --init runs/ppo9/ckpt/round_02595.zip --lr 1e-4 --target-kl 0.03 --bc-coef 0.15 --bc-min 0.15 --opponents all --level 5"`.
Os estados vêm de `scripts/make_opponent_states.py --level 5` (`games/iss_deluxe/states/lvl5/<time>/`), e o
placar de cada partida, com o adversário, fica em `runs/ppo10/matches.csv`. Nas métricas, "ARG" passa a ser o
adversário sorteado.

No nível 5 o `ppo10` quase não marcava (0,02 gol por partida nas 27 primeiras rodadas, nenhuma vitória). Desde
2026-11-22 roda o `ppo11` (container `snesrl-ppo11`, mesmas portas; `ppo10` parado com `--restart no`), que também
começa do `runs/ppo9/ckpt/round_02595.zip`, com os 35 adversários e um currículo de níveis (`--level 1-5`):
começa só no nível 1 e libera o próximo quando, nas últimas 160 partidas no nível mais alto liberado, vence 60% ou
mais e faz 1 gol ou mais por partida (`--promote-matches`, `--promote-wins`, `--promote-goals`). Depois de liberado,
o nível mais alto fica com 60% das partidas e os mais fáceis dividem o resto (`--top-share`). O nível atual fica
em `runs/ppo11/curriculum.json`, a subida aparece no `train.log` e no TensorBoard (`curriculo/*`), e o
`matches.csv` ganhou a coluna `nivel`. Estados: `make_opponent_states.py --level N` para N = 1..5.
O `ppo11` subiu para o nível 2 e, na rodada 284, para o 3, mas travou nele (0,06 gol por partida e 4% de vitórias
no nível 3) e passou a piorar também nos níveis 1 e 2, porque 60% das partidas eram no nível em que não marcava.
Desde 2026-11-22 roda o `ppo13` (container `snesrl-ppo13`; `ppo11` e o `ppo12`, que durou 12 rodadas, parados com
`--restart no`), que começa do `runs/ppo11/ckpt/round_00280.zip` (antes da piora) e, em vez do currículo, sorteia o
nível de cada rodada entre fácil (1), intermediário (3) e difícil (5), 1/3 para cada:
`TRAIN_ARGS="... --init runs/ppo11/ckpt/round_00280.zip ... --opponents all --level 1,3,5 --level-weights 1,1,1"`.
As 8 partidas da rodada jogam no mesmo nível: cada ambiente sorteia com a semente (`--seed`, número da partida) e
cada um joga exatamente 1 partida por rodada (`set_level_schedule` no `ISSEnv`). O nível de cada rodada aparece no
`train.log`, na coluna `nivel` do `progress.csv` e na página de status (tabela por nível e últimas rodadas); o
TensorBoard tem `nivel_<N>/gols_bra`, `gols_adv` e `vitorias`. O padrão do `pichau_view.ps1` agora é `-Name ppo13`.

A página de status (`status_server.py`) abre com uma partida **ao vivo**: o `last.zip` mais novo jogando em tempo
real (MJPEG em `/live.mjpg`, 30 fps; placar, adversário, nível e rodada do modelo em `/live.json`), recarregado a cada
partida, contra um adversário e um nível (1, 3 ou 5) sorteados (`scripts/live_player.py`). Só joga enquanto alguém
assiste e para 90 s depois. O resto da página se atualiza sozinho a cada 60 s sem recarregar o vídeo. O placar da
legenda é o certo: depois de cada gol o ambiente recarrega o estado da saída de bola e o placar da tela volta a 0-0.

Na rodada 485 o `ppo13` estava estável no nível 1 (~1,2 gol, 65% de vitórias), subindo devagar no 3 (0,20 gol, 16%)
e parado no 5 (0,02 gol). Desde 2026-11-22 roda o `ppo14` (container `snesrl-ppo14`; `ppo13` parado com
`--restart no`), com a **rede big** de `snesrl/policies.py` (`--arch big`, 3,2 M de parâmetros contra 2,1 M): a
visão é a mesma, a RAM ganha um ramo próprio (232->256->256) e as cabeças passam de 64->64 para 512->256. A parte que
decide sobe de ~70 mil para ~1,1 M de parâmetros, com ~3% a mais de processador. `--widen-from` copia a rede do
`ppo13` (rodada 485, em `runs/ppo14/init_ppo13.zip`) sem mudar o que ela calcula (Net2Net: neurônios novos começam
com peso de saída zero; o treino confere que a diferença das probabilidades é zero antes de seguir) e depois faz 500
lotes de pré-treino nas partidas de `demos/`. O resto é igual ao `ppo13`:
`TRAIN_ARGS="... --arch big --widen-from runs/ppo14/init_ppo13.zip --bc-pretrain 500 ... --level 1,3,5 --level-weights 1,1,1"`.
O `ppo14` superou o `ppo13` entre as rodadas ~2100 e ~2720 (nível 1: ~1,7 gol e 75% de vitórias; nível 3: ~0,22 gol
e 18%), mas a partir da ~2880 desandou: a entropia da política subiu de 0,28 para 2,4 (máximo ~3,8), os chutes
caíram e, na rodada 3835, fazia ~0,4 gol no nível 1. Causa provável: o bônus de entropia (`--ent 0.01`) passou a
dominar na rede maior; a imitação não segura porque só exige que a ação mais provável seja a humana.
Desde 2026-11-23 roda o `ppo15` (container `snesrl-ppo15`; `ppo14` parado com `--restart no`), que começa do
`runs/ppo14/ckpt/round_02720.zip` com o bônus de entropia 10x menor (`--init ... --ent 0.001`; o `train.py` agora
aplica `--ent` também ao retomar).

O `ppo15` repetiu a melhor fase do `ppo14` (nível 3: 0,30 gol e 23% de vitórias nas rodadas 61–120) com a entropia
estável (~0,6). Na rodada 190 recebeu 17 partidas jogadas pelo Max no nível 5 (`play_demo.py --nivel 5`, 2 vitórias,
nenhum gol sofrido); a imitação passou a ter 55% delas, o agente copiou o jogo cauteloso também no nível 1 (posse de
25% para 15%, ~0,2 gol) e o nível 1 já vinha caindo desde a rodada ~170.

Desde 2026-11-24 roda o `ppo16` (container `snesrl-ppo16`, **14 ambientes**, `--cpus 14 --memory 13g`; `ppo15`
parado com `--restart no`), do `runs/ppo15/ckpt/round_00165.zip`, com duas mudanças:
- **recompensa `--reward ppo16`** (`RewardConfig.ppo16()`), na escala do gol 50: gol +50 / sofrido −30, finalização
  +5 / do adversário −2, avanço +5 por campo (recorde da posse), posse do adversário −0,01 por decisão, posse do
  Brasil 0; **roubada ativa** (desarme direto pelo jogador controlado: o adversário estava com a bola na decisão
  anterior) +2,5 e recuperação sem mérito +0,5; **perder a bola** driblando ou em passe interceptado −1,5 (depois
  de chute, lançamento A ou chutão forçado não conta); passe certo +0,1 (só os 3 primeiros da posse), passe certo
  do adversário −0,1, **passe que tira adversários da jogada** +1,5 por adversário de linha a menos entre a bola e o
  gol (só o recorde da posse), **passe de jogador pressionado (adversário a < 48) para livre (ninguém a < 96)** +0,5;
  escanteio ±0,5, lateral ±0,1, falta sofrida +0,25 / cometida −0,5, cartão para o adversário +0,5 / para o Brasil −1
  (o detector não separa a cor; vermelho ainda sem detector). Estatísticas novas no log e no TensorBoard
  (`eventos/`): `roubada_ativa_bra`, `perda_bola`, `perda_apos_chute`, `passe_quebra_bra`, `adv_tirados_bra`,
  `passe_livre_bra`;
- **imitação por nível** (`--bc-by-level`): depois de cada rodada imita só as demos do nível mais alto que não passa
  do nível da rodada (nome `_n<N>_`; sem marca = nível 1). Níveis 1 e 3 imitam as 14 partidas antigas; o 5, as 17
  do nível 5.

Desde 2026-11-24 (tarde) roda o `ppo17` (container `snesrl-ppo17`, 14 ambientes; `ppo16` parado com `--restart no` na
rodada 1021), **com memória**:
- **LSTM** (`--algo recurrent --lstm 512`): `RecurrentPPO` do **sb3-contrib** (instalado no `/workspace/venv` do
  Pichau e no `.venv` local; está no `requirements-runpod.txt`) com a política `MultiInputLstmPolicy`. A visão é a
  mesma `BigExtractor`; depois dela, uma LSTM de 512 para a política e outra para o crítico, e cabeças de 256
  (`lstm_policy_kwargs` em `snesrl/policies.py`), 8,1 M de parâmetros. A memória zera no início de cada partida (não
  no gol). A imitação passa trechos contíguos de 32 decisões das demos (`bc_steps_recurrent`).
- **Memória explícita** (`--memory`, `ISSEnv(memory=True)`): 30 números a mais por quadro no vetor da RAM (88 em vez
  de 58): placar e saldo; as 3 últimas finalizações do Brasil (de onde saiu o chute, resultado — gol, defesa,
  linha/trave, bloqueada — e há quanto tempo); bolas perdidas na defesa, no meio e no ataque. As demos não têm
  esses números (entram como zeros, memória vazia).
- **Destilação** (`--distill-from runs/ppo17/professor_ppo16.zip --distill-iters 60`, `snesrl/distill.py`): antes da
  1ª rodada, copia a visão e o ramo da RAM do `ppo16` (as colunas novas começam com peso zero) e ensina a LSTM e as
  cabeças a jogar como ele: o professor joga 256 decisões em cada um dos 14 ambientes e o aluno copia a distribuição
  de ações (KL) e o valor, em trechos de 64 decisões; ~37 s por iteração. Salva `ckpt/destilado.zip`.
- Recompensa `ppo16`, imitação por nível, `--ent 0.001`, níveis 1/3/5 sorteados por rodada, como no `ppo16`.
`watch.py` e a página ao vivo carregam PPO ou RecurrentPPO (`load_any`) e passam a memória entre as decisões; o
`watch.py` ganhou `--niveis 1,3,5 [--adversario ...]`. Para só jogar, o modelo é carregado sem o buffer de coleta do
treino (`custom_objects={"n_steps": 2, "batch_size": 2}`; o salvo ocupa ~2 GB com 14 ambientes).
O padrão do `pichau_view.ps1` agora é `-Name ppo17`.
Para trocar só a página sem parar o treino: matar dentro do contêiner o processo
`/workspace/venv/bin/python -u scripts/status_server.py` e subir de novo com `nohup` (o contêiner não tem `pkill`).

### Partidas de humano e imitação

`python scripts/play_demo.py` abre o jogo no mesmo ambiente do treino (ação `single`, 1 minuto, pontuação
padrão no canto da tela) e grava cada partida em `demos/demo_<data>_<placar>.npz` (tela, memória, ação e
recompensa de cada decisão; semente para reproduzir). Teclas: setas, S = chute, Z = passe, X = lançamento,
A = correr, P = pausa, Esc = sai. Com `--demos demos`, o `train.py` (ver `snesrl/demos.py`):
1. antes da 1ª rodada de um modelo novo, faz `--bc-pretrain` lotes (2000) ensinando a rede a prever a ação do
   humano (minimiza -log p(ação humana), com o otimizador do próprio PPO);
2. depois de cada atualização do PPO, faz `--bc-batches` lotes (50) do mesmo, com peso `--bc-coef` (1,0)
   caindo em linha reta até 0 em `--bc-rounds` rodadas (400), para o PPO não esquecer o que imitou.

## Ambiente Python

```powershell
cd rl
uv venv --python 3.12 .venv
uv pip install --python .venv -r requirements.txt
```

## Uso

```python
from snesrl import SnesCore, buttons_mask

core = SnesCore(r"..\roms\International Superstar Soccer Deluxe (USA).sfc")
core.step(buttons_mask("RIGHT", "B"), frames=4)   # segura os botões por 4 quadros
img = core.frame_rgb()                           # (224, 256, 3) uint8
ram = core.ram                                   # 128 KiB de WRAM ($7E0000-$7FFFFF), visão ao vivo
s = core.save_state(); core.load_state(s)        # save state em memória (< 1 ms)
```

Só há um emulador por processo (o core usa variáveis globais). Para partidas em paralelo, use um
processo por ambiente.

Teste: `.venv\Scripts\python.exe scripts\test_core.py <rom.sfc> [pasta_saida]`.

## ISS Deluxe: Brasil x Argentina

A ROM fica em `roms/International Superstar Soccer Deluxe (USA).sfc` (fora do git).

Estados iniciais (recriados do zero, de forma determinística, em ~3 s):

```powershell
.venv\Scripts\python.exe scripts\make_iss_states.py
```

| Estado | O que é |
|---|---|
| `games/iss_deluxe/states/bra_kickoff.state` | 0-0, 7:00, Brasil dá a saída |
| `games/iss_deluxe/states/arg_kickoff.state` | 0-0, 7:00, Argentina dá a saída |
| `games/iss_deluxe/states/pregame.state` | menu GAME START (para mudar formação, estratégia etc.) |

Configuração: nível 1 (CPU mais fácil), tempo de jogo 7 (o relógio anda 1 s por segundo de emulação),
estádio U.S.A, tempo bom, goleiro da CPU com habilidade 1, goleiro do Brasil automático.

Controles do jogo (controle 1): **A** lançamento alto, **B** passe rasteiro (sem direção levanta a bola:
cabeceio/bicicleta), **X** chute (força pelo tempo apertado), **Y** correr (gasta fôlego).

Jogar pelo teclado:

```powershell
.venv\Scripts\python.exe scripts\play.py --state bra_kickoff
```

Setas = direcional, Z = B (passe), X = A (lançamento), A = Y (correr), S = X (chute), Enter = START,
F5 volta ao início, F2/F4 salvam/carregam um estado rápido, Tab acelera, P pausa, Esc sai.
`--record arquivo.npz` grava os botões de cada quadro.

Navegar por script e tirar fotos: `scripts\nav.py` (veja a sintaxe das macros em `snesrl/macro.py`).

## Mapa da RAM

`snesrl/games/iss_ram.py` lê posições da bola e dos 22 jogadores, dono da bola, jogador controlado,
placar, relógio, bola em jogo e lado de ataque. Detalhes e grau de certeza em [docs/iss_ram.md](docs/iss_ram.md).

```python
from snesrl.games.iss_ram import read_state
s = read_state(core.ram)
s.ball, s.players, s.owner_team, s.controlled, s.score_bra, s.score_arg, s.clock_s, s.in_play
```

Teste: `.venv\Scripts\python.exe scripts\test_iss_ram.py`. Gravar RAM e tela para investigar outros
endereços: `scripts\record_ram.py`.

## Ambiente Gymnasium (`snesrl/envs/iss_env.py`)

```python
import snesrl.envs                      # registra "snesrl/ISS-BraArg-v0"
from snesrl.envs import ISSEnv, RewardConfig
env = ISSEnv(obs_type="pixels")         # ou "ram", "pixels+ram"
obs, info = env.reset(seed=0)
obs, r, terminated, truncated, info = env.step(env.action_space.sample())
```

- **Episódio:** 1 minuto de emulação (3600 quadros); começa em `bra_kickoff` ou `arg_kickoff` (sorteado)
  com 0–30 quadros parados aleatórios. Termina por `truncated` (tempo).
- **Ação:** `MultiDiscrete([9, 2, 2, 2, 2])` = direção (nada + 8) e A, B, X, Y apertados ou não.
  O agente decide a cada 4 quadros (~15 vezes por segundo); segurar um botão dá força ao chute.
- **Observação:** tela reduzida (`pixels`, padrão 84×84; `obs_size=(112, 128)` dá 128×112), vetor de 58
  números da RAM (`ram`) ou os dois (`pixels+ram`). O vetor vem em coordenadas do campo como na tela
  (x para a direita, y para baixo, centro em 0): bola (x, y, altura, velocidade), os 11 do Brasil, os 11
  da Argentina, lado do Brasil e lado da Argentina (−1 = defende o gol da esquerda, +1 = o da direita),
  posse (Brasil, Argentina, ninguém), jogador controlado, bola em jogo e fração do tempo.
- **Gol:** o ambiente pula comemoração e replay e recomeça na saída de bola (quem sofreu dá a saída). Placar
  do episódio em `info["score"]`.
- **Recompensa padrão** (`RewardConfig()`, desde 2026-11-21, treino `ppo9`; `RewardConfig.ppo8()` = posse 0,01):
  gol +10, gol levado -5, sem
  prêmio de resultado; finalização no gol +1, avanço além do ponto mais longe da posse +1 por campo, posse com
  jogador de linha +0,002 por decisão, roubada +0,2 (perder não desconta), passe 0. Nas partidas gravadas: humano
  +3,5 a +17, agente parado ou aleatório ~+1 antes dos gols levados. A tabela abaixo é a do `ppo7`
  (`RewardConfig.ppo7()`).
- **Recompensa do ppo7** (`RewardConfig.ppo7()`, 2026-11-20): só o placar.

  | evento | valor |
  |---|---|
  | gol do Brasil | +5 |
  | gol da Argentina | −5 |
  | vitória (no apito final) | +50 |
  | empate (no apito final) | +25 |
  | derrota (no apito final) | −50 |

  Todo o resto vale 0 e fica só como estatística. Com resultado na recompensa, o fim da partida é
  `terminated` (fim de verdade), não `truncated`. Motivo: no `ppo6` a posse pagava 0,01 por decisão sem teto
  e o agente aprendeu a ficar com a bola no goleiro (posse 50%, nenhum chute, nenhum gol).
- **Anti-cera** (o ambiente aperta os botões no lugar do agente): goleiro do Brasil com a bola por mais de
  3 s (`keeper_hold_steps=45`) dá um chutão para a frente (frente + A; com a bola na mão, A é o chutão até
  o meio-campo, B o arremesso curto, X e Y não fazem nada, e sem apertar nada ele fica com a bola para
  sempre). Bola parada com um jogador de linha do Brasil por mais de 3 s (`still_hold_steps=45`; na saída
  de bola o jogo espera ~20 s) vira um passe forçado (frente + B). Contagens `forcado_goleiro` e
  `forcado_parado`; o `progress.csv` também tem vitórias/empates/derrotas, `posse_goleiro` e
  `posse_defesa` (fração das decisões com a bola no goleiro e com o Brasil no próprio campo).
- **Cartão vermelho:** procurado em 54 cartões provocados de propósito (tempos inteiros de 7 min); todos
  foram amarelos. Sem um vermelho para comparar, não há detector, e `red_card` vale 0.
- **Incentivos do `ppo6`** (`RewardConfig.ppo6()`). Valores para o Brasil; um evento a favor da Argentina
  vale o mesmo com sinal trocado, salvo onde há valor separado "contra":

  | termo | a favor do Brasil | a favor da Argentina |
  |---|---|---|
  | gol | +5 | −5 |
  | finalização no gol (`shot_on_target`) | +0,3 | −0,3 |
  | posse com a bola andando, por decisão | +0,01 | −0,005 |
  | bola com o Brasil no campo adversário, por decisão (`half_step`) | +0,01 | — |
  | progresso da bola mantida pelo time (`ball_progress`, por campo inteiro) | +1,0 × avanço do Brasil | −1,0 × avanço da Argentina |
  | escanteio | +0,2 (ganhar) | −0,05 (ceder) |
  | lateral | 0 (ganhar) | −0,05 (ceder) |
  | falta sofrida (impedimento conta como falta) | +0,1 | −0,1 |
  | cartão para o adversário | +0,5 | −0,5 |

  Passe certo, roubada e perseguição continuam contados nas estatísticas, mas valem 0.
  `RewardConfig.ppo6()`, `RewardConfig.ppo5()` e `RewardConfig.legacy()` devolvem os valores dos treinos `ppo5` e `ppo3` (só os
  valores: o critério antigo de chute não existe mais).
  **Finalização** é medida pelo resultado, para os dois times, uma vez por bola solta: a bola que saiu do pé
  de um jogador do time (último dono), sem ninguém dominá-la nem um jogador de linha adversário desviá-la,
  (i) chega à linha de fundo dentro da boca do gol (279 ≤ y ≤ 366) e abaixo do travessão (z ≤ 50) sem
  virar gol (trave, linha), ou (ii) é defendida pelo goleiro adversário (ele vira dono ou dá o primeiro
  toque), vindo rápida (≥ 10 px por decisão em média), de até 600 px da linha, numa reta que passa pela
  boca do gol (+16 px), ou (iii) vira gol. O gol conta na estatística `chute`, mas não soma os 0,3 (o gol
  já paga 5; por isso o prêmio da linha espera 2 decisões para ver se a bola entrou). Bola recuada para o
  próprio goleiro não conta. Detalhe por tipo em `fin_gol_*`, `fin_linha_*`, `fin_defesa_*` e
  `fin_bloqueada_*` (finalizações desviadas por um adversário, que não contam).
  Cartão: contador em `$0DAE`, atribuído a quem fez a falta (só vimos cartões do Brasil; não está
  confirmado que os da Argentina passem por esse contador).
  Contagens em `info["event_counts"]`, no `progress.csv` e no TensorBoard (`eventos/`).
- **Monitoramento:** `info["unscored_goal_line"]` conta bolas que cruzaram a linha do gol argentino sem o
  placar mudar (se aparecer, o endereço do placar do Brasil está errado).

Teste: `.venv\Scripts\python.exe scripts\test_env.py`.

## Treinar e assistir

```powershell
.venv\Scripts\python.exe scripts\train.py --name ppo1 --envs 8 --rounds 500        # pixels (padrão)
.venv\Scripts\python.exe scripts\train.py --name ppo1 --resume                     # continua
.venv\Scripts\python.exe scripts\train.py --name ppo4 --obs pixels+ram --obs-size 128x112   # tela maior + vetor da RAM
.venv\Scripts\python.exe scripts\progress.py ppo1 --png curva.png                 # resumo do andamento
.venv\Scripts\python.exe scripts\watch.py --name ppo1                              # assiste em tempo real
.venv\Scripts\tensorboard.exe --logdir runs                                        # gráficos
```

Cada rodada = 8 partidas de 1 minuto em paralelo, depois uma atualização do PPO. Saídas em
`runs/<nome>/`: `ckpt/` (modelos), `videos/` (uma partida gravada a cada 25 rodadas), `tb/` e
`progress.csv`. O `watch.py` recarrega o modelo mais novo a cada partida, então dá para assistir
enquanto treina (Esc sai, Tab acelera, P pausa, N pula a partida). Velocidade medida neste PC (Ryzen 7 7735HS):
~1.200 quadros/s com 1 processo, ~3.800 quadros/s com 8 processos (≈1 partida de 1 minuto por segundo).

### Population Based Training (`scripts/pbt.py`)

Vários modelos PPO (membros) treinam em revezamento sobre as mesmas partidas paralelas; a cada geração os
piores copiam o modelo de um dos melhores e variam a taxa de aprendizado e a entropia. A nota de cada
membro é, por padrão (`--fitness saldo`), saldo de gols + 5 × posse do Brasil (fração), na média das
partidas das 2 últimas vezes que ele treinou; `--fitness reward` usa a recompensa por partida. Saídas em
`runs/<nome>/` (`members/`, `pbt.csv`, `progress.csv`, `tb/` com `partida/` e `eventos/`, `ckpt/best.zip`).

```powershell
.venv\Scripts\python.exe scripts\pbt.py --name pbt1 --envs 8 --members 4 --interval 5 --obs pixels+ram --obs-size 128x112 --action single
```
