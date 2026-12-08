#!/usr/bin/env bash
# Treino como servico (EasyPanel, so CPU): prepara o ambiente Python no volume (uma vez), sobe a pagina
# de status na porta STATUS_PORT (padrao 7000) e treina sem parar, retomando do ultimo modelo salvo.
# Chamado pelo /start.sh do container a cada inicio; tudo fica em /workspace (volume), entao reiniciar
# ou refazer o deploy nao perde nada.
#
# Variaveis: NAME (padrao ppo3), ENVS (padrao 3 partidas em paralelo), STATUS_PORT, TB_PORT e TRAIN_ARGS
# (argumentos extras do train.py, ex.: "--obs pixels+ram --obs-size 128x112").
set -u
cd "$(dirname "$0")"
NAME="${NAME:-ppo3}"
ENVS="${ENVS:-3}"
VENV=/workspace/venv
RUN="runs/$NAME"
mkdir -p "$RUN"

if [ ! -f "$VENV/.pronto" ]; then
  echo "$(date -u +%FT%TZ) instalando dependencias (uma vez)" | tee -a "$RUN/train.log"
  python -m venv "$VENV" && "$VENV/bin/pip" install -q --upgrade pip \
    && "$VENV/bin/pip" install -q torch --index-url https://download.pytorch.org/whl/cpu \
    && "$VENV/bin/pip" install -q -r requirements-runpod.txt && touch "$VENV/.pronto" \
    || { echo "falha na instalacao" | tee -a "$RUN/train.log"; sleep 300; exit 1; }
fi
PY="$VENV/bin/python"
export OMP_NUM_THREADS="$ENVS" MKL_NUM_THREADS="$ENVS"

pkill -f status_server.py 2>/dev/null
nohup "$PY" -u scripts/status_server.py --name "$NAME" --port "${STATUS_PORT:-7000}" > "$RUN/status.log" 2>&1 &
# TensorBoard na porta TB_PORT (padrao 7006; 0 desliga)
if [ "${TB_PORT:-7006}" != 0 ]; then
  pkill -f "tensorboard.main" 2>/dev/null
  mkdir -p "$RUN/tb"
  nohup "$PY" -m tensorboard.main --logdir "$RUN/tb" --host 0.0.0.0 --port "${TB_PORT:-7006}" > "$RUN/tensorboard.log" 2>&1 &
fi

while true; do
  echo "$(date -u +%FT%TZ) inicio do treino $NAME, $ENVS partidas em paralelo" | tee -a "$RUN/train.log"
  "$PY" -u scripts/train.py --name "$NAME" --resume --envs "$ENVS" --rounds 100000 ${TRAIN_ARGS:-} \
      --save-every 5 --video-every 50 2>&1 | grep --line-buffered -v Map_LoROMMap >> "$RUN/train.log"
  echo "$(date -u +%FT%TZ) treino parou; recomeca em 60 s" | tee -a "$RUN/train.log"
  sleep 60
done
