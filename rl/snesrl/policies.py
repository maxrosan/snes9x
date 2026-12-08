"""Rede maior para a politica do PPO (--arch big no train.py) e a copia de pesos de uma rede padrao para ela.

Rede padrao do SB3 (MultiInputPolicy), usada ate o ppo13:
    imagem -> NatureCNN (3 convs + Linear 7680->256)  \
    RAM (232) crua --------------------------------------> 488 -> politica 64->64 / critico 64->64

Rede big (ppo14 em diante): a visao e a mesma; a RAM ganha um ramo proprio e as cabecas crescem:
    imagem -> NatureCNN (igual)                         \
    RAM (232) crua -------------------------------------->  744 -> politica 512->256 / critico 512->256
    RAM -> Linear 232->256, ReLU -> 256->256, ReLU -------/

A RAM crua continua entrando para que `widen_from` consiga copiar uma rede padrao sem mudar o que ela calcula
(Net2Net): os neuronios antigos recebem os pesos antigos e so as entradas antigas; os neuronios novos comecam
com peso de saida zero, entao na largada a rede big joga exatamente como a rede copiada.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch as th
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor, NatureCNN
from torch import nn

BIG_NET_ARCH = {"pi": [512, 256], "vf": [512, 256]}


class BigExtractor(BaseFeaturesExtractor):
    """Saida: [visao (256), RAM crua (232), RAM processada (ram_hidden)], nesta ordem."""

    def __init__(self, observation_space: gym.spaces.Dict, cnn_output_dim: int = 256, ram_hidden: int = 256,
                 normalized_image: bool = False):
        n_ram = int(np.prod(observation_space.spaces["ram"].shape))
        super().__init__(observation_space, features_dim=cnn_output_dim + n_ram + ram_hidden)
        self.pixels = NatureCNN(observation_space.spaces["pixels"], features_dim=cnn_output_dim,
                                normalized_image=normalized_image)
        self.ram_mlp = nn.Sequential(nn.Linear(n_ram, ram_hidden), nn.ReLU(),
                                     nn.Linear(ram_hidden, ram_hidden), nn.ReLU())

    def forward(self, obs: dict) -> th.Tensor:
        ram = obs["ram"].flatten(1)
        return th.cat([self.pixels(obs["pixels"]), ram, self.ram_mlp(ram)], dim=1)


def big_policy_kwargs() -> dict:
    return {"features_extractor_class": BigExtractor, "net_arch": BIG_NET_ARCH}


def _linears(seq: nn.Module) -> list[nn.Linear]:
    return [m for m in seq.modules() if isinstance(m, nn.Linear)]


@th.no_grad()
def widen_from(new_model, old_model) -> None:
    """Copia uma politica padrao (CombinedExtractor pixels+ram, cabecas pequenas) para a rede big de
    `new_model`, preservando exatamente as saidas (acoes e valor)."""
    new, old = new_model.policy, old_model.policy
    oe = old.features_extractor
    if list(oe.extractors.keys()) != ["pixels", "ram"]:
        raise ValueError(f"rede de origem inesperada: {list(oe.extractors.keys())}")
    new.features_extractor.pixels.load_state_dict(oe.extractors["pixels"].state_dict())

    for name in ("policy_net", "value_net"):
        nl = _linears(getattr(new.mlp_extractor, name))
        ol = _linears(getattr(old.mlp_extractor, name))
        if len(nl) != len(ol):
            raise ValueError(f"{name}: {len(ol)} camadas na origem, {len(nl)} na rede nova")
        for n, o in zip(nl, ol):
            oo, oi = o.weight.shape
            n.weight[:oo].zero_()                 # neuronio antigo: so as entradas antigas...
            n.weight[:oo, :oi] = o.weight         # ...com os pesos antigos
            n.bias[:oo] = o.bias
    for name in ("action_net", "value_net"):
        n, o = getattr(new, name), getattr(old, name)
        n.weight.zero_()                          # neuronios novos ainda nao influem na saida
        n.weight[:, :o.weight.shape[1]] = o.weight
        n.bias.copy_(o.bias)


@th.no_grad()
def max_output_diff(model_a, model_b, obs) -> tuple[float, float]:
    """Maior diferenca de probabilidade de acao e de valor entre dois modelos nas mesmas observacoes."""
    out = []
    for m in (model_a, model_b):
        o, _ = m.policy.obs_to_tensor(obs)
        dist = m.policy.get_distribution(o)
        probs = th.cat([d.probs for d in dist.distribution], dim=1)
        out.append((probs, m.policy.predict_values(o)))
    return (float((out[0][0] - out[1][0]).abs().max()), float((out[0][1] - out[1][1]).abs().max()))


# ---------------------------------------------------------------------------------------------- rede com memoria
# ppo17 em diante (--algo recurrent): RecurrentPPO (sb3-contrib) com a mesma visao (BigExtractor) e uma LSTM depois
# dela. A visao e o ramo da RAM sao copiados de um modelo big (ppo16); a LSTM e as cabecas comecam do zero e sao
# ensinadas primeiro a imitar esse modelo (snesrl/distill.py).
LSTM_HIDDEN = 512
LSTM_NET_ARCH = {"pi": [256], "vf": [256]}


def lstm_policy_kwargs(hidden: int = LSTM_HIDDEN) -> dict:
    return {"features_extractor_class": BigExtractor, "lstm_hidden_size": hidden, "net_arch": LSTM_NET_ARCH}


def ram_column_map(old_width: int, new_width: int, n_stack: int = 4) -> list[tuple[int, int]]:
    """(coluna nova, coluna antiga) do vetor da RAM empilhado: cada quadro ganhou colunas no fim (memoria explicita)."""
    return [(k * new_width + j, k * old_width + j) for k in range(n_stack) for j in range(old_width)]


@th.no_grad()
def copy_vision(student_model, teacher_model, old_width: int, new_width: int) -> None:
    """Copia a CNN e o ramo da RAM de um modelo big para o extrator do modelo novo. As colunas novas da RAM
    (memoria explicita) comecam com peso zero."""
    s = student_model.policy.features_extractor
    t = teacher_model.policy.features_extractor
    s.pixels.load_state_dict(t.pixels.state_dict())
    sl, tl = s.ram_mlp[0], t.ram_mlp[0]
    sl.weight.zero_()
    for new, old in ram_column_map(old_width, new_width):
        sl.weight[:, new] = tl.weight[:, old]
    sl.bias.copy_(tl.bias)
    s.ram_mlp[2].load_state_dict(t.ram_mlp[2].state_dict())


def is_recurrent_zip(path) -> bool:
    import json
    import zipfile
    with zipfile.ZipFile(path) as z:
        data = json.loads(z.read("data"))
    pc = json.dumps(data.get("policy_class", ""))
    return "Lstm" in pc or "sb3_contrib" in pc


def load_any(path, **kw):
    """Carrega um checkpoint PPO ou RecurrentPPO. Devolve (modelo, recorrente)."""
    if is_recurrent_zip(path):
        from sb3_contrib import RecurrentPPO
        return RecurrentPPO.load(path, **kw), True
    from stable_baselines3 import PPO
    return PPO.load(path, **kw), False
