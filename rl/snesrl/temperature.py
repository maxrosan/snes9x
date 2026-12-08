"""Temperatura por partida na coleta do PPO (exploracao): cada ambiente sorteia as jogadas com as probabilidades
da rede "achatadas" por um fator T (logits / T). T = 1 e o sorteio normal; T > 1 arrisca mais.

So o sorteio muda. O log-prob guardado para o PPO continua o da rede sem temperatura, entao a razao do PPO comeca
em 1 e as jogadas ousadas entram no gradiente como se a propria rede as tivesse escolhido (com T alto isso fica
enviesado; por isso T moderado). Treino (evaluate_actions), predict, watch.py e videos nao sao afetados: a
temperatura so vale enquanto `policy.temps` estiver definido, e o callback de rodadas so o define durante a coleta.
"""
from __future__ import annotations

import torch as th


def enable_temperature(policy) -> None:
    """Instala o sorteio com temperatura na politica (atributo da instancia, nao vai para o checkpoint).
    Depois disso, `policy.temps = tensor(n_envs)` liga e `policy.temps = None` desliga."""
    if getattr(policy, "_temp_enabled", False):
        return
    orig = policy._get_action_dist_from_latent
    policy.temps = None

    def patched(latent_pi):
        dist = orig(latent_pi)
        # o SB3 reaproveita o mesmo objeto de distribuicao em toda chamada (proba_distribution devolve self):
        # tira o sorteio com temperatura de uma chamada anterior antes de decidir
        dist.__dict__.pop("sample", None)
        t = policy.temps
        if t is None or latent_pi.shape[0] != len(t):
            return dist
        tt = t.to(latent_pi.device, latent_pi.dtype).unsqueeze(1)

        def sample():
            d = dist.distribution
            if isinstance(d, (list, tuple)):    # MultiDiscrete: uma Categorical por eixo (direcao, botao)
                return th.stack([th.distributions.Categorical(logits=x.logits / tt).sample() for x in d], dim=1)
            return th.distributions.Categorical(logits=d.logits / tt).sample()

        dist.sample = sample
        return dist

    policy._get_action_dist_from_latent = patched
    policy._temp_enabled = True
