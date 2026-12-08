"""Lotes do RecurrentPPO (sb3-contrib) com muitos episodios curtos, como os ataques de --attack-scenarios.

O sb3-contrib abre uma sequencia por episodio e completa todas com zeros ate o tamanho da maior: com ~25 ataques por
bloco, um lote de 450 decisoes vira mais de 1.800 telas passando pela rede (no Lenovo faltou memoria em 2026-12-01).
Aqui a sequencia so quebra na troca de ambiente e no comeco do lote; dentro dela, a propria politica zera a memoria
da LSTM onde `episode_starts` vale 1 (_process_sequence). As contas sao as mesmas, sem os zeros a mais.
"""

import numpy as np


def keep_short_episodes_together() -> None:
    from sb3_contrib.common.recurrent import buffers

    orig = buffers.create_sequencers
    if getattr(orig, "_junta_episodios", False):
        return

    def create_sequencers(episode_starts, env_change, device):
        return orig(np.zeros_like(episode_starts), env_change, device)

    create_sequencers._junta_episodios = True
    create_sequencers._original = orig
    buffers.create_sequencers = create_sequencers
