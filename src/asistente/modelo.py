"""Red nueva (la única que se entrena en la etapa 1).

LayerNorm -> Linear(264->oculto) -> ReLU -> Dropout -> núcleo temporal -> dos cabezas por tecla:
  - estado (B, T, 88, 4): sin nota, correcta, omitida, agregada
  - desviación (B, T, 88) en unidades de 100 ms (positivo = tarde)

Núcleos disponibles (todos vistos en clase, sin transformers):
  - gru / lstm: recurrentes, uni o bidireccionales. La bidireccional no es causal (usa el futuro
    de la ventana), por eso el aviso llega al terminar cada ventana.
  - mlp: sin contexto temporal (cada paso se decide solo). Línea base para medir cuánto aporta
    la recurrencia.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .config import Modelo
from .constantes import N_ENTRADA, N_PULSO, N_TECLAS, RAMAS


class AsistenteRitmo(nn.Module):
    def __init__(self, cfg: Modelo | None = None):
        super().__init__()
        cfg = cfg or Modelo()
        self.cfg = cfg
        h = cfg.oculto
        # Ablación de ramas: las entradas que no se usan se ponen en cero (la red no puede verlas).
        n_entrada = N_ENTRADA + (N_PULSO if "pulso" in cfg.entradas else 0)
        mascara = torch.zeros(n_entrada)
        for rama in cfg.entradas:
            mascara[RAMAS[rama]] = 1.0
        self.register_buffer("mascara", mascara)
        self.proy = nn.Sequential(nn.LayerNorm(n_entrada), nn.Linear(n_entrada, h), nn.ReLU(), nn.Dropout(cfg.dropout))
        if cfg.tipo in ("gru", "lstm"):
            rnn = nn.GRU if cfg.tipo == "gru" else nn.LSTM
            self.nucleo = rnn(
                h,
                h,
                num_layers=cfg.capas,
                batch_first=True,
                bidirectional=cfg.bidireccional,
                dropout=cfg.dropout if cfg.capas > 1 else 0.0,
            )
            salida = h * (2 if cfg.bidireccional else 1)
        elif cfg.tipo == "mlp":
            capas = []
            for _ in range(cfg.capas):
                capas += [nn.Linear(h, h), nn.ReLU(), nn.Dropout(cfg.dropout)]
            self.nucleo = nn.Sequential(*capas)
            salida = h
        else:
            raise ValueError(f"tipo de modelo desconocido: {cfg.tipo}")
        self.cab_estado = nn.Linear(salida, N_TECLAS * 4)
        self.cab_dev = nn.Linear(salida, N_TECLAS)

    def forward(self, x):  # x: (B, T, 264), o (B, T, 266) con la rama "pulso"
        z = self.proy(x * self.mascara)
        h = self.nucleo(z)[0] if isinstance(self.nucleo, nn.RNNBase) else self.nucleo(z)
        b, t, _ = h.shape
        return self.cab_estado(h).view(b, t, N_TECLAS, 4), self.cab_dev(h)


def n_parametros(modelo: nn.Module) -> int:
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)
