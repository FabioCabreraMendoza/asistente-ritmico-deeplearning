"""Red nueva (la única que se entrena en la etapa 1).

LayerNorm -> Linear(264->oculto) -> ReLU -> Dropout -> núcleo temporal -> dos cabezas por tecla:
  - estado (B, T, 88, 4): sin nota, correcta, omitida, agregada
  - desviación (B, T, 88) en unidades de 100 ms (positivo = tarde), o (B, T, 88, K) logits por
    intervalo de ms si modelo.salida_dev = intervalos (ver `desviacion`)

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
from .constantes import N_ENTRADA, N_PULSO, N_TECLAS, RAMAS, UNIDAD_DEV_MS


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
        if cfg.salida_dev == "regresion":
            self.n_int = 1
        elif cfg.salida_dev == "intervalos":
            centros = torch.arange(-cfg.dev_max_ms, cfg.dev_max_ms + 1e-6, cfg.dev_paso_ms) / UNIDAD_DEV_MS
            self.register_buffer("centros", centros)  # en unidades de 100 ms
            self.n_int = len(centros)
        else:
            raise ValueError(f"salida_dev desconocida: {cfg.salida_dev}")
        self.cab_dev = nn.Linear(salida, N_TECLAS * self.n_int)

    def forward(self, x):  # x: (B, T, 264), o (B, T, 266) con la rama "pulso"
        z = self.proy(x * self.mascara)
        h = self.nucleo(z)[0] if isinstance(self.nucleo, nn.RNNBase) else self.nucleo(z)
        b, t, _ = h.shape
        dv = self.cab_dev(h)
        if self.n_int > 1:
            dv = dv.view(b, t, N_TECLAS, self.n_int)  # logits por intervalo
        return self.cab_estado(h).view(b, t, N_TECLAS, 4), dv

    def desviacion(self, dv):
        """Salida de desviación -> valor (B,T,88) en unidades de 100 ms."""
        if self.n_int == 1:
            return dv
        return (dv.softmax(-1) * self.centros).sum(-1)


def n_parametros(modelo: nn.Module) -> int:
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)
