"""Frontier optimizer suite for swinus (`adamw`, `muon`, `polar_muon`, `normuon`, `cautious_normuon`, `soap`)."""
from swinus_rhythms.optim.muon import OPTIMIZER_CHOICES, MuonWithAuxAdamW, build_optimizer
from swinus_rhythms.optim.soap import SOAPWithAuxAdamW

__all__ = ["OPTIMIZER_CHOICES", "MuonWithAuxAdamW", "SOAPWithAuxAdamW", "build_optimizer"]
