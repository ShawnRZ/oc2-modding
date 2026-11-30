"""Experiment identity and fresh-rollout handling for the reward-aware entry."""
import torch
from .ppo import restore

def initialize(model, optimizer, config, *, resume=None, fine_tune=None):
    if resume and fine_tune:
        raise ValueError("Select one checkpoint operation")
    if resume:
        saved=torch.load(resume,map_location="cpu",weights_only=False)
        if config!=saved["config"]:
            raise ValueError("Resume configuration mismatch; use a new fine-tuning experiment")
        del saved
        ck=restore(resume,model,optimizer)
        return ck["step"],ck["updates"]
    if fine_tune:
        if optimizer.state:
            raise ValueError("Fine-tuning requires a fresh optimizer")
        saved=torch.load(fine_tune,map_location="cpu",weights_only=False)
        if saved["config"].get("embedding_type")!=config["embedding_type"]:
            raise ValueError("Incompatible object embedding")
        model.load_state_dict(saved["model"],strict=True)
    return 0,0
