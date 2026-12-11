"""Actor and state-only critic use an independent, trainable WM encoder."""
import copy
import torch
from torch import nn
from teacher_policy.model import mlp


class Policy(nn.Module):
    def __init__(self, wm):
        super().__init__()
        self.entities = copy.deepcopy(wm.entities).requires_grad_(True)
        self.state = copy.deepcopy(wm.state).requires_grad_(True)
        self.actor = mlp(128, 64, 15)
        self.critic = mlp(128, 64, 1)
        # Auxiliary action-value regression, conditioned on frozen WM forecasts.
        self.q = mlp(130, 64, 1)

    def forward(self, obs, predicted_progress=None):
        tokens, mask = self.entities(obs)
        encoded = self.state(tokens, mask)
        global_token = encoded[:, 0]
        logits = self.actor(encoded[:, 6:10])
        value = self.critic(global_token).squeeze(-1)
        if predicted_progress is None:
            return logits, value
        auxiliary = self.q(torch.cat((global_token, predicted_progress.detach()), -1))
        return logits, value, auxiliary.squeeze(-1)

    def optimizer(self):
        return torch.optim.Adam([
            dict(params=list(self.entities.parameters()) + list(self.state.parameters()), lr=3e-5),
            dict(params=list(self.actor.parameters()) + list(self.critic.parameters())
                 + list(self.q.parameters()), lr=3e-4),
        ])
