"""One-step World Model. forward returns differentiable heads; predict returns observations."""
from torch import nn

from .action_dynamics import ActionEncoder, DynamicsTransformer, StateActionFusion, StateTransformer
from .decoder import StructuredDecoder, assemble
from .entity_encoder import EntityEncoder


class WorldModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.entities = EntityEncoder()
        self.state = StateTransformer()
        self.action = ActionEncoder()
        self.fusion = StateActionFusion()
        self.dynamics = DynamicsTransformer()
        self.decoder = StructuredDecoder()

    def forward(self, current_obs, *, prev_action, action):
        tokens, valid = self.entities(current_obs)
        state = self.state(tokens, valid)
        fused = self.fusion(state, self.action(action, prev_action), valid)
        return self.decoder(self.dynamics(fused, valid))

    def predict(self, current_obs, *, prev_action, action):
        import torch
        with torch.no_grad():
            return assemble(self(current_obs, prev_action=prev_action, action=action), current_obs)
