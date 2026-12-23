"""Joint embedding prediction with recurrent MuLO dynamics."""
import torch
from einops import rearrange
from torch import nn


class JEPA(nn.Module):
    def __init__(self, encoder, predictor, projector):
        super().__init__()
        self.encoder = encoder
        self.predictor = predictor
        self.projector = projector

    def encode(self, info):
        pixels = info['pixels'].float()
        b = pixels.size(0)
        pixels = rearrange(pixels, "b t ... -> (b t) ...") # flatten for encoding
        output = self.encoder(pixels, interpolate_pos_encoding=True)
        pixels_emb = output.last_hidden_state[:, 0]  # cls token
        emb = self.projector(pixels_emb)
        info["emb"] = rearrange(emb, "(b t) d -> b t d", b=b)

        return info

    def predict(self, emb, actions):
        return self.predictor(emb, actions)

    def get_cost(self, info_dict, action_candidates):
        """Score [batch, candidates, horizon, action] by terminal goal distance."""
        b, n = action_candidates.shape[:2]
        device = next(self.parameters()).device
        # SWM repeats the observed frame and goal across candidates.
        images = torch.cat([info_dict[k][:, 0, -1:] for k in ("pixels", "goal")])
        z, goal = self.encode({"pixels": images.to(device)})["emb"][:, 0].chunk(2)
        actions = action_candidates.to(device).reshape(b*n, -1, self.predictor.action_dim)
        start = z[:, None].expand(-1, n, -1).reshape(b*n, -1)
        end = self.predictor.rollout_features(start, actions, terminal_only=True)
        return (end.reshape(b, n, -1) - goal[:, None]).square().sum(-1)
