"""Parameter-matched MLP over the shared paper AP-track tokens."""
from torch import nn

from algorithms.utils.paper_track_features import TRACK_FEATURES, masked_track_rows
from utils.paper_observation import MAX_AP


class TrackMLP(nn.Module):
    """Residual MLP branch reading the same tokens and mask as the Transformer.

    For every current AP the encoder consumes the six continuous features of
    all frames, zeroed where the AP was not measured, plus the explicit mask.
    Widths are chosen so that a four-frame actor with the nine-action flat head
    matches the Transformer actor to well under 3% of its total parameters; the
    zero-initialized readout keeps the initial policy identical to the plain
    instantaneous MLP until training moves the residual.
    """

    def __init__(self, frames, hidden=None, per_ap=8, out_dim=32):
        super().__init__()
        self.frames = int(frames)
        if hidden is None:
            hidden = 69 if self.frames == 1 else 60
        self.per_ap = int(per_ap)
        self.encoder = nn.Sequential(
            nn.Linear(self.frames * (TRACK_FEATURES + 1), hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, self.per_ap),
        )
        self.readout = nn.Linear(MAX_AP * self.per_ap, out_dim, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self, tokens, mask):
        rows = masked_track_rows(tokens, mask)
        encoded = self.encoder(rows) * mask.any(-1, keepdim=True).to(rows.dtype)
        return self.readout(encoded.flatten(1))
