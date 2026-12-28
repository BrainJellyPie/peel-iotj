"""Embeddings of all windows from the frozen pretrained encoder Mantis-8M (authors' code and released weights)."""

from common import *
import torch, types

sys.path.insert(0, EXT + "mantis/mantis-main/src")
pk = types.ModuleType("mantis")
pk.__path__ = [EXT + "mantis/mantis-main/src/mantis"]
sys.modules["mantis"] = pk
from mantis.architecture import Mantis8M

torch.set_num_threads(THREADS)
REVISION = "bc7d5ab40c02133386a28e2c127f35c17c86901d"  # version of the weights used in the article
net = Mantis8M(device="cpu").from_pretrained("paris-noah/Mantis-8M", revision=REVISION).eval()
S = windows()
out = {}
with torch.inference_mode():
    for p in S:
        for d in data.DOMAINS:
            X = torch.as_tensor(rocket_input(S[p][d]))[:, None]
            out[p + "_" + d] = torch.cat([net(x) for x in X.split(128)]).numpy()
            print(p, d, flush=True)
np.savez(WORK + "mantis.npz", **out)
