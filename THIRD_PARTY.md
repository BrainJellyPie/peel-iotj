# Third-party code

## Downloaded by `scripts/get_external.sh`

This code is not part of the repository.

| Method | Repository | Commit | License |
|---|---|---|---|
| MiniRocket | https://github.com/angus924/minirocket | `0b1c245d9c9dbc50886f28bc7b32d5d45b5663d6` | GPL-3.0 |
| MultiRocket | https://github.com/ChangWeiTan/MultiRocket | `3ccaa4f8ed11769b904af885e17018c39c89a2ac` | GPL-3.0 |
| Hydra | https://github.com/angus924/hydra | `144bb7aa3186654042f00f36b078370c620acb06` | GPL-3.0 |
| Quant | https://github.com/angus924/quant | `f3907f7e531b6a304e3c54310869a0023a9e0fd6` | GPL-3.0 |
| catch22 | https://github.com/DynamicsAndNeuralSystems/catch22 | `08b4b3b40b167807a863047887e3385d517cb8a5` | GPL-3.0 |
| ConvTran | https://github.com/Navidfoumani/ConvTran | `148afb6ca549915b7e78b05e2ec3b4ba6e052341` | MIT |
| Mantis-8M | https://github.com/vfeofanov/mantis, weights `paris-noah/Mantis-8M` on Hugging Face | `23ecfe493830db177546ef159947de7d79a573bd` (code), `bc7d5ab40c02133386a28e2c127f35c17c86901d` (weights) | Apache-2.0 (code and weights) |

## Contained in `exif/baselines.py`

ResNet-1D (Wang et al., 2017), InceptionTime (Fawaz et al., 2020), PatchTST (Nie et al., 2023), and the constrained convolutional network (Bayar and Stamm, 2018) are written in PyTorch after the descriptions in the articles.

The adaptive spectral block of TSLANet (Eldele et al., 2024) follows the code of its authors (https://github.com/emadeldeen24/TSLANet, commit `ca0e88416d3ae49fd50e399c44ae94868378a94d`), which has the following license.

> MIT License
> 
> Copyright (c) 2024 Emadeldeen Eldele
> 
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
> 
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
> 
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.
