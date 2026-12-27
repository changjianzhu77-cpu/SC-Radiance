# Provenance and reuse

- The training adapter and selected Python modules under gh/source use [2DGH](https://github.com/AuroraRyan0301/2DGH/tree/76dc791737f468891e4598efc94353234239b1de). The renderer import list was narrowed to the supported surfel backend. See [upstream terms](gh/source/LICENSE.md).
- The modified kernel under patch/disk derives from [original-2dgs](https://github.com/AuroraRyan0301/original-2dgs/tree/cba9cb7a7c97a38efd055ae6036183831c066b30). Forward and backward code use compact fourth-power disk weights. See [kernel terms](patch/disk/LICENSE.md) and [GLM notices](patch/disk/third_party/glm/copying.txt).
- Upstream Gaussian-Splatting components carry non-commercial research and evaluation restrictions. Preserve the original notices. No blanket permissive license is granted here.
- simple-knn, Torchvision model weights and LPIPS dependencies are obtained separately under their respective terms.
- Input photographs, camera metadata, derived videos, reconstructions and models require appropriate permissions. Access to this repository does not grant rights to third-party datasets.
- The main experiment uses a custom split and resolution. Please identify those settings when reporting results.
