"""Plug-and-play reconstruction with Microsoft's SNRAware-small denoiser."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from mr2.algorithms.reconstruction import PlugAndPlayReconstruction
from mr2.data import IData, KData
from mr2.nn.nets import SNRAware


def load_model() -> SNRAware:
    """Cache the converted weights in the user's Torch cache."""
    model = SNRAware(variant='small')
    path = Path(os.getenv('MR1_SNRAWARE_WEIGHTS', Path(torch.hub.get_dir()) / 'checkpoints' / 'snraware-small.pt'))
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as temp:
            checkpoint = Path(temp) / 'model.pts'
            torch.hub.download_url_to_file(
                'https://huggingface.co/microsoft/SNRAware/resolve/'
                '2e42c3d3581fabb9b7472f65b04417ae9112a368/small/snraware_small_model.pts',
                str(checkpoint),
                hash_prefix='08a78f0e61e7657356edfa6f37f1e3e97b6fa380fe41a357584e05123d7caed5',
                progress=False,
            )
            state = torch.jit.load(str(checkpoint), map_location='cpu').state_dict()
            torch.save(model.convert_state_dict(state), checkpoint)
            checkpoint.replace(path)
    model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
    return model.eval()


def reconstruct(kdata: KData, *, iterations: int = 3, noise_percent: float = 2.0) -> IData:
    """Alternate data consistency and denoising on 64 × 64 images."""
    if (kdata.header.recon_matrix.y, kdata.header.recon_matrix.x) != (64, 64):
        raise ValueError('The SNRAware example requires a 64 × 64 reconstruction matrix.')
    model = load_model().to(kdata.data.device)

    def denoise(image: torch.Tensor) -> torch.Tensor:
        sigma = (noise_percent / 100 * image.abs().quantile(0.99)).clamp_min(1e-8)
        planes = image.reshape(-1, 1, 64, 64) / sigma
        channels = torch.stack((planes.real, planes.imag, torch.ones_like(planes.real)), dim=1)
        real, imag = model(channels.float()).unbind(1)
        return torch.complex(real, imag).reshape_as(image).to(image.dtype) * sigma

    recon = PlugAndPlayReconstruction(
        kdata, csm=None, denoiser=denoise, tau=10, max_iterations=iterations, cg_max_iterations=30
    )
    return recon.to(kdata.data.device)(kdata)
