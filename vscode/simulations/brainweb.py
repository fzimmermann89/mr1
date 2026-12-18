"""Simulate a cached BrainWeb slice. Run this file once to fetch one subject."""

import torch
from mr2.data import KData

import mr1


def simulate(seq: mr1.seq.Sequence) -> tuple[KData, torch.Tensor]:
    """Simulate single-coil data and return the reference density."""
    from mr2.phantoms.brainweb import BrainwebSlices, resize

    slices = BrainwebSlices(what=('m0', 't1', 't2'), orientation='axial', slice_preparation=resize(64), seed=1)
    maps = slices[100]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    m0 = maps['m0'].abs().nan_to_num()
    model = mr1.PDGSignalModel(seq).to(device)
    return model.kdata(m0[None].to(device), maps['t1'].to(device), maps['t2'].to(device)), m0


if __name__ == '__main__':
    # Only the explicit download command runs this file as a script.
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from mr2.phantoms.brainweb import CACHE_DIR_BRAINWEB, BrainwebSlices, download_brainweb

    if not any(CACHE_DIR_BRAINWEB.glob('s??.h5')):
        # Publish only a complete subject, even if VS Code closes during download.
        CACHE_DIR_BRAINWEB.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=CACHE_DIR_BRAINWEB) as directory:
            download_brainweb(directory, n_files=1, compress=True)
            for subject in Path(directory).glob('s??.h5'):
                subject.replace(CACHE_DIR_BRAINWEB / subject.name)
    BrainwebSlices(orientation='axial')  # Verify the cache before reporting success.
