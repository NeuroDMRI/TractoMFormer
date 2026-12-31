# Installation

## Requirements
- Python >= 3.9
- PyTorch >= 2.0, please follow PyTorch official instructions at [pytorch.org](https://pytorch.org)
- [fvcore](https://github.com/facebookresearch/fvcore/): `pip install 'git+https://github.com/facebookresearch/fvcore'`
- iopath: `pip install -U iopath` or `conda install -c iopath iopath`
- [torchvision](https://github.com/pytorch/vision/) that matches the PyTorch installation. You can install them together at [pytorch.org](https://pytorch.org) to make sure of this.
- simplejson: `pip install simplejson`
- FairScale: `pip install 'git+https://github.com/facebookresearch/fairscale'`
- psutil: `pip install psutil`
- nibabel `pip install nibabel`

## MViT

Run from `TractoFormer-MVIT-main/` in the environment with the dependencies above.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -m pip install pandas -r attention_inverse/requirements.txt
python -m g1g2 --help
python -m unittest -v g1g2.test_protocol attention_inverse.test_mapping attention_inverse.test_pooling
```
