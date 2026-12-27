# CLAUDE.md

HoloSeg (ICRA 2022): real-time semantic segmentation network, PyTorch. The repository holds the network, one prediction
script, trained Cityscapes weights and three sample images. There is no training or evaluation script.

## Run
- `python predict.py --cpu --image images/example0.png` (the README says `--image_path`; the option is `--image`).
- Without `--cpu` the script fails: it calls `.cuda()` on a NumPy array. It also opens an OpenCV window.

## Architecture
- `libs/model/icra.py`: `HoloSeg`. `SToD`/`DToS` rearrange pixels and channels, `LSP_D`/`LSP_U` are the lossless sample
  pair with channel attention, `DPL` is the four-dilation block, the `t*` members fuse the 1/8, 1/16 and 1/32 stages.
- `config/holoseg_cityscapes.yaml`: 19 classes, 512x1024 for training and test.
- `libs/datasets/cityscapes.py`, `libs/utils.py`: loader, loss and confusion matrix for the unreleased training code.

## Docker (added for replication)
- `Dockerfile`: Python 3.9, PyTorch 1.11 cu113. `docker build -t osrr/lishutj__holoseg:demo .`
- `docker/run_demo.py` (default command): weights, authors' figures, parameters, MACs, speed (with `--gpus all`).
- `docker/predict_headless.py`: unchanged `predict.py` with the window calls replaced.
