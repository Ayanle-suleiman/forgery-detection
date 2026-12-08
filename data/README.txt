Datasets go here (they are not included because they are large).

  data/casia2/      made by: python src/prepare_casia.py --au CASIA2/Au --tp CASIA2/Tp --out data/casia2
  data/synthetic/   made by: python src/synth.py --src <folder of real photos> --out data/synthetic --n 1500

Every dataset folder uses this layout (optionally inside train/ val/ test/):
  authentic/   real images
  tampered/    edited images
  masks/       optional, white = edited pixels (same file name as the image, .png)
