# video_prep

Decodes the source video once into raw frame arrays, so every backend gets identical input and decoding is never timed.

> **Not included:** the source video (`videos/bird.mov`) and the frame arrays (`frames/*.npy`) were removed from this repo. `frames/` still has the preview PNGs and `bird_meta.json`, which describe the original run.

## Files

| file | purpose |
|---|---|
| `videos/bird.mov` | Source clip (removed): 65 frames, about 30 fps, 558x576 after rotation. |
| `prep_video.py` | Decodes the clip, applies the phone's rotation flag, center-crops to 4:3 and resizes. |
| `preview.py` | Plays the prepared frames or saves them as an `.mp4` (viewing only). |
| `frames/` | Output: `bird_<WxH>.npy` (removed), a preview PNG per size, and `bird_meta.json`. |

Each `.npy` file is uint8 BGR with shape (frames, height, width, 3). The default sizes are 160x120 and 320x240; the FPGA runs use 160x120. `bird_meta.json` records the crop box and SHA-256 hashes of the source and outputs.

## Usage

The later scripts expect files named `bird_*`, so save your own clip as `videos/bird.mov`. Then, from the `video/` folder:

```
python video_prep/prep_video.py              # write frames/
python video_prep/preview.py --play          # watch them
```

With a different clip, the hashes in `bird_meta.json` and all timings will change.
