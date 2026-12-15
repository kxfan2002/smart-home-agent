# Camera images

Provide two real images of the same entrance: one dark, one illuminated. The doorbell
example expects `entrance_dark.jpg` and `entrance_lit.jpg` here, or accepts overrides:

```sh
uv run home-agent run examples/doorbell.json --backend mlx --model /path/to/mlx-model \
  --camera-dark /path/to/dark.jpg --camera-lit /path/to/lit.jpg
```

The simulator selects the image based on the entrance light's current state. The
backend resizes actual pixels to a maximum side of 768 px and includes them in the
model context. Missing images return `ASSET_NOT_FOUND`, never a substitute description.

The test suite creates plain image fixtures solely to verify image transport. Those
fixtures do not test recognition quality. Camera images are excluded from version control.
