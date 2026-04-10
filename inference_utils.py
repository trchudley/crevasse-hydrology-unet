import numpy as np
import xarray as xr
from tqdm import tqdm


def _generate_chip_offsets(H: int, W: int, patch_size: int, overlap: float) -> list:
    """Generate (y0, x0) pixel-space origins for overlapping chips.

    Origins are clamped so that every chip is a full patch_size × patch_size
    window within the array bounds.
    """
    stride = max(1, int(patch_size * (1.0 - overlap)))
    offsets = []
    yi = 0
    while True:
        y0 = min(yi, H - patch_size)
        xi = 0
        while True:
            x0 = min(xi, W - patch_size)
            offsets.append((y0, x0))
            if x0 >= W - patch_size:
                break
            xi += stride
        if y0 >= H - patch_size:
            break
        yi += stride
    return offsets


def run_inference(
    model,
    scene: xr.DataArray,
    patch_size: int = None,
    overlap: float = 0.2,
    border_trim: int = 10,
) -> xr.DataArray:
    """Run overlapping tiled U-Net inference on a spatially-referenced xarray DataArray.

    Chips are extracted by direct array slicing (fast, no geometry overhead).
    A running sum and count accumulator track predictions across all overlapping
    chips in O(H × W) memory, regardless of how many chips are generated. The
    ``border_trim`` outermost pixels of every chip prediction are discarded
    before accumulating, suppressing U-Net edge artefacts. The final per-pixel
    value is the mean over all chips that contributed to it.

    Parameters
    ----------
    model : keras Model
        Loaded U-Net model. If ``patch_size`` is not given, it is inferred from
        ``model.input_shape``.
    scene : xr.DataArray, shape (band, y, x)
        Five-band (R, G, B, NIR, SWIR) scene normalised to [0, 1].
    patch_size : int, optional
        Spatial size of square tiles fed to the model. Defaults to
        ``model.input_shape[1]``.
    overlap : float, optional
        Fractional overlap between adjacent tiles (0–1). Default is 0.2 (20 %).
    border_trim : int, optional
        Number of pixels to discard from each edge of every chip prediction
        before accumulating. Default is 10.

    Returns
    -------
    xr.DataArray, shape (y, x)
        Per-pixel water probability in [0, 1]. Pixels not covered by any chip
        (only possible if border_trim is very large) are NaN.
    """
    if patch_size is None:
        patch_size = model.input_shape[1]
        if patch_size is None:
            patch_size = 512  # model accepts variable-size inputs; use default tile size

    # (band, y, x) → (y, x, band), float32
    X = np.nan_to_num(scene.values, nan=0.0).transpose(1, 2, 0).astype("float32")
    H, W = X.shape[:2]

    pred_sum = np.zeros((H, W), dtype=np.float64)
    pred_count = np.zeros((H, W), dtype=np.float32)

    offsets = _generate_chip_offsets(H, W, patch_size, overlap)

    for y0, x0 in tqdm(offsets, desc="Classifying chips", unit="chip"):
        patch = X[y0 : y0 + patch_size, x0 : x0 + patch_size, :]

        raw = model(patch[np.newaxis], training=False).numpy()[0]
        if raw.ndim == 3:
            raw = raw[..., 0]

        # Accumulate only the trimmed interior to suppress border artefacts
        bt = border_trim
        pred_sum[y0 + bt : y0 + patch_size - bt, x0 + bt : x0 + patch_size - bt] += raw[bt:-bt, bt:-bt]
        pred_count[y0 + bt : y0 + patch_size - bt, x0 + bt : x0 + patch_size - bt] += 1

    # Mean over contributing chips; NaN where no chip contributed
    with np.errstate(invalid="ignore"):
        pred_mean = (pred_sum / pred_count).astype("float32")
    pred_mean[pred_count == 0] = np.nan

    prediction = xr.DataArray(
        pred_mean,
        dims=["y", "x"],
        coords={"y": scene.y, "x": scene.x},
        attrs={"long_name": "Supraglacial water probability"},
    )
    prediction.rio.write_crs(scene.rio.crs, inplace=True)
    return prediction

