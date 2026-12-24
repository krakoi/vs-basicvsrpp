from __future__ import annotations

import math
import os
import warnings
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
import vapoursynth as vs

from . import hack_registry  # isort: split
from mmengine.registry import MODELS
from mmengine.runner import load_checkpoint

from .__main__ import download_model
from .basicvsr import BasicVSR
from .basicvsr_plusplus_net import BasicVSRPlusPlusNet

__version__ = "3.0.0.post1"

os.environ["CUDA_MODULE_LOADING"] = "LAZY"

warnings.filterwarnings("ignore", "The given NumPy array is not writable")

model_dir = os.path.join(os.path.dirname(os.path.realpath(__file__)), "models")


@torch.inference_mode()
def basicvsrpp(
    clip: vs.VideoNode,
    device_index: int = 0,
    model: int = 1,
    auto_download: bool = False,
    length: int = 15,
    cpu_cache: bool = False,
    tile: list[int] = [0, 0],
    tile_pad: int = 16,
    chunk_overlap: int = 8,
) -> vs.VideoNode:
    """Improving Video Super-Resolution with Enhanced Propagation and Alignment

    :param clip:            Clip to process. Only RGBH and RGBS formats are supported.
                            RGBH performs inference in FP16 mode while RGBS performs inference in FP32 mode.
    :param device_index:    Device ordinal of the GPU.
    :param model:           Model to use.
                            0 = Video Super-Resolution (REDS)
                            1 = Video Super-Resolution (Vimeo-90K BI degradation)
                            2 = Video Super-Resolution (Vimeo-90K BD degradation)
                            3 = NTIRE 2021 Video Super-Resolution
                            4 = NTIRE 2021 Quality Enhancement of Compressed Video - Track 1
                            5 = NTIRE 2021 Quality Enhancement of Compressed Video - Track 2
                            6 = NTIRE 2021 Quality Enhancement of Compressed Video - Track 3
                            7 = Video Deblurring (DVD)
                            8 = Video Deblurring (GoPro)
                            9 = Video Denoising
    :param auto_download:   Automatically download the specified model if the file has not been downloaded.
    :param length:          Length of sequence to process.
    :param cpu_cache:       Send the intermediate features to CPU.
                            This saves GPU memory, but slows down the inference speed.
    :param tile:            Tile width and height. As too large images result in the out of GPU memory issue, so this
                            tile option will first crop input images into tiles, and then process each of them. Finally,
                            they will be merged into one image. 0 denotes for do not use tile.
    :param tile_pad:        Pad size for each tile, to remove border artifacts. Tiles are crossfaded over it.
    :param chunk_overlap:   Number of frames shared by two consecutive sequences. They are processed in both and
                            crossfaded, to avoid a visible jump. At most half of length is used. 0 disables it.
    """
    if not isinstance(clip, vs.VideoNode):
        raise vs.Error("basicvsrpp: this is not a clip")

    if clip.format.id not in [vs.RGBH, vs.RGBS]:
        raise vs.Error("basicvsrpp: only RGBH and RGBS formats are supported")

    if not torch.cuda.is_available():
        raise vs.Error("basicvsrpp: CUDA is not available")

    if model not in range(10):
        raise vs.Error("basicvsrpp: model must be 0, 1, 2, 3, 4, 5, 6, 7, 8, or 9")

    if length < 1:
        raise vs.Error("basicvsrpp: length must be at least 1")

    if chunk_overlap < 0:
        raise vs.Error("basicvsrpp: chunk_overlap must be at least 0")

    if not isinstance(tile, list) or len(tile) != 2:
        raise vs.Error("basicvsrpp: tile must be a list with 2 items")

    torch.set_float32_matmul_precision("high")

    dtype = torch.half if clip.format.bits_per_sample == 16 else torch.float

    device = torch.device("cuda", device_index)

    match model:
        case 0:
            model_name = "basicvsr_plusplus_c64n7_8x1_600k_reds4_20210217-db622b2f.pth"
            mid_channels = 64
            num_blocks = 7
            is_low_res_input = True
        case 1:
            model_name = "basicvsr_plusplus_c64n7_8x1_300k_vimeo90k_bi_20210305-4ef437e2.pth"
            mid_channels = 64
            num_blocks = 7
            is_low_res_input = True
        case 2:
            model_name = "basicvsr_plusplus_c64n7_8x1_300k_vimeo90k_bd_20210305-ab315ab1.pth"
            mid_channels = 64
            num_blocks = 7
            is_low_res_input = True
        case 3:
            model_name = "basicvsr_plusplus_c128n25_ntire_vsr_20210311-1ff35292.pth"
            mid_channels = 128
            num_blocks = 25
            is_low_res_input = True
        case 4:
            model_name = "basicvsr_plusplus_c128n25_ntire_decompress_track1_20210223-7b2eba02.pth"
            mid_channels = 128
            num_blocks = 25
            is_low_res_input = False
        case 5:
            model_name = "basicvsr_plusplus_c128n25_ntire_decompress_track2_20210314-eeae05e6.pth"
            mid_channels = 128
            num_blocks = 25
            is_low_res_input = False
        case 6:
            model_name = "basicvsr_plusplus_c128n25_ntire_decompress_track3_20210304-6daf4a40.pth"
            mid_channels = 128
            num_blocks = 25
            is_low_res_input = False
        case 7:
            model_name = "basicvsr_plusplus_deblur_dvd-ecd08b7f.pth"
            mid_channels = 64
            num_blocks = 15
            is_low_res_input = False
        case 8:
            model_name = "basicvsr_plusplus_deblur_gopro-3c5bb9b5.pth"
            mid_channels = 64
            num_blocks = 15
            is_low_res_input = False
        case 9:
            model_name = "basicvsr_plusplus_denoise-28f6920c.pth"
            mid_channels = 64
            num_blocks = 15
            is_low_res_input = False

    model_path = os.path.join(model_dir, model_name)
    spynet_path = os.path.join(model_dir, "spynet_20210409-c6c1bd09.pth")

    if os.path.getsize(model_path) == 0:
        if auto_download:
            download_model(f"https://github.com/HolyWu/vs-basicvsrpp/releases/download/model/{model_name}")
        else:
            raise vs.Error(
                "basicvsrpp: model file has not been downloaded. run `python -m vsbasicvsrpp` to download all "
                "models, or set `auto_download=True` to only download the specified model"
            )

    if os.path.getsize(spynet_path) == 0:
        download_model("https://github.com/HolyWu/vs-basicvsrpp/releases/download/model/spynet_20210409-c6c1bd09.pth")

    cfg = dict(
        type="BasicVSR",
        generator=dict(
            type="BasicVSRPlusPlusNet",
            mid_channels=mid_channels,
            num_blocks=num_blocks,
            is_low_res_input=is_low_res_input,
            spynet_pretrained=spynet_path,
            cpu_cache=cpu_cache,
        ),
    )

    module = MODELS.build(cfg)
    load_checkpoint(module, model_path, map_location="cpu", logger="silent")
    # the GPU convolutions work in this layout, with any other one PyTorch converts around each of them
    module.eval().to(device, dtype, memory_format=torch.channels_last)

    if is_low_res_input:
        min_res = 64
        modulo = 1
        scale = 4
    else:
        min_res = 256
        modulo = 4
        scale = 1

    if all(t > 0 for t in tile):
        pad_w = math.ceil(max(tile[0] + 2 * tile_pad, min_res) / modulo) * modulo
        pad_h = math.ceil(max(tile[1] + 2 * tile_pad, min_res) / modulo) * modulo
    else:
        pad_w = math.ceil(max(clip.width, min_res) / modulo) * modulo
        pad_h = math.ceil(max(clip.height, min_res) / modulo) * modulo

    chunks = chunk_bounds(clip.num_frames, length, min(chunk_overlap, length // 2))
    cache: OrderedDict[int, np.ndarray] = OrderedDict()
    # torch keeps a CPU heap per thread and never returns it: on the changing frame threads every new one adds memory
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vsbasicvsrpp")

    @torch.inference_mode()
    def process(frames: list[vs.VideoFrame]) -> np.ndarray:
        img = torch.stack([frame_to_tensor(frame) for frame in frames]).unsqueeze(0)

        if all(t > 0 for t in tile):
            output = tile_process(img, scale, tile, tile_pad, device, pad_w, pad_h, module)
        else:
            img = img.to(device, non_blocking=True).clamp(0.0, 1.0)

            h, w = img.shape[3:]
            if need_pad := pad_w - w > 0 or pad_h - h > 0:
                img = F.pad(img, (0, pad_w - w, 0, pad_h - h, 0, 0), "replicate")

            output = module(img)
            if need_pad:
                output = output[:, :, :, : h * scale, : w * scale]

        return output.squeeze(0).detach().cpu().numpy()

    def get_chunk(idx: int) -> np.ndarray:
        if idx not in cache:
            # frames can be requested slightly out of order, so keep the previous chunks for a while
            while len(cache) >= 3:
                cache.popitem(last=False)
            # fetched here: only the frame thread knows the VapourSynth environment
            frames = [clip.get_frame(i) for i in range(*chunks[idx])]
            cache[idx] = worker.submit(process, frames).result()
        cache.move_to_end(idx)
        return cache[idx]

    def inference(n: int, f: list[vs.VideoFrame]) -> vs.VideoFrame:
        weights = chunk_weights(chunks, n)
        if len(weights) == 1:
            idx = next(iter(weights))
            output = get_chunk(idx)[n - chunks[idx][0]]
        else:
            output = sum(get_chunk(idx)[n - chunks[idx][0]].astype(np.float32) * w for idx, w in weights.items())
        return ndarray_to_frame(output, f[1].copy())

    new_clip = clip.std.BlankClip(width=clip.width * scale, height=clip.height * scale, keep=True)
    new_clip = new_clip.std.CopyFrameProps(clip)
    return new_clip.std.ModifyFrame([clip, new_clip], inference)


def chunk_bounds(num_frames: int, length: int, overlap: int) -> list[tuple[int, int]]:
    """Split the clip into chunks of the given length; the last one is shifted back to be a full chunk as well."""
    last = max(num_frames - length, 0)
    return [(start, min(start + length, num_frames)) for start in [*range(0, last, length - overlap), last]]


def chunk_weights(chunks: list[tuple[int, int]], n: int) -> dict[int, float]:
    """Weight of each chunk containing frame n: linear crossfades over the shared frames, adding up to 1."""
    weights = {}
    for idx, (start, end) in enumerate(chunks):
        if start <= n < end:
            weight = 1.0
            if idx > 0 and n < (prev_end := chunks[idx - 1][1]):
                weight *= (n - start + 1) / (prev_end - start + 1)
            if idx < len(chunks) - 1 and n >= (next_start := chunks[idx + 1][0]):
                weight *= (end - n) / (end - next_start + 1)
            weights[idx] = weight
    total = sum(weights.values())
    return {idx: weight / total for idx, weight in weights.items()}


def frame_to_tensor(frame: vs.VideoFrame) -> torch.Tensor:
    return torch.stack([torch.from_numpy(np.asarray(frame[plane])) for plane in range(frame.format.num_planes)])


def ndarray_to_frame(array: np.ndarray, frame: vs.VideoFrame) -> vs.VideoFrame:
    for plane in range(frame.format.num_planes):
        np.copyto(np.asarray(frame[plane]), array[plane])
    return frame


def tile_spans(size: int, tile: int, pad: int) -> list[tuple[int, int]]:
    """Start and end of each tile along one axis, including the padding shared with its neighbours."""
    return [(max(start - pad, 0), min(start + tile + pad, size)) for start in range(0, size, tile)]


def tile_weights(spans: list[tuple[int, int]], scale: int) -> list[torch.Tensor]:
    """Weights of each tile along one axis: raised cosine crossfades over the shared pixels, adding up to 1."""
    spans = [(start * scale, end * scale) for start, end in spans]
    weights = [torch.ones(end - start) for start, end in spans]
    for i in range(1, len(spans)):
        shared = spans[i - 1][1] - spans[i][0]
        if shared > 0:
            ramp = 0.5 - 0.5 * torch.cos(math.pi * (torch.arange(shared) + 0.5) / shared)
            weights[i][:shared] *= ramp
            weights[i - 1][-shared:] *= ramp.flip(0)

    # more than two tiles share pixels if a tile is smaller than the padding
    total = torch.zeros(spans[-1][1])
    for (start, end), weight in zip(spans, weights):
        total[start:end] += weight
    return [weight / total[start:end] for (start, end), weight in zip(spans, weights)]


def tile_process(
    img: torch.Tensor,
    scale: int,
    tile: list[int],
    tile_pad: int,
    device: torch.device,
    pad_w: int,
    pad_h: int,
    module: torch.nn.Module,
) -> torch.Tensor:
    batch, length, channel, height, width = img.shape
    output_shape = (batch, length, channel, height * scale, width * scale)

    # start with black image
    output = img.new_zeros(output_shape)

    spans_x = tile_spans(width, tile[0], tile_pad)
    spans_y = tile_spans(height, tile[1], tile_pad)
    weights_x = tile_weights(spans_x, scale)
    weights_y = tile_weights(spans_y, scale)

    # loop over all tiles
    for (start_y, end_y), weight_y in zip(spans_y, weights_y):
        for (start_x, end_x), weight_x in zip(spans_x, weights_x):
            # extract tile with padding from input image
            input_tile = img[:, :, :, start_y:end_y, start_x:end_x]
            input_tile = input_tile.to(device, non_blocking=True).clamp(0.0, 1.0)

            h, w = input_tile.shape[3:]
            if need_pad := pad_w - w > 0 or pad_h - h > 0:
                input_tile = F.pad(input_tile, (0, pad_w - w, 0, pad_h - h, 0, 0), "replicate")

            # process tile
            output_tile = module(input_tile)
            if need_pad:
                output_tile = output_tile[:, :, :, : h * scale, : w * scale]

            # blend tile into output image
            output_tile = output_tile * (weight_y[:, None] * weight_x).to(output_tile)
            output[:, :, :, start_y * scale : end_y * scale, start_x * scale : end_x * scale] += output_tile.to(output)

    return output
