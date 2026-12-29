# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Fused CPU kernels for the networks, compiled from ``kernels.cpp`` on first use.

They need an x86 processor with AMX, Linux and a C++ compiler. PyTorch runs the networks everywhere else.
"""

import ctypes
import functools
import hashlib
import math
import os
import platform
import shutil
import subprocess
import tempfile
import warnings
from collections.abc import Iterable
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from stem_fission import encoder, separator

BLOCK = 32  # rows and columns of a packed block of weights
HIDDEN_PART = 512  # hidden units that the feed-forward layers compute at once
SCORE_SCALE = 128 / math.log(2)  # unit of the attention scores in the kernels
CPU_FEATURES = {
    *("amx_tile", "amx_bf16", "amx_int8"),
    *("avx512f", "avx512bw", "avx512dq", "avx512vl", "avx512_bf16", "avx512vbmi"),
}
COMPILER_FLAGS = (
    *("-std=c++17", "-O3", "-shared", "-fPIC", "-fopenmp", "-mfma", "-mamx-tile", "-mamx-bf16", "-mamx-int8"),
    *("-mavx512f", "-mavx512bw", "-mavx512dq", "-mavx512vl", "-mavx512bf16", "-mavx512vbmi"),
)


def accelerate(networks: Iterable[encoder.AudioEncoder | separator.Separator]) -> bool:
    """Makes ``networks`` on the CPU use the kernels and returns whether this machine supports them.

    The kernels keep a copy of the weights, so changes of the parameters have no effect afterwards.
    """
    library = load_library()
    if library is None:
        return False
    for network in networks:
        if isinstance(network, separator.Separator):
            network._transform = SeparatorKernels(library, network)
        else:
            network._run_block = EncoderKernels(library, network)
    return True


@functools.cache
def load_library() -> ctypes.CDLL | None:
    """Returns the compiled kernels, or None if this machine can't compile or run them."""
    if os.environ.get("STEM_FISSION_KERNELS") == "0" or not _is_supported():
        return None
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++")
    if compiler is None:
        warnings.warn("Separation is much faster on this processor if a C++ compiler such as g++ is installed.")
        return None
    source = Path(__file__).with_name("kernels.cpp")
    key = hashlib.sha256(source.read_bytes() + " ".join(COMPILER_FLAGS).encode()).hexdigest()[:16]
    path = Path(torch.hub.get_dir()).parent / "stem_fission" / f"kernels-{key}.so"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            output = Path(directory) / path.name
            command = [compiler, *COMPILER_FLAGS, str(source), "-o", str(output)]
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode != 0:
                warnings.warn(f"The CPU kernels could not be compiled:\n{result.stderr[-2000:]}")
                return None
            output.replace(path)  # atomic, as other processes may compile at the same time
    library = ctypes.CDLL(str(path))
    return library if library.enable_amx() else None


def _is_supported() -> bool:
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        return False
    flags = next((line for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("flags")), "")
    return set(flags.split()) >= CPU_FEATURES


# ----------------------------------------------------------------------------------------------------------------------
# Arguments of the kernels


def _structure(name: str, integers: str, pointers: str, doubles: str = "") -> type[ctypes.Structure]:
    """Returns the ctypes structure of a C++ struct with integers followed by pointers and doubles."""
    types = {ctypes.c_int64: integers, ctypes.c_void_p: pointers, ctypes.c_double: doubles}
    fields = [(field, type_) for type_, names in types.items() for field in names.split()]
    return type(name, (ctypes.Structure,), {"_fields_": fields})


Block = _structure(
    "Block",
    "dim heads kernel_size",
    "qkv qkv_scales gate gate_scales out out_scales expand expand_scales contract contract_scales "
    "gate_bias expand_bias contract_bias norm value_gain bias "
    "conv_in conv_out conv_in_bias conv_weight conv_bias conv_norm conv_out_bias",
    "largest_bias",
)
Spectral = _structure(
    "Spectral",
    "dim heads queries keys conv_inputs conv_outputs outputs",
    "query key_value out expand contract conv_in conv_out "
    "bias expand_bias contract_bias conv_in_bias conv_out_bias norm_in norm_out",
    "largest_bias",
)
EncoderLayer = _structure(
    "EncoderLayer",
    "dim heads head_dim",
    "qkv out expand expand_scales contract contract_scales qkv_bias out_bias expand_bias contract_bias",
)


class Arguments:
    """A C++ struct together with the tensors it points to."""

    def __init__(self, structure: type[ctypes.Structure], **fields: float | Tensor | None) -> None:
        self.tensors = [value.contiguous() for value in fields.values() if isinstance(value, Tensor)]
        tensors = iter(self.tensors)
        values = {k: next(tensors).data_ptr() if isinstance(v, Tensor) else v for k, v in fields.items()}
        self.pointer = ctypes.byref(structure(**values))


def _pointer(tensor: Tensor) -> ctypes.c_void_p:
    assert tensor.is_contiguous()
    return ctypes.c_void_p(tensor.data_ptr())


def _round_up(size: int) -> int:
    return -(-size // BLOCK) * BLOCK


def _pad(x: Tensor, dim: int = -1) -> Tensor:
    """Pads ``dim`` of ``x`` with zeros to a multiple of ``BLOCK``."""
    x = x.movedim(dim, -1)
    return F.pad(x, (0, _round_up(x.shape[-1]) - x.shape[-1])).movedim(-1, dim)


def _pack(weight: Tensor) -> Tensor:
    """Packs ``weight`` [outputs, inputs] for AMX.

    Each panel of 32 outputs by 32 inputs consists of two tiles of 16 outputs. A tile has a row per pair of inputs.
    """
    weight = _pad(_pad(weight.float(), 0), 1)
    outputs, inputs = weight.shape
    tiles = weight.reshape(outputs // BLOCK, 2, 16, inputs // BLOCK, 16, 2)
    return tiles.permute(0, 3, 1, 4, 2, 5).to(torch.bfloat16, memory_format=torch.contiguous_format)


def _quantize(name: str, weight: Tensor) -> dict[str, Tensor]:
    """Packs ``weight`` [outputs, inputs] in 8-bit integers with a scale for each output."""
    weight = _pad(weight.float(), 0)
    outputs, inputs = weight.shape
    scale = (weight.abs().amax(1, keepdim=True) / 127).clamp(min=1e-30)
    tiles = (weight / scale).round().to(torch.int8).reshape(outputs // BLOCK, 2, 16, inputs // (2 * BLOCK), 16, 4)
    return {name: tiles.permute(0, 3, 1, 4, 2, 5).contiguous(), f"{name}_scales": scale.flatten()}


def _quantize_parts(name: str, weight: Tensor) -> dict[str, Tensor]:
    """Packs the weights of every ``HIDDEN_PART`` inputs one after the other, with a scale for each part and output."""
    assert weight.shape[1] % HIDDEN_PART == 0
    parts = [_quantize(name, part) for part in weight.split(HIDDEN_PART, dim=1)]
    return {key: torch.cat([part[key].flatten() for part in parts]) for key in parts[0]}


def _pack_conv2d(weight: Tensor) -> Tensor:
    """Packs a 3x3 convolution as a matrix that maps a flattened neighborhood [3, 3, channels] to the outputs."""
    return _pack(_pad(weight.permute(0, 2, 3, 1)).flatten(1))


def _packed_order(size: int) -> Tensor:
    """Returns the order in which the kernels pack columns 0 to ``size`` into 16-bit integers."""
    columns = torch.arange(size)
    return columns // BLOCK * BLOCK + columns % 8 // 4 * 16 + columns % BLOCK // 8 * 4 + columns % 4


def _score_bias(bias: Tensor) -> dict[str, Tensor | float]:
    """Brings a bias [heads, queries, keys] of attention scores to the scale and the order of the kernels."""
    bias = bias.float() * SCORE_SCALE
    padded = F.pad(bias, (0, _round_up(bias.shape[-1]) - bias.shape[-1]), value=-1e6)  # hides the padding
    order = _packed_order(padded.shape[-1]).argsort()
    return {"bias": padded[..., order].contiguous(), "largest_bias": bias.max().item()}


def _vector(x: Tensor) -> Tensor:
    return _pad(x.float()).clone()


def _angles(rotary: Tensor) -> tuple[Tensor, Tensor]:
    """Splits a rotary embedding into the cosines and sines of every channel."""
    cosine, sine = (_pad(x.float().repeat_interleave(2, dim=-1)).contiguous() for x in (rotary.real, rotary.imag))
    return cosine, sine


# ----------------------------------------------------------------------------------------------------------------------
# Networks


def _block(block: separator.TransformerBlock) -> Arguments:
    attention, conv = block.attention, block.conv
    norm, expand, _, contract = block.feed_forward
    # The weights of a norm and the scale of the attention scores become part of the linear layer that follows.
    scale = torch.ones(3, attention.heads * separator.HEAD_DIM)
    scale[1] = SCORE_SCALE * separator.HEAD_DIM**-0.5
    hidden = _packed_order(contract.in_features)
    fields = {
        "dim": len(norm.weight),
        "heads": attention.heads,
        "kernel_size": 0,
        **_quantize("qkv", attention.qkv.weight.float() * attention.norm.weight.float() * scale.view(-1, 1)),
        **_quantize("gate", attention.gate.weight.float() * attention.norm.weight.float()),
        **_quantize("out", attention.out.weight),
        **_quantize("expand", expand.weight.float() * norm.weight.float()),
        **_quantize_parts("contract", contract.weight[:, hidden]),
        "gate_bias": _vector(attention.gate.bias),
        "expand_bias": _vector(expand.bias),
        "contract_bias": _vector(contract.bias),
        "norm": _vector(block.norm.weight),
        "value_gain": None if attention.value_gain is None else attention.value_gain.float().flatten(),
    }
    if attention.bias is not None:
        fields |= _score_bias(attention.bias)
    if conv is not None:
        fields |= {
            "kernel_size": conv.conv.kernel_size[0],
            "conv_in": _pack(conv.proj_in.weight.float() * conv.norm_in.weight.float()),
            "conv_in_bias": _vector(conv.proj_in.bias),
            "conv_weight": conv.conv.weight.float()[:, 0].T,
            "conv_bias": _vector(conv.conv.bias),
            "conv_norm": _vector(conv.norm_out.weight),
            "conv_out": _pack(conv.proj_out.weight),
            "conv_out_bias": _vector(conv.proj_out.bias),
        }
    return Arguments(Block, **fields)


def _spectral(layer: separator.SpectralEncoder | separator.SpectralDecoder) -> Arguments:
    attention = layer.attention
    heads, queries, head_dim = attention.queries.shape
    dim = heads * head_dim
    scale = torch.tensor([SCORE_SCALE * head_dim**-0.5, 1]).view(2, 1, 1)
    key_value = attention.key_value.weight.float() * attention.norm.weight.float()
    key_value = _pad(key_value.unflatten(0, (heads, 2, head_dim)) * scale, 2)
    is_encoder = isinstance(layer, separator.SpectralEncoder)
    return Arguments(
        Spectral,
        dim=dim,
        heads=heads,
        queries=queries,
        keys=attention.bias.shape[-1],
        conv_inputs=layer.conv_in.in_channels,
        conv_outputs=layer.conv_out.out_channels,
        outputs=layer.conv_out.out_channels,
        query=_pad(attention.queries).bfloat16().contiguous(),
        **_score_bias(attention.bias),
        key_value=_pack(key_value.flatten(0, 2)),
        out=_pack(_pad(attention.out.weight.unflatten(1, (heads, head_dim))).flatten(1)),
        expand=_pack(attention.feed_forward_in.weight.float() * attention.feed_forward_norm.weight.float()),
        expand_bias=_vector(attention.feed_forward_in.bias),
        contract=_pack(attention.feed_forward_out.weight),
        contract_bias=_vector(attention.feed_forward_out.bias),
        conv_in=_pack_conv2d(layer.conv_in.weight),
        conv_in_bias=_vector(layer.conv_in.bias),
        conv_out=_pack_conv2d(layer.conv_out.weight),
        conv_out_bias=_vector(layer.conv_out.bias),
        norm_in=_vector(layer.norm_in.weight) if is_encoder else None,
        norm_out=_vector(layer.norm_out.weight) if is_encoder else None,
    )


class SeparatorKernels:
    """Predicts the masks of a :class:`~stem_fission.separator.Separator`."""

    def __init__(self, library: ctypes.CDLL, model: separator.Separator) -> None:
        self.library = library
        self.config = model.config
        self.masks = model.decoder.conv_out.out_channels
        self.encoder = _spectral(model.encoder)
        self.decoder = _spectral(model.decoder)
        self.layers = [(_block(layer.time), _block(layer.band)) for layer in model.layers]
        self.downsample = model.downsample
        self.upsample = model.upsample
        self.band_angles = _angles(separator.rotary_positions(self.config.bands, torch.device("cpu")))

    def __call__(self, spectrum: Tensor, residuals: list[Tensor], embedding: Tensor | None) -> Tensor:
        return torch.stack(
            [self._transform(x, [r[i, :, 0] for r in residuals], embedding) for i, x in enumerate(spectrum)]
        )

    def _transform(self, spectrum: Tensor, residuals: list[Tensor], embedding: Tensor | None) -> Tensor:
        """Predicts masks from ``spectrum`` [channels, frames, freqs], like ``Separator._transform``."""
        self.library.set_threads(torch.get_num_threads())
        channels, frames, freqs = spectrum.shape
        bands = self.config.bands
        padded = torch.zeros(frames + 2, freqs + 2, BLOCK, dtype=torch.bfloat16)
        padded[1:-1, 1:-1, :channels] = spectrum.permute(1, 2, 0)

        residual = _extend(residuals[0], frames)
        if embedding is not None:
            residual = residual + embedding.float()
        compressed = torch.zeros(frames + 2, bands + 2, self.config.spectral_dim, dtype=torch.bfloat16)
        x = self._tokens(frames)
        tensors = map(_pointer, (residual, compressed, x))
        self.library.encode_spectrum(self.encoder.pointer, _pointer(padded), ctypes.c_int64(frames), *tensors)

        skips: list[Tensor] = []
        stride = 1
        for (time, band), next_stride, residual in zip(self.layers, self.config.strides, residuals[1:]):
            if next_stride > stride:
                skips.append(x)
                x = self._resample(self.downsample[len(skips) - 1], x)
            elif next_stride < stride:
                skip = skips.pop()
                x = self._resample(self.upsample[len(skips)], x, skip)
            stride = next_stride
            frames = x.shape[0] - 2
            angles = _angles(separator.rotary_positions(frames, torch.device("cpu")))
            size = ctypes.c_int64(frames), ctypes.c_int64(bands)
            self.library.transform_time(time.pointer, _pointer(x), *size, *map(_pointer, angles))
            residual = _extend(residual, frames)
            self.library.transform_bands(
                band.pointer, _pointer(x), *size, *map(_pointer, self.band_angles), _pointer(residual)
            )

        masks = torch.empty(frames, freqs, self.masks)
        self.library.decode_spectrum(self.decoder.pointer, _pointer(x), ctypes.c_int64(frames), _pointer(masks))
        return masks.permute(2, 0, 1)

    def _tokens(self, frames: int) -> Tensor:
        """Returns band tokens with a border of zeros, which pads the convolutions."""
        return torch.zeros(frames + 2, self.config.bands + 2, self.config.dim, dtype=torch.bfloat16)

    def _resample(self, module: torch.nn.Module, *tokens: Tensor) -> Tensor:
        dtype = module.proj.weight.dtype
        x = module(*(t[None, 1:-1, 1:-1].to(dtype) for t in tokens))[0]
        out = self._tokens(len(x))
        out[1:-1, 1:-1] = x
        return out


def _extend(residual: Tensor, frames: int) -> Tensor:
    """Pads ``residual`` [frames, dim] with zeros."""
    return F.pad(residual.float(), (0, 0, 0, frames - len(residual))).contiguous()


class EncoderKernels:
    """Runs the blocks of an :class:`~stem_fission.encoder.AudioEncoder`."""

    def __init__(self, library: ctypes.CDLL, model: encoder.AudioEncoder) -> None:
        self.library = library
        self.layers = [self._layer(block) for block in model.blocks]

    @staticmethod
    def _layer(block: encoder.EncoderBlock) -> Arguments:
        heads, dim = block.heads, block.qkv.in_features
        head_dim = dim // heads

        def absorb(norm: torch.nn.LayerNorm, linear: torch.nn.Linear) -> tuple[Tensor, Tensor]:
            """Makes the weights and the bias of ``norm`` part of the layer that follows."""
            weight = linear.weight.float()
            return weight * norm.weight.float(), linear.bias.float() + weight @ norm.bias.float()

        scale = torch.tensor([1, SCORE_SCALE * head_dim**-0.5, 1]).view(3, 1, 1)
        weight, bias = absorb(block.attention_norm, block.qkv)
        weight = _pad(weight.unflatten(0, (3, heads, head_dim)) * scale[..., None], 2)
        bias = _pad(bias.unflatten(0, (3, heads, head_dim)) * scale)
        expand, expand_bias = absorb(block.feed_forward_norm, block.feed_forward_in)
        return Arguments(
            EncoderLayer,
            dim=dim,
            heads=heads,
            head_dim=_round_up(head_dim),
            qkv=_pack(weight.flatten(0, 2)),
            qkv_bias=bias.flatten(),
            out=_pack(_pad(block.attention_out.weight.unflatten(1, (heads, head_dim))).flatten(1)),
            out_bias=_vector(block.attention_out.bias),
            **_quantize("expand", torch.cat(expand.chunk(2)[::-1])),  # the values come before the gates
            expand_bias=torch.cat(expand_bias.chunk(2)[::-1]),
            **_quantize("contract", block.feed_forward_out.weight),
            contract_bias=_vector(block.feed_forward_out.bias),
        )

    def __call__(self, index: int, x: Tensor, rotary: Tensor) -> Tensor:
        """Returns the output of a block for ``x`` [batch, length, dim]."""
        self.library.set_threads(torch.get_num_threads())
        angles = _angles(rotary)
        out = x.to(torch.bfloat16, copy=True, memory_format=torch.contiguous_format)
        for sequence in out:
            size = ctypes.c_int64(len(sequence))
            self.library.encode_audio(self.layers[index].pointer, _pointer(sequence), size, *map(_pointer, angles))
        return out.to(x.dtype)
