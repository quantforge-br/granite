"""The nemotron_h pack's product units: 32 rows by 32 columns of a projection, in the order a warp's lanes hand them to
the tensor cores (src/models/nemotron_h/kernels/units.cuh reads them).

A step of int8 `mma m16n8k32` takes 16 rows by 32 columns, so a unit is two steps' first operands, of rows 0 .. 15 and of
rows 16 .. 31. Lane 4 g + t has eight words of four values, columns 8 t .. 8 t + 7 of the rows g, g + 8, g + 16, g + 24:

    word 4 h + 2 k + u: row 16 h + 8 u + g, columns 8 t + 4 k .. + 3, a byte a column

  Q8_0   the eight words as they are: 512 bytes of words 0 .. 3, lane after lane, then 512 of words 4 .. 7
  5 bits the eight words in five. Words 0 .. 4 keep their values in bits 7 .. 3 of each byte, and the three bits below
         hold the other words, byte by byte: 5's upper three bits in word 0 and its lower two in word 3 (bits 1, 0); 6's
         the same in words 1 and 4; 7's upper three in word 2, then a bit each in words 3 and 4 (bit 2). 512 bytes of
         words 0 .. 3, lane after lane, then 128 of word 4
  scales after the values: fp16 [g][4], of rows g, g + 8, g + 16, g + 24; Q5_1's offsets after its scales, the same way

A Q5_0 value is stored as code - 16 in two's complement, so a masked byte is the int8 8 (code - 16); a Q5_1 value is its
code, so a masked byte is the uint8 8 code. No value or scale is rounded: the units hold the GGUF's blocks bit for bit.

BF16 has units of 32 rows by 16 columns, two steps of `mma m16n8k16`: 512 bytes for rows 0 .. 15, then for 16 .. 31. Lane
4 g + t has four words of two values: rows g, g + 8 of columns 4 t, 4 t + 1, then of columns 4 t + 2, 4 t + 3.
"""
from __future__ import annotations

import numpy as np

ROWS, COLS = 32, 32
Q5_0, Q5_1, Q8_0 = 6, 7, 8                                 # ggml's types
BLOCK = {Q5_0: 22, Q5_1: 24, Q8_0: 34}                    # a block of 32 values in a GGUF
UNIT = {ty: ROWS * n for ty, n in BLOCK.items()}           # a unit holds 32 of them and nothing else


def _check(rows: int, cols: int, step: int) -> None:
    if rows % ROWS or cols % step:
        raise ValueError(f"{rows} rows by {cols} columns are not whole units of {ROWS} by {step}")


def split_blocks(ty: int, blocks: np.ndarray):
    """[rows][steps][BLOCK[ty]] bytes of a GGUF -> the values [rows][steps][32] as stored in a unit, and the block's fp16
    words (scale; and offset) as bits, each [rows][steps]."""
    if ty == Q8_0:
        return blocks[..., 2:], [_u16(blocks, 0)]
    at = {Q5_0: 2, Q5_1: 4}[ty]
    fifth = np.unpackbits(blocks[..., at:at + 4], axis=-1, bitorder="little")
    nibbles = blocks[..., at + 4:]
    q = np.concatenate([nibbles & 15, nibbles >> 4], axis=-1) | fifth << 4
    return (q ^ 16, [_u16(blocks, 0)]) if ty == Q5_0 else (q, [_u16(blocks, 0), _u16(blocks, 2)])


def _u16(blocks: np.ndarray, at: int) -> np.ndarray:
    return blocks[..., at].astype(np.uint16) | blocks[..., at + 1].astype(np.uint16) << 8


def _lanes(v: np.ndarray) -> np.ndarray:
    """[rows][steps][32] bytes -> [rows / 32][steps][32 lanes][8 words][4]."""
    rows, steps, _ = v.shape
    return v.reshape(rows // ROWS, 2, 2, 8, steps, 4, 2, 4).transpose(0, 4, 3, 5, 1, 6, 2, 7).reshape(rows // ROWS, steps, 32, 8, 4)


def pack(ty: int, blocks: np.ndarray) -> np.ndarray:
    """[rows][steps][BLOCK[ty]] bytes, whole rows of a GGUF's blocks -> [rows / 32][steps][UNIT[ty]] bytes."""
    rows, steps, size = blocks.shape
    if ty not in BLOCK or size != BLOCK[ty]:
        raise ValueError(f"blocks of {size} bytes are not of type {ty}")
    _check(rows, steps * COLS, COLS)
    values, scales = split_blocks(ty, blocks)
    o = _lanes(values)
    out = np.empty((rows // ROWS, steps, UNIT[ty]), np.uint8)
    if ty == Q8_0:
        out[..., :512] = o[..., :4, :].reshape(rows // ROWS, steps, 512)
        out[..., 512:1024] = o[..., 4:, :].reshape(rows // ROWS, steps, 512)
        at = 1024
    else:
        w = o[..., :5, :] << 3
        five, six, seven = o[..., 5, :], o[..., 6, :], o[..., 7, :]
        w[..., 0, :] |= five >> 2
        w[..., 1, :] |= six >> 2
        w[..., 2, :] |= seven >> 2
        w[..., 3, :] |= (five & 3) | (seven >> 1 & 1) << 2
        w[..., 4, :] |= (six & 3) | (seven & 1) << 2
        out[..., :512] = w[..., :4, :].reshape(rows // ROWS, steps, 512)
        out[..., 512:640] = w[..., 4, :].reshape(rows // ROWS, steps, 128)
        at = 640
    for s in scales:
        words = np.ascontiguousarray(s.reshape(rows // ROWS, 4, 8, steps).transpose(0, 3, 2, 1)).astype("<u2")
        out[..., at:at + 64] = words.view(np.uint8).reshape(rows // ROWS, steps, 64)
        at += 64
    return out


def unpack(ty: int, units: np.ndarray):
    """What pack() made -> the values [rows][steps][32] and the scales, as split_blocks() gives them."""
    tiles, steps, _ = units.shape
    o = np.empty((tiles, steps, 32, 8, 4), np.uint8)
    if ty == Q8_0:
        o[..., :4, :] = units[..., :512].reshape(tiles, steps, 32, 4, 4)
        o[..., 4:, :] = units[..., 512:1024].reshape(tiles, steps, 32, 4, 4)
        at = 1024
    else:
        w = np.concatenate([units[..., :512].reshape(tiles, steps, 32, 4, 4), units[..., 512:640].reshape(tiles, steps, 32, 1, 4)], axis=3)
        o[..., :5, :] = w >> 3
        o[..., 5, :] = (w[..., 0, :] & 7) << 2 | w[..., 3, :] & 3
        o[..., 6, :] = (w[..., 1, :] & 7) << 2 | w[..., 4, :] & 3
        o[..., 7, :] = (w[..., 2, :] & 7) << 2 | (w[..., 3, :] >> 2 & 1) << 1 | w[..., 4, :] >> 2 & 1
        at = 640
    values = o.reshape(tiles, steps, 8, 4, 2, 2, 2, 4).transpose(0, 4, 6, 2, 1, 3, 5, 7).reshape(tiles * ROWS, steps, 32)
    scales = []
    while at < units.shape[-1]:
        s = np.ascontiguousarray(units[..., at:at + 64]).view("<u2").reshape(tiles, steps, 8, 4)
        scales.append(s.transpose(0, 3, 2, 1).reshape(tiles * ROWS, steps))
        at += 64
    return values, scales


def pack_bf16(x: np.ndarray) -> np.ndarray:
    """[rows][cols] BF16 bits -> [rows / 32][cols / 16][2][32 lanes][8] of them."""
    rows, cols = x.shape
    _check(rows, cols, 16)
    v = x.reshape(rows // ROWS, 2, 2, 8, cols // 16, 4, 2, 2)
    return np.ascontiguousarray(v.transpose(0, 4, 1, 3, 5, 6, 2, 7)).reshape(rows // ROWS, cols // 16, 2, 32, 8)
