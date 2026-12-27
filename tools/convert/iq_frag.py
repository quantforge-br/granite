"""GGUF weight blocks in the order the int8 tensor cores take them, without a bit more or less.

A GGUF block holds 256 weights of one row. The products (src/models/muse_glimmer/kernels/iq_products.cu) take 16 rows
and 32 columns at a time (mma m16n8k32's first operand), and a thread of the 32 holds columns 8 t .. 8 t + 7 of rows g
and g + 8 (thread 4 g + t). So a tile of 16 rows and a block of 256 columns is written as what each thread reads: its
planes of 16-byte words, then its planes of 4-byte words, then what a pair of rows shares (scales). The codes, signs,
grid indices and scales are the block's own; a tile takes the bytes of its 16 blocks.

pack(type, blocks) -> [tiles][blocks][16 * block bytes]; the kernels' parity test holds a product over the packed
bytes to one over the dequantized weights. Needs numpy.

SIGNED has a second order of two types, under numbers of the pack's own: a field a grid index, with the signs of its four
values above the index, so that one look-up gives the signed values. IQ3_XXS's takes 102 bytes for GGUF's 98: the eighth
sign of a group of 8, which GGUF leaves to the parity of the others, is written, and the scales have a word of their own.
"""
from __future__ import annotations

import numpy as np

IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, Q2_K = 19, 29, 16, 17, 22, 10
IQ3_XXS, IQ3_S, Q3_K, IQ4_XS, Q4_K, Q8_0, Q2_0, Q1_0 = 18, 21, 11, 23, 12, 8, 42, 41
NAME = {IQ1_S: "IQ1_S", IQ1_M: "IQ1_M", IQ2_XXS: "IQ2_XXS", IQ2_XS: "IQ2_XS", IQ2_S: "IQ2_S", Q2_K: "Q2_K",
        IQ3_XXS: "IQ3_XXS", IQ3_S: "IQ3_S", Q3_K: "Q3_K", IQ4_XS: "IQ4_XS", Q4_K: "Q4_K", Q8_0: "Q8_0", Q2_0: "Q2_0",
        Q1_0: "Q1_0"}
# bytes of 256 weights as GGUF holds them (Q8_0: eight blocks of 32, Q2_0: four of 64, Q1_0: two of 128)
BYTES = {IQ1_S: 50, IQ1_M: 56, IQ2_XXS: 66, IQ2_XS: 74, IQ2_S: 82, Q2_K: 84, IQ3_XXS: 98, IQ3_S: 110, Q3_K: 110,
         IQ4_XS: 136, Q4_K: 144, Q8_0: 272, Q2_0: 72, Q1_0: 36}
SIGNED = {IQ3_XXS: IQ3_XXS + 64, IQ3_S: IQ3_S + 64}
NAME |= {to: NAME[ty] + "_SIGNED" for ty, to in SIGNED.items()}
PACKED = BYTES | {SIGNED[IQ3_XXS]: 102, SIGNED[IQ3_S]: 110}      # and as an order of pack() holds them


def _u16(a):
    return np.ascontiguousarray(a).view("<u2")


def _u32(a):
    return np.ascontiguousarray(a).view("<u4")


class _Tile:
    """What the threads read, assembled plane by plane. Fields come as [rows][blocks][8 steps][4 groups of 8 columns]."""

    def __init__(self, rows: int, blocks: int):
        self.tiles, self.blocks, self.parts = rows // 16, blocks, []

    def pair(self, f):
        """[rows][blocks][...] -> (rows g, rows g + 8), each [tiles][blocks][8 g][...]"""
        x = np.moveaxis(f.reshape((self.tiles, 2, 8) + f.shape[1:]), 3, 1)     # [tiles][blocks][2][8][...]
        return x[:, :, 0], x[:, :, 1]

    def lanes(self, w):
        """[tiles][blocks][8 g][words][4 t] u32: a thread's words, whole planes of four words"""
        n = w.shape[3]
        x = np.ascontiguousarray(np.moveaxis(w.astype("<u4"), 3, 4))            # [tiles][blocks][g][t][words]
        x = x.reshape(self.tiles, self.blocks, 32, n)
        at = 0
        while at < n:
            k = 4 if n - at >= 4 else n - at
            self.parts.append(x[..., at:at + k].reshape(self.tiles, self.blocks, -1))
            at += k

    def rows(self, w):
        """[tiles][blocks][8 g][words] u32: what a pair of rows shares, one plane"""
        self.parts.append(np.ascontiguousarray(w.astype("<u4")).reshape(self.tiles, self.blocks, -1))

    def bytes(self, size: int) -> np.ndarray:
        out = np.concatenate(self.parts, -1)
        if out.shape[-1] * 4 != 16 * size:
            raise ValueError(f"a tile of {out.shape[-1] * 4} bytes for blocks of {size}")
        return out.view(np.uint8)


def _halves(lo, hi):
    return lo.astype(np.uint32) | hi.astype(np.uint32) << 16


def _nibble_share(ls0, ls1):
    """Two rows' eight 4-bit scales [..][8 g][8 steps] as two bits a thread and step [..][8 g][8 steps][4 t]: threads 0
    and 1 the first row's low and high halves, 2 and 3 the second's."""
    return np.stack([ls0 & 3, ls0 >> 2, ls1 & 3, ls1 >> 2], -1).astype(np.uint32)


def _nibbles(v):
    """[..][8 n] 4-bit values -> [..][n] words, the first lowest"""
    v = v.astype(np.uint32).reshape(v.shape[:-1] + (-1, 8))
    return sum(v[..., i] << (4 * i) for i in range(8))


def _d(b, at):
    return _u16(b[..., at:at + 2])[..., 0]


def _fields(f0, f1, bits: int):
    """Two rows' fields [..][8 steps][4 t][2 halves] as a lane's words [..][bits][4 t]: a step's four, the first row's low
    and high columns, then the second's, one step after the other from the first word's lowest bit"""
    w = np.zeros(f0.shape[:-3] + (bits, 4), np.uint32)
    for i in range(32):
        v, (k, at) = (f1 if i & 2 else f0)[..., i >> 2, :, i & 1], divmod(bits * i, 32)
        w[..., k, :] |= v << np.uint32(at)
        if at + bits > 32:
            w[..., k + 1, :] |= v >> np.uint32(32 - at)
    return w


def _pack_signed(t: _Tile, ty: int, b: np.ndarray) -> None:
    R, B, _ = b.shape
    q = b[..., 2:66].reshape(R, B, 8, 4, 2).astype(np.uint32)
    if ty == IQ3_S:
        low = 9
        q |= np.stack([(b[..., 66:74, None] >> np.arange(h, 8, 2, dtype=np.uint8)) & 1 for h in range(2)], -1).astype(np.uint32) << 8
        sg = b[..., 74:106].reshape(R, B, 8, 4)
        ls = np.stack([b[..., 106:110] & 15, b[..., 106:110] >> 4], -1).reshape(R, B, 8)
    else:
        low = 8
        aux = _u32(b[..., 66:98]).reshape(R, B, 8)
        sg = (aux[..., None] >> np.arange(0, 28, 7, dtype=np.uint32)) & 127
        sg = sg | (np.bitwise_count(sg).astype(np.uint32) & 1) << 7
        ls = aux >> 28
    f0, f1 = t.pair(q | np.stack([sg & 15, sg >> 4], -1).astype(np.uint32) << low)
    t.lanes(_fields(f0, f1, low + 4))
    l0, l1 = t.pair(ls)
    t.rows(np.stack([_nibbles(l0)[..., 0], _nibbles(l1)[..., 0]], -1))
    d0, d1 = t.pair(_d(b, 0))
    t.rows(_halves(d0, d1)[..., None])


def pack(ty: int, b: np.ndarray) -> np.ndarray:
    """[rows][blocks][bytes of 256 weights] u8 -> [rows / 16][blocks][16 * PACKED[ty]] u8; of a SIGNED order the blocks are
    those of the type it orders"""
    R, B, size = b.shape
    own = next((of for of, to in SIGNED.items() if to == ty), None)
    if R % 16 or size != BYTES[own or ty]:
        raise ValueError(f"{NAME[ty]}: {R} rows of blocks of {size} bytes")
    t = _Tile(R, B)
    if own:
        _pack_signed(t, own, b)
    elif ty == IQ3_S:
        q = b[..., 2:66].reshape(R, B, 8, 4, 2)
        qh = b[..., 66:74]
        hi = np.stack([(qh >> (2 * i)) & 3 for i in range(4)], -1)              # two high bits a group of 8
        sg = b[..., 74:106].reshape(R, B, 8, 4)
        ls = np.stack([b[..., 106:110] & 15, b[..., 106:110] >> 4], -1).reshape(R, B, 8)
        (q0, q1), (h0, h1), (s0, s1), (l0, l1) = t.pair(q), t.pair(hi), t.pair(sg), t.pair(ls)
        idx = (q0[..., 0].astype(np.uint32) | q0[..., 1].astype(np.uint32) << 8 | q1[..., 0].astype(np.uint32) << 16 |
               q1[..., 1].astype(np.uint32) << 24)
        sign = s0.astype(np.uint32) | s1.astype(np.uint32) << 8
        sign = _halves(sign[..., 0::2, :], sign[..., 1::2, :])
        high = sum((h0 | h1 << 2).astype(np.uint32)[..., s, :] << (4 * s) for s in range(8))[..., None, :]
        t.lanes(np.concatenate([idx, sign, high], -2))
        t.rows(np.stack([_nibbles(l0)[..., 0], _nibbles(l1)[..., 0]], -1))
        d0, d1 = t.pair(_d(b, 0))
        t.rows(_halves(d0, d1)[..., None])
    elif ty == IQ3_XXS:
        q = b[..., 2:66].reshape(R, B, 8, 4, 2)
        aux = _u32(b[..., 66:98]).reshape(R, B, 8)
        sg = np.stack([(aux >> (7 * i)) & 127 for i in range(4)], -1)
        (q0, q1), (s0, s1), (l0, l1) = t.pair(q), t.pair(sg), t.pair(aux >> 28)
        idx = (q0[..., 0].astype(np.uint32) | q0[..., 1].astype(np.uint32) << 8 | q1[..., 0].astype(np.uint32) << 16 |
               q1[..., 1].astype(np.uint32) << 24)
        h = s0 | s1 << 7 | _nibble_share(l0, l1) << 14
        t.lanes(np.concatenate([idx, _halves(h[..., 0::2, :], h[..., 1::2, :])], -2))
        d0, d1 = t.pair(_d(b, 0))
        t.rows(_halves(d0, d1)[..., None])
    elif ty == IQ2_XXS:
        w = _u32(b[..., 2:66]).reshape(R, B, 8, 2)
        q = np.stack([(w[..., 0] >> (8 * i)) & 255 for i in range(4)], -1)
        sg = np.stack([(w[..., 1] >> (7 * i)) & 127 for i in range(4)], -1)
        (h0, h1), (l0, l1) = t.pair(q | sg << 8), t.pair(w[..., 1] >> 28)
        share = _nibble_share(l0, l1)
        t.lanes(_halves(h0 | (share & 1) << 15, h1 | (share >> 1) << 15))
        d0, d1 = t.pair(_d(b, 0))
        t.rows(_halves(d0, d1)[..., None])
    elif ty in (IQ2_XS, IQ2_S):
        if ty == IQ2_XS:
            h0, h1 = t.pair(_u16(b[..., 2:66]).reshape(R, B, 8, 4))
            t.lanes(_halves(h0, h1))
        else:
            q, sg = b[..., 2:34].reshape(R, B, 8, 4), b[..., 34:66].reshape(R, B, 8, 4)
            hi = np.stack([(b[..., 66:74] >> (2 * i)) & 3 for i in range(4)], -1)
            (h0, h1), (i0, i1) = t.pair(q.astype(np.uint32) | sg.astype(np.uint32) << 8), t.pair(hi)
            high = sum((i0 | i1 << 2).astype(np.uint32)[..., s, :] << (4 * s) for s in range(8))[..., None, :]
            t.lanes(np.concatenate([_halves(h0, h1), high], -2))
        sc = b[..., 66:74] if ty == IQ2_XS else b[..., 74:82]
        l0, l1 = t.pair(_nibbles(np.stack([sc & 15, sc >> 4], -1).reshape(R, B, 16)))
        t.rows(np.concatenate([l0, l1], -1))
        d0, d1 = t.pair(_d(b, 0))
        t.rows(_halves(d0, d1)[..., None])
    elif ty in (IQ1_S, IQ1_M):
        if ty == IQ1_S:
            q = b[..., 2:34].reshape(R, B, 8, 4).astype(np.uint32)
            qh = _u16(b[..., 34:50]).reshape(R, B, 8).astype(np.uint32)
            idx = np.stack([q[..., i] | ((qh >> (3 * i)) & 7) << 8 for i in range(4)], -1)
            # a step's 4 bits a row: the 3-bit scale, then the shift
            (i0, i1), (l0, l1) = t.pair(idx), t.pair(qh >> 12)
            share = _nibble_share(l0, l1)
            f = i0 | i1 << 11 | share << 22
        else:
            q = b[..., 0:32].reshape(R, B, 8, 4).astype(np.uint32)
            n = np.stack([b[..., 32:48] & 15, b[..., 32:48] >> 4], -1).reshape(R, B, 8, 4).astype(np.uint32)
            i0, i1 = t.pair(q | n << 8)
            f = i0 | i1 << 12
        # eight 24-bit fields in six words: four words' low 24 bits are steps 0 .. 3 and their high bytes step 4; the
        # other two words hold steps 5 and 6, their high bytes and the pieces of step 7 the same way
        w = [f[..., s, :] | ((f[..., 4, :] >> (8 * s)) & 255) << 24 if s < 3 else f[..., 3, :] | (f[..., 7, :] >> 16) << 24
             for s in range(4)]
        w += [f[..., 5, :] | (f[..., 7, :] & 255) << 24, f[..., 6, :] | ((f[..., 7, :] >> 8) & 255) << 24]
        t.lanes(np.stack(w, -2))
        if ty == IQ1_S:
            d0, d1 = t.pair(_d(b, 0))
            t.rows(_halves(d0, d1)[..., None])
        else:
            s0, s1 = t.pair(_u32(b[..., 48:56]).reshape(R, B, 2))                # scales and the packed fp16, as stored
            t.rows(np.concatenate([s0, s1], -1))
    elif ty in (Q2_K, Q3_K):
        qs = b[..., 16:80] if ty == Q2_K else b[..., 32:96]
        # 32 bytes hold 128 values, value 32 i + j the bits 2 i of byte j
        q = np.stack([(qs.reshape(R, B, 2, 32) >> (2 * i)) & 3 for i in range(4)], 3).reshape(R, B, 256)
        t_lo = _twos(t, q.reshape(R, B, 8, 4, 8).astype(np.uint32))
        if ty == Q2_K:
            t.lanes(t_lo)
            s0, s1 = t.pair(_u32(b[..., 0:16]).reshape(R, B, 4))
            t.rows(s0), t.rows(s1)
            d0, d1 = t.pair(_u32(b[..., 80:84]).reshape(R, B))
            t.rows(np.stack([d0, d1], -1))
        else:
            h = np.unpackbits(b[..., 0:32], axis=-1, bitorder="little").reshape(R, B, 32, 8)
            h = 1 - np.moveaxis(h, 3, 2).reshape(R, B, 256)                        # 1: the value is negative
            n0, n1 = t.pair(h.reshape(R, B, 8, 4, 8).astype(np.uint32))
            nw = [n0[..., :4], n0[..., 4:], n1[..., :4], n1[..., 4:]]
            hi = sum(nw[k][..., i] << (8 * i + k) for k in range(4) for i in range(4))
            t.lanes(np.concatenate([t_lo, hi[..., 0::2, :] | hi[..., 1::2, :] << 4], -2))
            sc = b[..., 96:108].astype(np.uint32)
            lo = np.concatenate([sc[..., :8] & 15, sc[..., :8] >> 4], -1)
            up = np.stack([(sc[..., 8 + (j & 3)] >> (2 * (j >> 2))) & 3 for j in range(16)], -1)
            l6 = (lo | up << 4) ^ 32                                               # 6-bit two's complement
            w = [sum(l6[..., 5 * k + i] << (6 * i) for i in range(5)) for k in range(3)]
            w[0] |= (l6[..., 15] & 3) << 30
            w[1] |= ((l6[..., 15] >> 2) & 3) << 30
            w[2] |= (l6[..., 15] >> 4) << 30
            s0, s1 = t.pair(np.stack(w, -1))
            d0, d1 = t.pair(_d(b, 108))
            t.rows(np.stack([s0[..., 0], s0[..., 1], s0[..., 2], _halves(d0, d1)], -1))
            t.rows(s1)
    elif ty == IQ4_XS:
        q = b[..., 8:136].reshape(R, B, 8, 16)
        v = np.concatenate([q & 15, q >> 4], -1).reshape(R, B, 8, 4, 8).astype(np.uint32)
        v0, v1 = t.pair(v)
        t.lanes(np.stack([_nibbles(v0)[..., 0], _nibbles(v1)[..., 0]], -2).reshape(v0.shape[:3] + (16, 4)))
        sh = _u16(b[..., 2:4]).reshape(R, B).astype(np.uint32)
        sl = np.stack([b[..., 4:8] & 15, b[..., 4:8] >> 4], -1).reshape(R, B, 8).astype(np.uint32)
        l6 = (sl | np.stack([(sh >> (2 * i)) & 3 for i in range(8)], -1) << 4) ^ 32   # ls - 32
        lo, hi = sum(l6[..., i] << (6 * i) for i in range(5)), sum(l6[..., 5 + i] << (6 * i) for i in range(3))
        (a0, a1), (c0, c1), (d0, d1) = t.pair(lo), t.pair(hi), t.pair(_d(b, 0))
        t.rows(np.stack([a0 | (c0 & 3) << 30, a1 | (c1 & 3) << 30, c0 >> 2 | (c1 >> 2) << 16, _halves(d0, d1)], -1))
    elif ty == Q4_K:
        q = b[..., 16:144].reshape(R, B, 4, 32)
        v = np.stack([q & 15, q >> 4], -2).reshape(R, B, 8, 4, 8).astype(np.uint32)
        _four(t, v)
        u = _u32(b[..., 4:16]).reshape(R, B, 3)
        # ggml's 12 bytes: scales 0 .. 3 and mins 0 .. 3 low 6 bits, the high bits the others' upper two
        dm = _u32(b[..., 0:4]).reshape(R, B, 1)
        (u0, u1), (d0, d1) = t.pair(u), t.pair(dm)
        t.rows(np.concatenate([u0, d0], -1)), t.rows(np.concatenate([u1, d1], -1))
    elif ty == Q2_0:
        x = b.reshape(R, B, 4, 18)
        q = np.stack([(x[..., 2:] >> (2 * i)) & 3 for i in range(4)], -1)
        t.lanes(_twos(t, q.reshape(R, B, 8, 4, 8).astype(np.uint32)))
        d0, d1 = t.pair(_u16(x[..., :2]).reshape(R, B, 4))
        t.rows(_halves(d0, d1))
    elif ty == Q1_0:
        x = b.reshape(R, B, 2, 18)
        # a step's signs of a lane are a byte a row: four words hold all of its 256 columns
        q0, q1 = t.pair(x[..., 2:].reshape(R, B, 8, 4))
        f = q0.astype(np.uint32) | q1.astype(np.uint32) << 8
        t.lanes(_halves(f[..., 0::2, :], f[..., 1::2, :]))
        d0, d1 = t.pair(_u16(x[..., :2]).reshape(R, B, 2))
        t.rows(np.stack([_halves(d[..., 0], d[..., 1]) for d in (d0, d1)], -1))
    elif ty == Q8_0:
        x = b.reshape(R, B, 8, 34)
        v = _u32(x[..., 2:]).reshape(R, B, 8, 4, 2)
        v0, v1 = t.pair(v)
        w = np.stack([v0[..., 0], v0[..., 1], v1[..., 0], v1[..., 1]], -2)       # [tiles][B][g][step][4 words][t]
        t.lanes(w.reshape(w.shape[:3] + (32, 4)))
        s0, s1 = t.pair(_u16(x[..., :2]).reshape(R, B, 8))
        t.rows(_halves(s0[..., 0::2], s0[..., 1::2])), t.rows(_halves(s1[..., 0::2], s1[..., 1::2]))
    else:
        raise ValueError(f"no order for GGUF type {ty}")
    return t.bytes(PACKED[ty])


def _twos(t: _Tile, v):
    """2-bit codes [rows][blocks][8 steps][4 t][8 columns]: a thread's step is a word, byte i the columns i and 4 + i of
    row g, then of row g + 8, lowest first."""
    a0, a1 = t.pair(v)
    words = [a0[..., :4], a0[..., 4:], a1[..., :4], a1[..., 4:]]
    return sum(words[k][..., i] << (8 * i + 2 * k) for k in range(4) for i in range(4))


def _four(t: _Tile, v):
    """4-bit codes [rows][blocks][8 steps][4 t][8 columns]: a thread's step is a word a row, columns 0 .. 3 its bytes'
    low nibbles and 4 .. 7 their high ones."""
    v0, v1 = t.pair(v)
    w = [sum((x[..., i] | x[..., 4 + i] << 4) << (8 * i) for i in range(4)) for x in (v0, v1)]
    s = np.stack(w, -2)                                                            # [tiles][B][g][step][2][t]
    t.lanes(s.reshape(s.shape[:3] + (16, 4)))
