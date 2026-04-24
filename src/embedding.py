import cv2
import numpy as np
import os
import csv
from PIL import Image as PILImage
import math

# ----------------------------------------------------------------------
# Helper: binary strings (MSB first)
# ----------------------------------------------------------------------
def bin18(x): return ''.join(str((x >> i) & 1) for i in range(17, -1, -1))
def bin16(x): return ''.join(str((x >> i) & 1) for i in range(15, -1, -1))
def bin10(x): return ''.join(str((x >> i) & 1) for i in range(9, -1, -1))

# ----------------------------------------------------------------------
# EMBEDDING
# ----------------------------------------------------------------------
def emb(Image, direction='h'):
    m, n = Image.shape
    p  = np.zeros((m, n), dtype=np.int16)   # high nibble
    p1 = np.zeros((m, n), dtype=np.int16)   # low nibble

    # ---- split pixels ----
    for i in range(m):
        for j in range(n):
            a = Image[i, j]
            p[i, j]  = a // 10
            p1[i, j] = a %  10

    if direction == 'h':
        pair_iter = [(i, j, i, j+1) for i in range(m) for j in range(0, n, 2)]
    else:
        pair_iter = [(i, j, i+1, j) for j in range(n) for i in range(0, m, 2)]

    # ---- count embeddable pairs ----
    cnt = sum(1 for i1, j1, i2, j2 in pair_iter if p[i1, j1] > 1 and p[i1, j1] == p[i2, j2])
    print(f"[{direction}] Valid embedding opportunities (pairs) : {cnt}")

    # ---- L: 1-bit flags for false shift-back ----
    L = []
    for i1, j1, i2, j2 in pair_iter:
        if p[i1, j1] > 1:
            if p[i2, j2] == 0:
                L.append(0)
            elif p[i2, j2] == 1:
                L.append(1)

    print(f"[{direction}] False-positive pairs (|L|)            : {len(L)}")

    # ---- payload W ----
    # Let's say 18 bits for payload length (P_len)
    
    aux_len = 18 + len(L)
    payload_len = cnt - aux_len
    if payload_len < 0:
        print(f"[{direction}] Warning: Insufficient capacity; setting W empty")
        W = []
        payload_len = 0
    else:
        W = list(np.random.randint(2, size=payload_len))
    print(f"[{direction}] Payload bits (W)                     : {len(W)}")
    print(f"[{direction}] Total embedded bits (P_len+L+W)      : {18 + len(L) + len(W)}")

    W_len_bin = bin18(len(W))
    P_len_bits = [int(bit) for bit in W_len_bin]

    B1 = P_len_bits + L + W

    K1, K2, AR = 4, 6, 5

    # ---- space creation (shift non-embeddable pairs with diff >=1) ----
    shifted_count = 0
    for i1, j1, i2, j2 in pair_iter:
        if p[i1, j1] > 1 and p[i1, j1] - p[i2, j2] >= 1 and p[i2, j2] >= 1:
            p[i2, j2] -= 1
            if p1[i2, j2] <= AR:
                p1[i2, j2] += K1
            else:
                p1[i2, j2] -= K2
            shifted_count += 1
    print(f"[{direction}] Number of shifted pairs               : {shifted_count}")

    # ---- embed bits in embeddable pairs ----
    bit = 0
    for i1, j1, i2, j2 in pair_iter:
        if p[i1, j1] > 1 and p[i1, j1] == p[i2, j2]:
            if bit < len(B1):
                if B1[bit] == 1:
                    p[i2, j2] -= 1
                    if p1[i2, j2] <= AR:
                        p1[i2, j2] += K1
                    else:
                        p1[i2, j2] -= K2
                bit += 1

    # ---- recompose ----
    emb_img = (p * 10 + p1).astype(np.uint8)
    return emb_img, payload_len, aux_len, cnt, W