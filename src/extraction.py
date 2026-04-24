import numpy as np
def ext(Image, direction='h'):
    m, n = Image.shape
    p  = np.zeros((m, n), dtype=np.int16)
    p1 = np.zeros((m, n), dtype=np.int16)
    D_p1 = np.zeros((m, n), dtype=np.int16)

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

    K1, K2, AR = 4, 6, 5
    B1 = []
    conflicts = []

    for i1, j1, i2, j2 in pair_iter:
        if p[i1, j1] <= 1:
            continue
        x = p[i1, j1]
        y = p[i2, j2]
        if y == 0:
            conflicts.append((i2, j2))
        diff = x - y
        if diff == 1:
            B1.append(1)
            p[i2, j2] += 1
            if p1[i2, j2] >= K1:
                p1[i2, j2] -= K1
            else:
                p1[i2, j2] += K2
        elif diff == 0:
            B1.append(0)
        elif diff >= 2:
            p[i2, j2] += 1
            if y == 0:
                D_p1[i2, j2] = p1[i2, j2]
            if p1[i2, j2] >= K1:
                p1[i2, j2] -= K1
            else:
                p1[i2, j2] += K2

    print(f"[{direction}] Raw extracted total bits from image : {len(B1)}")

    # ---- decode P_len ----
    Size_P_len = 18
    P_len_temp = B1[:Size_P_len]
    P_len_temp_str = ''.join(str(i) for i in P_len_temp)
    expected_payload_len = int(P_len_temp_str, 2) if P_len_temp_str else 0
    print(f"[{direction}] Expected payload bits (W) : {expected_payload_len}")

    # ---- decode L ----
    # The L map is exactly the number of theoretical false-positives (y=0 in embedded space).
    l_size = len(conflicts)
    print(f"[{direction}] Location-map bits (L) length deduced from conflicts: {l_size}")

    Start_Index_loc = Size_P_len
    End_Index_loc = Start_Index_loc + l_size
    if End_Index_loc > len(B1):
        End_Index_loc = len(B1)
    L = B1[Start_Index_loc:End_Index_loc]

    print(f"[{direction}] False-positive flags decoded : {len(L)}")
    
    # ---- determine actual payload ----
    payload_start = Size_P_len + l_size
    payload_end = payload_start + expected_payload_len
    W_extracted = B1[payload_start:payload_end]
    
    print(f"[{direction}] Extracted actual payload W   : {len(W_extracted)}")

    # ---- restore R positions ----
    for k in range(min(len(L), len(conflicts))):
        if L[k] == 0:
            row, col = conflicts[k]
            p[row, col] = 0
            p1[row, col] = D_p1[row, col]

    # ---- recompose ----
    img = np.clip(p * 10 + p1, 0, 255).astype(np.uint8)
    return img, len(W_extracted), W_extracted
