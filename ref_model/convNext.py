
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os

# ============================================================
# 1. CONFIGURATION
# ============================================================

HEIGHT = 4
WIDTH = 4
CHANNELS = 3
N_FIL = 12

FIL_HEIGHT = 3
FIL_WIDTH = 3

P = 1
U = 1

PRINT_FULL = True
SAVE_FILES = True

OUTPUT_DIR = "convnext_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

torch.set_printoptions(
    precision=6,
    sci_mode=False,
    linewidth=200
)


# ============================================================
# 2. FUNCTION: PRINT AND SAVE TENSOR
# ============================================================

def print_tensor(name, tensor):
    """
    Tensor được đưa về định dạng NHWC:
    [HEIGHT][WIDTH][CHANNELS]
    """

    if isinstance(tensor, torch.Tensor):
        data = tensor.detach().cpu().numpy()
    else:
        data = np.asarray(tensor)

    # Bỏ batch dimension nếu có
    if data.ndim == 4:
        data = data[0]

    print("\n" + "=" * 80)
    print(name)
    print("Shape:", data.shape)
    print("Min:", data.min())
    print("Max:", data.max())
    print("=" * 80)

    if PRINT_FULL:
        # Tensor NHWC: H x W x C
        if data.ndim == 3:
            for c in range(data.shape[2]):
                print(f"\nChannel {c}:")
                print(data[:, :, c])

        elif data.ndim == 2:
            print(data)

        else:
            print(data)

    if SAVE_FILES:
        np.save(
            os.path.join(OUTPUT_DIR, name + ".npy"),
            data
        )

        with open(
            os.path.join(OUTPUT_DIR, name + ".txt"),
            "w"
        ) as f:

            f.write(f"Name: {name}\n")
            f.write(f"Shape: {data.shape}\n\n")

            if data.ndim == 3:
                for c in range(data.shape[2]):
                    f.write(f"\nChannel {c}:\n")
                    f.write(
                        np.array2string(
                            data[:, :, c],
                            precision=6,
                            suppress_small=True
                        )
                    )
                    f.write("\n")

            else:
                f.write(
                    np.array2string(
                        data,
                        precision=6,
                        suppress_small=True
                    )
                )


# ============================================================
# 3. INITIALIZE INPUT
# ============================================================

# Input layout: NHWC
# Channel chẵn = 2
# Channel lẻ = 1

input_nhwc = np.zeros(
    (HEIGHT, WIDTH, CHANNELS),
    dtype=np.float32
)

for c in range(CHANNELS):
    for i in range(HEIGHT):
        for j in range(WIDTH):

            if c % 2 == 0:
                input_nhwc[i, j, c] = 2.0
            else:
                input_nhwc[i, j, c] = 1.0


# PyTorch Conv2d sử dụng NCHW
x = torch.tensor(
    input_nhwc,
    dtype=torch.float32
).unsqueeze(0).permute(0, 3, 1, 2)


print_tensor("01_input", x.permute(0, 2, 3, 1))


# ============================================================
# 4. DEPTHWISE CONVOLUTION
# ============================================================

# Weight shape:
# [CHANNELS][1][FIL_HEIGHT][FIL_WIDTH]

dw_filter = torch.zeros(
    CHANNELS, 1, FIL_HEIGHT, FIL_WIDTH
)

for c in range(CHANNELS):
    for i in range(FIL_HEIGHT):
        for j in range(FIL_WIDTH):

            if j == 0:
                dw_filter[c, 0, i, j] = 1.0

            elif j == 1:
                dw_filter[c, 0, i, j] = 0.0

            else:
                dw_filter[c, 0, i, j] = -1.0


# Explicit zero padding giống hàm zeropadding() trong C++
x_pad = F.pad(
    x,
    (P, P, P, P),
    mode="constant",
    value=0
)

print_tensor(
    "02_zero_padding",
    x_pad.permute(0, 2, 3, 1)
)


# Depthwise convolution
# groups = CHANNELS: mỗi channel sử dụng một filter riêng
depthwise = F.conv2d(
    x_pad,
    dw_filter,
    bias=None,
    stride=U,
    padding=0,
    groups=CHANNELS
)

print_tensor(
    "03_depthwise_conv",
    depthwise.permute(0, 2, 3, 1)
)


# ============================================================
# 5. LAYER NORMALIZATION
# ============================================================

# Chuyển NCHW -> NHWC
depthwise_nhwc = depthwise.permute(0, 2, 3, 1)

# LayerNorm trên trục CHANNELS
ln_weight = torch.ones(CHANNELS)
ln_bias = torch.zeros(CHANNELS)

layer_norm = F.layer_norm(
    depthwise_nhwc,
    normalized_shape=(CHANNELS,),
    weight=ln_weight,
    bias=ln_bias,
    eps=1e-5
)

print_tensor(
    "04_layer_norm",
    layer_norm
)


# ============================================================
# 6. POINTWISE CONVOLUTION - EXTEND
# ============================================================

# Weight shape: [N_FIL][CHANNELS]
# Mỗi output feature:
# weight = [1, 0, 1]

extend_filter = torch.zeros(
    N_FIL, CHANNELS
)

for c in range(N_FIL):
    for i in range(CHANNELS):

        if i == 0:
            extend_filter[c, i] = 1.0

        elif i == 1:
            extend_filter[c, i] = 0.0

        elif i == 2:
            extend_filter[c, i] = 1.0


extend_bias = torch.zeros(N_FIL)

# Linear áp dụng trên chiều channel cuối cùng
pointwise_extend = F.linear(
    layer_norm,
    extend_filter,
    extend_bias
)

print_tensor(
    "05_pointwise_extend",
    pointwise_extend
)


# ============================================================
# 7. GELU ACTIVATION
# ============================================================

gelu_output = F.gelu(
    pointwise_extend,
    approximate="none"
)

print_tensor(
    "06_gelu",
    gelu_output
)


# ============================================================
# 8. POINTWISE CONVOLUTION - NARROW
# ============================================================

# Weight shape: [CHANNELS][N_FIL]
# Mỗi output channel:
# weight = [0, 1, 0, 0, ..., 0]

narrow_filter = torch.zeros(
    CHANNELS, N_FIL
)

for c in range(CHANNELS):
    for i in range(N_FIL):

        if i == 0:
            narrow_filter[c, i] = 0.0

        elif i == 1:
            narrow_filter[c, i] = 1.0

        else:
            narrow_filter[c, i] = 0.0


narrow_bias = torch.zeros(CHANNELS)
print_tensor(
    "narrow_filter",
    narrow_filter
)

pointwise_narrow = F.linear(
    gelu_output,
    narrow_filter,
    narrow_bias
)

print_tensor(
    "07_pointwise_narrow",
    pointwise_narrow
)


# ============================================================
# 9. LAYER SCALE (GAMMA)
# ============================================================

# Gamma = 1.0 cho tất cả channel
gamma = torch.ones(CHANNELS)

layer_scale = pointwise_narrow * gamma

print_tensor(
    "08_layer_scale",
    layer_scale
)


# ============================================================
# 10. RESIDUAL CONNECTION
# ============================================================

# Input ban đầu NHWC
residual = input_nhwc

output = layer_scale + torch.tensor(residual)

print_tensor(
    "09_final_output",
    output
)


# ============================================================
# 11. SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("CONVNEXT BLOCK FINISHED")
print("=" * 80)

print("Input shape:          ", input_nhwc.shape)
print("Depthwise shape:      ", depthwise_nhwc.shape)
print("LayerNorm shape:      ", layer_norm.shape)
print("Pointwise Extend:     ", pointwise_extend.shape)
print("GELU shape:           ", gelu_output.shape)
print("Pointwise Narrow:     ", pointwise_narrow.shape)
print("Final Output:         ", output.shape)

print("\nIntermediate files saved in:", OUTPUT_DIR)
