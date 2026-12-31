#include <stdio.h>
#include <math.h>

#include "convNext.h"

//Main function
void convNext(
    mat_in_t in[HEIGHT][WIDTH][CHANNELS],
    mat_float_t conv7_output[HEIGHT][WIDTH][CHANNELS]
){
    mat_float_t conv7_LN[HEIGHT][WIDTH][CHANNELS];
    mat_fil fil[FIL_HEIGHT][FIL_WIDTH][CHANNELS];
    mat_float_t point_fil_extend[N_FIL][CHANNELS];
    mat_float_t point_fil_narrow[CHANNELS][N_FIL];
    mat_out_t mat_zero[HEIGHT + 2 * P][WIDTH + 2 * P][CHANNELS];
    mat_out_t mat_conv[HEIGHT][WIDTH][CHANNELS];
    mat_float_t conv7_pointwise[HEIGHT][WIDTH][4 * CHANNELS];
    mat_float_t conv7_GELU[HEIGHT][WIDTH][4 * CHANNELS];
    mat_float_t residual_output[HEIGHT][WIDTH][CHANNELS];

    zeropadding(in, mat_zero);

    conv7x7(mat_zero,fil,mat_conv);

    Layer_Norm(mat_conv,conv7_LN);

    pointwise_conv_extend(conv7_LN, point_fil_extend, conv7_pointwise);

    GELU(conv7_pointwise,conv7_GELU);

    pointwise_conv_narrow(conv7_GELU, point_fil_narrow,conv7_output);

    residual_comb(in,conv7_output,residual_output);
}

void zeropadding(
    mat_in_t in[HEIGHT][WIDTH][CHANNELS],
    mat_out_t out[HEIGHT + 2 * P][WIDTH + 2 * P][CHANNELS]
)
{
    for (int c = 0; c < CHANNELS; c++) {
        for (int i = 0; i < HEIGHT + 2 * P; i++) {
            for (int j = 0; j < WIDTH + 2 * P; j++) {
                if (i >= P && i < HEIGHT + P &&
                    j >= P && j < WIDTH + P) {
                    out[i][j][c] = in[i - P][j - P][c];
                } else {
                    out[i][j][c] = 0;
                }
            }
        }
    }
}

void conv7x7(
    mat_out_t in[HEIGHT + 2 * P][WIDTH + 2 * P][CHANNELS],
    mat_fil fil[FIL_HEIGHT][FIL_WIDTH][CHANNELS],
    mat_out_t conv7[HEIGHT][WIDTH][CHANNELS]
)
{
    mat_out_t sum[HEIGHT][WIDTH][CHANNELS];

    for (int m = 0; m < CHANNELS; m++) {
        for (int x = 0; x < HEIGHT; x++) {
            for (int y = 0; y < WIDTH; y++) {
                sum[x][y][m] = 0;

                for (int i = 0; i < FIL_HEIGHT; i++) {
                    for (int j = 0; j < FIL_WIDTH; j++) {
                        sum[x][y][m] += in[U * x + i][U * y + j][m]
                                       * fil[i][j][m];
                    }
                }
                conv7[x][y][m] = sum[x][y][m];
            }
        }
    }
}

void Layer_Norm(
    mat_out_t conv7[HEIGHT][WIDTH][CHANNELS],
    mat_float_t conv7_LN[HEIGHT][WIDTH][CHANNELS]
)
{
    mat_float_t u[HEIGHT][WIDTH];
    mat_float_t o[HEIGHT][WIDTH];
    const float EPSILON = 1e-5f;

    printf("Matrix input: \n");
    for (int c = 0; c < CHANNELS; c++) {
        for (int i = 0; i < HEIGHT; i++) {
            for (int j = 0; j < WIDTH; j++) {
                printf("%d ", (int)conv7[i][j][c]);
            }
            printf("\n");
        }
        printf("\n");
    }

    for (int i = 0; i < HEIGHT; i++) {
        for (int j = 0; j < WIDTH; j++) {
            float sum = 0.0f;

            for (int c = 0; c < CHANNELS; c++) {
                sum += (float)conv7[i][j][c];
            }

            u[i][j] = sum / CHANNELS;
        }
    }

    printf("Matrix means: \n");
    for (int i = 0; i < HEIGHT; i++) {
        for (int j = 0; j < WIDTH; j++) {
            printf("%f ", u[i][j]);
        }
        printf("\n");
    }
    printf("\n");

    for (int i = 0; i < HEIGHT; i++) {
        for (int j = 0; j < WIDTH; j++) {
            float sum = 0.0f;

            for (int c = 0; c < CHANNELS; c++) {
                float diff = (float)conv7[i][j][c] - u[i][j];
                sum += diff * diff;
            }

            o[i][j] = sum / CHANNELS;
        }
    }

    printf("Matrix variance: \n");
    for (int i = 0; i < HEIGHT; i++) {
        for (int j = 0; j < WIDTH; j++) {
            printf("%f ", o[i][j]);
        }
        printf("\n");
    }
    printf("\n");

    for (int i = 0; i < HEIGHT; i++) {
        for (int j = 0; j < WIDTH; j++) {
            float inv_std = 1.0f / sqrtf(o[i][j] + EPSILON);

            for (int c = 0; c < CHANNELS; c++) {
                float norm =
                    ((float)conv7[i][j][c] - u[i][j]) * inv_std;
                conv7_LN[i][j][c] = norm;
            }
        }
    }
}

void pointwise_conv_extend(
    mat_float_t conv7_LN[HEIGHT][WIDTH][CHANNELS],
    mat_float_t filter[N_FIL][CHANNELS],
    mat_float_t conv7_pointwise[HEIGHT][WIDTH][4 * CHANNELS]
)
{
    for (int m = 0; m < HEIGHT; m++) {
        for (int n = 0; n < WIDTH; n++) {
            for (int c = 0; c < N_FIL; c++) {
                conv7_pointwise[m][n][c] = 0.0f;

                for (int k = 0; k < CHANNELS; k++) {
                    conv7_pointwise[m][n][c] += conv7_LN[m][n][k] * filter[c][k];
                }
            }
        }
    }
}

void GELU(
    mat_float_t conv7_pointwise[HEIGHT][WIDTH][4 * CHANNELS],
    mat_float_t conv7_GELU[HEIGHT][WIDTH][4 * CHANNELS]
)
{
    const mat_float_t SQRT_2_PI = 0.7978845608f;
    const mat_float_t COEFF = 0.044715f;

    for (int c = 0; c < 4 * CHANNELS; c++) {
        for (int i = 0; i < HEIGHT; i++) {
            for (int j = 0; j < WIDTH; j++) {
                mat_float_t x = conv7_pointwise[i][j][c];
                mat_float_t x3 = x * x * x;
                mat_float_t tanh_input =
                SQRT_2_PI * (x + COEFF * x3);

                conv7_GELU[i][j][c] =
                    0.5f * x * (1.0f + tanhf(tanh_input));
            }
        }
    }
}

void pointwise_conv_narrow(
    mat_float_t conv7_GELU[HEIGHT][WIDTH][4 * CHANNELS],
    mat_float_t filter[CHANNELS][N_FIL],
    mat_float_t conv7_output[HEIGHT][WIDTH][CHANNELS]
)
{
    for (int m = 0; m < HEIGHT; m++) {
        for (int n = 0; n < WIDTH; n++) {
            for (int c = 0; c < CHANNELS; c++) {
                conv7_output[m][n][c] = 0.0f;

                for (int k = 0; k < 4 * CHANNELS; k++) {
                    conv7_output[m][n][c] += conv7_GELU[m][n][k] * filter[c][k];
                }
            }
        }
    }
}

void residual_comb(
    mat_in_t in[HEIGHT][WIDTH][CHANNELS],
    mat_float_t conv7_maps[HEIGHT][WIDTH][CHANNELS],
    mat_float_t output_maps[HEIGHT][WIDTH][CHANNELS]
)
{
    for (int m = 0; m < HEIGHT; m++) {
        for (int n = 0; n < WIDTH; n++) {
            for (int c = 0; c < CHANNELS; c++) {
                output_maps[m][n][c] = (float)in[m][n][c] + conv7_maps[m][n][c];
            }
        }
    }
}
