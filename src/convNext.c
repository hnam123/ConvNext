#include<math.h>

#include "convNext.h"

void zeropadding(
    mat_in_t in[HEIGHT][WIDTH][CHANNELS],
    mat_out_t mat_zero[HEIGHT + 2 * P][WIDTH + 2 * P][CHANNELS]
)
{
	zeropadding_channel_loop:for (int c = 0; c < CHANNELS; c++) {
		zeropadding_height_loop:for (int i = 0; i < HEIGHT + 2 * P; i++) {
			zeropadding_width_loop:for (int j = 0; j < WIDTH + 2 * P; j++) {
                if (i >= P && i < HEIGHT + P &&
                    j >= P && j < WIDTH + P) {
                    mat_zero[i][j][c] = in[i - P][j - P][c];
                } else {
                    mat_zero[i][j][c] = 0;
                }
            }
        }
    }
}

void conv7x7(
    mat_in_t in[HEIGHT][WIDTH][CHANNELS],
    mat_fil fil[FIL_HEIGHT][FIL_WIDTH][CHANNELS],
    mat_out_t conv7[HEIGHT][WIDTH][CHANNELS]
)
{
    mat_out_t sum[HEIGHT][WIDTH][CHANNELS];
    mat_out_t mat_zero[HEIGHT + 2 * P][WIDTH + 2 * P][CHANNELS];

    zeropadding(in, mat_zero);

    conv7_channel_loop:for (int m = 0; m < CHANNELS; m++) {
        conv7_height_loop:for (int x = 0; x < HEIGHT; x++) {
            conv7_width_loop:for (int y = 0; y < WIDTH; y++) {
                sum[x][y][m] = 0;

                conv7_fil_height_loop:for (int i = 0; i < FIL_HEIGHT; i++) {
                    conv7_fil_width_loop:for (int j = 0; j < FIL_WIDTH; j++) {
                        sum[x][y][m] += in[U * x + i][U * y + j][m] * fil[i][j][m];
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
    int i,j,c;
    // Calculate Mean
    mean_height_loop: for (i = 0; i < HEIGHT; i++) {
        mean_width_loop: for (j = 0; j < WIDTH; j++) {

            float sum = 0.0f;

            mean_channel_loop:for (c = 0; c < CHANNELS; c++) {
                sum += (float)conv7[i][j][c];
            }

            u[i][j] = sum / CHANNELS;
        }
    }

    // Calculate Variance
    variance_height_loop:for (i = 0; i < HEIGHT; i++) {
        variance_width_loop:for (j = 0; j < WIDTH; j++) {

            float sum = 0.0f;

            variance_channel_loop:for (c = 0; c < CHANNELS; c++) {

                float diff = (float)conv7[i][j][c] - u[i][j];

                sum += diff * diff;
            }

            o[i][j] = sum / CHANNELS;
        }
    }

    // Normalize
    Norm_height_loop: for (i = 0; i < HEIGHT; i++) {
        Norm_width_loop:for (j = 0; j < WIDTH; j++) {

            float inv_std = 1.0f / sqrtf(o[i][j] + EPSILON);

            Norm_channel_loop:for (c = 0; c < CHANNELS; c++) {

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
    point_extend_height_loop: for (int m = 0; m < HEIGHT; m++) {
    	point_extend_width_loop: for (int n = 0; n < WIDTH; n++) {
    		point_extend_N_FIL_loop: for (int c = 0; c < N_FIL; c++) {
                conv7_pointwise[m][n][c] = 0.0f;

                point_extend_channel_loop: for (int k = 0; k < CHANNELS; k++) {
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

    GELU_CHANNEL_LOOP:for (int c = 0; c < 4 * CHANNELS; c++) {
    	GELU_HEIGHT_LOOP:for (int i = 0; i < HEIGHT; i++) {
    		GELU_WIDTH_LOOP:for (int j = 0; j < WIDTH; j++) {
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
    point_narrow_height_loop:for (int m = 0; m < HEIGHT; m++) {
        point_narrow_width_loop:for (int n = 0; n < WIDTH; n++) {
            point_narrow_N_FIL_loop:for (int c = 0; c < CHANNELS; c++) {
                conv7_output[m][n][c] = 0.0f;

                point_narrow_channel_loop:for (int k = 0; k < 4 * CHANNELS; k++) {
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
    res_height_loop:for (int m = 0; m < HEIGHT; m++) {
        res_width_loop:for (int n = 0; n < WIDTH; n++) {
            res_channel_loop:for (int c = 0; c < CHANNELS; c++) {
                output_maps[m][n][c] = (float)in[m][n][c] + conv7_maps[m][n][c];
            }
        }
    }
}

//Main function
void convNext(
    mat_in_t in[HEIGHT][WIDTH][CHANNELS],
    mat_float_t conv7_output[HEIGHT][WIDTH][CHANNELS]
){
    mat_float_t conv7_LN[HEIGHT][WIDTH][CHANNELS];
    mat_fil fil[FIL_HEIGHT][FIL_WIDTH][CHANNELS];
    mat_float_t point_fil_extend[N_FIL][CHANNELS];
    mat_float_t point_fil_narrow[CHANNELS][N_FIL];
    mat_out_t mat_conv[HEIGHT][WIDTH][CHANNELS];
    mat_float_t conv7_pointwise[HEIGHT][WIDTH][4 * CHANNELS];
    mat_float_t conv7_GELU[HEIGHT][WIDTH][4 * CHANNELS];
    mat_float_t residual_output[HEIGHT][WIDTH][CHANNELS];

    conv7x7(in,fil,mat_conv);

    Layer_Norm(mat_conv,conv7_LN);

    pointwise_conv_extend(conv7_LN, point_fil_extend, conv7_pointwise);

    GELU(conv7_pointwise,conv7_GELU);

    pointwise_conv_narrow(conv7_GELU, point_fil_narrow,conv7_output);

    residual_comb(in,conv7_output,residual_output);
}
