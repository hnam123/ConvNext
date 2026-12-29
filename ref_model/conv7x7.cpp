#include<iostream>
#include<math.h>
#include"convNext.h"

using namespace std;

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
                }
                else {
                    out[i][j][c] = 0;
                }
            }
        }
    }
}

void conv7x7(
    mat_zero_t in[HEIGHT + 2 * P][WIDTH + 2 * P][CHANNELS],
    mat_fil fil[FIL_HEIGHT][FIL_WIDTH][CHANNELS],
    mat_out_t conv7[HEIGHT][WIDTH][CHANNELS]
){
    for(int m = 0; m < CHANNELS; m++){
        for(int x = 0; x < HEIGHT; x++){
            for(int y = 0; y < WIDTH; y++){

                conv7[x][y][m] = 0;

                //Depthwise Conv
                    for(int i = 0; i < FIL_HEIGHT;   i++){
                        for(int j = 0; j < FIL_WIDTH;  j++){
                                conv7[x][y][m] += in[U*x+i][U*y+j][m] * fil[i][j][m];
                        }
                    }
            }
        }
    }
}
void Layer_Norm(
    mat_out_t conv7[HEIGHT][WIDTH][CHANNELS],
    mat_float_t conv7_LN[HEIGHT][WIDTH][CHANNELS]
){
    mat_float_t u[HEIGHT][WIDTH]; //muy
    mat_float_t o[HEIGHT][WIDTH]; //omega
    mat_float_t Norm[HEIGHT][WIDTH][CHANNELS];
    const float EPSILON = 1e-5f;

    // Calculate Mean
    for(int i = 0; i < HEIGHT; i++){
        for(int j = 0; j < WIDTH; j++){

            float sum = 0.0f;

            for(int c = 0; c < CHANNELS; c++){
                sum += (float)conv7[i][j][c];
            }

            u[i][j] = sum / CHANNELS;
        }
    }

    // Calculate Variance
    for(int i = 0; i < HEIGHT; i++){
        for(int j = 0; j < WIDTH; j++){

            float sum = 0.0f;

            for(int c = 0; c < CHANNELS; c++){

                float diff = (float)conv7[i][j][c] - u[i][j];

                sum += diff * diff;
            }

            o[i][j] = sum / CHANNELS;
        }
    }

    // Normalize
    for(int i = 0; i < HEIGHT; i++){
        for(int j = 0; j < WIDTH; j++){

            float inv_std = 1.0f / sqrtf(o[i][j] + EPSILON);

            for(int c = 0; c < CHANNELS; c++){

                float norm = 
                    ((float)conv7[i][j][c] - u[i][j]) * inv_std;

                conv7_LN[i][j][c] = norm;
            }
        }
    }
}

void pointwise_conv(
    mat_float_t conv7_LN[HEIGHT][WIDTH][CHANNELS],
    mat_float_t filter [N_FIL][CHANNELS], // Number of filter, filter's channels
    mat_float_t conv7_pointwise[HEIGHT][WIDTH][4 * CHANNELS]
){

    for(int m = 0; m < HEIGHT; m++){
        for(int n = 0; n < WIDTH; n++){
            for(int c = 0; c < N_FIL ; c++){
            conv7_pointwise[m][n][c] = 0.0f;

                for(int k = 0; k < CHANNELS; k++){
                    conv7_pointwise[m][n][c] += conv7_LN[m][n][k] * filter[c][k]; 
                }
        }
    }
}

}
int main(){
    mat_in_t in[HEIGHT][WIDTH][CHANNELS];
    mat_float_t conv7_LN[HEIGHT][WIDTH][CHANNELS];
    mat_fil fil[FIL_HEIGHT][FIL_WIDTH][CHANNELS];
    mat_float_t point_fil[N_FIL][CHANNELS];
    mat_out_t mat_zero[HEIGHT + 2 * P][WIDTH + 2 * P][CHANNELS];
    mat_out_t mat_conv[HEIGHT][WIDTH][CHANNELS];
    mat_float_t conv7_pointwise[HEIGHT][WIDTH][4 * CHANNELS];
    // Initialize input
    for (int c = 0; c < CHANNELS; c++) {
        for (int i = 0; i < HEIGHT; i++) {
            for (int j = 0; j < WIDTH; j++) {
                if(c % 2 == 0){
                    in[i][j][c] = 2;
                }
                else{
                    in[i][j][c] = 1;
                }
            }
        }
    }
//initial filter
    for(int c = 0; c < CHANNELS; c++){
    for(int i = 0; i < FIL_HEIGHT; i++){
        for(int j = 0; j < FIL_WIDTH; j++){

            if(j == 0)
                fil[i][j][c] = 1;
            else if(j == 1)
                fil[i][j][c] = 0;
            else
                fil[i][j][c] = -1;

        }
    }
}
    //input
    printf("Matrix input: \n");
for (int c = 0; c < CHANNELS; c++) {
    for (int i = 0; i < HEIGHT ; i++) {
        for (int j = 0; j < WIDTH; j++) {
            printf("%d ",in[i][j][c]);
        }
        printf("\n");
    }
    printf("\n");
}
    // Zero padding
    zeropadding(in, mat_zero);

        // Print result
    printf("Matrix zero-padded: \n");
for (int c = 0; c < CHANNELS; c++) {
    for (int i = 0; i < HEIGHT + 2 * P; i++) {
        for (int j = 0; j < WIDTH + 2 * P; j++) {
            printf("%d ",mat_zero[i][j][c]);
        }
        printf("\n");
    }
    printf("\n");
}
    conv7x7(mat_zero,fil,mat_conv);
printf("Conv matrix calculated: \n");
for (int c = 0; c < CHANNELS; c++) {
    for (int i = 0; i < HEIGHT; i++) {
        for (int j = 0; j < WIDTH ; j++) {
            printf("%d ", mat_conv[i][j][c]);
        }
        printf("\n");
    }
    printf("\n");
}
    Layer_Norm(mat_conv,conv7_LN);
    printf("Layer Normalized conv matrix calculated: \n");
//Print LN mat result
for (int c = 0; c < CHANNELS; c++) {
    for (int i = 0; i < HEIGHT; i++) {
        for (int j = 0; j < WIDTH ; j++) {
            printf("%f ", conv7_LN[i][j][c]);
        }
        printf("\n");
    }
    printf("\n");
}

//initial 1x1_filter
for(int c = 0; c < N_FIL; c++){
    for(int i = 0; i < CHANNELS; i++){
            if(i == 0)
                point_fil[c][i] = 1.0f;
            else if(i == 1)
                point_fil[c][i] = 0.0f;
            else if(i == 2)
                point_fil[c][i] = 1.0f;
    }
}

//print 1x1_filter
    printf("Conv1x1 filter matirx: \n");
for(int c = 0; c < N_FIL; c++){
    for(int i = 0; i < FIL_HEIGHT; i++){
                printf("%f ", point_fil[c][i]);
    }
    printf("\n");
}
pointwise_conv(conv7_LN, point_fil, conv7_pointwise);
printf("Conv1x1 matirx output: \n");
//Print 1x1 conv mat result
for (int c = 0; c < 4 * CHANNELS; c++) {
    for (int i = 0; i < HEIGHT; i++) {
        for (int j = 0; j < WIDTH ; j++) {
            printf("%f ", conv7_pointwise[i][j][c]);
        }
        printf("\n");
    }
    printf("\n");
}
    return 0;
}
