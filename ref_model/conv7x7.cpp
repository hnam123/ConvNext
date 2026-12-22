#include<iostream>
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
        for(int x = 0; x < HEIGHT + 2*P; x++){
            for(int y = 0; y < WIDTH + 2*P; y++){

                conv7[x][y][m] = 0;

                //Depthwise Conv
                    for(int i = 0; i < CHANNELS; i++){
                        for(int j = 0; j < FIL_HEIGHT; j++){
                            for(int k = 0; k < FIL_WIDTH; k++){
                                conv7[x][y][m] += in[U*x+i][U*y+j][k] * fil[i][j][k];
                            }
                        }
                    }
            }
        }
    }
}

int main(){
    mat_in_t in[HEIGHT][WIDTH][CHANNELS];
    mat_fil fil[FIL_HEIGHT][FIL_WIDTH][CHANNELS];
    mat_out_t mat_zero[HEIGHT + 2 * P][WIDTH + 2 * P][CHANNELS];
    mat_out_t mat_conv[HEIGHT][WIDTH][CHANNELS];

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

    // Zero padding
    zeropadding(in, mat_zero);
    conv7x7(mat_zero,fil,mat_conv);
    return 0;
}