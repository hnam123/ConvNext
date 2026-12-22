#include<iostream>
#include "convNext.h"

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

int main()
{
    mat_in_t in[HEIGHT][WIDTH][CHANNELS];
    mat_out_t out[HEIGHT + 2 * P][WIDTH + 2 * P][CHANNELS];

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
    zeropadding(in, out);

    // Print channel 0
for (int c = 0; c < CHANNELS; c++) {
    for (int i = 0; i < HEIGHT + 2 * P; i++) {
        for (int j = 0; j < WIDTH + 2 * P; j++) {
            printf("%d ", out[i][j][c]);
        }
        printf("\n");
    }
    printf("\n");
}
    return 0;
}