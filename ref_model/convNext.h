#ifndef __CONVNEXT_H__
#define __CONVNEXT_H__

// Uncomment this line to compare TB vs HW C-model and/or RTL
// #define HW_COSIM

#define WIDTH 32       //Input width
#define HEIGHT 32      //Input height
#define CHANNELS 96
#define N_FIL      384
#define P        3    //PADDING
#define U        1    //STRIDE

#define FIL_WIDTH 7
#define FIL_HEIGHT 7

typedef char mat_in_t;
typedef char mat_fil;
typedef short mat_out_t;
typedef float mat_float_t;
typedef short mat_zero_t;

// Prototype of top level function for C-synthesis
void zero_padding(
      mat_in_t in[HEIGHT][WIDTH][CHANNELS],
      mat_out_t out[HEIGHT + 2 * P][WIDTH + 2 * P][CHANNELS]);
void conv7x7(
    mat_in_t in[HEIGHT + 2 * P][WIDTH + 2 * P][CHANNELS],
    mat_fil fil[FIL_HEIGHT][FIL_WIDTH][CHANNELS],
    mat_out_t conv7[HEIGHT][WIDTH][CHANNELS]
);
#endif // __CONVNEXT_H__ not defined




