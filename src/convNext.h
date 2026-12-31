#ifndef __CONVNEXT_H__
#define __CONVNEXT_H__

#define HW_COSIM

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

// Prototype of top level function for C-synthesis
void convNext(
    mat_in_t in[HEIGHT][WIDTH][CHANNELS],
    mat_float_t conv7_output[HEIGHT][WIDTH][CHANNELS]
);
#endif // __CONVNEXT_H__ not defined




