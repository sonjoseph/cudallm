#include <cstdio>
#include <cstdlib>
#include "util.h"

void printMatrix(float* matrix, int num_rows, int num_cols) {
    for (int i=0; i<num_rows; i++) {
        for (int j=0; j<num_cols; j++) {
            printf("%f ", matrix[i*num_cols + j]);
            if (j == num_cols-1) {
                printf("\n");
            }
        }
    }
}

void fillMatrix(float* matrix, int num_rows, int num_cols){
    for (int i=0; i<num_rows; i++) {
        for (int j=0; j<num_cols; j++) {
            int num = rand() % 10 + 1;   // Random number from 1 to 10
            matrix[i*num_cols+j] = num;
        }
    }
}