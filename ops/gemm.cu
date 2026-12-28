#include <cstdlib>
#include "util/matrix.cuh"

void cpu_1d_gemm(float* a, float* b, float* c, int n, int shared_dim, int d) {
    for (int row=0; row<n; ++row) {
        for (int col=0; col<d; ++col) {
            // c_(row, col) = sum(from k 0 to n: a_(row, k)*b_(k, col)))
            float dot = 0;
            // printf("row: %i \n", row);
            // printf("col: %i \n", col);
            for(int k=0; k<shared_dim; ++k) {
                int a_ = row * shared_dim + k;
                int b_ = k * d + col;

                // printf("a_: %f \n", a[a_]);
                // printf("b_: %f \n", b[b_]);

                dot += a[a_] * b[b_];
            }
            int c_ = row * d + col;
            //printf("(%i, %i) -> %i: %f \n", row, col, c_, dot);
            c[c_] = dot;
        }
    }
}

__global__ void gemm(float *a, float* b, float* c, int n, int shared_dim, int d){
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    for (int k=0; k<shared_dim; k++) {
        if (row < n && col < d) {
            c[row * d + col] += a[row * shared_dim + k] * b[k * d + col];
        }
    }
}

int main() {
    int n = 2;
    int shared_dim = 3;
    int d = 5;

    int bytes_a = n * shared_dim * sizeof(float);
    int bytes_b = shared_dim * d * sizeof(float);
    int bytes_c = n * d * sizeof(float);

    float *h_a = (float*)malloc(bytes_a);
    float *h_b = (float*)malloc(bytes_b);
    float *h_c = (float*)malloc(bytes_c);

    float *d_a, *d_b, *d_c;

    cudaMalloc((void**)&d_a, bytes_a);
    cudaMalloc((void**)&d_b, bytes_b);
    cudaMalloc((void**)&d_c, bytes_c);

    fillMatrix(h_a, n, shared_dim);
    fillMatrix(h_b, shared_dim, d);

    cudaMemcpy(d_a, h_a, bytes_a, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, bytes_b, cudaMemcpyHostToDevice);

    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid(
        (d + threadsPerBlock.y - 1) / threadsPerBlock.y,
        (n + threadsPerBlock.x - 1) / threadsPerBlock.x 
    );

    gemm<<<blocksPerGrid, threadsPerBlock>>>(d_a, d_b, d_c, n, shared_dim, d);

    cudaMemcpy(h_c, d_c, bytes_c, cudaMemcpyDeviceToHost);

    // printMatrix(h_a, n, shared_dim);
    // printf("\n");
    // printMatrix(h_b, shared_dim, d);
    // printf("\n");
    // printMatrix(h_c, n, d);

    free(h_a);
    free(h_b);
    free(h_c);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    return 0;
}