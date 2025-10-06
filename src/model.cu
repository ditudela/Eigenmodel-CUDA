#include <stdio.h>  // input and output
#include <iostream>
#include <stdlib.h>  
#include <math.h>  // pow function
#include <cuda_runtime.h>  // CUDA
#include "cublas_v2.h"  // CUBLAS
#define IDX2C(i,j,ld) (((j)*(ld))+(i))  // column-major index


//////////////////// DEVICE FUNCTIONS //////////////////////////////////////////
__device__ unsigned comb_gpu(unsigned n, unsigned k) {
    /*Choose k items from n items without repetition and without order*/
    if (k > n) return 0;
    if (k > n-k) k = n-k;
    if (k == 0) return 1;  // n=k

    int res = n;
    for (int i = 2; i <= k; ++i) {  // from 2 to min(k, n-k)
        res *= (n-i+1);  // from n-1 to n-k+1 (n!/(n-k)!)
        res /= i;  // from 2 to k (n!/k!)
    }
    return res;
}


//////////////////// GLOBAL FUNCTIONS //////////////////////////////////////////


__global__ void calcQ_gpu(double* Q, int length, float q) {
    // 2D grid In row-major.
    // Return must be column-major, so column becomes row and viceversa.
    int k = blockIdx.y * blockDim.y + threadIdx.y;  // row
    int l = blockIdx.x * blockDim.x + threadIdx.x;  // col
    if (l <= length && k <= length) {  // "i<N" == "i<length+1" == "i<=length"
        double Qlk = 0;
        int begin, end;
        // begin = max(l-length+k, 0);
        begin = l-length+k;
        if (begin < 0) begin = 0;
        // end = min(k, l);
        end = k < l? k : l;
        for (int i=begin; i<=end; i++) {
                Qlk += comb_gpu(k, i) * comb_gpu(length-k,l-i) *
                       pow(q,length) *
                       pow((1.0-q)/q, k+l-2*i);
        }
        // Note column-major index
        Q[IDX2C(k, l, length+1)] = Qlk;
    }
}


//////////////////// HOST FUNCTIONS ////////////////////////////////////////////
__host__ void printMatrix(double* m, int dimi, int dimj){
    for (int i=0; i<dimi; i++){
        for (int j=0; j<dimj; j++){
            printf("% 8.6e\t", m[i*dimj + j]);  // 8 positions 6 decimals
        }
        printf("\n");
    }
}

__host__ void printCBMatrix(double* m, int rows, int cols) {
    for (int j=0; j<cols; j++) {
        for (int i=0; i<rows; i++) {
            printf("% 8.6e\t", m[IDX2C(i,j,rows)]);
        }
        printf("\n");
    }
}


__host__ unsigned comb(unsigned n, unsigned k) {
    /*Choose k items from n items without repetition and without order*/
    if (k > n) return 0;
    if (k > n-k) k = n-k;
    if (k == 0) return 1;  // n=k

    int res = n;
    for (int i = 2; i <= k; ++i) {  // from 2 to min(k, n-k)
        res *= (n-i+1);  // from n-1 to n-k+1 (n!/(n-k)!)
        res /= i;  // from 2 to k (n!/k!)
    }
    return res;
}


__host__ void calcQ_cpu(double* Q, int length, float q) {
    double Qlk;
    int begin, end;
    //  "i<N" == "i<length+1" == "i<=length"
    for (int l=0; l<=length; l++) {  // iterate over rows
        for (int k=0; k<=length; k++) {  // irerate over column
            Qlk = 0;
            // begin = max(l-length+k, 0);
            begin = l-length+k;
            if (begin < 0) begin = 0;
            // end = min(k, l);
            end = k < l? k : l;
            for (int i=begin; i<=end; i++) {
                Qlk += comb(k, i) * comb(length-k,l-i) *
                       pow(q, length) *
                       pow((1.0-q)/q, k+l-2*i);
            }
            Q[l*(length+1) + k] = Qlk;
        }
    }
}


class Model {
private:
    double *QA, *A;
    int N;
    size_t size_pop;
    cudaError_t cudaState;
public:
    const double default_A = 1.0;
    const double A0 = 2.0;
    const double A_master = 10.0;
    
    Model(cublasHandle_t handle, int length, double q) {
        double *Q;
        double *A_h;
        this->N = length + 1;
        size_pop = N * sizeof(double);
        size_t size_Q = N * size_pop;
        // Initialize A within host
        A_h = (double*)malloc(size_pop);
        A_h[0] = A0;
        for (int i = 1; i<N-1; i++) {
            A_h[i] = default_A;
        }
        A_h[N-1] = A_master;
        // Transfer A to device
        cudaState = cudaMalloc((void**)&(A), size_pop);
        if (cudaState != cudaSuccess) {
            printf("Device memory allocation failed.\n");
            exit(-1);
        }
        cudaMemcpy(A, A_h, size_pop, cudaMemcpyHostToDevice);
        free(A_h);  // Will no longer use A within host
        // Initialize QA
        cudaMalloc((void**)&Q, size_Q);  // check errors once or twice?
        cudaState = cudaMalloc((void**)&QA, size_Q);
        if (cudaState != cudaSuccess) {
            printf("Device memory allocation failed.\n");
            exit(-1);
        }
        // Calculate grid dimensions for calcQ
        int BLOCK_SIZE = (N > 32) ? 32 : N;
        dim3 blockDim(BLOCK_SIZE, BLOCK_SIZE);
        dim3 gridDim(1+(N+1)/BLOCK_SIZE, 1+(N+1)/BLOCK_SIZE);
        // Calculate Q matrix (row-major)
        calcQ_gpu<<<gridDim, blockDim>>>(Q, length, q);
        cudaDeviceSynchronize();
        // Compute QA = Q*A (vector element * matrix column, matrix on the right)
        cublasDdgmm(handle, CUBLAS_SIDE_LEFT, N, N, Q, N, A, 1, QA, N);
        cudaFree(Q);  // Will no longuer use Q matrix
    }
    
    ~Model() {
        cudaFree(QA);
        cudaFree(A);
    }
    
    void operator() (cublasHandle_t handle, const double *pop, double *dpop, double /*t*/) {
        // Assuming constant population
        double phi;
        double one;
        cudaMemcpy(dpop, pop, size_pop, cudaMemcpyDeviceToDevice);
        cublasDdot(handle, N, pop, 1, A, 1, &phi);
        phi *= -1;
        // QA @ pop + (-phi)*pop
        cublasDgemv(handle, CUBLAS_OP_N, N, N, &one, QA, N, pop, 1, &phi, dpop, 1);
    }
};


int main () {
    const int length = 5;
    const int N = length+1;
    const double q = 0.99;
    double *pop_h, *pop_d, *dpop_d;
    size_t size_pop = N * sizeof(double);
    
    pop_h = (double*)malloc(size_pop);
    cudaMalloc((void**)&pop_d, size_pop);
    cudaMalloc((void**)&dpop_d, size_pop);
    pop_h[0] = 1;
    for (int i=1; i<N; i++) {
        pop_h[i] = 0;
    }
    
    cudaMemcpy(pop_d, pop_h, size_pop, cudaMemcpyHostToDevice);
    
    
    // Create cuBLAS handle
    cublasHandle_t handle;
    cublasCreate(&handle);
    
    // Instantiate system
    Model dp(handle, length, q);
    
    // Do the thing
    printMatrix(pop_h, 1, N);
    dp(handle, pop_d, dpop_d, 0);
    cudaMemcpy(pop_h, dpop_d, size_pop, cudaMemcpyDeviceToHost);
    
    printMatrix(pop_h, 1, N);
    
    
    // Done with cuBLAS
    cublasDestroy(handle);
}