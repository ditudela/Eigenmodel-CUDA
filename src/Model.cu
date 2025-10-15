#include "../include/Model.hpp"
#include <stdio.h>  // input and output
#include <iostream>
#include <stdlib.h>  
#include <math.h>  // pow function
#include <string>
#define IDX2C(i,j,ld) (((j)*(ld))+(i)) // column-major index


//////////////////// DEVICE FUNCTIONS //////////////////////////////////////////
__device__ double logcomb_gpu(unsigned n, unsigned k) {
    /*Choose k items from n items without repetition and without order*/
    if (k > n) return (-1)*INFINITY;
    if (k > n-k) k = n-k;
    if (k == 0) return 0;  // n==k

    double res = logf(n);
    for (int i = 2; i <= k; ++i) {  // from 2 to min(k, n-k)
        res += logf(n-i+1);  // from n-1 to n-k+1 (n!/(n-k)!)
        res -= logf(i);  // from 2 to k (n!/k!)
    }
    return res;
}


//////////////////// GLOBAL FUNCTIONS //////////////////////////////////////////


__global__ void calcQ_gpu(double* Q, int length, float q) {
    // 2D grid
    int k = blockIdx.y * blockDim.y + threadIdx.y;
    int l = blockIdx.x * blockDim.x + threadIdx.x;
    if (l <= length && k <= length) {  // "i<N" == "i<length+1" == "i<=length"
        double Qlk = 0;
        int begin, end;
        // begin = max(l-length+k, 0);
        begin = l-length+k;
        if (begin < 0) begin = 0;
        // end = min(k, l);
        end = k < l? k : l;
        for (int i=begin; i<=end; i++) {
                Qlk += exp(logcomb_gpu(k, i) + logcomb_gpu(length-k,l-i) +
                       length*log(q) +
                       (k+l-2*i)*log((1.0-q)/q));
        }
        // Note column-major index
        Q[IDX2C(l,k,length+1)] = Qlk;
    }
}

__global__ void Ddvv(double *v, const double *w, int n) {
    /*Divides each element of v by its corresponding element of w and stores the
    result in v.
    Divisions by zero are skipped*/
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= n  && w[i] != 0) {
        v[i] = v[i]/w[i];
    }
}


//////////////////// HOST FUNCTIONS ////////////////////////////////////////////
Model::Model(cublasHandle_t handle, int length, double q) {
    double *Q;
    double *A_h;
    this->N = length + 1;
    size_pop = N * sizeof(double);
    size_t size_Q = N * size_pop;
    
    // Allocate device memory (dpop, A, Q, AQ)
    cudaMalloc((void**)&dpop, size_pop);
    cudaState = cudaMalloc((void**)&(A), size_pop);
    if (cudaState != cudaSuccess) {
        printf("Device memory allocation failed.\n");
        exit(-1);
    }
    cudaMalloc((void**)&Q, size_Q);  // TODO: check errors one time or several?
    cudaState = cudaMalloc((void**)&QA, size_Q);
    if (cudaState != cudaSuccess) {
        printf("Device memory allocation failed.\n");
        exit(-1);
    }
    // Allocate host memory for A 
    cudaState = cudaMallocHost((void**)&A_h, size_pop);
    if (cudaState != cudaSuccess) {
        printf("Host memory allocation failed.\n");
        exit(-1);
    }
    
    // Initialize A within host
    A_h = (double*)malloc(size_pop);
    A_h[0] = A0;
    for (int i = 1; i<N-1; i++) {
        A_h[i] = default_A;
    }
    A_h[N-1] = A_master;
    // Transfer A to device
    cudaMemcpy(A, A_h, size_pop, cudaMemcpyHostToDevice);
    cudaFree(A_h);  // Will no longer use A within host
    // Initialize QA
    // Calculate grid dimensions for calcQ
    int BLOCK_SIZE = 32;
    dim3 blockDim(BLOCK_SIZE, BLOCK_SIZE);
    dim3 gridDim(1+(N+1)/BLOCK_SIZE, 1+(N+1)/BLOCK_SIZE);
    // Calculate Q matrix
    calcQ_gpu<<<gridDim, blockDim>>>(Q, length, q);
    cudaDeviceSynchronize();
    // Checksum for Q
    double checksum;
    for (int i=0; i<N; i++) {
        cublasDasum(handle, N, Q+(i*N), 1, &checksum);
        if (abs(checksum-1) > 1e-6) {
            printf("Qmatrix checksum error. Col %d: %12.10e.\n", i, checksum);
        }
    }
    // Compute QA = Q*A (vector element * matrix column, matrix on the right)
    cublasDdgmm(handle, CUBLAS_SIDE_RIGHT, N, N, Q, N, A, 1, QA, N);
    cudaFree(Q);  // Will no longuer use Q matrix
}

Model::~Model() {
    cudaFree(A);
    cudaFree(dpop);
    cudaFree(QA);
}

void Model::operator() (cublasHandle_t &handle, const double *pop, double *dpop, double /*t*/) {
    // Assuming constant population
    double phi;
    double one = 1;
    cudaMemcpy(dpop, pop, size_pop, cudaMemcpyDeviceToDevice);
    cublasDdot(handle, N, pop, 1, A, 1, &phi);
    phi *= -1;
    
    // QA @ pop + (-phi)*pop
    cublasDgemv(handle, CUBLAS_OP_N, N, N, &one, QA, N, pop, 1, &phi, dpop, 1);
}

double Model::getNorm(cublasHandle_t &handle, const double *pop) {
    int i;  // stores the index of the max element
    double norm;  // "absolute" norm
    double rnorm;  // "relative" norm
    // Call operator() to calculate derivative of state
    (*this)(handle, pop, dpop, 0.0);
    // Store infinite norm
    cublasIdamax(handle, N, dpop, 1, &i);
    cudaState = cudaMemcpy(&norm, dpop + i, sizeof(double), cudaMemcpyDeviceToHost);
    if (cudaState != cudaSuccess) {
        std::cout << "Data transfer (Device->Host) failed";
    }
    // Normalize dpop dividing element-by-element by pop
    // TODO: Is this grid calculation ok?
    int BLOCK_SIZE = (N >= 1024) ? 1024 : 32*(1+((N-1)/32));
    dim3 blockDim(BLOCK_SIZE);
    dim3 gridDim(1+(N+1)/BLOCK_SIZE);
    Ddvv<<<gridDim, blockDim>>>(dpop, pop, N);
    // Store infinite relative norm
    cublasIdamax(handle, N, dpop, 1, &i);
    cudaState = cudaMemcpy(&rnorm, dpop + i, sizeof(double), cudaMemcpyDeviceToHost);
    if (cudaState != cudaSuccess) {
        std::cout << "Data transfer (Device->Host) failed";
    }
    // return max(norm, rnorm)
    return (norm > rnorm) ? norm : rnorm;
}


/*int main() {
   cublasHandle_t handle;
    cublasCreate(&handle);
    int length = 400;
    double q = 0.99;
    int N = length+1;
    Model model(handle, length, q);
    
    // simulate pop vector
    double *pop_h, *pop_d;
    size_t size_pop =  N*sizeof(double);
    cudaMallocHost((void**)&pop_h, size_pop);
    cudaMalloc((void**)&pop_d, size_pop);
    memset(pop_h, 0, size_pop);
    pop_h[0] = 1;
    cudaMemcpy(pop_d, pop_h, size_pop, cudaMemcpyDeviceToHost);
    
    
    std::cout << "hii" << std::endl;
    
    double norm = model.getNorm(handle, pop_d);
    
    std::cout << norm << "\n";
    
    return EXIT_SUCCESS;
}*/
