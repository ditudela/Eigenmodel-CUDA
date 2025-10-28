#include "../include/Model.hpp"
#include <stdio.h>  // input and output
#include <iostream>
#include <fstream>
#include <stdlib.h>
#include <math.h>  // pow function
#include <new>  // bad_alloc exception
#define IDX2C(i,j,ld) (((j)*(ld))+(i))  // column-major index


//////////////////// DEVICE FUNCTIONS //////////////////////////////////////////
__device__ double logcomb_gpu(unsigned n, unsigned k) {
    /*Choose k items from n items without repetition and without order*/
    if (k > n) {return (-1)*INFINITY;}  // TODO: do something about this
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
    // 2D grid.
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


//////////////////// HOST FUNCTIONS ////////////////////////////////////////////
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


Eigen::Eigen(cublasHandle_t handle, int length, double q) :
    N(length + 1), A(length + 1), QA((length + 1)*(length + 1))
{
    DevVector<double> Q(N*N);
    double *A_h;
    // Initialize A within host
    cudaState = cudaMallocHost(&A_h, N*N*sizeof(double));
    if (cudaState != cudaSuccess) {
        std::cout << "Host memory allocation failed";
        throw std::bad_alloc();
    }
    A_h[0] = A0;
    for (int i=1; i<N-1; i++) {
        A_h[i] = default_A;
    }
    A_h[N-1] = A_master;

    // Transfer A to device
    A.copyFromHost(A_h, N);
    cudaFree(A_h);  // Will no longer use A within host
    // Calculate grid dimensions for calcQ
    int BLOCK_SIZE = (N > 32) ? 32 : N;
    dim3 blockDim(BLOCK_SIZE, BLOCK_SIZE);
    dim3 gridDim(1+(N+1)/BLOCK_SIZE, 1+(N+1)/BLOCK_SIZE);
    // Calculate Q matrix
    calcQ_gpu<<<gridDim, blockDim>>>(Q.ptr, length, q);
    cudaDeviceSynchronize();
    // iterate over columns and check they all sum 1
    for (int i=0; i<N; i++) {
        double checksum = 0;
        cublasDasum(handle, N, Q.ptrAt(N*i), 1, &checksum);
        if (std::abs(1-checksum) > 1e-10) {
            std::cout << "Q matrix checksum error on col " << i << ": " <<
            abs(1-checksum) << "\n";
        }
    }
    // Compute QA = Q*A (vector element * matrix column, matrix on the right)
    cublasDdgmm(handle, CUBLAS_SIDE_RIGHT, N, N, Q.ptrAt(), N, A.ptrAt(), 1, QA.ptrAt(), N);
}

void Eigen::operator()(cublasHandle_t handle, double /*t*/, const DevVector<double> &pop, DevVector<double> &dpop) {
    // Assuming constant population
    // std::cout << "DEBUG: Entering Eigen::operator()\n";
    double phi;
    double one = 1;
    cublasDdot(handle, N, pop.ptr, 1, A.ptr, 1, &phi);
    phi *= -1;
    // Required for later call
    dpop = pop;
    // QA @ pop + (-phi)*pop
    // dpop = one*no-op(QA)@pop + phi*dpop (where dpop==pop)
    cublasDgemv(handle, CUBLAS_OP_N, N, N, &one, QA.ptr, N, pop.ptr, 1, &phi, dpop.ptr, 1);
    // std::cout << "DEBUG: Returning Eigen::operator()\n";
}

void Eigen::QAtoFile(const char filename[], double *target) {
    std::cout << "storing " << filename << "\n";
    if (target) {
        std::cout << "WARNING: check target dimensions.\n";
    } else {
        target = QA.ptrAt();
    }
    double *QA_h = new double[N*N];
    cudaState = cudaMemcpy(QA_h, target, N*N*sizeof(double), cudaMemcpyDeviceToHost);

    char number[17];
    char format[] = "%10.8e";
    std::ofstream file(filename);

    for (int i=0; i<N; i++) {
        int j;
        for (j=0; j<N-1; j++) {  // skip last to avoid hanguing separator
            sprintf(number, format, QA_h[i + j*N]);
            file << number << "\t";
        }
        sprintf(number, format, QA_h[i + j*N]);
        file << number << "\n";  // newline after last element
    }
    delete[] QA_h;
}

/*int main() {
    int length = 50;
    double q = 0.99;
    cublasHandle_t handle;

    cublasCreate(&handle);

    std::cout << "length: " << length << std::endl;

    Eigen model(handle, length, q);

    cublasDestroy(handle);
    return EXIT_SUCCESS;
}*/