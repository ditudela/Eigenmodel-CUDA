// -*- coding: utf-8 -*-
#include <stdio.h>
#include <stdlib.h>
#include <cublas_v2.h>
#include <math.h>

/*row major -> col major*/
#define IDX2C(i,j,ld) (((j)*(ld))+(i))  // j*ld + i (ld = dimi)


// max and min
#define max(a,b) \
  ({ __typeof__ (a) _a = (a); \
      __typeof__ (b) _b = (b); \
    _a > _b ? _a : _b; })

#define min(a,b) \
  ({ __typeof__ (a) _a = (a); \
      __typeof__ (b) _b = (b); \
    _a < _b ? _a : _b; })

void printMatrix(double* m, int dimi, int dimj){

	for (int i=0; i<dimi; i++){
        for (int j=0; j<dimj; j++){
            printf("% 8.6e ", m[i*dimj + j]);  // 8 positions 6 decimals
        }
        printf("\n");
	}
}


unsigned comb(unsigned n, unsigned k) {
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


void calcQ(double* Q, int length, float q) {
	double Qlk;
	int begin, end;
	for (int l=0; l<lenght; l++) {  // iterate over rows
		for (int k=0; k<lenght; k++) {  // irerate over column
			Qlk = 0;
			// begin = max(l-length+k, 0);
            begin = l-length+k;
            begin < 0 ? begin = 0 : 0;  // second 0 stands for no-op.
			// end = min(k, l);
            end = k < l? k : l;
			for (int i=begin; i<=end; i++) {
				Qlk += comb(k, i) * comb(length-k,l-i) *
					   pow(q,length) *
					   pow((1.0-q)/q, k+l-2*i);
			}
			Q[l*length + k] = Qlk;
		}
	}
}


int main() {
    cudaError_t cudaStat;  // used to check status after CUDA calls
    cublasStatus_t stat;  // used to check status after cublas library calls
    cublasHandle_t handle;  // cublas handle
    const int dimi = 4;
    const int dimj = 3;
    double* m_h = (double*)malloc(dimi * dimj * sizeof(double));
    memset(m_h, 0, sizeof(m_h))
    if (!m_h) {  // check for nullPtr
        printf ("host memory allocation failed");
        return EXIT_FAILURE;
    }
    double* m_d;
    cudaStat = cudaMalloc((void**)&m_d, sizeof(m_h));
    if (cudaStat != cudaSuccess) {
        printf ("device memory allocation failed");
        free(m_h);
        return EXIT_FAILURE;
    }
    stat = cublasCreate(&handle);
    
    
    printMatrix(m_h, dimi, dimj);
    
    free(m);
    
    return EXIT_SUCCESS;
}
