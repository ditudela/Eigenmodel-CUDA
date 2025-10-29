#include "../include/Steppers.hpp"

// Constant values for interpolator
namespace Dopr5prepare_dense {
    const double d1=-12715105075.0/11282082432.0,
    d3=87487479700.0/32700410799.0, d4=-10690763975.0/1880347072.0,
    d5=701980252875.0/199316789632.0, d6=-1453857185.0/822651844.0,
    d7=69997945.0/29380423.0;
}

__global__ void prepare_sk(int n, const double *yerr, const double *y, const double *yout,
                           double atol, double rtol, double *result) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        // sk = yerr/(atol+rtol*max(y, yout))
        result[i] = yerr[i]*__drcp_rn(atol + rtol*max(y[i], yout[i]));
    }
}


__global__ void calculate_dense(double h, int n, double *y, double *yout,
                                double *dydx, double *dydxnew, double *rcont1,
                                double *rcont2, double *rcont3, double *rcont4,
                                double *rcont5, double *k3, double *k4,
                                double *k5, double *k6) {
    using namespace Dopr5prepare_dense;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        rcont1[i] = y[i];
        double ydiff = yout[i] - y[i];
        rcont2[i] = ydiff;
        double bspl = h*dydx[i] - ydiff;
        rcont3[i] = bspl;
        rcont4[i] = ydiff - h*dydxnew[i] - bspl;
        rcont5[i] = h*(d1*dydx[i] + d3*k3[i] + d4*k4[i] + d5*k5[i] + d6*k6[i] +
        d7*dydxnew[i]);
    }
}