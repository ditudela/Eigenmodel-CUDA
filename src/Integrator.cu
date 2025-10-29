#include "../include/Integrator.hpp"

__global__ void Ddvv(double *v, const double *w, int n) {
    /*Divides each element of v by its corresponding element of w and stores the
    result in v.
    Divisions by zero are skipped*/
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n  && w[i] != 0) {
        v[i] = v[i]/w[i];
    }
}

__global__ void compv(const double *v, const double *w, bool *result, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) result[i] = (v[i] == w[i]);
}


__global__ void fillCup(double *y, double *dydx, double *cup, int n, double h, double eps) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // Detect underflow
    if (i < n && y[i] > 0 && dydx[i]*h + y[i] == y[i]) {  // Sum variation condition
    // if (i <= n && abs(dydx[i]*h*__drcp_rn(y[i])) <= eps) {  // Epsilon condition
        // Fill cup with underflowing value
        cup[i] += dydx[i]*h;
        /*DEBUG*/if(y[i]>1e-300) printf("Filling. y: %e, dydx: %e, cup: %e, h: %f, eps: %e\n", y[i], dydx[i], cup[i], h, eps);
        // If cup has enough content to clear underflow, add to y
        if (cup[i] + y[i] > y[i]) {
            double yold = y[i];
            y[i] += cup[i];
            // Remove from cup what was added to y
            cup[i] -= y[i]-yold;
        }
    }
}


__host__ void printDV(const DevVector<double> &v) {
    double *temp = new double[v.length];
    cudaError_t cudaStatus = cudaMemcpy(temp, v.ptr, v.bitsize, cudaMemcpyDeviceToHost);
    if (cudaStatus != cudaSuccess) {
            std::cout << "oh no";
            std::abort();
        }
    for (int i=0; i<v.length; i++) {
        std::cout << temp[i] << "\t";
    }
    std::cout << "\n";
    delete[] temp;
}


void PythagoreanCup::operator()(double h){
    /*
    Wrapper/launcher for fillCup()
    */
    int BLOCK_SIZE = (n >= 1024) ? 1024 : 32*(1+((n-1)/32));
    dim3 blockDim(BLOCK_SIZE);
    dim3 gridDim(1+(n+1)/BLOCK_SIZE);
    fillCup<<<gridDim, blockDim>>>(y.ptr, dydx.ptr, cup.ptr, n, h, EPS);
}


/*template<class Stepper>
void integrateToConvergence(double threshold, double x0) {
    double distance = distanceToConvergence();
    int steps_per_check = 10000;
    x = x0;
    // Calculate starting derivative
    df(handle, y, dydx, x);
    // TODO: add data saving code
    // TODO: add an explanatory comment here
    nstp=0
    while (distance > threshold && nstp<MAX_STEP) {
        stepper.step(h);
        ++nstp;
        // if taken stepsize is what was expected, increase ok counter
        if (stepper.hdid == h) ++nok; else ++nbad;
        // TODO: add data saving code
        // calculate distance to convergence every steps_per_check steps
        if (nstp % steps_per_check == 0) {
            distance = distanceToConvergence();
            // adjust steps_per_check;
            // TODO: improve this adjustment to something not magical
            double ratio = threshold/distance;
            if (ratio < 10 && ratio > 1) {
                steps_per_check = 5000;
            } else if (ratio > 0.1) {
                steps_per_check = 500;
            } else {
                steps_per_check = 100;
            }
        }
        // check stepsize is greater than the minimum
        if (std::abs(stepper.hnext) <= hmin) {
            // FIXME: is this the right exception?
            throw std::runtime_error("Integrator stepsize too small");
        }
    }
    // Check if loop ended because of too many steps
    if (nstp >= MAX_STEP) {
        throw std::runtime_error("Too many steps in routine Odeint");
    }
}*/


/*void RK4::step(double x, double dt.ptrAt(), dydx) {
    // set y0 to initial state
    cudaMemcpy(y0, y, size_y, cudaMemcpyDeviceToDevice);
    // calculate k1 and store on k
    (*f)(handle, y0, k, x);
    double coef[] = {1, 2, 2, 1};
    double alpha = dt/6;
    // dy <- dt/6  * k1 + dy
    cublasDaxpy(handle, n, &alpha, k, 1, dydx, 1);
    // calculate k2-k4 and add weighted to y
    for (int i=1; i<4; i++) {
        // b <- y0
        cudaMemcpy(b, y0, size_y, cudaMemcpyDeviceToDevice);
        alpha = dt/coef[i];
        // b <- dt/coef[i]*k + y0
        cublasDaxpy(handle, n, &alpha, k, 1, b, 1);
        // f(dt/coef[i]*k + y0) = ki
        (*f)(handle, b, k, x);
        alpha = (dt/6)*coef[i];
        // dy <- (dt/6)*coef[i] * k + dy
        cublasDaxpy(handle, n, &alpha, k, 1, dydx, 1);
    }
}


double RK4strict::distanceToConvergence() {
    int imax;  // stores the index of the max element
    double norm;  // "absolute" norm
    double rNorm;  // "relative" norm
    // Store derivative of state (dy) in k
    (*f)(handle, y, k, x);
    // Store infinite norm
    cublasIdamax(handle, n, k, 1, &imax);
    --imax; // Goddamn 1-based index
    cudaState = cudaMemcpy(&norm, k + imax, sizeof(double), cudaMemcpyDeviceToHost);
    if (cudaState != cudaSuccess) {
        std::cout << "Data transfer (Device->Host) failed\n";
        std::cout << cudaGetErrorString(cudaState) << "\n";
    }
    // Normalize dy dividing element-by-element by y
    // TODO: Is this grid calculation ok?
    int BLOCK_SIZE = (n >= 1024) ? 1024 : 32*(1+((n-1)/32));
    dim3 blockDim(BLOCK_SIZE);
    dim3 gridDim(1+(n+1)/BLOCK_SIZE);
    Ddvv<<<gridDim, blockDim>>>(k, y, n);
    cudaState = cudaDeviceSynchronize();
    if (cudaState != cudaSuccess) {
        std::cout << "Vector division failed\n";
        std::cout << cudaGetErrorString(cudaState) << "\n";
    }
    // Store infinite relative norm
    cublasState = cublasIdamax(handle, n, k, 1, &imax);
    --imax; // Goddamn 1-based index
    cudaState = cudaMemcpy(&rNorm, k + imax, sizeof(double), cudaMemcpyDeviceToHost);
    if (cudaState != cudaSuccess) {
        std::cout << "Data transfer (Device->Host) failed\n";
        std::cout << cudaGetErrorString(cudaState) << "\n";
    }
    // return max(norm, rNorm)
    norm = std::abs(norm);
    rNorm = std::abs(rNorm);
    return (norm > rNorm) ? norm : rNorm;
}*/