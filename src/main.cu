#include "../include/Integrator.hpp"
#include "../include/Model.hpp"
#include <vector>
#include <string>


void full(cublasHandle_t &handle, int length, double q, double *pop_h) {
    double x0 = 0, xf = 40000;
    double h0 = 1e-3;
    double hmin = 1e-4;
    double eps = 1e-6;
    const int N = length+1;
    double atol = eps;
    double rtol = eps;
    
    std::string filename = "full_trajectory_len_" + std::to_string(length) + 
        "_q_" + std::to_string(q) + ".txt";
    
    Eigen model(handle, length, q);
    Trajectory out(N);
    Integrator< StepperDopr5<Eigen> > integrator(handle, model, pop_h, N, atol, rtol,  h0, hmin, out);
    integrator.integrate(x0, xf);
    out.toFile(filename);
}


int main() {
    const int length = 400;
    const double q = 0.999999;
    
    // Set up initial populations
    double *pop_h;
    size_t size_pop = (length + 1)*sizeof(double);
    cudaMallocHost(&pop_h, size_pop);
    memset(pop_h, 0, size_pop);
    pop_h[0] = 1;

    cublasHandle_t handle;
    cublasCreate(&handle);
    
    try {
        full(handle, length, q, pop_h);
    } catch (std::runtime_error e) {
        std::cout << "WARNING: Caught runtime_error: " << e.what() << "\n";
        cudaFree(pop_h);
        cublasDestroy(handle);
        return EXIT_FAILURE;
    }
    
    // Cleanup
    cudaFree(pop_h);
    cublasDestroy(handle);
    return EXIT_SUCCESS;
}
