#include "../include/Integrator.hpp"
#include <iostream>
#include <cstdio>
#include <fstream>

#define IDX2C(i,j,ld) (((j)*(ld))+(i))

Trajectory::Trajectory(double *t_in, double *data_in, int rows, int cols, TrajectoryMode_t mode) {
    this->n = cols;
    this->len = rows;
    this->size_time = len * sizeof(double);
    this->size_data = n * size_time;
    this->t = (double*)malloc(size_time);
    this->data = (double*)malloc(size_data);
    if (!t || !data) {
        std::cout << "Host memory allocation failed.\n";
        exit(-1);
    }
    // Transfer data from device
    if (mode == TrajectoryFromDevice) {
        // t is expected to be within host memory regardless of mode
        cudaError_t cudaState;
        cudaState = cudaMemcpy(data, data_in, size_data, cudaMemcpyDeviceToHost);
        // Check success
        if (cudaState != cudaSuccess) {
            std::cout <<  "Data transfer (device->host) failed.\n";
            exit(-1);
        }
        memcpy(t, t_in, size_time);
    }
    else if (mode == TrajectoryFromHost) {
        memcpy(data, data_in, size_data);
        memcpy(t, t_in, size_time);
    }
}


// Constructor for filename calls
// TODO: implement
Trajectory::Trajectory(std::string filename) {
    std::cout << "TODO: Implement file read method. Exiting.";
    exit(EXIT_FAILURE);
    std::string extension = getFilenameExtension(filename);
    if (extension == "csv" || extension == "txt") {
        0;
    }
}

// constructor for filename string literal calls
Trajectory::Trajectory(char filename[])
    : Trajectory::Trajectory(std::string(filename)) {}


Trajectory::~Trajectory() {
    free(t);
    free(data);
}


std::string Trajectory::getFilenameExtension(std::string filename) {
    int i;
    for (i = filename.length()-1; i>=0; --i){
        if (filename[i] == '.') {
            break;
        }
    }
    if (i == -1) return std::string();  // "No-break" condition
    return filename.substr(i+1, filename.length()-i-1);
}

// Class method for storing trajectory to file
void Trajectory::toFile(std::string filename) {
    std::string extension = getFilenameExtension(filename);
    if (extension == "csv" || extension == "txt") {
        // Generate write stream object
        std::ofstream file(filename);
        // Column separator = "," for csv or "\t" for txt
        std::string sep = (extension == "csv") ? "," : "\t";
        for (int i=0; i<len; i++) {
            // Write row i
            file << t[i] << sep;
            int j;
            for (j=0; j<n-1; j++) {  // skip last to avoid hanguing separator
                file << data[i*n + j] << sep;
            }
            file << data[i*n + j] << "\n";  // newline after last element
        }
    } else if (extension == "bin" || extension.empty()) {
        std::cout << "TODO: implement support for binary files\n";
        std::cout << "WARNING: "<< filename << " was not written.\n";
    } else {
        std::cout << "WARNING: invalid filename.\n";
        std::cout << "WARNING: "<< filename << " was not written.\n";
        
    }
}


// Class method for printing trajectory to console
void Trajectory::print() {
    // Print header
    printf("time\t");
    for (int j=0; j<n; j++) {
                printf("%d\t", j);
            }
    printf("\n");
    // Print time and data
    for (int i=0; i<len; i++) {
            // print row i time
            printf("%8.6e\t", t[i]);
            // print row i data
            int j;
            for (j=0; j<n-1; j++) {  // skip last to avoid hanguing separator
                printf("%8.6e\t", data[i*n + j]);
            }
            printf("%8.6e\n", data[i*n + j]);  // newline after last element
        }
}


// Toy system a*x should integrate to pow(x, a)
class Model {
private:
    double a;
    int n;
public:
    Model(int a, double n) {
        this->a = a;
        this->n = n;
    }

    void operator() (cublasHandle_t handle, const double *x, double *dx, double /*t*/) {
        // printf("You called, honey?\n");
        // REMEMBER X MUST BE WITHIN DEVICE MEMORY
        // for the (0,0, ld) case, IDX2C(i,j,ld) = 0
        cudaMemcpy(dx, x, n*sizeof(double), cudaMemcpyDeviceToDevice);
        cublasDscal(handle, n, &a, dx, 1);
    }
};


Integrator::Integrator(cublasHandle_t &handle, Model *f, double *y_h, int n, double dt, T_Span t_span){    
    // TODO: Rewrite as template mayhaps
    this->f = f;
    this->n = n;
    this->dt = dt;
    t_start = t_span.t_start;
    t_end = t_span.t_end;
    steps = t_span.steps;
    dt_return = (t_end-t_start)/(steps-1);  // Account for t=t0
    
    // CUBLAS handle
    this->handle = handle;
    
    size_y = n * sizeof(double);
    size_sols =  steps * size_y;
    // Allocate device memory for y
    cudaState = cudaMalloc((void**)&y, size_y);
    // Check success
    if(cudaState != cudaSuccess) {
        std::cout << "Device memory allocation failed.\n";
        exit(EXIT_FAILURE);
    }
    // Transfer y from host to device (y_d <- y_h)
    cudaState = cudaMemcpy(y, y_h, size_y, cudaMemcpyHostToDevice);
    // Check success
    if(cudaState != cudaSuccess) {
            std::cout << "Data transfer (Host -> Device) failed.\n";
            exit(EXIT_FAILURE);
        }
    // Allocate device memory for y0
    cudaState = cudaMalloc((void**)&y0, size_y);
    // Check success
    if(cudaState != cudaSuccess) {
        std::cout << "Device memory allocation failed.\n";
        exit(EXIT_FAILURE);
    }
    // Allocate device memory for k
    cudaState = cudaMalloc((void**)&k, size_y);
    // Check success
    if(cudaState != cudaSuccess) {
        std::cout << "Device memory allocation failed.";
        cudaFree(y0);
        exit(EXIT_FAILURE);
    }
    // Allocate device memory for b
    cudaState = cudaMalloc((void**)&b, size_y);
    // Check success
    if(cudaState != cudaSuccess) {
        std::cout << "Device memory allocation failed.";
        cudaFree(y0);
        cudaFree(k);
        exit(EXIT_FAILURE);
    }
     // Allocate device memory for trajectory
    cudaMalloc((void**)&sols, size_sols);
    // Syncronize and check for any errors
    cudaState = cudaDeviceSynchronize();
    if (cudaState != cudaSuccess) {
        std::cout << "CUDA Error: " << cudaGetErrorString(cudaState);
        cudaFree(y0);
        cudaFree(k);
        cudaFree(b);
        exit(EXIT_FAILURE);
    }
    
}


// destructor
Integrator::~Integrator() {
    cudaFree(y);
    cudaFree(y0);
    cudaFree(k);
    cudaFree(sols);
}


void Integrator::rk4(double t) {
    // set y0 to initial state
    cudaMemcpy(y0, y, size_y, cudaMemcpyDeviceToDevice);
    // if(cudaState != cudaSuccess) {        
        // std::cout << "Device local state copy failed.";
        // exit(EXIT_FAILURE);
    // }
    // calculate k1 and store on k
    (*f)(handle, y0, k, t);
    double coef[] = {1, 2, 2, 1};
    double alpha = dt/6;
    // y <- dt/6  * k1 + y (where y=y0)
    cublasDaxpy(handle, n, &alpha, k, 1, y, 1);  // afterwards, y != y0
    
    // calculate k1-k3 and add weighted to y
    for (int i=1; i<4; i++) {
        // b <- y0
        cudaMemcpy(b, y0, size_y, cudaMemcpyDeviceToDevice);
        alpha = dt/coef[i];
        // b <- dt/coef[i]*k + y0
        cublasDaxpy(handle, n, &alpha, k, 1, b, 1);
        // f(dt/coef[i]*k + y0) = ki
        (*f)(handle, b, k, t);  
        alpha = (dt/6)*coef[i];
        // y <- (dt/6)*coef[i] * k + y
        cublasDaxpy(handle, n, &alpha, k, 1, y, 1);
    }
}


Trajectory Integrator::integrateTrj() {
    double t = t_start;
    double modt;
    int sol_count = 0;
    double *times = (double*)malloc(steps * sizeof(double));

    //store initial condition
    cudaMemcpy(sols+(n*sol_count), y, size_y, cudaMemcpyDeviceToDevice);
    times[sol_count] = t;
    sol_count++;
    
    while (t < t_end) {
        rk4(t);  // (t, f(t)) -> step -> (t + dt, f(t + dt))
        
        t += dt;
        // TODO: un poco chapuza, igual cambia a interpolado
        modt = t;
        // calculate sort-of modt <- t%dt_return
        while (modt > dt_return) modt -= dt_return;
        if (modt<dt) {
            // Store solution
            cudaState = cudaMemcpy(sols+(n*sol_count), y, size_y, cudaMemcpyDeviceToDevice);
            times[sol_count] = t;
            sol_count++;
            if (cudaState != cudaSuccess) {
                std::cout << "Solution storage failed.\n";
                exit(-1);
            }
        }
    }
    if(sol_count != steps) {  // TODO: remove debug
        std::cout << "Interpolator wrong number of steps.\n";
    }
    // Syncronize and check for any errors
    cudaState = cudaDeviceSynchronize();
    if (cudaState != cudaSuccess) {
        std::cout << "CUDA Error: " << cudaGetErrorString(cudaState);
        exit(EXIT_FAILURE);
    }
    
    // Instantiate return object
    return Trajectory(times, sols, steps, n, TrajectoryFromDevice);
}

void Integrator::update_system(double *y_h) {
    // Copy system state to host vector
    cudaState = cudaMemcpy(y_h, y, size_y, cudaMemcpyDeviceToHost);
    // Check success
    if (cudaState != cudaSuccess) {
        std::cout << "Data transfer (device->host) failed";
        exit(EXIT_FAILURE);
    }
}


int main(){
    cublasStatus_t cublasState;
    // cudaError_t cudaState;
    cublasHandle_t handle;
    cublasState = cublasCreate(&handle);
    if (cublasState != CUBLAS_STATUS_SUCCESS) {
        std::cout << "CUBLAS initialization failed\n";
        return EXIT_FAILURE;
    }
    
    
    double a = 2;  // a * x on the derfun
    int n = 4;  // state vector length
    double *x_h;  // state vector pointer
    size_t size_x = n*sizeof(double);  // size of state vector
    double dt = 1e-3;  // integration step
    T_Span t_span = {0, 10, 10+1};  // keep in mind this includes (t, f(t)) = (0, f(0))
    
    // Alocate host memory
    x_h = (double*)malloc(size_x);
    if (!x_h) {
        std::cout << "Host memory allocation failed miserably.";
        return EXIT_FAILURE;
    }
    
    // Initialize x_h with some EXAMPLE values
    double x[] = {0, 0.1, 1.0, 2.0};
    for (int i=0; i<n; i++) {
        x_h[i] = x[i];
    }

    // Integrate the EXAMPLE system
    Model toy_system(a, n);
    Integrator integrator(handle, &toy_system, x_h, n, dt, t_span);
    Trajectory sol = integrator.integrateTrj();
    sol.print();
    
    // cleanup
    cublasDestroy(handle);
    free(x_h);
    return EXIT_SUCCESS;
}