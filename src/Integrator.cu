#include "../include/Integrator.hpp"
#include "../include/Model.hpp"
#include <iostream>
#include <cstdio>
#include <fstream>
#include <cmath>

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
Trajectory::Trajectory(const char filename[])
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
        std::cout << "Storing " << filename << ".\n";
        std::ofstream file(filename);
        // String formatter
        char number[15];
        // Column separator = "," for csv or "\t" for txt
        std::string sep = (extension == "csv") ? "," : "\t";
        for (int i=0; i<len; i++) {
            // Write row i
            sprintf(number, "%8.6e", t[i]);
            file << number << sep;
            int j;
            for (j=0; j<n-1; j++) {  // skip last to avoid hanguing separator
                sprintf(number, "%8.6e", data[i*n + j]);
                file << number << sep;
            }
            sprintf(number, "%8.6e", data[i*n + j]);
            file << number << "\n";  // newline after last element
        }
    } else if (extension == "bin" || extension.empty()) {
        std::cout << "TODO: implement support for binary files\n";
        std::cout << "WARNING: "<< filename << " was not written.\n";
    } else {
        std::cout << "WARNING: invalid filename.\n";
        std::cout << "WARNING: "<< filename << " was not written.\n";
    }
}


/*void Trajectory::toFile(std::string filename) {
    std::string extension = getFilenameExtension(filename);
    if (extension == "csv" || extension == "txt") {
        std::cout << "Storing " << filename << ".\n";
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
}*/


void Trajectory::toFile(const char filename[]) {
    toFile(std::string(filename));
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


Integrator::Integrator(cublasHandle_t &handle, Model *f, double *y_h, int n, double dt, T_Span t_span){    
    // TODO: Rewrite as template mayhaps
    this->f = f;
    this->n = n;
    this->dt = dt;
    t_start = t_span.t_start;
    t_end = t_span.t_end;
    steps = t_span.steps;
    steps_per_sol = (int)ceil((t_end-t_start)/(dt*steps));
    
    // CUBLAS handle
    this->handle = handle;
    size_y = n * sizeof(double);
    size_sols =  (steps+1) * size_y;  // One extra for t=0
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
    int sol_count = 0;
    int step_count = 0;
    double *times = (double*)malloc((steps+1) * sizeof(double));
    
    std::cout << "Starting integration." << std::endl;
    
    //store initial condition
    cudaMemcpy(sols + (n*sol_count), y, size_y, cudaMemcpyDeviceToDevice);
    times[sol_count] = t;
    sol_count++;
    step_count++;
    
    while (t < t_end) {
        rk4(t);  // (t, f(t)) -> step -> (t + dt, f(t + dt))
        step_count++;
        t += dt;
        if (step_count % steps_per_sol == 0) {
            // Store solution
            cudaState = cudaMemcpy(sols+(n*sol_count), y, size_y, cudaMemcpyDeviceToDevice);
            times[sol_count] = t;
            sol_count++;
            if (cudaState != cudaSuccess) {
                std::cout << "Integrator: Device -> Device memcpy failed.\n";
                std::cout << "CUDA Error: " << cudaGetErrorString(cudaState) << "\n";
                exit(-1);
            }
        }
    }
    if(sol_count > steps+1) {  // TODO: remove debug
        std::cout << "Interpolator stored too many steps.\n";
    }
    // Syncronize and check for any errors
    cudaState = cudaDeviceSynchronize();
    if (cudaState != cudaSuccess) {
        std::cout << "CUDA Error: " << cudaGetErrorString(cudaState);
        exit(EXIT_FAILURE);
    }
    
    std::cout << "Finished integration." << std::endl;
    
    
    // Instantiate return object
    return Trajectory(times, sols, sol_count, n, TrajectoryFromDevice);
}


Trajectory Integrator::integrateToConvergence(int max_steps, double threshold) {
    double t = t_start;
    double norm = 1;
    unsigned long step_count;  // necesario?
    
    // TODO: cada cuántos pasos comprobamos la norma?
    while (norm > threshold) {
        if (max_steps >= 0 && step_count > max_steps) {
            break;
        }
        rk4(t);
        t += dt;
        if (step_count % 100) {
            cublasDnrm2(handle, n, y, 1, &norm);
        }
    }
    return Trajectory(&t, y, 1, n, TrajectoryFromDevice);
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