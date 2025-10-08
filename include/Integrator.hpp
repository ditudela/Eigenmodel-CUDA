#include <string>
#include <cuda_runtime.h>  // CUDA
#include "cublas_v2.h"  // CUBLAS

// Forward declarations
class Model;

// Type definitions
typedef struct {
    double t_start;
    double t_end;
    int steps;
}T_Span;

typedef int TrajectoryMode_t;
const TrajectoryMode_t TrajectoryFromHost = 0;
const TrajectoryMode_t TrajectoryFromDevice = 1;

// Classes
class Trajectory {
private:
    size_t size_time, size_data;  // size of t vector and data matrix
    // Return all characters after the last ".", or empty string if no ".".
    std::string getFilenameExtension(std::string filename);
public:
    int n, len;  // number and length (in words) of individual trajectories
    double *t, *data;  // t as in time
    // Constructor from data stored in host or device memory
    Trajectory(double *t_in, double *data_in, int rows, int cols, TrajectoryMode_t mode);
    // Constructor from data in file
    Trajectory(std::string filename);
    Trajectory(const char filename[]);
    // Destructor
    ~Trajectory();
    // Saves data to file in format especified by filename extension
    void toFile(std::string filename);
    void toFile(const char filename[]);
    // Print contents to cout
    void print();
};


class Integrator {
    // TODO: Rewrite as template mayhaps
private:
    Model *f;  // A class representing the system to be integrated
    double *y, *y0, *k, *b, *sols;  // host pointers pointing to device memory
    double dt;  // step size
    int n;  // state vector length
    int steps, steps_per_sol; // Number of steps in stored solution.
    size_t size_y, size_sols;
    cublasHandle_t handle;
    cudaError_t cudaState;
    cublasStatus_t cublasState;

    void rk4(double t);  // fixed-step stepper
    
public:
    double t_start, t_end, dt_return;
    
    Integrator(cublasHandle_t &handle, Model *f, double *y_h, int n, double dt, T_Span t_span);  // constructor

    ~Integrator();  // destructor
    
    Trajectory integrateTrj();
    Trajectory integrateToConvergence(int max_steps = -1, double threshold = 1e-6);
    void update_system(double *y_h);
};