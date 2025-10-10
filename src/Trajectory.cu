#include "../include/Trajectory.hpp"
#include <iostream>
#include <cstdio>
#include <fstream>
#include <cmath>
#include <stdexcept>


Trajectory::Trajectory(double *t_in, double *data_in, int rows, int cols, TrajectoryMode_t mode)
    : n(cols),
      // initialize empty vectors
      t(std::make_unique< std::vector<double> >()),
      data(std::make_unique< std::vector<double> >())
{
    t->insert(t->begin(), t_in, t_in + rows);
    
    if(mode == TrajectoryFromDevice) {
        data->resize(n*rows);
        cudaState = cudaMemcpy(&(*data)[0], data_in, n*rows*sizeof(double), cudaMemcpyDeviceToHost);
        if (cudaState != cudaSuccess) {
        std::cout <<  "Data transfer (device->host) failed.\n";
        exit(-1);
    }
    } else if (mode == TrajectoryFromHost) {
        data->insert(data->begin(), data_in, data_in + n*rows);
    }
    
}

Trajectory::Trajectory(int cols)
    : n(cols),
      t(std::make_unique< std::vector<double> >()),
      data(std::make_unique< std::vector<double> >())
{ }


// Constructor for filename calls
// TODO: implement
// FIXME vector initializer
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


void Trajectory::append(double* t_app, double* data_app, int rows_app, TrajectoryMode_t mode) {
    t->insert(t->end(), t_app, t_app + rows_app);
    if(mode == TrajectoryFromDevice) {
        data->resize(data->size() + n*rows_app);
        cudaState = cudaMemcpy(&(*data)[data->size()-n*rows_app], data_app, n*rows_app*sizeof(double), cudaMemcpyDeviceToHost);
        // cudaState = cudaMemcpy(data->end() - n*rows_app, data_app, n*rows_app*sizeof(double), cudaMemcpyDeviceToHost);
        if (cudaState != cudaSuccess) {
        std::cout <<  "Data transfer (device->host) failed.\n";
        exit(-1);
    }
    } else if (mode == TrajectoryFromHost) {
        data->insert(data->end(), data_app, data_app + n*rows_app);
    }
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
        int len = t->size();
        for (int i=0; i<len; i++) {
            // Write row i
            sprintf(number, "%8.6e", t->at(i));
            file << number << sep;
            int j;
            for (j=0; j<n-1; j++) {  // skip last to avoid hanguing separator
                sprintf(number, "%8.6e", data->at(i*n + j));
                file << number << sep;
            }
            sprintf(number, "%8.6e", data->at(i*n + j));
            file << number << "\n";  // newline after last element
        }
    } else if (extension == "bin" || extension.empty()) {
        std::cout << "TODO: implement support for binary files\n";
        std::cout << "WARNING: "<< filename << " was not written.\n";
    } else {
        std::cout << "WARNING: invalid file extension.\n";
        std::cout << "WARNING: "<< filename << " was not written.\n";
    }
}


void Trajectory::toFile(const char filename[]) {
    toFile(std::string(filename));
}

void Trajectory::print() {
    // print header
    std::cout << "time\t";
    for (int j=0; j<n; j++) {
        std::cout << j << "\t";
    }
    std::cout << "\n";
    char number[15];
    int len = t->size();
    for (int i=0; i<len; i++) {
        sprintf(number, "%8.6e", t->at(i));
        std::cout << number << "\t";
        int j;
        for (j=0; j<n-1; j++) {
            sprintf(number, "%8.6e", data->at(i*n + j));
            std::cout << number << "\t";
            
        }
        sprintf(number, "%8.6e", data->at(i*n + j));
            std::cout << number << "\n";
    }
}

/*int main() {
    
    int rows = 10;
    int cols = 5;
    double *times = new double[rows];
    double *data = new double[rows*cols];
    
    for (int i=0; i<rows; i++) {
        times[i] = i;
        int j;
        for (j=0; j<cols; j++) {
            data[i*cols + j] = i*cols + j + 1;
        }
    }
    
    Trajectory trajectory(times, data, rows, cols, TrajectoryFromHost);
    trajectory.append(times, data, rows, TrajectoryFromHost);
    trajectory.toFile("a.txt");
    
    delete[] times;
    delete[] data;
}*/