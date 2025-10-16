#include "../include/Trajectory.hpp"
#include <iostream>
#include <cstdio>
#include <fstream>
#include <cmath>
#include <stdexcept>


Trajectory::Trajectory(double *t_in, double *data_in, int rows, int cols, TrajectoryMode_t mode)
    : n(cols), len(rows),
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
    : n(cols), len(0),
      t(std::make_unique< std::vector<double> >()),
      data(std::make_unique< std::vector<double> >())
{ }


// Constructor for filename calls
Trajectory::Trajectory(std::string filename)
    // initialize empty vectors
    :   t(std::make_unique< std::vector<double> >()),
        data(std::make_unique< std::vector<double> >())
{
    std::string extension = getFilenameExtension(filename);
    if (extension == "csv" || extension == "txt") {
        std::string sep = (extension == "csv") ? "," : "\t";
        std::ifstream file(filename);
        if (!file.is_open()) {
            std::cout << "Could not open " << filename << "\n";
            exit(-1);
        }
        std::string line;
        double num;
        size_t pos = 0;
        std::vector<double> numbers;
        bool firstIt = true;
        while(std::getline(file, line)) {
            // Get time
            pos = line.find(sep);
            num = std::stod(line.substr(0, pos));
            t->push_back(num);
            line.erase(0, pos + sep.length());
            // Split the rest
            numbers = splitToDouble(line, sep);
            // Append numbers to data
            data->insert(data->end(), numbers.begin(), numbers.end());
            if(firstIt) {
                n = data->size();
                firstIt = false;
            }
        }
        len = t->size();
    }
}


// constructor for filename string literal calls
Trajectory::Trajectory(const char filename[])
    : Trajectory::Trajectory(std::string(filename)) {}


void Trajectory::append(double* t_app, double* data_app, int rows_app, TrajectoryMode_t mode) {
    t->insert(t->end(), t_app, t_app + rows_app);
    if (mode == TrajectoryFromDevice) {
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

std::vector<double> Trajectory::splitToDouble(std::string s, const std::string sep) {
    std::vector<double> numbers;
    double num;
    size_t pos = 0;
    while ((pos = s.find(sep)) != std::string::npos) {
        try {
        num = std::stod(s.substr(0, pos));
        } catch (std::out_of_range e) {
            num = 0;
        }
        numbers.push_back(num);
        s.erase(0, pos + sep.length());
    }
    if(s.back() == '\n') s.pop_back();
    numbers.push_back(std::stod(s));
    return numbers;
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

void Trajectory::print(int row, int col) {
    char number[15];
    if (col == -1){
        sprintf(number, "%8.6e", t->at(row));
        std::cout << number << "\t";
        for (j=0; j<n-1; j++) {
                sprintf(number, "%8.6e", data->at(row*n + j));
                std::cout << number << "\t";
            }
        sprintf(number, "%8.6e", data->at(i*n + j));
        std::cout << number << "\n";
    } else if (row == -1) {
        for (int i=0; i<len; i++) {
            sprintf(number, "%8.6e", t->at(i));
            std::cout << number << "\t";
            sprintf(number, "%8.6e", data->at(i*n + col));
            std::cout << number << "\n";
        }
    } else {
        throw std::logic_error("Slicing not yet implemented")
    }
}

/*int main() {
    std::string filename = "full_trajectory_len_400_q_0.999999.txt";
    Trajectory trajectory(filename);
    trajectory.toFile("copy.txt");
    return EXIT_SUCCESS;
}*/