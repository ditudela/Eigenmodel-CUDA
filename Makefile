SRC := src
BIN := bin
BUILD := build

CC := nvcc
FLAGS := -o


# Applications using the cuBLAS library need to link against the
# DSO cublas.so for Linux
# nvcc myCublasApp.c -lcublas -o myCublasApp
main: ${SRC}/main.c
	${CC} ${FLAGS} ${BIN}/main ${SRC}/main.c