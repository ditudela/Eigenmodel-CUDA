SRC := src
BIN := bin
BUILD := build
LIBS := -lcublas

CC := nvcc

OBJ := ${BUILD}/Trajectory.o ${BUILD}/Integrator.o ${BUILD}/Model.o ${BUILD}/main.o
#HEAD

# Applications using the cuBLAS library need to link against the
# DSO cublas.so for Linux
# nvcc myCublasApp.c -lcublas -o myCublasApp
main: ${OBJ}
	${CC} ${LIBS} ${OBJ} -o ${BIN}/main

# ${BUILD}/%.o:${SRC}/%.cu
${BUILD}/%.o: ${SRC}/%.cu include/%.hpp 
	${CC} -c ${SRC}/$*.cu -o ${BUILD}/$*.o

${BUILD}/main.o: ${SRC}/main.cu
	${CC} -c ${SRC}/main.cu -o ${BUILD}/main.o

calcQ: ${SRC}/calcQ.cu
	${CC} ${LIBS} ${SRC}/calcQ.cu -o ${BIN}/calcQ

clean:
	rm ${BUILD}/*.o

deepclean:
	rm ${BIN}/*
	$(MAKE) clean