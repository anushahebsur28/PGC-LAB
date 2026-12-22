NVCC = nvcc
NVCCFLAGS = -O2 -arch=sm_120

TARGET = exp6

all: $(TARGET)

$(TARGET): exp6.cu
	$(NVCC) $(NVCCFLAGS) exp6.cu -o $(TARGET)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET) *.exe *.obj *.lib *.exp
