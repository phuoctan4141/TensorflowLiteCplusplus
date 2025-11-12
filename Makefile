# Compiler
CXX = g++

# Compiler flags
CXXFLAGS = -std=c++11 -Wall -O3

# Include directories
INCLUDES = -I./include \
           -I/usr/include/opencv4

# Library directories
LDFLAGS = -L./lib

# Libraries to link
LIBS = -lopencv_core \
       -lopencv_highgui \
       -lopencv_imgproc \
       -lopencv_videoio \
       -lopencv_imgcodecs \
       -ltensorflowlite \
       -lpthread \
       -ldl

# Target executable name
TARGET = detector

# Source files
SOURCES = main.cpp object_detector.cpp

# Object files
OBJECTS = $(SOURCES:.cpp=.o)

# Default target
all: $(TARGET)

# Link object files to create executable
$(TARGET): $(OBJECTS)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $(TARGET) $(OBJECTS) $(LIBS)
	@echo "Build completed successfully!"

# Compile source files to object files
%.o: %.cpp
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

# Clean build files
clean:
	rm -f $(OBJECTS) $(TARGET)
	@echo "Cleaned build files"

# Run the program
run: $(TARGET)
	export LD_LIBRARY_PATH=./lib:$$LD_LIBRARY_PATH && ./$(TARGET)

# Phony targets
.PHONY: all clean run