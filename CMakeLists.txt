cmake_minimum_required(VERSION 3.15)
project(DetectorProject LANGUAGES CXX)

# Set C++ standard
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Set build type to Release
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Include directories
include_directories(
    ${CMAKE_SOURCE_DIR}/include
    /usr/include/opencv4
)

# Source files
set(SOURCES
    main.cpp
    object_detector.cpp
)

# Add executable
add_executable(detector ${SOURCES})

# Link directories
link_directories(${CMAKE_SOURCE_DIR}/lib)

# Link libraries
target_link_libraries(detector
    ${CMAKE_SOURCE_DIR}/lib/libtensorflowlite.so
    opencv_core
    opencv_highgui
    opencv_imgproc
    opencv_videoio
    opencv_imgcodecs
    pthread
    dl
)

# Set rpath where can find libtensorflowlite.so at runtime
set_target_properties(detector PROPERTIES
    BUILD_RPATH "${CMAKE_SOURCE_DIR}/lib"
    INSTALL_RPATH "${CMAKE_SOURCE_DIR}/lib"
)

# Set output directory where execute
set_target_properties(detector PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}"
)
