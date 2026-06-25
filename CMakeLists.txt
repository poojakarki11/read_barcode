cmake_minimum_required(VERSION 3.10)
project(read_barcode)

set(CMAKE_CXX_STANDARD 17)

find_package(OpenCV REQUIRED)

add_executable(read_barcode read_barcode.cpp)

target_link_libraries(read_barcode ${OpenCV_LIBS})