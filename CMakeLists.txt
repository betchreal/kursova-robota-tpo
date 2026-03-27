cmake_minimum_required(VERSION 3.29)
project(floyd_warshall)

set(CMAKE_CXX_STANDARD 20)
set(OpenMP_ROOT "/opt/homebrew/opt/libomp")

find_package(OpenMP REQUIRED)

add_executable(floyd_warshall main.cpp)

if(OpenMP_CXX_FOUND)
    target_link_libraries(floyd_warshall PUBLIC OpenMP::OpenMP_CXX)
    target_include_directories(floyd_warshall PUBLIC ${OpenMP_CXX_INCLUDE_DIRS})
endif()
