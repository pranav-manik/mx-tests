cmake_minimum_required(VERSION 3.10)
project(MatrixExample)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Try to find installed mdspan first
list(APPEND CMAKE_PREFIX_PATH "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/mdspan_install")
find_package(mdspan QUIET)

add_executable(matrix_example
    main.cpp
    Matrix.cpp
    MatrixFlattened.cpp)

target_include_directories(matrix_example
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR})

if(mdspan_FOUND)
    # Use the installed package
    target_link_libraries(matrix_example PRIVATE std::mdspan)
    message(STATUS "Using installed mdspan package")
else()
    # Fallback: use source directly
    message(STATUS "mdspan package not found, using source headers")
    
    # Check if we have the source
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/mdspan/include")
        target_include_directories(matrix_example 
            PRIVATE 
                "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/mdspan/include")
        message(STATUS "Using mdspan from source: thirdparty/mdspan/include")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/mdspan_install/include")
        target_include_directories(matrix_example 
            PRIVATE 
                "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/mdspan_install/include")
        message(STATUS "Using mdspan from install: thirdparty/mdspan_install/include")
    else()
        message(FATAL_ERROR "Cannot find mdspan headers in either source or install directory")
    endif()
endif()

