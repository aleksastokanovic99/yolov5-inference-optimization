cmake_minimum_required(VERSION 3.16)
project(yolov5_inference_optimization LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Default to an optimized build - benchmarks in Debug mode are meaningless
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Prebuilt ONNX Runtime (third_party/onnxruntime/{include,lib})
set(ORT_DIR ${CMAKE_SOURCE_DIR}/third_party/onnxruntime)
find_library(ORT_LIB onnxruntime PATHS ${ORT_DIR}/lib NO_DEFAULT_PATH REQUIRED)

# Embed the ORT lib path in the binary so it finds libonnxruntime.so at runtime
set(CMAKE_BUILD_RPATH ${ORT_DIR}/lib)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)

add_executable(ort_smoke_test src/inference/smoke_test.cpp)
target_include_directories(ort_smoke_test PRIVATE ${ORT_DIR}/include)
target_link_libraries(ort_smoke_test PRIVATE ${ORT_LIB})
target_compile_options(ort_smoke_test PRIVATE -Wall -Wextra)

# Shared pipeline code (preprocess, ORT session wrapper, postprocess) as a static library,
# so the detector app and the benchmark compile it once and run exactly the same code.
add_library(yolo_core STATIC
  src/inference/preprocess.cpp
  src/inference/postprocess.cpp
  src/inference/detector.cpp
)
target_include_directories(yolo_core PUBLIC src/inference ${ORT_DIR}/include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(yolo_core PUBLIC ${ORT_LIB} ${OpenCV_LIBS})
target_compile_options(yolo_core PRIVATE -Wall -Wextra)

# Single image: image -> preprocess -> ORT -> postprocess -> annotated image
add_executable(yolo_detect src/inference/main.cpp)
target_link_libraries(yolo_detect PRIVATE yolo_core)
target_compile_options(yolo_detect PRIVATE -Wall -Wextra)

# Per-stage latency / throughput / memory benchmark
add_executable(yolo_benchmark src/benchmark/benchmark.cpp)
target_link_libraries(yolo_benchmark PRIVATE yolo_core)
target_compile_options(yolo_benchmark PRIVATE -Wall -Wextra)

# ---- Part 2: hand-optimized GEMM ------------------------------------------------
# -O3 -march=native for ALL variants (fair comparison: the compiler may auto-vectorize
# any of them; the hand-written AVX2 kernel has to beat that, not a crippled -O0 build).
find_package(OpenMP REQUIRED)
add_executable(gemm_bench src/gemm/gemm_bench.cpp src/gemm/gemm.cpp)
target_compile_options(gemm_bench PRIVATE -O3 -march=native -Wall -Wextra)
target_link_libraries(gemm_bench PRIVATE OpenMP::OpenMP_CXX)

# Optional baseline: OpenBLAS (sudo apt install libopenblas-dev)
find_library(OPENBLAS_LIB openblas)
find_path(OPENBLAS_INCLUDE cblas.h PATH_SUFFIXES openblas x86_64-linux-gnu/openblas-pthread)
if(OPENBLAS_LIB AND OPENBLAS_INCLUDE)
  message(STATUS "OpenBLAS found: ${OPENBLAS_LIB}")
  target_compile_definitions(gemm_bench PRIVATE HAVE_OPENBLAS)
  target_include_directories(gemm_bench PRIVATE ${OPENBLAS_INCLUDE})
  target_link_libraries(gemm_bench PRIVATE ${OPENBLAS_LIB})
else()
  message(STATUS "OpenBLAS not found - gemm_bench built without the OpenBLAS baseline")
endif()
