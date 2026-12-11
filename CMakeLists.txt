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

# Full pipeline: image -> preprocess -> ORT -> postprocess -> annotated image
add_executable(yolo_detect
  src/inference/main.cpp
  src/inference/preprocess.cpp
  src/inference/postprocess.cpp
)
target_include_directories(yolo_detect PRIVATE ${ORT_DIR}/include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(yolo_detect PRIVATE ${ORT_LIB} ${OpenCV_LIBS})
target_compile_options(yolo_detect PRIVATE -Wall -Wextra)
