cmake_minimum_required(VERSION 3.16)
project(track_fly_drivers CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wall> $<$<COMPILE_LANGUAGE:CXX>:-Wextra> $<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>)

find_package(ament_cmake REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(jsoncpp REQUIRED)

# CUDA for the Livox adapter's GPU backend (Jetson Orin: sm_87). Without nvcc the adapter builds CPU-only.
include(CheckLanguage)
if(NOT DEFINED CMAKE_CUDA_COMPILER AND EXISTS /usr/local/cuda/bin/nvcc)
  set(CMAKE_CUDA_COMPILER /usr/local/cuda/bin/nvcc)
endif()
check_language(CUDA)
option(TRACK_FLY_CUDA "Build the Livox adapter's CUDA backend" ON)
if(TRACK_FLY_CUDA AND CMAKE_CUDA_COMPILER)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 87)      # Orin; pass -DCMAKE_CUDA_ARCHITECTURES=... for another GPU
  endif()
  set(CMAKE_CUDA_STANDARD 17)
  set(TRACK_FLY_HAVE_CUDA ON)
endif()

# librealsense2: the RSUSB-backend build that pyrealsense2 (camera_publisher) uses on this Jetson, so both
# drivers talk to the camera through the same library. Override with -Drealsense2_DIR=...
set(realsense2_DIR "$ENV{HOME}/opt/librealsense-rsusb/lib/cmake/realsense2" CACHE PATH "librealsense2 CMake config")
find_package(realsense2 CONFIG)

# Livox SDK2 (built from /opt/Livox-SDK2, installed in /usr/local). Without it the MID-360 driver
# still builds, with the passive mode only.
find_library(LIVOX_SDK2_LIBRARY NAMES livox_lidar_sdk_shared PATHS /usr/local/lib)
find_path(LIVOX_SDK2_INCLUDE_DIR NAMES livox_lidar_api.h PATHS /usr/local/include)

set(CMAKE_INSTALL_RPATH_USE_LINK_PATH ON)
set(dependencies ament_index_cpp rclcpp rclcpp_components sensor_msgs std_msgs)

# ---- MID-360 ---------------------------------------------------------------------------------------
add_library(track_fly_mid360 SHARED src/mid360_driver.cpp)
target_include_directories(track_fly_mid360 PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>)
ament_target_dependencies(track_fly_mid360 ${dependencies})
if(LIVOX_SDK2_LIBRARY AND LIVOX_SDK2_INCLUDE_DIR)
  message(STATUS "Livox SDK2: ${LIVOX_SDK2_LIBRARY}")
  target_compile_definitions(track_fly_mid360 PRIVATE TRACK_FLY_HAVE_LIVOX_SDK)
  target_include_directories(track_fly_mid360 PRIVATE ${LIVOX_SDK2_INCLUDE_DIR})
  target_link_libraries(track_fly_mid360 ${LIVOX_SDK2_LIBRARY})
else()
  message(WARNING "Livox SDK2 not found: mid360_driver is built with mode:=passive only")
endif()
rclcpp_components_register_node(track_fly_mid360
  PLUGIN "track_fly_drivers::Mid360Driver" EXECUTABLE mid360_driver)

# ---- Livox adapter (native livox_adapter: CPU, or CUDA) -------------------------------------------
# -ffp-contract=off / -fmad=false: no fused multiply-adds, so the arithmetic rounds as numpy's does.
add_library(track_fly_lidar_backend SHARED)
target_include_directories(track_fly_lidar_backend PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>)
if(TRACK_FLY_HAVE_CUDA)
  message(STATUS "Livox adapter: CUDA backend for sm_${CMAKE_CUDA_ARCHITECTURES}")
  target_sources(track_fly_lidar_backend PRIVATE src/lidar_adapter_cuda.cu)
  target_compile_options(track_fly_lidar_backend PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-fmad=false --expt-relaxed-constexpr -Xcompiler=-fPIC>)
  target_link_libraries(track_fly_lidar_backend CUDA::cudart)
else()
  message(WARNING "nvcc not found: the Livox adapter is built CPU-only")
  target_sources(track_fly_lidar_backend PRIVATE src/lidar_adapter_cuda_stub.cpp)
endif()

add_library(track_fly_livox_adapter SHARED src/livox_adapter.cpp)
target_compile_options(track_fly_livox_adapter PRIVATE -ffp-contract=off)
ament_target_dependencies(track_fly_livox_adapter ${dependencies} nav_msgs geometry_msgs)
target_link_libraries(track_fly_livox_adapter track_fly_lidar_backend yaml-cpp jsoncpp_lib)
rclcpp_components_register_node(track_fly_livox_adapter
  PLUGIN "track_fly_drivers::LivoxAdapter" EXECUTABLE livox_adapter_native)

# ---- RealSense -------------------------------------------------------------------------------------
if(realsense2_FOUND)
  message(STATUS "librealsense2 ${realsense2_VERSION}: ${realsense2_DIR}")
  add_library(track_fly_realsense SHARED src/realsense_driver.cpp)
  target_include_directories(track_fly_realsense PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>)
  ament_target_dependencies(track_fly_realsense ${dependencies})
  target_link_libraries(track_fly_realsense realsense2::realsense2)
  rclcpp_components_register_node(track_fly_realsense
    PLUGIN "track_fly_drivers::RealSenseDriver" EXECUTABLE realsense_driver)
  install(TARGETS track_fly_realsense ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
else()
  message(WARNING "librealsense2 not found: realsense_driver is not built")
endif()

# ---- tools -----------------------------------------------------------------------------------------
# Writes a cloud assembled from synthetic packets, for the Python contract test (test_native_drivers.py).
add_executable(livox_cloud_contract tools/livox_cloud_contract.cpp)
target_include_directories(livox_cloud_contract PRIVATE include)

# Runs the native adapter on a recorded cloud: parity with the Python adapter and backend timing
# (test_native_adapter.py, scripts/native_drivers/bench_livox_adapter.py).
add_executable(livox_adapter_replay tools/livox_adapter_replay.cpp)
target_compile_options(livox_adapter_replay PRIVATE -ffp-contract=off)
target_link_libraries(livox_adapter_replay track_fly_lidar_backend jsoncpp_lib)

install(TARGETS track_fly_mid360 track_fly_lidar_backend track_fly_livox_adapter
  ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
install(TARGETS livox_cloud_contract livox_adapter_replay DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_clock_mapper test/test_clock_mapper.cpp)
  target_include_directories(test_clock_mapper PRIVATE include)
  ament_add_gtest(test_livox_wire test/test_livox_wire.cpp)
  target_include_directories(test_livox_wire PRIVATE include)
  ament_add_gtest(test_lidar_adapter_core test/test_lidar_adapter_core.cpp)
  target_compile_options(test_lidar_adapter_core PRIVATE -ffp-contract=off)
  target_link_libraries(test_lidar_adapter_core track_fly_lidar_backend)
endif()

ament_export_include_directories(include)
ament_package()
