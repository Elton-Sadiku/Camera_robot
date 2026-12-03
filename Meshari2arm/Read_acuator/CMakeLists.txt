cmake_minimum_required(VERSION 3.8)
project(read_acuator)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(diagnostic_msgs REQUIRED)

# protocol + SocketCAN: no ROS dependency (can be reused by the controller and tested alone)
add_library(robstride_can src/robstride_protocol.cpp src/socketcan.cpp)
target_include_directories(robstride_can PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)

add_executable(actuator_reader src/main.cpp src/actuator_reader_node.cpp)
target_link_libraries(actuator_reader robstride_can)
ament_target_dependencies(actuator_reader rclcpp sensor_msgs diagnostic_msgs)

install(TARGETS robstride_can EXPORT export_read_acuator
  ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
install(TARGETS actuator_reader DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})
install(PROGRAMS scripts/start_can_bridge.sh DESTINATION lib/${PROJECT_NAME})


ament_export_include_directories(include)
ament_export_targets(export_read_acuator HAS_LIBRARY_TARGET)
ament_export_dependencies(rclcpp sensor_msgs diagnostic_msgs)
ament_package()
