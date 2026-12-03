#include <memory>

#include "rclcpp/rclcpp.hpp"
#include "read_acuator/actuator_reader_node.hpp"

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  int code = 0;
  try {
    rclcpp::spin(std::make_shared<read_acuator::ActuatorReaderNode>());
  } catch (const std::exception & e) {
    RCLCPP_FATAL(rclcpp::get_logger("actuator_reader"), "%s", e.what());
    code = 1;
  }
  rclcpp::shutdown();
  return code;
}
