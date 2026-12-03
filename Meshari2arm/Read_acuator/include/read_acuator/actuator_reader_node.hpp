// ROS 2 node that READS the RobStride arm motors over CAN (it never sends a motion command):
//   - decodes every feedback frame on the bus (type 2): position, velocity, torque, temperature, mode, fault bits
//   - optionally switches each motor's active reporting on (type 24), so the motors report every 10 ms by themselves
//   - optionally reads the bus voltage (parameter VBUS, type 17) and decodes fault reports (type 21)
// Publishes:
//   actuators/joint_states  sensor_msgs/JointState  (joint angle = sign * motor angle + offset; only fresh joints)
//   /diagnostics            diagnostic_msgs/DiagnosticArray (per motor: OK / stale / fault, temperature, ...)
#pragma once

#include <atomic>
#include <chrono>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "diagnostic_msgs/msg/diagnostic_array.hpp"
#include "rclcpp/rclcpp.hpp"
#include "read_acuator/robstride_protocol.hpp"
#include "read_acuator/socketcan.hpp"
#include "sensor_msgs/msg/joint_state.hpp"

namespace read_acuator
{

class ActuatorReaderNode : public rclcpp::Node
{
public:
  explicit ActuatorReaderNode(const rclcpp::NodeOptions & options = rclcpp::NodeOptions());
  ~ActuatorReaderNode() override;

  // One received CAN frame (public so it can be fed from tests / a recorded log).
  void handle_frame(const CanFrame & frame);

private:
  struct Joint
  {
    std::string name;
    uint8_t can_id{0};
    std::string model;
    ModelLimits limits{};
    double sign{1.0};
    double offset{0.0};
    // latest data (guarded by mutex_)
    bool have_feedback{false};
    Feedback feedback;
    std::chrono::steady_clock::time_point last_seen{};
    uint64_t frames{0};
    double vbus{std::nan("")};
    uint32_t fault_report{0};
    uint32_t warning_report{0};
    std::chrono::steady_clock::time_point last_report_request{};
  };

  void receive_loop();
  void publish_joint_states();
  void publish_diagnostics();
  void request_active_report(Joint & j, bool enable);
  void send(const CanFrame & f);
  double age_s(const Joint & j, std::chrono::steady_clock::time_point now) const;

  std::string can_interface_;
  uint8_t host_id_{0xFD};
  bool enable_active_report_{true};
  bool disable_active_report_on_exit_{true};
  bool read_bus_voltage_{true};
  double stale_timeout_s_{0.2};

  std::vector<Joint> joints_;
  std::unordered_map<uint8_t, size_t> by_can_id_;
  std::mutex mutex_;

  SocketCan can_;
  std::mutex can_mutex_;
  std::atomic<bool> running_{true};
  std::thread rx_thread_;

  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joint_pub_;
  rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr diag_pub_;
  rclcpp::TimerBase::SharedPtr joint_timer_;
  rclcpp::TimerBase::SharedPtr diag_timer_;
};

}  // namespace read_acuator
