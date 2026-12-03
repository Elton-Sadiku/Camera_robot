#include "read_acuator/actuator_reader_node.hpp"

#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace read_acuator
{

using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

namespace
{
std::string hex2(unsigned v)
{
  std::ostringstream s;
  s << "0x" << std::hex << std::uppercase << std::setw(2) << std::setfill('0') << v;
  return s.str();
}
std::string fmt(double v, int prec = 3)
{
  std::ostringstream s;
  s << std::fixed << std::setprecision(prec) << v;
  return s.str();
}
}  // namespace

ActuatorReaderNode::ActuatorReaderNode(const rclcpp::NodeOptions & options)
: rclcpp::Node("actuator_reader", options)
{
  can_interface_ = declare_parameter<std::string>("can_interface", "can0");
  host_id_ = static_cast<uint8_t>(declare_parameter<int>("host_id", 0xFD));
  enable_active_report_ = declare_parameter<bool>("enable_active_report", true);
  disable_active_report_on_exit_ = declare_parameter<bool>("disable_active_report_on_exit", true);
  read_bus_voltage_ = declare_parameter<bool>("read_bus_voltage", true);
  stale_timeout_s_ = declare_parameter<double>("stale_timeout_s", 0.2);
  const double rate_hz = declare_parameter<double>("publish_rate_hz", 100.0);
  const double diag_hz = declare_parameter<double>("diagnostics_rate_hz", 1.0);

  const auto names = declare_parameter<std::vector<std::string>>("joint_names", std::vector<std::string>{});
  const auto ids = declare_parameter<std::vector<int64_t>>("can_ids", std::vector<int64_t>{});
  const auto models = declare_parameter<std::vector<std::string>>("models", std::vector<std::string>{});
  auto signs = declare_parameter<std::vector<double>>("signs", std::vector<double>{});
  auto offsets = declare_parameter<std::vector<double>>("offsets", std::vector<double>{});

  if (names.empty() || names.size() != ids.size() || names.size() != models.size()) {
    throw std::runtime_error("joint_names, can_ids and models must be set and have the same length");
  }
  if (signs.empty()) {signs.assign(names.size(), 1.0);}
  if (offsets.empty()) {offsets.assign(names.size(), 0.0);}
  if (signs.size() != names.size() || offsets.size() != names.size()) {
    throw std::runtime_error("signs / offsets must be empty or have one value per joint");
  }
  for (size_t i = 0; i < names.size(); ++i) {
    const auto lim = limits_for_model(models[i]);
    if (!lim) {throw std::runtime_error("unknown motor model '" + models[i] + "' (RS00, RS02 or RS03)");}
    if (ids[i] < 1 || ids[i] > 127) {throw std::runtime_error("can_id of " + names[i] + " must be 1..127");}
    if (by_can_id_.count(static_cast<uint8_t>(ids[i]))) {
      throw std::runtime_error("CAN ID " + std::to_string(ids[i]) + " is used twice");
    }
    Joint j;
    j.name = names[i];
    j.can_id = static_cast<uint8_t>(ids[i]);
    j.model = models[i];
    j.limits = *lim;
    j.sign = signs[i];
    j.offset = offsets[i];
    by_can_id_[j.can_id] = joints_.size();
    joints_.push_back(j);
  }

  joint_pub_ = create_publisher<sensor_msgs::msg::JointState>("actuators/joint_states", rclcpp::SensorDataQoS());
  diag_pub_ = create_publisher<diagnostic_msgs::msg::DiagnosticArray>("/diagnostics", 10);
  joint_timer_ = create_wall_timer(std::chrono::duration<double>(1.0 / std::max(rate_hz, 1.0)),
                                   [this] {publish_joint_states();});
  diag_timer_ = create_wall_timer(std::chrono::duration<double>(1.0 / std::max(diag_hz, 0.1)),
                                  [this] {publish_diagnostics();});

  RCLCPP_INFO(get_logger(), "reading %zu RobStride motors on %s (host id %s, active reporting %s)", joints_.size(),
              can_interface_.c_str(), hex2(host_id_).c_str(), enable_active_report_ ? "on" : "off");
  rx_thread_ = std::thread([this] {receive_loop();});
}

ActuatorReaderNode::~ActuatorReaderNode()
{
  running_ = false;
  if (rx_thread_.joinable()) {rx_thread_.join();}
  if (enable_active_report_ && disable_active_report_on_exit_ && can_.is_open()) {
    for (auto & j : joints_) {request_active_report(j, false);}
  }
}

void ActuatorReaderNode::send(const CanFrame & f)
{
  std::lock_guard<std::mutex> lk(can_mutex_);
  if (!can_.send(f)) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "CAN send failed: %s", can_.error().c_str());
  }
}

void ActuatorReaderNode::request_active_report(Joint & j, bool enable)
{
  send(make_active_report(host_id_, j.can_id, enable));
  j.last_report_request = Clock::now();
}

void ActuatorReaderNode::receive_loop()
{
  auto last_open_try = Clock::now() - 10s;
  while (running_ && rclcpp::ok()) {
    if (!can_.is_open()) {                                // (re)open: the adapter may be plugged in later
      if (Clock::now() - last_open_try < 2s) {
        std::this_thread::sleep_for(100ms);
        continue;
      }
      last_open_try = Clock::now();
      std::lock_guard<std::mutex> lk(can_mutex_);
      if (!can_.open(can_interface_)) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 10000, "%s - retrying every 2 s", can_.error().c_str());
        continue;
      }
      RCLCPP_INFO(get_logger(), "CAN interface %s open", can_interface_.c_str());
    }
    CanFrame f;
    if (can_.receive(f, 50)) {
      handle_frame(f);
    } else if (!can_.is_open()) {
      RCLCPP_ERROR(get_logger(), "CAN: %s", can_.error().c_str());
      continue;
    }
    // motors that are silent (powered later, or reporting switched off): ask them again, at most once a second
    if (enable_active_report_) {
      const auto now = Clock::now();
      for (auto & j : joints_) {
        bool silent;
        {
          std::lock_guard<std::mutex> lk(mutex_);
          silent = !j.have_feedback || age_s(j, now) > 0.5;
        }
        if (silent && now - j.last_report_request > 1s) {request_active_report(j, true);}
      }
    }
  }
}

void ActuatorReaderNode::handle_frame(const CanFrame & f)
{
  const auto now = Clock::now();
  if (is_feedback(f)) {
    const auto it = by_can_id_.find(feedback_motor_id(f));
    if (it == by_can_id_.end()) {return;}                // a motor that is not in the list
    Joint & j = joints_[it->second];
    const auto fb = decode_feedback(f, j.limits);
    if (!fb) {return;}
    std::lock_guard<std::mutex> lk(mutex_);
    if (fb->faults && (!j.have_feedback || j.feedback.faults != fb->faults)) {
      RCLCPP_ERROR(get_logger(), "%s (CAN %d): %s", j.name.c_str(), j.can_id, fault_text(fb->faults).c_str());
    }
    j.feedback = *fb;
    j.have_feedback = true;
    j.last_seen = now;
    ++j.frames;
    return;
  }
  if (const auto r = decode_param_reply(f)) {
    const auto it = by_can_id_.find(r->motor_id);
    if (it == by_can_id_.end() || !r->ok) {return;}
    std::lock_guard<std::mutex> lk(mutex_);
    if (r->index == param::kVbus) {joints_[it->second].vbus = r->as_float();}
    return;
  }
  if (const auto r = decode_fault_report(f)) {
    const auto it = by_can_id_.find(r->motor_id);
    if (it == by_can_id_.end()) {return;}
    std::lock_guard<std::mutex> lk(mutex_);
    Joint & j = joints_[it->second];
    if (r->faults != j.fault_report) {
      RCLCPP_ERROR(get_logger(), "%s (CAN %d) fault report: %s", j.name.c_str(), j.can_id,
                   fault_report_text(r->faults).c_str());
    }
    j.fault_report = r->faults;
    j.warning_report = r->warnings;
  }
}

double ActuatorReaderNode::age_s(const Joint & j, Clock::time_point now) const
{
  return std::chrono::duration<double>(now - j.last_seen).count();
}

void ActuatorReaderNode::publish_joint_states()
{
  sensor_msgs::msg::JointState msg;
  msg.header.stamp = now();
  const auto t = Clock::now();
  {
    std::lock_guard<std::mutex> lk(mutex_);
    for (const auto & j : joints_) {
      if (!j.have_feedback || age_s(j, t) > stale_timeout_s_) {continue;}   // only fresh data
      msg.name.push_back(j.name);
      msg.position.push_back(j.sign * j.feedback.position + j.offset);
      msg.velocity.push_back(j.sign * j.feedback.velocity);
      msg.effort.push_back(j.sign * j.feedback.torque);
    }
  }
  if (!msg.name.empty()) {joint_pub_->publish(msg);}
}

void ActuatorReaderNode::publish_diagnostics()
{
  diagnostic_msgs::msg::DiagnosticArray arr;
  arr.header.stamp = now();
  const auto t = Clock::now();
  std::vector<uint8_t> ask_vbus;
  {
    std::lock_guard<std::mutex> lk(mutex_);
    for (const auto & j : joints_) {
      diagnostic_msgs::msg::DiagnosticStatus s;
      s.name = "actuator_reader: " + j.name;
      s.hardware_id = j.model + " CAN " + std::to_string(j.can_id);
      auto kv = [&s](const std::string & k, const std::string & v) {
          diagnostic_msgs::msg::KeyValue p;
          p.key = k;
          p.value = v;
          s.values.push_back(p);
        };
      if (!j.have_feedback) {
        s.level = diagnostic_msgs::msg::DiagnosticStatus::STALE;
        s.message = "no data yet";
      } else if (j.feedback.faults || j.fault_report) {
        s.level = diagnostic_msgs::msg::DiagnosticStatus::ERROR;
        s.message = j.feedback.faults ? fault_text(j.feedback.faults) : fault_report_text(j.fault_report);
      } else if (age_s(j, t) > stale_timeout_s_) {
        s.level = diagnostic_msgs::msg::DiagnosticStatus::STALE;
        s.message = "no data for " + fmt(age_s(j, t), 1) + " s";
      } else {
        s.level = diagnostic_msgs::msg::DiagnosticStatus::OK;
        s.message = std::string("ok, mode ") + mode_text(j.feedback.mode);
      }
      if (j.have_feedback) {
        kv("position_rad", fmt(j.feedback.position, 4));
        kv("velocity_rad_s", fmt(j.feedback.velocity, 3));
        kv("torque_Nm", fmt(j.feedback.torque, 3));
        kv("temperature_C", fmt(j.feedback.temperature, 1));
        kv("mode", mode_text(j.feedback.mode));
        kv("age_s", fmt(age_s(j, t), 3));
      }
      kv("feedback_faults", fault_text(j.have_feedback ? j.feedback.faults : 0));
      kv("fault_report", fault_report_text(j.fault_report));
      kv("frames", std::to_string(j.frames));
      if (!std::isnan(j.vbus)) {kv("bus_voltage_V", fmt(j.vbus, 2));}
      arr.status.push_back(s);
      if (read_bus_voltage_ && j.have_feedback && age_s(j, t) < 1.0) {ask_vbus.push_back(j.can_id);}
    }
  }
  diag_pub_->publish(arr);
  for (const auto id : ask_vbus) {send(make_param_read(host_id_, id, param::kVbus));}   // reply arrives later
}

}  // namespace read_acuator
