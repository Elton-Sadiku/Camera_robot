#include "read_acuator/robstride_protocol.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>

namespace read_acuator
{

namespace
{
constexpr double kFourPi = 4.0 * M_PI;

uint16_t be16(const std::array<uint8_t, 8> & d, int i)  // high byte first
{
  return static_cast<uint16_t>((static_cast<uint16_t>(d[i]) << 8) | d[i + 1]);
}
uint32_t le32(const uint8_t * p)  // low byte first
{
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}
}  // namespace

std::optional<ModelLimits> limits_for_model(const std::string & model)
{
  std::string m(model);
  std::transform(m.begin(), m.end(), m.begin(), [](unsigned char c) {return static_cast<char>(std::toupper(c));});
  if (m == "RS00") {return ModelLimits{kFourPi, 33.0, 14.0, 500.0, 5.0};}
  if (m == "RS02") {return ModelLimits{kFourPi, 44.0, 17.0, 500.0, 5.0};}
  if (m == "RS03") {return ModelLimits{kFourPi, 20.0, 60.0, 5000.0, 100.0};}
  return std::nullopt;
}

double uint16_to_value(uint16_t x, double lo, double hi)
{
  return lo + (hi - lo) * static_cast<double>(x) / 65535.0;
}

bool is_feedback(const CanFrame & f)
{
  return id_type(f.id) == static_cast<uint8_t>(CommType::Feedback) && f.len == 8;
}

uint8_t feedback_motor_id(const CanFrame & f) {return static_cast<uint8_t>((f.id >> 8) & 0xFF);}

std::optional<Feedback> decode_feedback(const CanFrame & f, const ModelLimits & lim)
{
  if (!is_feedback(f)) {return std::nullopt;}
  Feedback fb;
  fb.motor_id = feedback_motor_id(f);
  fb.host_id = id_low_byte(f.id);
  fb.faults = static_cast<uint8_t>((f.id >> 16) & 0x3F);
  const uint8_t mode = static_cast<uint8_t>((f.id >> 22) & 0x3);
  fb.mode = mode <= 2 ? static_cast<MotorMode>(mode) : MotorMode::Unknown;
  fb.position = uint16_to_value(be16(f.data, 0), -lim.p_max, lim.p_max);
  fb.velocity = uint16_to_value(be16(f.data, 2), -lim.v_max, lim.v_max);
  fb.torque = uint16_to_value(be16(f.data, 4), -lim.t_max, lim.t_max);
  fb.temperature = static_cast<double>(be16(f.data, 6)) / 10.0;
  return fb;
}

std::string fault_text(uint8_t faults)
{
  if (faults == 0) {return "none";}
  std::string s;
  auto add = [&s](const char * t) {if (!s.empty()) {s += ", ";} s += t;};
  if (faults & kUndervoltage) {add("undervoltage");}
  if (faults & kOvercurrent) {add("overcurrent");}
  if (faults & kOvertemperature) {add("overtemperature");}
  if (faults & kEncoderFault) {add("magnetic encoder fault");}
  if (faults & kStallOverload) {add("stall overload");}
  if (faults & kUncalibrated) {add("uncalibrated");}
  return s;
}

const char * mode_text(MotorMode m)
{
  switch (m) {
    case MotorMode::Reset: return "reset";
    case MotorMode::Calibration: return "calibration";
    case MotorMode::Run: return "run";
    default: return "unknown";
  }
}

float ParamReply::as_float() const
{
  const uint32_t u = le32(raw.data());
  float v;
  std::memcpy(&v, &u, sizeof(v));
  return v;
}

uint32_t ParamReply::as_uint() const {return le32(raw.data());}

CanFrame make_param_read(uint8_t host_id, uint8_t motor_id, uint16_t index)
{
  CanFrame f;
  f.id = make_id(CommType::ParamRead, host_id, motor_id);
  f.data = {static_cast<uint8_t>(index & 0xFF), static_cast<uint8_t>(index >> 8), 0, 0, 0, 0, 0, 0};
  return f;
}

std::optional<ParamReply> decode_param_reply(const CanFrame & f)
{
  if (id_type(f.id) != static_cast<uint8_t>(CommType::ParamRead) || f.len != 8) {return std::nullopt;}
  ParamReply r;
  r.motor_id = static_cast<uint8_t>((f.id >> 8) & 0xFF);
  r.ok = ((f.id >> 16) & 0xFF) == 0;
  r.index = static_cast<uint16_t>(f.data[0] | (f.data[1] << 8));
  std::copy(f.data.begin() + 4, f.data.end(), r.raw.begin());
  return r;
}

std::optional<FaultReport> decode_fault_report(const CanFrame & f)
{
  if (id_type(f.id) != static_cast<uint8_t>(CommType::FaultReport) || f.len != 8) {return std::nullopt;}
  FaultReport r;
  r.motor_id = static_cast<uint8_t>((f.id >> 8) & 0xFF);
  r.faults = le32(f.data.data());
  r.warnings = le32(f.data.data() + 4);
  return r;
}

std::string fault_report_text(uint32_t faults)
{
  if (faults == 0) {return "none";}
  static const struct {int bit; const char * text;} kBits[] = {
    {0, "motor overtemperature"}, {1, "driver chip fault"}, {2, "undervoltage"}, {3, "overvoltage"},
    {4, "B-phase overcurrent"}, {5, "C-phase overcurrent"}, {7, "encoder not calibrated"},
    {8, "hardware ID fault"}, {9, "position init fault"}, {14, "stall overload"}, {16, "A-phase overcurrent"}};
  std::string s;
  for (const auto & b : kBits) {
    if (faults & (1u << b.bit)) {
      if (!s.empty()) {s += ", ";}
      s += b.text;
    }
  }
  return s.empty() ? "unknown fault bits" : s;
}

CanFrame make_active_report(uint8_t host_id, uint8_t motor_id, bool enable)
{
  CanFrame f;
  f.id = make_id(CommType::ActiveReport, host_id, motor_id);
  f.data = {0x01, 0x02, 0x03, 0x04, 0x05, 0x06, static_cast<uint8_t>(enable ? 0x01 : 0x00), 0x00};
  return f;
}

}  // namespace read_acuator
