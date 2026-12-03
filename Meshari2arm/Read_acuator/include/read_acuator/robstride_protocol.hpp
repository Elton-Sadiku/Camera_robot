// RobStride private CAN protocol (CAN 2.0, 1 Mbit/s, 29-bit extended frames) - only what is needed to READ the
// motors: feedback frames, parameter reads, fault reports, and switching the motor's active reporting on / off.
//
// 29-bit ID:  bits 28..24 communication type | bits 23..8 "data area 2" | bits 7..0 destination address
// Source: RobStride RS02 / RS03 user manuals, chapter "Driver protocol and instructions" (communication types 2, 17,
// 21, 24 and the read-parameter example).
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>

namespace read_acuator
{

enum class CommType : uint8_t
{
  GetDeviceId = 0x00,
  MotionControl = 0x01,
  Feedback = 0x02,
  Enable = 0x03,
  Stop = 0x04,
  SetZero = 0x06,
  SetCanId = 0x07,
  ParamRead = 0x11,      // 17
  ParamWrite = 0x12,     // 18
  FaultReport = 0x15,    // 21
  SaveParams = 0x16,     // 22
  SetBaudRate = 0x17,    // 23
  ActiveReport = 0x18,   // 24
  SetProtocol = 0x19,    // 25
};

// The 16-bit fields of a feedback frame map 0..65535 onto [-max, +max]; the ranges differ per motor model.
struct ModelLimits
{
  double p_max;   // rad   (angle in feedback: -4 pi .. 4 pi for all models)
  double v_max;   // rad/s
  double t_max;   // N m
  double kp_max;  // N m / rad (MIT gains; not needed for reading, kept for the later controller)
  double kd_max;  // N m s / rad
};

// "RS00", "RS02", "RS03" (case-insensitive). RS02 / RS03 from their user manuals; RS00 from its specification
// (315 rpm = 33 rad/s, 14 N m peak) - check against the RS00 manual.
std::optional<ModelLimits> limits_for_model(const std::string & model);

struct CanFrame
{
  uint32_t id{0};               // 29-bit identifier (without flags)
  uint8_t len{8};
  std::array<uint8_t, 8> data{};
};

inline uint32_t make_id(CommType type, uint16_t data_area2, uint8_t destination)
{
  return (static_cast<uint32_t>(type) << 24) | (static_cast<uint32_t>(data_area2) << 8) | destination;
}
inline uint8_t id_type(uint32_t id) { return static_cast<uint8_t>((id >> 24) & 0x1F); }
inline uint16_t id_data_area2(uint32_t id) { return static_cast<uint16_t>((id >> 8) & 0xFFFF); }
inline uint8_t id_low_byte(uint32_t id) { return static_cast<uint8_t>(id & 0xFF); }

// 0..65535 -> [lo, hi] (the manual's "[0~65535] corresponds to (lo~hi)")
double uint16_to_value(uint16_t x, double lo, double hi);

// ---- feedback (communication type 2): sent in reply to every command, and periodically with active reporting on
//   ID bits 15..8 = CAN ID of the motor, bits 21..16 = fault bits, bits 23..22 = mode, bits 7..0 = host CAN ID
//   data (high byte first): angle, angular velocity, torque (0..65535 over the model's range), temperature x 10
enum FeedbackFault : uint8_t
{
  kUndervoltage = 1u << 0,      // bit 16
  kOvercurrent = 1u << 1,       // bit 17 (three-phase overcurrent)
  kOvertemperature = 1u << 2,   // bit 18
  kEncoderFault = 1u << 3,      // bit 19 (magnetic encoder)
  kStallOverload = 1u << 4,     // bit 20 ("gridlock" / stall overload)
  kUncalibrated = 1u << 5,      // bit 21
};

enum class MotorMode : uint8_t { Reset = 0, Calibration = 1, Run = 2, Unknown = 3 };

struct Feedback
{
  uint8_t motor_id{0};
  uint8_t host_id{0};
  uint8_t faults{0};            // FeedbackFault bits
  MotorMode mode{MotorMode::Unknown};
  double position{0.0};         // rad
  double velocity{0.0};         // rad/s
  double torque{0.0};           // N m
  double temperature{0.0};      // deg C
};

bool is_feedback(const CanFrame & f);
uint8_t feedback_motor_id(const CanFrame & f);
std::optional<Feedback> decode_feedback(const CanFrame & f, const ModelLimits & lim);
std::string fault_text(uint8_t faults);
const char * mode_text(MotorMode m);

// ---- single parameter read (communication type 17)
//   request: ID data area 2 bits 15..8 = host CAN ID; data[0..1] = index (low byte first)
//   reply:   ID bits 15..8 = motor CAN ID, bits 23..16 = 0 ok / 1 failed; data[0..1] index, data[4..7] value
//            (low byte first; float = IEEE-754 single precision)
namespace param
{
constexpr uint16_t kRunMode = 0x7005;    // uint8
constexpr uint16_t kMechPos = 0x7019;    // float, rad (load side)
constexpr uint16_t kIqFilt = 0x701A;     // float, A
constexpr uint16_t kMechVel = 0x701B;    // float, rad/s
constexpr uint16_t kVbus = 0x701C;       // float, V
constexpr uint16_t kEpscanTime = 0x7026; // uint16, active-report interval: 1 = 10 ms, +1 = +5 ms
}  // namespace param

struct ParamReply
{
  uint8_t motor_id{0};
  uint16_t index{0};
  bool ok{false};
  std::array<uint8_t, 4> raw{};
  float as_float() const;
  uint32_t as_uint() const;
};

CanFrame make_param_read(uint8_t host_id, uint8_t motor_id, uint16_t index);
std::optional<ParamReply> decode_param_reply(const CanFrame & f);

// ---- fault report (communication type 21): ID bits 15..8 = motor CAN ID; data[0..3] faults, data[4..7] warnings
//   (byte order is not stated in the manual; read low byte first like the parameter values)
struct FaultReport
{
  uint8_t motor_id{0};
  uint32_t faults{0};
  uint32_t warnings{0};
};
std::optional<FaultReport> decode_fault_report(const CanFrame & f);
std::string fault_report_text(uint32_t faults);

// ---- active reporting (communication type 24): data 01 02 03 04 05 06 F_CMD; F_CMD 1 = on, 0 = off (default).
//   With it on, the motor sends a type-2 feedback frame every 10 ms (interval: parameter EPScan_time).
CanFrame make_active_report(uint8_t host_id, uint8_t motor_id, bool enable);

}  // namespace read_acuator
