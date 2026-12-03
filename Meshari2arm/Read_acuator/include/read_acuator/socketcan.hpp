// Minimal Linux SocketCAN raw socket (extended frames). Works with any interface Linux sees as CAN: a USB-CAN adapter
// (can0), an STM32 running as a USB-CAN bridge (slcan -> `slcand` -> can0), or a virtual vcan0 for testing.
#pragma once

#include <string>

#include "read_acuator/robstride_protocol.hpp"

namespace read_acuator
{

class SocketCan
{
public:
  SocketCan() = default;
  ~SocketCan();
  SocketCan(const SocketCan &) = delete;
  SocketCan & operator=(const SocketCan &) = delete;

  // Opens and binds the interface. On failure returns false and error() says why.
  bool open(const std::string & interface);
  void close();
  bool is_open() const {return fd_ >= 0;}
  const std::string & error() const {return error_;}

  // Waits up to timeout_ms for one frame. Returns true and fills `frame` for an extended data frame; false on timeout,
  // on other frames (standard / RTR / error frames are skipped) or on an error (then error() is set and the socket is
  // closed, so the caller can reopen it).
  bool receive(CanFrame & frame, int timeout_ms);
  bool send(const CanFrame & frame);

private:
  int fd_{-1};
  std::string error_;
};

}  // namespace read_acuator
