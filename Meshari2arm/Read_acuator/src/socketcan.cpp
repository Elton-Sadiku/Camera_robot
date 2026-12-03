#include "read_acuator/socketcan.hpp"

#include <linux/can.h>
#include <linux/can/raw.h>
#include <net/if.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>

namespace read_acuator
{

SocketCan::~SocketCan() {close();}

bool SocketCan::open(const std::string & interface)
{
  close();
  fd_ = ::socket(PF_CAN, SOCK_RAW, CAN_RAW);
  if (fd_ < 0) {
    error_ = std::string("socket(): ") + std::strerror(errno);
    return false;
  }
  struct ifreq ifr{};
  std::strncpy(ifr.ifr_name, interface.c_str(), IFNAMSIZ - 1);
  if (::ioctl(fd_, SIOCGIFINDEX, &ifr) < 0) {
    error_ = "no CAN interface '" + interface + "' (" + std::strerror(errno) + ")";
    close();
    return false;
  }
  struct sockaddr_can addr{};
  addr.can_family = AF_CAN;
  addr.can_ifindex = ifr.ifr_ifindex;
  if (::bind(fd_, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) < 0) {
    error_ = std::string("bind(): ") + std::strerror(errno);
    close();
    return false;
  }
  error_.clear();
  return true;
}

void SocketCan::close()
{
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

bool SocketCan::receive(CanFrame & frame, int timeout_ms)
{
  if (fd_ < 0) {return false;}
  struct pollfd p{fd_, POLLIN, 0};
  const int r = ::poll(&p, 1, timeout_ms);
  if (r == 0) {return false;}
  if (r < 0) {
    if (errno == EINTR) {return false;}
    error_ = std::string("poll(): ") + std::strerror(errno);
    close();
    return false;
  }
  if (p.revents & (POLLERR | POLLHUP | POLLNVAL)) {
    error_ = "CAN interface went down";
    close();
    return false;
  }
  struct can_frame cf{};
  const ssize_t n = ::read(fd_, &cf, sizeof(cf));
  if (n < 0) {
    error_ = std::string("read(): ") + std::strerror(errno);
    close();
    return false;
  }
  if (n != static_cast<ssize_t>(sizeof(cf))) {return false;}
  if (!(cf.can_id & CAN_EFF_FLAG) || (cf.can_id & (CAN_RTR_FLAG | CAN_ERR_FLAG))) {return false;}
  frame.id = cf.can_id & CAN_EFF_MASK;
  frame.len = cf.can_dlc;
  std::memcpy(frame.data.data(), cf.data, 8);
  return true;
}

bool SocketCan::send(const CanFrame & frame)
{
  if (fd_ < 0) {return false;}
  struct can_frame cf{};
  cf.can_id = (frame.id & CAN_EFF_MASK) | CAN_EFF_FLAG;
  cf.can_dlc = frame.len;
  std::memcpy(cf.data, frame.data.data(), 8);
  const ssize_t n = ::write(fd_, &cf, sizeof(cf));
  if (n != static_cast<ssize_t>(sizeof(cf))) {
    error_ = std::string("write(): ") + std::strerror(errno);
    return false;
  }
  return true;
}

}  // namespace read_acuator
