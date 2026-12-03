/*
 * slcan (Lawicel ASCII) protocol: parsing the commands that come from the PC and formatting received CAN frames.
 * Pure C, no HAL - also built and tested on the PC (test/test_slcan.c).
 *
 * Supported commands (each ends with '\r'):
 *   O        open the CAN channel             C        close it
 *   Sn       bitrate n = 0..8: 10k 20k 50k 100k 125k 250k 500k 800k 1M   (only while closed)
 *   tiiildd..   send standard frame (iii = 11-bit id hex, l = length 0..8, dd = data bytes hex)
 *   Tiiiiiiiildd..  send extended frame (8 hex digits, 29-bit id)
 *   riiil / Riiiiiiiil   send remote (RTR) frame
 *   V / v    version     N  serial number     F  status flags     Zn timestamps (accepted, ignored)
 * Answers: '\r' = OK, '\a' (BEL) = error; after a successful t/T also "z\r" / "Z\r".
 * Received frames go to the PC as "Tiiiiiiiildd..\r" (extended) or "tiiildd..\r" (standard).
 */
#ifndef SLCAN_H
#define SLCAN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct
{
  uint32_t id;     /* 11 or 29 bit */
  uint8_t ext;     /* 1 = extended (29-bit) id */
  uint8_t rtr;     /* 1 = remote frame */
  uint8_t dlc;     /* 0..8 */
  uint8_t data[8];
} slcan_frame_t;

typedef enum
{
  SLCAN_CMD_OPEN,
  SLCAN_CMD_CLOSE,
  SLCAN_CMD_BITRATE,
  SLCAN_CMD_TX,
  SLCAN_CMD_VERSION,
  SLCAN_CMD_SERIAL,
  SLCAN_CMD_STATUS,
  SLCAN_CMD_IGNORED   /* known but nothing to do (Z timestamps, empty line) -> answer OK */
} slcan_cmd_type_t;

typedef struct
{
  slcan_cmd_type_t type;
  uint8_t bitrate_code;  /* SLCAN_CMD_BITRATE: 0..8 */
  slcan_frame_t frame;   /* SLCAN_CMD_TX */
} slcan_cmd_t;

/* bit rate in bit/s for code 0..8, or 0 for an invalid code */
uint32_t slcan_bitrate(uint8_t code);

/* Parses one line (without the '\r'). Returns 0 and fills *cmd, or -1 for a malformed / unknown command. */
int slcan_parse_line(const char *line, size_t len, slcan_cmd_t *cmd);

/* Writes "T........ldd..\r" / "t...ldd..\r" for a received frame. Returns the number of characters written, or 0 if
 * buf is too small (needs at most 27 characters for an extended frame with 8 data bytes). */
size_t slcan_format_frame(const slcan_frame_t *f, char *buf, size_t cap);

#ifdef __cplusplus
}
#endif

#endif /* SLCAN_H */
