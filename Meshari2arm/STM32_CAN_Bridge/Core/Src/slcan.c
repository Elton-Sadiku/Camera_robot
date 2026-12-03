#include "slcan.h"

static const uint32_t kBitrates[9] = {10000u, 20000u, 50000u, 100000u, 125000u, 250000u, 500000u, 800000u,
                                      1000000u};

uint32_t slcan_bitrate(uint8_t code)
{
  return code < 9u ? kBitrates[code] : 0u;
}

static int hex_digit(char c)
{
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  return -1;
}

/* n hex digits -> value; -1 if a character is not hex */
static int parse_hex(const char *s, size_t n, uint32_t *out)
{
  uint32_t v = 0;
  for (size_t i = 0; i < n; ++i)
  {
    const int d = hex_digit(s[i]);
    if (d < 0) return -1;
    v = (v << 4) | (uint32_t)d;
  }
  *out = v;
  return 0;
}

static int parse_frame(const char *line, size_t len, int ext, int rtr, slcan_frame_t *f)
{
  const size_t id_len = ext ? 8u : 3u;
  uint32_t v;
  if (len < 1u + id_len + 1u) return -1;
  if (parse_hex(line + 1, id_len, &v) != 0) return -1;
  if ((ext && v > 0x1FFFFFFFu) || (!ext && v > 0x7FFu)) return -1;
  f->id = v;
  f->ext = (uint8_t)ext;
  f->rtr = (uint8_t)rtr;
  const int dlc = hex_digit(line[1 + id_len]);
  if (dlc < 0 || dlc > 8) return -1;
  f->dlc = (uint8_t)dlc;
  const size_t data_at = 1u + id_len + 1u;
  if (rtr)
  {
    return len == data_at ? 0 : -1;
  }
  if (len != data_at + 2u * (size_t)dlc) return -1;
  for (int i = 0; i < dlc; ++i)
  {
    if (parse_hex(line + data_at + 2 * i, 2, &v) != 0) return -1;
    f->data[i] = (uint8_t)v;
  }
  for (int i = dlc; i < 8; ++i) f->data[i] = 0;
  return 0;
}

int slcan_parse_line(const char *line, size_t len, slcan_cmd_t *cmd)
{
  if (len == 0u)
  {
    cmd->type = SLCAN_CMD_IGNORED;
    return 0;
  }
  switch (line[0])
  {
    case 'O': cmd->type = SLCAN_CMD_OPEN; return len == 1u ? 0 : -1;
    case 'C': cmd->type = SLCAN_CMD_CLOSE; return len == 1u ? 0 : -1;
    case 'S':
    {
      if (len != 2u) return -1;
      const int c = hex_digit(line[1]);
      if (c < 0 || c > 8) return -1;
      cmd->type = SLCAN_CMD_BITRATE;
      cmd->bitrate_code = (uint8_t)c;
      return 0;
    }
    case 't': cmd->type = SLCAN_CMD_TX; return parse_frame(line, len, 0, 0, &cmd->frame);
    case 'T': cmd->type = SLCAN_CMD_TX; return parse_frame(line, len, 1, 0, &cmd->frame);
    case 'r': cmd->type = SLCAN_CMD_TX; return parse_frame(line, len, 0, 1, &cmd->frame);
    case 'R': cmd->type = SLCAN_CMD_TX; return parse_frame(line, len, 1, 1, &cmd->frame);
    case 'V':
    case 'v': cmd->type = SLCAN_CMD_VERSION; return 0;
    case 'N': cmd->type = SLCAN_CMD_SERIAL; return 0;
    case 'F': cmd->type = SLCAN_CMD_STATUS; return 0;
    case 'Z':
    case 'M':
    case 'm':
    case 'X':
    case 'W': cmd->type = SLCAN_CMD_IGNORED; return 0;   /* timestamps / acceptance filters / auto-poll: no-op */
    default: return -1;
  }
}

static const char kHex[] = "0123456789ABCDEF";

size_t slcan_format_frame(const slcan_frame_t *f, char *buf, size_t cap)
{
  const size_t id_len = f->ext ? 8u : 3u;
  const uint8_t dlc = f->dlc > 8u ? 8u : f->dlc;
  const size_t need = 1u + id_len + 1u + (f->rtr ? 0u : 2u * dlc) + 1u;
  if (cap < need) return 0;
  size_t n = 0;
  buf[n++] = f->rtr ? (f->ext ? 'R' : 'r') : (f->ext ? 'T' : 't');
  for (size_t i = 0; i < id_len; ++i)
  {
    buf[n++] = kHex[(f->id >> (4u * (id_len - 1u - i))) & 0xFu];
  }
  buf[n++] = kHex[dlc];
  if (!f->rtr)
  {
    for (uint8_t i = 0; i < dlc; ++i)
    {
      buf[n++] = kHex[f->data[i] >> 4];
      buf[n++] = kHex[f->data[i] & 0xFu];
    }
  }
  buf[n++] = '\r';
  return n;
}
