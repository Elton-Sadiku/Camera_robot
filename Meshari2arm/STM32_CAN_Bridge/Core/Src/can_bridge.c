#include "can_bridge.h"

#include <string.h>

#include "slcan.h"

/* ------------------------------------------------------------------ buffers ------------------------------------- */
#define UART_RX_DMA_SIZE 512u     /* circular DMA from the PC */
#define UART_TX_RING_SIZE 4096u   /* text to the PC (power of two) */
#define CAN_RX_RING_SIZE 128u     /* frames from the bus, filled in the CAN interrupt (power of two) */
#define CAN_TX_QUEUE_SIZE 32u     /* frames from the PC waiting for a free mailbox (power of two) */
#define LINE_MAX 40u

static CAN_HandleTypeDef *s_can;
static UART_HandleTypeDef *s_uart;

static uint8_t s_rx_dma[UART_RX_DMA_SIZE];
static size_t s_rx_pos;
static char s_line[LINE_MAX];
static size_t s_line_len;
static uint8_t s_line_overflow;

static uint8_t s_tx_ring[UART_TX_RING_SIZE];
static volatile uint32_t s_tx_head;          /* written by the main loop */
static volatile uint32_t s_tx_tail;          /* advanced when a DMA transfer is done */
static volatile uint32_t s_tx_inflight;      /* bytes of the running DMA transfer */
static volatile uint8_t s_tx_busy;

static slcan_frame_t s_can_rx[CAN_RX_RING_SIZE];
static volatile uint32_t s_can_rx_head;      /* written in the CAN interrupt */
static volatile uint32_t s_can_rx_tail;
static slcan_frame_t s_can_tx[CAN_TX_QUEUE_SIZE];
static uint32_t s_can_tx_head, s_can_tx_tail;

static uint8_t s_open;
static uint8_t s_bitrate_code = CAN_BRIDGE_DEFAULT_BITRATE_CODE;
static volatile uint8_t s_flags;             /* slcan 'F' status bits */
#define FLAG_RX_FULL 0x01u
#define FLAG_TX_FULL 0x02u
#define FLAG_ERR_WARNING 0x04u
#define FLAG_DATA_OVERRUN 0x08u
#define FLAG_ERR_PASSIVE 0x20u
#define FLAG_BUS_ERROR 0x80u

/* ------------------------------------------------------------------ UART TX ------------------------------------- */
static void uart_kick(void)
{
  /* start the next DMA transfer if none is running (called from the main loop and the TX-complete interrupt) */
  if (s_tx_busy) return;
  const uint32_t head = s_tx_head, tail = s_tx_tail;
  if (head == tail) return;
  const uint32_t start = tail & (UART_TX_RING_SIZE - 1u);
  uint32_t n = head - tail;
  if (start + n > UART_TX_RING_SIZE) n = UART_TX_RING_SIZE - start;   /* up to the end of the ring */
  s_tx_inflight = n;
  s_tx_busy = 1u;
  if (HAL_UART_Transmit_DMA(s_uart, &s_tx_ring[start], (uint16_t)n) != HAL_OK)
  {
    s_tx_busy = 0u;
    s_tx_inflight = 0u;
  }
}

static int uart_write(const char *s, size_t n)
{
  if (UART_TX_RING_SIZE - (s_tx_head - s_tx_tail) < n)
  {
    s_flags |= FLAG_RX_FULL;   /* the PC link cannot keep up: this line is dropped */
    return -1;
  }
  for (size_t i = 0; i < n; ++i) s_tx_ring[(s_tx_head + i) & (UART_TX_RING_SIZE - 1u)] = (uint8_t)s[i];
  s_tx_head += n;
  __disable_irq();
  uart_kick();
  __enable_irq();
  return 0;
}

void HAL_UART_TxCpltCallback(UART_HandleTypeDef *huart)
{
  if (huart != s_uart) return;
  s_tx_tail += s_tx_inflight;
  s_tx_inflight = 0u;
  s_tx_busy = 0u;
  uart_kick();
}

void HAL_UART_ErrorCallback(UART_HandleTypeDef *huart)
{
  if (huart != s_uart) return;
  /* overrun / noise / framing: clear and restart reception; a running transmission is restarted from its start */
  __HAL_UART_CLEAR_FLAG(huart, UART_CLEAR_OREF | UART_CLEAR_NEF | UART_CLEAR_FEF | UART_CLEAR_PEF);
  if (huart->RxState == HAL_UART_STATE_READY)
  {
    HAL_UART_Receive_DMA(huart, s_rx_dma, UART_RX_DMA_SIZE);
    s_rx_pos = 0u;
  }
  if (huart->gState == HAL_UART_STATE_READY)
  {
    s_tx_busy = 0u;
    s_tx_inflight = 0u;
    uart_kick();
  }
}

/* ------------------------------------------------------------------ CAN ----------------------------------------- */
static int can_configure(uint8_t code)
{
  /* bit timing from the APB1 clock: 16 time quanta (sample point 87.5 %), or 10 (90 %) when 16 does not divide */
  const uint32_t pclk = HAL_RCC_GetPCLK1Freq();
  const uint32_t rate = slcan_bitrate(code);
  if (rate == 0u) return -1;
  uint32_t tq, bs1, bs2;
  if (pclk % (rate * 16u) == 0u)
  {
    tq = 16u; bs1 = CAN_BS1_13TQ; bs2 = CAN_BS2_2TQ;
  }
  else if (pclk % (rate * 10u) == 0u)
  {
    tq = 10u; bs1 = CAN_BS1_8TQ; bs2 = CAN_BS2_1TQ;
  }
  else
  {
    return -1;
  }
  const uint32_t prescaler = pclk / (rate * tq);
  if (prescaler < 1u || prescaler > 1024u) return -1;

  HAL_CAN_DeInit(s_can);
  s_can->Init.Prescaler = prescaler;
  s_can->Init.Mode = CAN_MODE_NORMAL;
  s_can->Init.SyncJumpWidth = CAN_SJW_1TQ;
  s_can->Init.TimeSeg1 = bs1;
  s_can->Init.TimeSeg2 = bs2;
  s_can->Init.TimeTriggeredMode = DISABLE;
  s_can->Init.AutoBusOff = ENABLE;           /* recover from bus-off by itself */
  s_can->Init.AutoWakeUp = DISABLE;
  s_can->Init.AutoRetransmission = ENABLE;
  s_can->Init.ReceiveFifoLocked = DISABLE;   /* on overflow keep the newest frames */
  s_can->Init.TransmitFifoPriority = ENABLE; /* send in the order the PC wrote */
  if (HAL_CAN_Init(s_can) != HAL_OK) return -1;

  CAN_FilterTypeDef f = {0};                 /* accept every frame into FIFO0 */
  f.FilterBank = 0;
  f.FilterMode = CAN_FILTERMODE_IDMASK;
  f.FilterScale = CAN_FILTERSCALE_32BIT;
  f.FilterIdHigh = 0;
  f.FilterIdLow = 0;
  f.FilterMaskIdHigh = 0;
  f.FilterMaskIdLow = 0;
  f.FilterFIFOAssignment = CAN_RX_FIFO0;
  f.FilterActivation = ENABLE;
  if (HAL_CAN_ConfigFilter(s_can, &f) != HAL_OK) return -1;
  s_bitrate_code = code;
  return 0;
}

static int can_open(void)
{
  if (s_open) return 0;
  if (HAL_CAN_Start(s_can) != HAL_OK) return -1;
  if (HAL_CAN_ActivateNotification(s_can, CAN_IT_RX_FIFO0_MSG_PENDING | CAN_IT_RX_FIFO0_OVERRUN |
                                    CAN_IT_ERROR_WARNING | CAN_IT_ERROR_PASSIVE | CAN_IT_BUSOFF |
                                    CAN_IT_LAST_ERROR_CODE | CAN_IT_ERROR) != HAL_OK)
  {
    HAL_CAN_Stop(s_can);
    return -1;
  }
  s_can_rx_head = s_can_rx_tail = 0u;
  s_can_tx_head = s_can_tx_tail = 0u;
  s_flags = 0u;
  s_open = 1u;
  return 0;
}

static void can_close(void)
{
  if (!s_open) return;
  HAL_CAN_DeactivateNotification(s_can, CAN_IT_RX_FIFO0_MSG_PENDING | CAN_IT_RX_FIFO0_OVERRUN |
                                 CAN_IT_ERROR_WARNING | CAN_IT_ERROR_PASSIVE | CAN_IT_BUSOFF |
                                 CAN_IT_LAST_ERROR_CODE | CAN_IT_ERROR);
  HAL_CAN_Stop(s_can);
  s_open = 0u;
}

void HAL_CAN_RxFifo0MsgPendingCallback(CAN_HandleTypeDef *hcan)
{
  if (hcan != s_can) return;
  CAN_RxHeaderTypeDef h;
  uint8_t d[8];
  while (HAL_CAN_GetRxFifoFillLevel(hcan, CAN_RX_FIFO0) > 0u)
  {
    if (HAL_CAN_GetRxMessage(hcan, CAN_RX_FIFO0, &h, d) != HAL_OK) break;
    if (s_can_rx_head - s_can_rx_tail >= CAN_RX_RING_SIZE)
    {
      s_flags |= FLAG_RX_FULL;   /* main loop too slow: drop */
      continue;
    }
    slcan_frame_t *f = &s_can_rx[s_can_rx_head & (CAN_RX_RING_SIZE - 1u)];
    f->ext = (h.IDE == CAN_ID_EXT) ? 1u : 0u;
    f->id = f->ext ? h.ExtId : h.StdId;
    f->rtr = (h.RTR == CAN_RTR_REMOTE) ? 1u : 0u;
    f->dlc = (uint8_t)(h.DLC > 8u ? 8u : h.DLC);
    memcpy(f->data, d, 8);
    s_can_rx_head++;
  }
}

void HAL_CAN_RxFifo0FullCallback(CAN_HandleTypeDef *hcan)
{
  (void)hcan;
}

void HAL_CAN_ErrorCallback(CAN_HandleTypeDef *hcan)
{
  if (hcan != s_can) return;
  const uint32_t e = HAL_CAN_GetError(hcan);
  if (e & HAL_CAN_ERROR_EWG) s_flags |= FLAG_ERR_WARNING;
  if (e & HAL_CAN_ERROR_EPV) s_flags |= FLAG_ERR_PASSIVE;
  if (e & HAL_CAN_ERROR_BOF) s_flags |= FLAG_BUS_ERROR;
  if (e & (HAL_CAN_ERROR_RX_FOV0 | HAL_CAN_ERROR_RX_FOV1)) s_flags |= FLAG_DATA_OVERRUN;
  HAL_CAN_ResetError(hcan);
}

static int can_send_now(const slcan_frame_t *f)
{
  if (HAL_CAN_GetTxMailboxesFreeLevel(s_can) == 0u) return -1;
  CAN_TxHeaderTypeDef h = {0};
  h.IDE = f->ext ? CAN_ID_EXT : CAN_ID_STD;
  h.ExtId = f->ext ? f->id : 0u;
  h.StdId = f->ext ? 0u : f->id;
  h.RTR = f->rtr ? CAN_RTR_REMOTE : CAN_RTR_DATA;
  h.DLC = f->dlc;
  h.TransmitGlobalTime = DISABLE;
  uint32_t mailbox;
  return HAL_CAN_AddTxMessage(s_can, &h, (uint8_t *)f->data, &mailbox) == HAL_OK ? 0 : -1;
}

static void can_tx_flush(void)
{
  while (s_can_tx_tail != s_can_tx_head)
  {
    if (can_send_now(&s_can_tx[s_can_tx_tail & (CAN_TX_QUEUE_SIZE - 1u)]) != 0) return;   /* mailboxes full */
    s_can_tx_tail++;
  }
}

/* ------------------------------------------------------------------ commands from the PC ------------------------ */
static void reply(const char *s) { uart_write(s, strlen(s)); }

static void handle_line(const char *line, size_t len)
{
  slcan_cmd_t cmd;
  if (slcan_parse_line(line, len, &cmd) != 0)
  {
    reply("\a");
    return;
  }
  switch (cmd.type)
  {
    case SLCAN_CMD_OPEN:
      reply(can_open() == 0 ? "\r" : "\a");
      break;
    case SLCAN_CMD_CLOSE:
      can_close();
      reply("\r");
      break;
    case SLCAN_CMD_BITRATE:
      if (s_open) { reply("\a"); break; }   /* only while closed */
      reply(can_configure(cmd.bitrate_code) == 0 ? "\r" : "\a");
      break;
    case SLCAN_CMD_TX:
      if (!s_open) { reply("\a"); break; }
      if (s_can_tx_head - s_can_tx_tail >= CAN_TX_QUEUE_SIZE)
      {
        s_flags |= FLAG_TX_FULL;
        reply("\a");
        break;
      }
      s_can_tx[s_can_tx_head & (CAN_TX_QUEUE_SIZE - 1u)] = cmd.frame;
      s_can_tx_head++;
      can_tx_flush();
      reply(cmd.frame.ext ? "Z\r" : "z\r");
      break;
    case SLCAN_CMD_VERSION: reply("V1010\r"); break;
    case SLCAN_CMD_SERIAL: reply("NMSH1\r"); break;
    case SLCAN_CMD_STATUS:
    {
      static const char hex[] = "0123456789ABCDEF";
      char s[5] = {'F', hex[(s_flags >> 4) & 0xFu], hex[s_flags & 0xFu], '\r', 0};
      s_flags = 0u;
      reply(s);
      break;
    }
    case SLCAN_CMD_IGNORED:
    default: reply("\r"); break;
  }
}

static void uart_rx_poll(void)
{
  const size_t pos = UART_RX_DMA_SIZE - __HAL_DMA_GET_COUNTER(s_uart->hdmarx);
  while (s_rx_pos != pos)
  {
    const char c = (char)s_rx_dma[s_rx_pos];
    s_rx_pos = (s_rx_pos + 1u) % UART_RX_DMA_SIZE;
    if (c == '\r' || c == '\n')
    {
      if (s_line_overflow) reply("\a");
      else if (s_line_len > 0u || c == '\r') handle_line(s_line, s_line_len);
      s_line_len = 0u;
      s_line_overflow = 0u;
    }
    else if (s_line_len < LINE_MAX)
    {
      s_line[s_line_len++] = c;
    }
    else
    {
      s_line_overflow = 1u;
    }
  }
}

/* ------------------------------------------------------------------ public -------------------------------------- */
void can_bridge_init(CAN_HandleTypeDef *hcan, UART_HandleTypeDef *huart)
{
  s_can = hcan;
  s_uart = huart;
  can_configure(s_bitrate_code);
  HAL_UART_Receive_DMA(s_uart, s_rx_dma, UART_RX_DMA_SIZE);   /* DMA in circular mode (set in CubeMX) */
  s_rx_pos = 0u;
#if CAN_BRIDGE_AUTO_OPEN
  can_open();
#endif
}

void can_bridge_poll(void)
{
  static uint32_t frames;
  uart_rx_poll();
  can_tx_flush();
  char buf[32];
  while (s_can_rx_tail != s_can_rx_head)   /* received CAN frames -> text to the PC */
  {
    const size_t n = slcan_format_frame(&s_can_rx[s_can_rx_tail & (CAN_RX_RING_SIZE - 1u)], buf, sizeof(buf));
    if (n == 0u || uart_write(buf, n) != 0) { s_can_rx_tail++; continue; }   /* dropped (counted in flags) */
    s_can_rx_tail++;
#ifdef CAN_BRIDGE_LED_PORT
    if ((++frames & 0x3Fu) == 0u) HAL_GPIO_TogglePin(CAN_BRIDGE_LED_PORT, CAN_BRIDGE_LED_PIN);
#endif
  }
}
