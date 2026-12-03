#ifndef MAIN_H
#define MAIN_H

#include "stm32l4xx_hal.h"

#ifdef __cplusplus
extern "C" {
#endif

extern CAN_HandleTypeDef hcan1;
extern UART_HandleTypeDef huart2;
extern DMA_HandleTypeDef hdma_usart2_rx;
extern DMA_HandleTypeDef hdma_usart2_tx;

void Error_Handler(void);

/* UART to the PC (ST-LINK virtual COM port). slcand on the PC must use the same: slcand -S 921600 */
#define BRIDGE_UART_BAUD 921600u

#ifdef __cplusplus
}
#endif

#endif /* MAIN_H */
