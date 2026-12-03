# STM32_CAN_Bridge - NUCLEO-L432KC as the PC's CAN interface

The NUCLEO-L432KC sits between the PC and the RobStride CAN bus. It speaks **slcan** (Lawicel ASCII) on its USB
port, so Linux turns it into an ordinary SocketCAN interface `can0` - the ROS 2 node `read_acuator`, `candump`,
`cansend` all work on it unchanged.

```
PC (ROS 2: read_acuator)  --USB-->  ST-LINK virtual COM (USART2, 921600 baud)  -->  STM32L432KC  --CAN1-->  transceiver  -->  RobStride motors
```

## Files
| file | |
|---|---|
| `Core/Src/slcan.c`, `Core/Inc/slcan.h` | slcan protocol: parse the PC's commands, format received frames (pure C, tested on the PC) |
| `Core/Src/can_bridge.c`, `Core/Inc/can_bridge.h` | the bridge: CAN1 interrupt -> ring -> UART DMA; UART circular DMA -> commands -> CAN mailboxes |
| `Core/Src/main.c`, `stm32l4xx_hal_msp.c`, `stm32l4xx_it.c`, `Core/Inc/main.h`, `stm32l4xx_hal_conf.h` | the board set-up (clock 80 MHz from MSI locked to the 32.768 kHz crystal, CAN1, USART2 + DMA, LED), as CubeMX would generate it |
| `Core/Src/system_stm32l4xx.c`, `Startup/startup_stm32l432xx.s`, `STM32L432KCUX_FLASH.ld` | start-up and memory map |
| `Drivers/` | the parts of ST's official STM32L4 HAL, CMSIS device and CMSIS core this firmware uses (github.com/STMicroelectronics) |
| `Makefile` | command-line build |
| `build/can_bridge.bin` / `.hex` / `.elf` | the built firmware, ready to flash |

## Build and flash (no CubeIDE needed)
```bash
# toolchain: sudo apt install gcc-arm-none-eabi   (or the ARM GNU toolchain from developer.arm.com)
make                      # -> build/can_bridge.bin / .hex / .elf   (FLASH 15.5 KB of 256 KB, RAM 10 KB of 64 KB)
```
Flash it - any of:
* copy `build/can_bridge.bin` onto the **NODE_L432KC** USB drive the Nucleo shows on the PC (drag and drop), or
* `make flash` (needs `sudo apt install stlink-tools`), or
* STM32CubeProgrammer: open `build/can_bridge.hex`, Download.

Checked here: builds with arm-none-eabi-gcc 13.3 and ST's HAL with no warnings in this code; the vector table points
CAN1_RX0, CAN1_SCE, USART2 and DMA1 channel 6 / 7 to these handlers. Not yet run on the board.

## Hardware
* The NUCLEO-L432KC has **no CAN transceiver**: add a 3.3 V one (e.g. SN65HVD230 / TJA1051T-3 / MCP2562 with
  VIO = 3.3 V).
  * `PA12` (pin D2) = CAN1_TX -> transceiver TXD
  * `PA11` (pin D10) = CAN1_RX -> transceiver RXD
  * transceiver 3.3 V + GND from the Nucleo; CANH / CANL to the motors' bus; **120 ohm at both ends of the bus**
    (motors' CAN GND to the same ground).
* USB: the Nucleo's own USB connector (ST-LINK) - it appears on the PC as `/dev/ttyACM0`. USART2 (PA2 TX / PA15 RX)
  is wired to it on the board by default.

## Or: in your own STM32CubeIDE project
Only if the bridge has to live inside another CubeIDE project: board NUCLEO-L432KC, clock 80 MHz with APB1 = 80 MHz,
CAN1 on PA11 / PA12 with the RX0 and SCE interrupts, USART2 921600 8N1 with DMA (RX circular, TX normal) and its
interrupt; copy `slcan.*` and `can_bridge.*`, then in `main.c`: `#include "can_bridge.h"`,
`can_bridge_init(&hcan1, &huart2);` after the MX_..._Init() calls and `can_bridge_poll();` in the `while (1)` loop.
(`main.c` / `stm32l4xx_hal_msp.c` here show exactly what those settings generate.)

## PC side (Ubuntu 22.04)
```bash
sudo apt install can-utils                                       # slcand, candump, cansend
sudo slcand -o -c -s8 -S 921600 /dev/ttyACM0 can0                # -s8 = 1 Mbit/s CAN, -S = UART baud
sudo ip link set can0 up
candump can0                                                     # see the motors' frames
```
or simply `Read_acuator/scripts/start_can_bridge.sh`. Then `ros2 launch read_acuator read_actuators.launch.py`.

## Load
14 motors reporting every 10 ms = 1400 frames/s. Each frame is 27 characters on the serial link (~270 bits) ->
~380 kbit/s of the 921 kbit/s link (about 40 %), and ~18 % of the 1 Mbit/s CAN bus. If frames are dropped
(`ip -details -statistics link show can0`, or the 'F' status), raise the UART to 2 000 000 baud in CubeMX and in
`slcand -S 2000000`, or make the motors report less often (RobStride parameter EPScan_time).
