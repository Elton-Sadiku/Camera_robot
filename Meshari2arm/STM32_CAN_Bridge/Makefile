# NUCLEO-L432KC CAN bridge - command-line build (no STM32CubeIDE needed).
#   make                      -> build/can_bridge.elf / .bin / .hex
#   make flash                -> flash with st-flash (or use STM32CubeProgrammer / drag the .bin onto the NODE_L432KC drive)
#   make TOOLCHAIN=/path/to/arm-gnu-toolchain/bin/   if arm-none-eabi-gcc is not on PATH
TARGET  := can_bridge
BUILD   := build
TOOLCHAIN ?=
CC      := $(TOOLCHAIN)arm-none-eabi-gcc
OBJCOPY := $(TOOLCHAIN)arm-none-eabi-objcopy
SIZE    := $(TOOLCHAIN)arm-none-eabi-size

HAL := Drivers/stm32l4xx_hal_driver
DEV := Drivers/cmsis_device_l4
CORE := Drivers/cmsis_core/CMSIS/Core

SRCS := Core/Src/main.c Core/Src/can_bridge.c Core/Src/slcan.c Core/Src/stm32l4xx_it.c \
        Core/Src/stm32l4xx_hal_msp.c Core/Src/system_stm32l4xx.c \
        $(addprefix $(HAL)/Src/stm32l4xx_hal, .c _can.c _cortex.c _dma.c _dma_ex.c _exti.c _flash.c _flash_ex.c \
          _gpio.c _pwr.c _pwr_ex.c _rcc.c _rcc_ex.c _uart.c _uart_ex.c)
ASM  := Startup/startup_stm32l432xx.s

MCU  := -mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard
DEFS := -DSTM32L432xx -DUSE_HAL_DRIVER
INCS := -ICore/Inc -I$(HAL)/Inc -I$(DEV)/Include -I$(CORE)/Include
CFLAGS := $(MCU) $(DEFS) $(INCS) -std=gnu11 -O2 -g3 -Wall -Wextra -ffunction-sections -fdata-sections
LDFLAGS := $(MCU) -TSTM32L432KCUX_FLASH.ld -Wl,--gc-sections -Wl,-Map=$(BUILD)/$(TARGET).map \
           --specs=nano.specs --specs=nosys.specs -Wl,--print-memory-usage

OBJS := $(addprefix $(BUILD)/,$(SRCS:.c=.o) $(ASM:.s=.o))

all: $(BUILD)/$(TARGET).elf $(BUILD)/$(TARGET).bin $(BUILD)/$(TARGET).hex

$(BUILD)/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/%.o: %.s
	@mkdir -p $(dir $@)
	$(CC) $(MCU) -x assembler-with-cpp -c $< -o $@

$(BUILD)/$(TARGET).elf: $(OBJS) STM32L432KCUX_FLASH.ld
	$(CC) $(OBJS) $(LDFLAGS) -o $@
	$(SIZE) $@

$(BUILD)/$(TARGET).bin: $(BUILD)/$(TARGET).elf
	$(OBJCOPY) -O binary $< $@

$(BUILD)/$(TARGET).hex: $(BUILD)/$(TARGET).elf
	$(OBJCOPY) -O ihex $< $@

flash: $(BUILD)/$(TARGET).bin
	st-flash --reset write $< 0x08000000

clean:
	rm -rf $(BUILD)

.PHONY: all flash clean
