This is a minimal implementation of a mini inference engine for running a language model on an esp32s3 16mb flash 8mb psram.


# ESP32-S3 LLM Inference

This repo currently generates 64 tokens at 2.4 tok/sec for a 20M param language model directly on an esp32s3 16mb flash 8mb psram using a lightweight C inference engine.

The implementation uses **4-bit quantized weights** with group-wise FP16 scales. Model weights are stored in flash and accessed through memory mapping, while PSRAM is used for runtime buffers and the KV cache. Inference runs token by token, with tokenization and text generation handled through a Python script over USB serial.

The project inspired by [esp32-ai](https://github.com/slvDev/esp32-ai/tree/main), which uses a ~28 param model of which ~556k dense transformer core participate in computation where ours is a 20M param model with a **~17.7M dense** transformer core.

**Hardware:** ESP32-S3 (N16R8).

## Usage

First, install and activate [ESP-IDF](https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/get-started/index.html). On Windows, use the ESP-IDF PowerShell terminal.

Replace `COM5` with your board's serial port.

###  Get start with just a few commands
If you just want to run the model, use the provided `build/` directory and `weights/model.bin`. No compilation is required.

**Flash the firmware**:

```bash
cd build
idf.py -p COM3 flash // or flash monitor
```

**Flash the model weights**:

```bash
python -m esptool --chip esp32s3 -p COM5 write-flash 0x210000 weights/model.bin
```

**Run inference**:

```bash
python generate.py
```

### 2. Building from source

Only the following project files are needed to build the firmware:

```text
project/
├── main/
│   ├── main.c
│   ├── llm.h
│   ├── float16_to_float32.S, dot_int8_s3.S
│   └── CMakeLists.txt
├── CMakeLists.txt
├── partitions.csv
├── export.py
└── generate.py
```

You will also need the model checkpoint to export weights, or the prebuilt `weights/model.bin`, plus the tokenizer files used by `generate.py`.

**Step 1 - Configure ESP-IDF**

From the project directory:

```bash
idf.py set-target esp32s3
idf.py menuconfig
```

Configure the following options:
```
Serial flasher config -> Flash size (2mb) -> Select 16mb
Partition Table -> Partition Table -> Select Custom partition table CSV
Component config -> ESP PSRAM -> Enable external PSRAM
Component config -> ESP PSRAM -> SPI RAM config -> Octal mode
Component config -> ESP PSRAM -> SPI RAM config -> Set RAM clock speed ->80 MHz
... -> SPI RAM config -> Set RAM clock speed ->Initialize PSRAM during startup (ignore if already enabled)
... -> SPI RAM config -> SPI RAM access mehtod -> Make RAM allocatable using malloc() (ignore if already enabled)
Component config -> ESP STDIO -> Channel for console output -> USB Serial/JITAG Controller
```
We are simply setting up the flash to 16mb, enabling Octal mode and Clock speed 80MHz for slightly better speed. The partition table (partitions.csv) to declare where our model will be found to read.

Save and exit.

**Step 2 - Export weights (already there weights/model.bin)**

```bash
python export.py
```

This generates the quantized model binary. Place it at `weights/model.bin`. If using a different model, ensure `MODEL_BYTES` in `main/main.c` matches the binary size.

**Step 3 - Build and Flash the firmware and model weights**

```bash
idf.py build
idf.py -p COM5 flash
```

```bash
python -m esptool --chip esp32s3 -p COM5 write-flash 0x210000 weights/model.bin
```
**Note:** The model partition begins at `0x210000` in the supplied partition layout. Since we left our offsets empty in partitions.csv, idf.py build defaults it to `0x210000`. You can check it with `idf.py partition-table`. If you change `partitions.csv`, update the flashing address accordingly. Close any serial monitor before running `generate.py`.

**Step 4 - Run inference**

Set the correct serial port in `generate.py`, then run:

```bash
python generate.py
```

The Python script handles tokenization, communicates with the ESP32-S3, and decodes generated tokens.

