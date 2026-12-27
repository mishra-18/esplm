idf_component_register(
    SRCS "main.c" "dot_int8_s3.S" "float16_to_float32.S" "dot_qk.S"
    INCLUDE_DIRS "."
    PRIV_REQUIRES
        esp_partition
        esp_psram
        esp_timer
        esp_driver_usb_serial_jtag
        esp_system
        heap
        vfs
)