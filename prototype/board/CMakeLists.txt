idf_component_register(
    SRCS main.cc main_functions.cc constants.cc output_handler.cc model.cc
    PRIV_REQUIRES spi_flash esp_timer esp_driver_uart esp_driver_tsens
    INCLUDE_DIRS "")
