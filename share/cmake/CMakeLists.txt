configure_file(${PROJECT_NAME}-config.cmake.in ${CTHYB_INSTALL_NAME}-config.cmake @ONLY)
configure_file(${PROJECT_NAME}-config-version.cmake.in ${CTHYB_INSTALL_NAME}-config-version.cmake @ONLY)
install(
  FILES
    ${CMAKE_CURRENT_BINARY_DIR}/${CTHYB_INSTALL_NAME}-config.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/${CTHYB_INSTALL_NAME}-config-version.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/${CTHYB_INSTALL_NAME}
)

install(
  EXPORT ${CTHYB_EXPORT_SET}
  NAMESPACE ${CTHYB_INSTALL_NAME}::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/${CTHYB_INSTALL_NAME}
)
