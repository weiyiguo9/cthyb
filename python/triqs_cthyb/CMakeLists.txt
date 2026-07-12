# Configure a complete build-tree package under the selected install name.
set(CTHYB_PYTHON_BUILD_DIR "${PROJECT_BINARY_DIR}/python/${CTHYB_INSTALL_NAME}")
file(MAKE_DIRECTORY "${CTHYB_PYTHON_BUILD_DIR}")
configure_file(version.py.in "${CTHYB_PYTHON_BUILD_DIR}/version.py" @ONLY)

# All Python files. Copy them in the build dir to have a complete package for the tests.
file(GLOB_RECURSE python_sources RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} *.py)
foreach(file ${python_sources})
  get_filename_component(destination_dir "${CTHYB_PYTHON_BUILD_DIR}/${file}" DIRECTORY)
  file(MAKE_DIRECTORY "${destination_dir}")
  configure_file(${file} "${CTHYB_PYTHON_BUILD_DIR}/${file}" COPYONLY)
endforeach()

# Keep the existing source-tree tests working with their historical import
# name.  This alias exists only in the build tree and is never installed.
if(NOT CTHYB_INSTALL_NAME STREQUAL PROJECT_NAME)
  file(MAKE_DIRECTORY "${PROJECT_BINARY_DIR}/python/${PROJECT_NAME}")
  configure_file(build_alias.py.in "${PROJECT_BINARY_DIR}/python/${PROJECT_NAME}/__init__.py" @ONLY)
endif()

# Install python files to proper location
set(PYTHON_LIB_DEST ${TRIQS_PYTHON_LIB_DEST_ROOT}/${CTHYB_INSTALL_NAME})
install(FILES "${CTHYB_PYTHON_BUILD_DIR}/version.py" DESTINATION ${PYTHON_LIB_DEST})
install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/" DESTINATION ${PYTHON_LIB_DEST} FILES_MATCHING PATTERN "*.py")

# Build bindings from a configured source copy.  This lets clair-c2py read a
# package-specific TOML file without modifying the source tree, and also makes
# the checked-in wrappers usable for either supported installation name.
set(CTHYB_BINDINGS_SOURCE_DIR "${CMAKE_CURRENT_BINARY_DIR}/bindings")
file(MAKE_DIRECTORY "${CTHYB_BINDINGS_SOURCE_DIR}")
foreach(file configuration.cpp solver_core.cpp)
  configure_file("${file}" "${CTHYB_BINDINGS_SOURCE_DIR}/${file}" COPYONLY)
endforeach()
foreach(file configuration.wrap.cxx configuration.wrap.hxx solver_core.wrap.cxx solver_core.wrap.hxx)
  file(READ "${CMAKE_CURRENT_SOURCE_DIR}/${file}" wrapper_source)
  string(REPLACE "triqs_cthyb." "${CTHYB_INSTALL_NAME}." wrapper_source "${wrapper_source}")
  file(WRITE "${CTHYB_BINDINGS_SOURCE_DIR}/${file}" "${wrapper_source}")
endforeach()
configure_file(configuration.toml.in "${CTHYB_BINDINGS_SOURCE_DIR}/configuration.toml" @ONLY)
configure_file(solver_core.toml.in "${CTHYB_BINDINGS_SOURCE_DIR}/solver_core.toml" @ONLY)
configure_file(bindings.CMakeLists.txt.in "${CTHYB_BINDINGS_SOURCE_DIR}/CMakeLists.txt" @ONLY)
add_subdirectory("${CTHYB_BINDINGS_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/bindings-build")

install(TARGETS configuration solver_core DESTINATION ${PYTHON_LIB_DEST})
