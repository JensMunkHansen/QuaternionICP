cmake_minimum_required(VERSION 3.22...3.28)

# TODO: Move MKL stuff into spsMKL.cmake

# CUDA is optional - only enable if available
option(USE_CUDA "Enable CUDA support" OFF)

if(USE_CUDA)
  project(Dependencies LANGUAGES C CXX CUDA)
else()
  project(Dependencies LANGUAGES C CXX)
endif()

# Add CMake module path for functionalities
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../CMake")

# Require MULTI_REGISTRATION_ROOT environment variable (for reference in messages)
# CMAKE_INSTALL_PREFIX should be passed from command line (e.g., by dependencies.sh)
if(DEFINED ENV{MULTI_REGISTRATION_ROOT})
  set(MULTI_REGISTRATION_ROOT "$ENV{MULTI_REGISTRATION_ROOT}")
  message(STATUS "MULTI_REGISTRATION_ROOT: ${MULTI_REGISTRATION_ROOT}")
  message(STATUS "  Install prefix: ${CMAKE_INSTALL_PREFIX}")
else()
  message(FATAL_ERROR "MULTI_REGISTRATION_ROOT environment variable not set. "
                      "Set it to the directory where dependencies should be built/installed.")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)


include(ExternalProject)
include(CMakeDependentOption)
include(spsSBOM)
include(spsCUDA)

# Control verbosity of ExternalProject builds
option(DEPS_VERBOSE "Enable verbose output for dependency builds" OFF)
if(NOT DEPS_VERBOSE)
  set(EP_LOG_LEVEL OFF)
else()
  set(EP_LOG_LEVEL ON)
endif()

# Version definitions (from versions.txt or fallback)
sps_get_version(EIGEN3_VERSION "3.4.0")
sps_get_version(ABSEIL_VERSION "20230125.3")
sps_get_version(CERES_VERSION "2.2.0")
sps_get_version(SOPHUS_VERSION "1.22.10")
sps_get_version(ARGS_VERSION "6.4.7")
sps_get_version(MINIZ_VERSION "3.0.2")
sps_get_version(TINYEXR_VERSION "v1.0.9")
sps_get_version(GRIDSEARCH_VERSION "v1.0.0")
sps_get_version(SIMDMATH_VERSION "v1.2.0")
sps_get_version(CATCH2_VERSION "3.5.2")
sps_get_version(SUITESPARSE_VERSION "7.6.0")
sps_get_version(GTSAM_VERSION "ef12d6c1b0b9f5158aee4c297f7401d4eedf7656")

# Build options
option(BUILD_CATCH2 "Build and deploy Catch2 test framework" ON)
option(BUILD_EIGEN3 "Build Eigen3 library" ON)
option(BUILD_ABSEIL "Build Abseil library" ON)
option(BUILD_CERES "Build Ceres Solver" ON)
option(BUILD_SOPHUS "Build Sophus library" OFF)
option(BUILD_ARGS "Build args command line parser (with bash completion)" OFF)
option(BUILD_MINIZ "Build miniz compression library" OFF)
option(BUILD_SIMDMATH "Build SIMDMath" ON)
cmake_dependent_option(BUILD_TINYEXR "Build tinyexr OpenEXR loader" OFF
  "BUILD_MINIZ" OFF)
cmake_dependent_option(BUILD_GRIDSEARCH "Build GridSearch" OFF
  "BUILD_SIMDMATH" OFF)
option(BUILD_GTSAM "Build GTSAM (factor graphs, iSAM2)" OFF)

# Optional accelerator support (disabled by default for simple builds)
option(USE_MKL "Enable Intel MKL (LAPACK) in Ceres" OFF)
option(USE_TBB "Enable TBB threading in Ceres" OFF)
option(USE_SUITESPARSE "Enable SuiteSparse in Ceres" OFF)

# Build shared libraries (reduces binary size but requires .so at runtime)
option(BUILD_SHARED_LIBS "Build shared libraries instead of static" OFF)

#------------------------------------------------------------------------------
# MKL detection (for Ceres LAPACK) - uses spsMKL for detection
#------------------------------------------------------------------------------
set(EP_NO_OPENMP_ARGS "")
if(USE_MKL)
  include(spsMKL)
  sps_find_mkl()

  if(NOT SPS_MKL_FOUND)
    message(FATAL_ERROR "USE_MKL=ON but MKL not found. Set MKLROOT")
  endif()

  # TODO BEGIN: Move to spsMKL
  
  # Determine BLA_VENDOR based on whether threaded MKL is available
  # SPS_MKL_THREADED and IOMP5_LIB_DIR are set by spsMKL.cmake
  # Use ILP64 (64-bit integers)
  if(SPS_MKL_THREADED)
    set(MKL_BLA_VENDOR "Intel10_64ilp")  # Threaded ILP64
    message(STATUS "  BLA_VENDOR: ${MKL_BLA_VENDOR} (threaded, ILP64)")
  else()
    set(MKL_BLA_VENDOR "Intel10_64ilp_seq")  # Sequential ILP64
    set(IOMP5_LIB_DIR "")
    message(STATUS "  BLA_VENDOR: ${MKL_BLA_VENDOR} (sequential, ILP64)")
  endif()

  # Get MKLROOT - try multiple sources:
  # 1. Environment variable (user preference)
  # 2. MKL_ROOT from find_package(MKL CONFIG) in spsMKL.cmake
  # 3. Derive from MKL_CORE_LIB path (find_library fallback in spsMKL.cmake)
  if(DEFINED ENV{MKLROOT})
    set(SPS_MKLROOT "$ENV{MKLROOT}")
  elseif(MKL_ROOT)
    # Set by find_package(MKL CONFIG) - oneAPI CMake config
    set(SPS_MKLROOT "${MKL_ROOT}")
  elseif(MKL_CORE_LIB)
    # MKL_CORE_LIB is set by sps_find_mkl() via find_library
    # e.g., /opt/intel/oneapi/mkl/latest/lib/libmkl_core.so -> /opt/intel/oneapi/mkl/latest
    get_filename_component(_mkl_lib_dir "${MKL_CORE_LIB}" DIRECTORY)
    get_filename_component(SPS_MKLROOT "${_mkl_lib_dir}" DIRECTORY)
  endif()

  # TODO END: Move to spsMKL
  
  # Disable other openmp libraries
  sps_ep_args_disable_openmp(EP_NO_OPENMP_ARGS)
  
  message(STATUS "  SPS_MKLROOT: ${SPS_MKLROOT}")
endif()


#------------------------------------------------------------------------------
# TBB detection (for Ceres threading)
#------------------------------------------------------------------------------
if(USE_TBB)
  include(spsTBB)
  if(NOT TBB_FOUND)
    message(FATAL_ERROR "USE_TBB=ON but TBB not found")
  endif()
  message(STATUS "TBB_DIR: ${TBB_DIR}")
endif()

set(_base_install_rpath "${CMAKE_INSTALL_PREFIX}/lib")

# Additional RPATH for MKL (if enabled). TODO: Move the MKL part to spsMKL (contain mkl and iomp5)
set(EP_MKL_RPATH_ARGS "")
if(USE_MKL AND SPS_MKLROOT)
  set(_mkl_rpath_list "${_base_install_rpath}" "${SPS_MKLROOT}/lib")
  if(IOMP5_LIB_DIR)
    list(APPEND _mkl_rpath_list "${IOMP5_LIB_DIR}")
  endif()

  string(REPLACE ";" "$<SEMICOLON>" _mkl_rpath_str "${_mkl_rpath_list}")
  set(EP_MKL_RPATH_ARGS "-DCMAKE_INSTALL_RPATH:STRING=${_mkl_rpath_str}")
endif()

# Common CMake arguments for all ExternalProject_Add
set(COMMON_CMAKE_ARGS
  -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}
  -DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}
  -DCMAKE_INSTALL_RPATH:STRING=${_base_install_rpath}
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON
  -DCMAKE_CXX_STANDARD=17
  -DBUILD_SHARED_LIBS=${BUILD_SHARED_LIBS}
)

if (BUILD_CATCH2)
  message("Catch2 will be build")
  # Google's test framework
  ExternalProject_Add(Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG        v${CATCH2_VERSION}
    GIT_SHALLOW TRUE
    CMAKE_ARGS
      -DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}
      -DBUILD_SHARED_LIBS=${BUILD_SHARED_LIBS}
      -DCMAKE_TOOLCHAIN_FILE=${CMAKE_TOOLCHAIN_FILE}
      ${ASAN_CMAKE_ARGS}
    LOG_BUILD ${EP_LOG_LEVEL}
    LOG_CONFIGURE ${EP_LOG_LEVEL}
    LOG_INSTALL ${EP_LOG_LEVEL})
endif()

#------------------------------------------------------------------------------
# Eigen3 - Header-only linear algebra library (no dependencies)
#------------------------------------------------------------------------------
if(BUILD_EIGEN3)
  message(STATUS "Will build Eigen3 ${EIGEN3_VERSION}")
  ExternalProject_Add(Eigen3
    GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
    GIT_TAG        ${EIGEN3_VERSION}
    GIT_SHALLOW    TRUE
    UPDATE_COMMAND ""
    CMAKE_ARGS
      ${COMMON_CMAKE_ARGS}
      -DCMAKE_Fortran_COMPILER:FILEPATH=
      -DEIGEN_BUILD_DOC=OFF
      -DEIGEN_BUILD_TESTING=OFF
      -DBUILD_TESTING=OFF
    LOG_BUILD ${EP_LOG_LEVEL}
    LOG_CONFIGURE ${EP_LOG_LEVEL}
    LOG_INSTALL ${EP_LOG_LEVEL}
  )
endif()

#------------------------------------------------------------------------------
# Abseil - Google's C++ common libraries (no dependencies)
# TODO: BUILD_SHARED_LIBS=ON fails on Windows with Abseil 20230125.3
#       MSVC doesn't recognize cxx_std_17 feature in CMAKE_CXX_COMPILE_FEATURES
#       Options: update to newer Abseil version or disable shared libs for Abseil
#------------------------------------------------------------------------------
if(BUILD_ABSEIL)
  message(STATUS "Will build Abseil ${ABSEIL_VERSION}")
  ExternalProject_Add(Abseil
    GIT_REPOSITORY https://github.com/abseil/abseil-cpp.git
    GIT_TAG        ${ABSEIL_VERSION}
    GIT_SHALLOW    TRUE
    UPDATE_COMMAND ""
    CMAKE_ARGS
      ${COMMON_CMAKE_ARGS}
      -DABSL_BUILD_TESTING=OFF
      -DABSL_USE_GOOGLETEST_HEAD=OFF
      -DABSL_ENABLE_INSTALL=ON
      -DABSL_PROPAGATE_CXX_STD=ON
    LOG_BUILD ${EP_LOG_LEVEL}
    LOG_CONFIGURE ${EP_LOG_LEVEL}
    LOG_INSTALL ${EP_LOG_LEVEL}
  )
endif()

#------------------------------------------------------------------------------
# SuiteSparse - Sparse matrix factorization with optional GPU acceleration
# (depends on Eigen3, optionally CUDA)
#------------------------------------------------------------------------------
if(USE_SUITESPARSE)
  # SuiteSparse requires a BLAS library
  find_package(BLAS QUIET)
  if(NOT BLAS_FOUND AND NOT USE_MKL)
    message(FATAL_ERROR
      "SuiteSparse requires a BLAS library.\n"
      "Options:\n"
      "  -DUSE_MKL=ON\n"
      "  Install OpenBLAS (apt, brew, vcpkg, etc.)"
    )
  endif()

  message(STATUS "Will build SuiteSparse ${SUITESPARSE_VERSION} (GPU: ${SPS_USE_CUDA})")

  set(SUITESPARSE_DEPENDS "")
  if(BUILD_EIGEN3)
    list(APPEND SUITESPARSE_DEPENDS Eigen3)
  endif()

  set(SUITESPARSE_CMAKE_ARGS
    ${COMMON_CMAKE_ARGS}
    -DSUITESPARSE_USE_FORTRAN=OFF
    -DBUILD_TESTING=OFF
  )
  set(SUITESPARSE_CMAKE_CACHE_ARGS
    "-DSUITESPARSE_ENABLE_PROJECTS:STRING=suitesparse_config$<SEMICOLON>amd$<SEMICOLON>colamd$<SEMICOLON>camd$<SEMICOLON>ccolamd$<SEMICOLON>cholmod$<SEMICOLON>spqr"
  )

  # Use MKL for SuiteSparse if available, otherwise Generic BLAS
  if(USE_MKL)
    # SuiteSparse allows bypassing FindBLAS by setting BLAS_LIBRARIES directly
    # Use cache vars if available (Method 2), otherwise construct from MKLROOT (Method 1)
    if(MKL_INTEL_ILP64_LIB AND MKL_CORE_LIB)
      # Method 2: Library paths from find_library in spsMKL.cmake
      set(_mkl_libs "${MKL_INTEL_ILP64_LIB}" "${MKL_CORE_LIB}")
      if(SPS_MKL_THREADED AND MKL_INTEL_THREAD_LIB AND IOMP5_LIB)
        list(APPEND _mkl_libs "${MKL_INTEL_THREAD_LIB}" "${IOMP5_LIB}")
      elseif(MKL_SEQUENTIAL_LIB)
        list(APPEND _mkl_libs "${MKL_SEQUENTIAL_LIB}")
      endif()
    else()
      # NOT TESTED
      # Method 1: Construct from MKLROOT (oneAPI CMake config)
      # Use CMake's platform-specific library naming conventions
      if(WIN32)
        set(_mkl_lib_dir "${SPS_MKLROOT}/lib/intel64")
        set(_mkl_prefix "")
        set(_mkl_suffix "${CMAKE_IMPORT_LIBRARY_SUFFIX}")  # .lib
        set(_iomp5_name "libiomp5md")
      else()
        set(_mkl_lib_dir "${SPS_MKLROOT}/lib")
        set(_mkl_prefix "${CMAKE_SHARED_LIBRARY_PREFIX}")  # lib
        set(_mkl_suffix "${CMAKE_SHARED_LIBRARY_SUFFIX}")  # .so
        set(_iomp5_name "iomp5")
      endif()

      set(_mkl_libs
        "${_mkl_lib_dir}/${_mkl_prefix}mkl_intel_ilp64${_mkl_suffix}"
        "${_mkl_lib_dir}/${_mkl_prefix}mkl_core${_mkl_suffix}"
      )
      if(SPS_MKL_THREADED)
        list(APPEND _mkl_libs
          "${_mkl_lib_dir}/${_mkl_prefix}mkl_intel_thread${_mkl_suffix}"
          "${IOMP5_LIB_DIR}/${_mkl_prefix}${_iomp5_name}${_mkl_suffix}"
        )
      else()
        list(APPEND _mkl_libs "${_mkl_lib_dir}/${_mkl_prefix}mkl_sequential${_mkl_suffix}")
      endif()
    endif()

    # Convert to semicolon-separated string for CMake cache arg
    string(REPLACE ";" "$<SEMICOLON>" _mkl_libs_str "${_mkl_libs}")

    list(APPEND SUITESPARSE_CMAKE_ARGS
      -DSUITESPARSE_USE_64BIT_BLAS=ON
    )
    list(APPEND SUITESPARSE_CMAKE_CACHE_ARGS
      "-DCMAKE_PREFIX_PATH:STRING=${CMAKE_INSTALL_PREFIX}"
      "-DBLAS_LIBRARIES:STRING=${_mkl_libs_str}"
      "-DLAPACK_LIBRARIES:STRING=${_mkl_libs_str}"
      "-DBLAS_INCLUDE_DIRS:STRING=${SPS_MKLROOT}/include"
    )
    message(STATUS "  SuiteSparse BLAS: ${_mkl_libs}")
    list(APPEND SUITESPARSE_CMAKE_ARGS ${EP_MKL_RPATH_ARGS})    
  else()
    list(APPEND SUITESPARSE_CMAKE_ARGS
      -DCMAKE_PREFIX_PATH=${CMAKE_INSTALL_PREFIX}
      -DBLA_VENDOR=Generic
    )
  endif()

  # Enable CUDA for CHOLMOD if requested
  list(APPEND SUITESPARSE_CMAKE_ARGS -DSUITESPARSE_USE_CUDA=${SPS_USE_CUDA})
  if(SPS_USE_CUDA)
    list(APPEND SUITESPARSE_CMAKE_ARGS
      -DCMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES}
      -DSUITESPARSE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES}
      -DCMAKE_CUDA_COMPILER=${CMAKE_CUDA_COMPILER}
    )
  endif()
  list(APPEND SUITESPARSE_CMAKE_ARGS
    ${EP_NO_OPENMP_ARGS}    
    -DSUITESPARSE_USE_OPENMP=OFF
  )

  ExternalProject_Add(SuiteSparse
    GIT_REPOSITORY https://github.com/DrTimothyAldenDavis/SuiteSparse.git
    GIT_TAG        v${SUITESPARSE_VERSION}
    GIT_SHALLOW    TRUE
    UPDATE_COMMAND ""
    DEPENDS        ${SUITESPARSE_DEPENDS}
    CMAKE_ARGS     ${SUITESPARSE_CMAKE_ARGS}
    CMAKE_CACHE_ARGS ${SUITESPARSE_CMAKE_CACHE_ARGS}
    LOG_BUILD ${EP_LOG_LEVEL}
    LOG_CONFIGURE ${EP_LOG_LEVEL}
    LOG_INSTALL ${EP_LOG_LEVEL}
  )
endif()

#------------------------------------------------------------------------------
# Ceres Solver - Nonlinear least squares (depends on Eigen3, Abseil)
#------------------------------------------------------------------------------
if(BUILD_CERES)
  message(STATUS "Will build Ceres ${CERES_VERSION}")

  set(CERES_DEPENDS "")
  if(BUILD_EIGEN3)
    list(APPEND CERES_DEPENDS Eigen3)
  else()
    # When not building Eigen, explicitly tell Ceres where to find it
    # Assumes Eigen was previously installed to CMAKE_INSTALL_PREFIX
    set(EIGEN3_DIR_HINT "${CMAKE_INSTALL_PREFIX}/share/eigen3/cmake")
    if(EXISTS "${EIGEN3_DIR_HINT}")
      message(STATUS "  Using pre-installed Eigen3: ${EIGEN3_DIR_HINT}")
    else()
      message(WARNING "BUILD_EIGEN3=OFF but Eigen3 not found at ${EIGEN3_DIR_HINT}")
    endif()
  endif()
  if(BUILD_ABSEIL)
    list(APPEND CERES_DEPENDS Abseil)
  endif()
  if(USE_SUITESPARSE)
    list(APPEND CERES_DEPENDS SuiteSparse)
  endif()

  # Base Ceres arguments - minimal build
  set(CERES_CMAKE_ARGS
    ${COMMON_CMAKE_ARGS}
    -DCMAKE_PREFIX_PATH=${CMAKE_INSTALL_PREFIX}
    -DBUILD_TESTING=OFF
    -DBUILD_EXAMPLES=OFF
    -DBUILD_BENCHMARKS=OFF
    -DBUILD_DOCUMENTATION=OFF
    -DMINIGLOG=ON
    -DGFLAGS=OFF
    -DSUITESPARSE=OFF
    -DCXSPARSE=OFF
    ${EP_NO_OPENMP_ARGS}    
    -DACCELERATESPARSE=OFF
    -DEIGENSPARSE=ON
    -DUSE_CUDA=OFF
  )
  set(CERES_CMAKE_CACHE_ARGS "")

  # CUDA support
  if(SPS_USE_CUDA)
    message(STATUS "  Ceres: CUDA enabled (arch=${CMAKE_CUDA_ARCHITECTURES})")
    list(APPEND CERES_CMAKE_ARGS
      -DUSE_CUDA=ON
      -DCMAKE_CUDA_COMPILER=${CMAKE_CUDA_COMPILER}
      -DCUDA_TOOLKIT_ROOT_DIR=${CUDA_TOOLKIT_ROOT}
    )
    # Use CMAKE_CACHE_ARGS to ensure architecture is set correctly
    list(APPEND CERES_CMAKE_CACHE_ARGS
      "-DCMAKE_CUDA_ARCHITECTURES:STRING=${CMAKE_CUDA_ARCHITECTURES}"
    )
  endif()

  # MKL/LAPACK support
  if(USE_MKL)
    message(STATUS "  Ceres: MKL/LAPACK enabled (${MKL_BLA_VENDOR})")
    # Build CMAKE_LIBRARY_PATH - include iomp5 dir only if available
    set(_ceres_lib_path "${SPS_MKLROOT}/lib")
    if(IOMP5_LIB_DIR)
      set(_ceres_lib_path "${_ceres_lib_path};${IOMP5_LIB_DIR}")
    endif()
    list(APPEND CERES_CMAKE_ARGS
      -DLAPACK=ON
      -DBLA_VENDOR=${MKL_BLA_VENDOR}
    )
    # Use CMAKE_CACHE_ARGS for paths with semicolons (list values)
    list(APPEND CERES_CMAKE_CACHE_ARGS
      "-DCMAKE_PREFIX_PATH:STRING=${CMAKE_INSTALL_PREFIX};${SPS_MKLROOT}"
      "-DCMAKE_LIBRARY_PATH:STRING=${_ceres_lib_path}"
    )
    list(APPEND CERES_CMAKE_ARGS ${EP_MKL_RPATH_ARGS})    
  else()
    list(APPEND CERES_CMAKE_ARGS -DLAPACK=OFF)
  endif()

  # TBB threading support
  if(USE_TBB)
    message(STATUS "  Ceres: TBB threading enabled")
    list(APPEND CERES_CMAKE_ARGS
      -DCERES_THREADING_MODEL=TBB
      -DTBB_DIR=${TBB_DIR}
    )
  else()
    find_package(Threads QUIET)
    list(APPEND CERES_CMAKE_ARGS
      -DCERES_THREADING_MODEL=CXX_THREADS
    )
  endif()

  # SuiteSparse support
  if(USE_SUITESPARSE)
    message(STATUS "  Ceres: SuiteSparse enabled")
    list(APPEND CERES_CMAKE_ARGS
      -DSUITESPARSE=ON
      -DSuiteSparse_DIR=${CMAKE_INSTALL_PREFIX}/lib/cmake/suitesparse-${SUITESPARSE_VERSION}
    )
  endif()

  # Patch Ceres to respect CMAKE_CUDA_ARCHITECTURES if already set
  # Ceres unconditionally overwrites it, which breaks custom arch settings
  set(CERES_PATCH_CMD "")
  if(SPS_USE_CUDA)
    set(CERES_PATCH_CMD
      git apply --reverse --check --ignore-whitespace ${CMAKE_CURRENT_SOURCE_DIR}/patches/ceres-cuda-arch.patch
      || git apply --ignore-whitespace ${CMAKE_CURRENT_SOURCE_DIR}/patches/ceres-cuda-arch.patch
    )
  endif()

  ExternalProject_Add(Ceres
    GIT_REPOSITORY https://github.com/ceres-solver/ceres-solver.git
    GIT_TAG        ${CERES_VERSION}
    GIT_SHALLOW    TRUE
    GIT_CONFIG     core.autocrlf=false
    UPDATE_COMMAND ""
    PATCH_COMMAND  ${CERES_PATCH_CMD}
    DEPENDS        ${CERES_DEPENDS}
    CMAKE_ARGS     ${CERES_CMAKE_ARGS}
    CMAKE_CACHE_ARGS ${CERES_CMAKE_CACHE_ARGS}
    LOG_BUILD ${EP_LOG_LEVEL}
    LOG_CONFIGURE ${EP_LOG_LEVEL}
    LOG_INSTALL ${EP_LOG_LEVEL}
  )
endif()

#------------------------------------------------------------------------------
# Sophus - Lie groups library (depends on Eigen3, optionally Ceres)
#------------------------------------------------------------------------------
if(BUILD_SOPHUS)
  message(STATUS "Will build Sophus ${SOPHUS_VERSION}")

  set(SOPHUS_DEPENDS "")
  if(BUILD_EIGEN3)
    list(APPEND SOPHUS_DEPENDS Eigen3)
  endif()
  if(BUILD_CERES)
    list(APPEND SOPHUS_DEPENDS Ceres)
  endif()

  ExternalProject_Add(Sophus
    GIT_REPOSITORY https://github.com/strasdat/Sophus.git
    GIT_TAG        ${SOPHUS_VERSION}
    GIT_SHALLOW    TRUE
    UPDATE_COMMAND ""
    DEPENDS        ${SOPHUS_DEPENDS}
    CMAKE_ARGS
      ${COMMON_CMAKE_ARGS}
      -DCMAKE_PREFIX_PATH=${CMAKE_INSTALL_PREFIX}
      -DBUILD_SOPHUS_TESTS=OFF
      -DBUILD_SOPHUS_EXAMPLES=OFF
      -DSOPHUS_USE_BASIC_LOGGING=ON
    LOG_BUILD ${EP_LOG_LEVEL}
    LOG_CONFIGURE ${EP_LOG_LEVEL}
    LOG_INSTALL ${EP_LOG_LEVEL}
  )
endif()

#------------------------------------------------------------------------------
# GTSAM - Factor graphs, iSAM2 incremental smoothing (depends on Eigen3)
# Boost-free build: serialization and boost features disabled.
# Pinned to a develop commit (see versions.txt) matching the local
# gtsam checkout, so the installed library and debuggable source agree.
#------------------------------------------------------------------------------
if(BUILD_GTSAM)
  message(STATUS "Will build GTSAM ${GTSAM_VERSION}")

  set(GTSAM_DEPENDS "")
  if(BUILD_EIGEN3)
    list(APPEND GTSAM_DEPENDS Eigen3)
  endif()

  set(GTSAM_CMAKE_ARGS
    ${COMMON_CMAKE_ARGS}
    -DCMAKE_PREFIX_PATH=${CMAKE_INSTALL_PREFIX}
    -DGTSAM_USE_SYSTEM_EIGEN=ON
    -DGTSAM_ENABLE_BOOST_SERIALIZATION=OFF
    -DGTSAM_USE_BOOST_FEATURES=OFF
    -DGTSAM_BUILD_TESTS=OFF
    -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF
    -DGTSAM_BUILD_UNSTABLE=OFF
    -DGTSAM_BUILD_PYTHON=OFF
    -DGTSAM_BUILD_DOCS=OFF
    # Skylake (AVX2, no AVX-512) matching SPS_DISABLE_AVX512 in
    # spsCompilerPlatformFlags.cmake: GCC 14 + AVX-512 trips a false-positive
    # -Werror=array-bounds inside GTSAM. EIGEN_MAX_ALIGN_BYTES pinned to match
    # the app in every config: differing Eigen alignment across the library
    # boundary corrupts the heap.
    # -Wno-error=array-bounds: GCC 14 + Eigen 3.4 AVX loads on small fixed-size
    # matrices raise a false-positive array-bounds warning that GTSAM's
    # -Werror turns fatal (newer Eigen suppresses it internally).
    -DGTSAM_BUILD_WITH_MARCH_NATIVE=OFF
    "-DCMAKE_CXX_FLAGS=-DEIGEN_MAX_ALIGN_BYTES=64 -march=skylake -Wno-error=array-bounds"
  )

  # TBB threading support (parallel Bayes tree elimination)
  if(USE_TBB)
    message(STATUS "  GTSAM: TBB threading enabled")
    list(APPEND GTSAM_CMAKE_ARGS
      -DGTSAM_WITH_TBB=ON
      -DTBB_DIR=${TBB_DIR}
    )
  else()
    list(APPEND GTSAM_CMAKE_ARGS -DGTSAM_WITH_TBB=OFF)
  endif()

  ExternalProject_Add(gtsam
    GIT_REPOSITORY https://github.com/borglab/gtsam.git
    GIT_TAG        ${GTSAM_VERSION}
    GIT_SHALLOW    FALSE
    UPDATE_COMMAND ""
    DEPENDS        ${GTSAM_DEPENDS}
    CMAKE_ARGS     ${GTSAM_CMAKE_ARGS}
    LOG_BUILD ${EP_LOG_LEVEL}
    LOG_CONFIGURE ${EP_LOG_LEVEL}
    LOG_INSTALL ${EP_LOG_LEVEL}
  )
endif()

#------------------------------------------------------------------------------
# args - Command line parser with bash completion (header-only, no dependencies)
# https://github.com/Taywee/args
#------------------------------------------------------------------------------
if(BUILD_ARGS)
  message(STATUS "Will build args ${ARGS_VERSION}")
  ExternalProject_Add(args
    GIT_REPOSITORY https://github.com/Taywee/args.git
    GIT_TAG        ${ARGS_VERSION}
    GIT_SHALLOW    TRUE
    UPDATE_COMMAND ""
    CMAKE_ARGS
      ${COMMON_CMAKE_ARGS}
      -DARGS_BUILD_EXAMPLE=OFF
      -DARGS_BUILD_UNITTESTS=OFF
    LOG_BUILD ${EP_LOG_LEVEL}
    LOG_CONFIGURE ${EP_LOG_LEVEL}
    LOG_INSTALL ${EP_LOG_LEVEL}
  )
endif()

#------------------------------------------------------------------------------
# miniz - Compression library (no dependencies)
#------------------------------------------------------------------------------
if(BUILD_MINIZ)
  message(STATUS "Will build miniz ${MINIZ_VERSION}")
  ExternalProject_Add(miniz
    GIT_REPOSITORY https://github.com/richgel999/miniz.git
    GIT_TAG        ${MINIZ_VERSION}
    GIT_SHALLOW    TRUE
    UPDATE_COMMAND ""
    CMAKE_ARGS
      ${COMMON_CMAKE_ARGS}
      -DBUILD_EXAMPLES=OFF
      -DBUILD_FUZZERS=OFF
      -DBUILD_HEADER_ONLY=OFF
      -DBUILD_SHARED_LIBS=OFF
      -DINSTALL_PROJECT=ON
    LOG_BUILD ${EP_LOG_LEVEL}
    LOG_CONFIGURE ${EP_LOG_LEVEL}
    LOG_INSTALL ${EP_LOG_LEVEL}
  )
endif()

#------------------------------------------------------------------------------
# tinyexr - OpenEXR loader (header-only, depends on miniz)
# Note: tinyexr doesn't have a proper CMake install, so we just copy the header
#------------------------------------------------------------------------------
if(BUILD_TINYEXR)
  message(STATUS "Will build tinyexr ${TINYEXR_VERSION}")

  set(TINYEXR_DEPENDS "")
  if(BUILD_MINIZ)
    list(APPEND TINYEXR_DEPENDS miniz)
  endif()

  # Generate tinyexrConfig.cmake from template
  configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/tinyexrConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/tinyexrConfig.cmake
    @ONLY
  )

  ExternalProject_Add(tinyexr
    GIT_REPOSITORY https://github.com/syoyo/tinyexr.git
    GIT_TAG        ${TINYEXR_VERSION}
    GIT_SHALLOW    TRUE
    GIT_SUBMODULES ""
    UPDATE_COMMAND ""
    DEPENDS        ${TINYEXR_DEPENDS}
    CONFIGURE_COMMAND ""
    BUILD_COMMAND ""
    INSTALL_COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_INSTALL_PREFIX}/include/tinyexr
            COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_INSTALL_PREFIX}/lib/cmake/tinyexr
            COMMAND ${CMAKE_COMMAND} -E copy <SOURCE_DIR>/tinyexr.h ${CMAKE_INSTALL_PREFIX}/include/tinyexr/
            COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_CURRENT_BINARY_DIR}/tinyexrConfig.cmake ${CMAKE_INSTALL_PREFIX}/lib/cmake/tinyexr/
    LOG_INSTALL ${EP_LOG_LEVEL}
  )
endif()

if (BUILD_SIMDMATH)
  ExternalProject_Add(simdmath
    GIT_REPOSITORY git@github.com:JensMunkHansen/SIMDMath.git
    GIT_TAG        ${SIMDMATH_VERSION}
    GIT_SHALLOW    FALSE
    UPDATE_COMMAND ""
    CMAKE_ARGS
      ${COMMON_CMAKE_ARGS}
      -DBUILD_TESTING=OFF
    LOG_BUILD ${EP_LOG_LEVEL}
    LOG_CONFIGURE ${EP_LOG_LEVEL}
    LOG_INSTALL ${EP_LOG_LEVEL}
  )
endif()

if (BUILD_GRIDSEARCH)
  ExternalProject_Add(gridsearch
    GIT_REPOSITORY git@github.com:JensMunkHansen/GridSearch.git
    GIT_TAG        main
    GIT_SHALLOW    FALSE
    UPDATE_COMMAND ""
    DEPENDS        simdmath
    CMAKE_ARGS
      ${COMMON_CMAKE_ARGS}
      -DBUILD_TESTING=OFF
      -DSIMDMath_DIR=${CMAKE_INSTALL_PREFIX}
      -DGRIDSEARCH_EXHAUSTIVE_SEARCH=OFF
    LOG_BUILD ${EP_LOG_LEVEL}
    LOG_CONFIGURE ${EP_LOG_LEVEL}
    LOG_INSTALL ${EP_LOG_LEVEL}
  )
endif()
