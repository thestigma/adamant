# cmake/target_arch.cmake - the two things a build is for: a CPU architecture and one GPU compute capability.
# Included right after project() by the root project and by the standalone tools/vision configuration.
#
#   BASALT_ARM64    ON when the target is Arm64: the CPU kernels are NEON. OFF on x86-64 (AVX2 / AVX-512).
#   BASALT_CUDA_CC  89 (Ada) or 86 (Ampere) -- the compute capabilities Adamant builds for.
#                   It follows CMAKE_CUDA_ARCHITECTURES, which defaults to 89. The two are independent.
#                   (Adamant is the Ada/Ampere port of Basalt, which is Blackwell sm_120/121 only. sm_86/89 have no
#                   architecture-specific 'a' variant, so BASALT_CUDA_ARCH_A falls back to the plain capability.)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$" OR "${CMAKE_CXX_COMPILER_ARCHITECTURE_ID}" MATCHES "^ARM64")
  set(BASALT_ARM64 ON)
else()
  set(BASALT_ARM64 OFF)
endif()

# _basalt_cuda_arch_default is set before project() when the caller named no architecture; compiler detection then
# fills in the default of nvcc itself, which is replaced here.
if(_basalt_cuda_arch_default)
  set(CMAKE_CUDA_ARCHITECTURES 89 CACHE STRING "CUDA architectures" FORCE)
endif()

set(BASALT_CUDA_CC "")
foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
  string(REGEX REPLACE "[-a].*$" "" _base "${_a}")     # 89-real / 86a are still 89 / 86
  if(NOT _base MATCHES "^(86|89)$" OR (BASALT_CUDA_CC AND NOT _base STREQUAL BASALT_CUDA_CC))
    message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES is '${CMAKE_CUDA_ARCHITECTURES}': Adamant builds for one compute capability, 8.9 or 8.6 (sm_86 and sm_89 are compiled as separate entries)")
  endif()
  set(BASALT_CUDA_CC ${_base})
endforeach()
# the architecture of the targets that use the FP4 / block-scaled tensor-core instructions.
# sm_86 and sm_89 have no architecture-specific 'a' variant (that exists only for sm_90a+), so for the
# Ada/Ampere targets BASALT_CUDA_ARCH_A is the plain capability: the FP4/TMA bodies it would tag are
# excluded from the build by the sm_8x source guards (see the re-derivation notes).
if(BASALT_CUDA_CC LESS 90)
  set(BASALT_CUDA_ARCH_A "${BASALT_CUDA_CC}")
else()
  set(BASALT_CUDA_ARCH_A "${BASALT_CUDA_CC}a-real")
endif()
add_compile_definitions(BASALT_CUDA_CC=${BASALT_CUDA_CC})
if(BASALT_ARM64)
  include(${CMAKE_CURRENT_LIST_DIR}/arm64.cmake)
  basalt_arm64_global_flags()
  message(STATUS "basalt: Arm64, NEON CPU kernels; CUDA arch ${CMAKE_CUDA_ARCHITECTURES}")
else()
  message(STATUS "basalt: x86-64, AVX2 / AVX-512 CPU kernels; CUDA arch ${CMAKE_CUDA_ARCHITECTURES}")
endif()
