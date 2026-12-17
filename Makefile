ARCH = sm_60
HOST_COMP = mpicc
NVCC = nvcc
HEADERS = src/problem.hpp src/profile.hpp
CXX = g++
MPICXX = mpicxx
CXXFLAGS = -O3 -std=c++11 -Wall -Wextra -pedantic

.PHONY: all clean
all: bin/poisson_seq bin/poisson_omp bin/poisson_mpi bin/poisson_hybrid bin/affinity_probe
ifneq ($(shell command -v $(NVCC) 2>/dev/null),)
all: gpu
endif

bin:
	mkdir -p bin

bin/poisson_seq: src/solver.cpp $(HEADERS) | bin
	$(CXX) $(CXXFLAGS) $< -o $@

bin/poisson_omp: src/solver.cpp $(HEADERS) | bin
	$(CXX) $(CXXFLAGS) -fopenmp $< -o $@

bin/poisson_mpi: src/solver.cpp $(HEADERS) | bin
	OMPI_CXX=$(CXX) $(MPICXX) $(CXXFLAGS) -DUSE_MPI $< -o $@

bin/poisson_hybrid: src/solver.cpp $(HEADERS) | bin
	OMPI_CXX=$(CXX) $(MPICXX) $(CXXFLAGS) -DUSE_MPI -fopenmp $< -o $@

bin/affinity_probe: src/affinity_probe.cpp | bin
	$(CXX) $(CXXFLAGS) -fopenmp $< -o $@

bin/poisson_legacy_omp: benchmarks/legacy_solver.cpp | bin
	$(CXX) $(CXXFLAGS) -fopenmp $< -o $@

PROFILE_BINS = bin/profile_seq bin/profile_omp bin/profile_mpi bin/profile_hybrid
.PHONY: profiles gpu cuda FORCE
profiles: $(PROFILE_BINS)
gpu: profiles cuda
cuda: bin/poisson_cuda
bin/profile_omp bin/profile_hybrid: PROFILE_OMP = -fopenmp
bin/profile_mpi bin/profile_hybrid: PROFILE_MPI = -DUSE_MPI
$(PROFILE_BINS): src/solver.cpp $(HEADERS) src/profile_main.hpp | bin
	OMPI_CXX=$(CXX) $(if $(PROFILE_MPI),$(MPICXX),$(CXX)) $(CXXFLAGS) -DPROFILE_RUN $(PROFILE_MPI) $(PROFILE_OMP) $< -o $@

# Rebuild even after a change of ARCH or HOST_COMP.
bin/poisson_cuda: src/cuda_solver.cu $(HEADERS) src/profile_main.hpp FORCE | bin
	@case "$(ARCH)" in sm_35|sm_60) ;; *) echo "Use ARCH=sm_35 or ARCH=sm_60"; exit 2;; esac
	OMPI_CC=gcc $(NVCC) -O3 -std=c++11 -arch=$(ARCH) -ccbin $(HOST_COMP) -DUSE_MPI -DPROFILE_RUN --fmad=false $< -o $@ -lstdc++ -lm

clean:
	rm -f $(PROFILE_BINS) bin/poisson_cuda
	rm -f bin/poisson_seq bin/poisson_omp bin/poisson_mpi bin/poisson_hybrid bin/affinity_probe
