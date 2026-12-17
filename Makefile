CXX = g++
MPICXX = mpicxx
CXXFLAGS = -O3 -std=c++11 -Wall -Wextra -pedantic

.PHONY: all clean
all: bin/poisson_seq bin/poisson_omp bin/poisson_mpi bin/poisson_hybrid bin/affinity_probe

bin:
	mkdir -p bin

bin/poisson_seq: src/solver.cpp | bin
	$(CXX) $(CXXFLAGS) $< -o $@

bin/poisson_omp: src/solver.cpp | bin
	$(CXX) $(CXXFLAGS) -fopenmp $< -o $@

bin/poisson_mpi: src/solver.cpp | bin
	OMPI_CXX=$(CXX) $(MPICXX) $(CXXFLAGS) -DUSE_MPI $< -o $@

bin/poisson_hybrid: src/solver.cpp | bin
	OMPI_CXX=$(CXX) $(MPICXX) $(CXXFLAGS) -DUSE_MPI -fopenmp $< -o $@

bin/affinity_probe: src/affinity_probe.cpp | bin
	$(CXX) $(CXXFLAGS) -fopenmp $< -o $@

bin/poisson_legacy_omp: benchmarks/legacy_solver.cpp | bin
	$(CXX) $(CXXFLAGS) -fopenmp $< -o $@

clean:
	rm -f bin/poisson_seq bin/poisson_omp bin/poisson_mpi bin/poisson_hybrid bin/affinity_probe
