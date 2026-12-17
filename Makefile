CXX = g++
bin/poisson_seq: src/solver.cpp
	mkdir -p bin
	$(CXX) -O3 -std=c++11 $< -o $@
